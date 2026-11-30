# data_processor.py
import os
import warnings
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import Config
from utils import (
    list_csv_files, dtw_distance, tail_dependence, granger_cause,
    normalize_adj, dense_to_sparse_edge_index, ascii_bar
)

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


_DATE_CANDIDATES = [
    "date", "Date", "DATE", "datetime", "DateTime", "trade_date",
    "交易日期", "日期", "time", "Time", "timestamp"
]


# =====================================================
# Robust CSV reading
# =====================================================
def _read_csv_robust(path):
    encodings = ["utf-8-sig", "utf-8", "gbk", "gb18030", "latin-1"]
    seps = [",", ";", "\t", "|"]
    last_err = None
    for enc in encodings:
        for sep in seps:
            try:
                df = pd.read_csv(path, encoding=enc, sep=sep, nrows=50, header=None)
                header_row = 0
                for r in range(min(10, len(df))):
                    row_vals = [str(x).strip().lower() for x in df.iloc[r].tolist()]
                    if any(v in ("date", "close", "日期", "收盘价",
                                 "trade_date", "datetime") for v in row_vals):
                        header_row = r
                        break
                df = pd.read_csv(path, encoding=enc, sep=sep,
                                 header=header_row, skipinitialspace=True)
                if df.shape[1] >= 2 and len(df) > 0:
                    return df, enc, sep, header_row
            except Exception as e:
                last_err = e
                continue
    raise RuntimeError(f"Cannot read {path}: {last_err}")


def _find_date_col(df):
    cleaned = {}
    for c in df.columns:
        key = str(c).replace("\ufeff", "").strip()
        cleaned[key] = c
    df.columns = list(cleaned.keys())

    for cand in _DATE_CANDIDATES:
        if cand in df.columns:
            return cand
    for c in df.columns:
        low = str(c).lower()
        if "date" in low or "日期" in low or "time" in low:
            return c
    return None


def load_single(path, cfg=Config):
    df, enc, sep, hrow = _read_csv_robust(path)
    date_col = _find_date_col(df)

    if date_col is None:
        raise ValueError(
            f"{path} is missing a date column.\n"
            f"  encoding={enc}, sep={repr(sep)}, header_row={hrow}\n"
            f"  actual columns (first 20)= {[str(c) for c in df.columns[:20]]}\n"
            f"  expected one of: {_DATE_CANDIDATES}"
        )

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    n_bad = int(df[date_col].isna().sum())
    if n_bad > 0:
        print(f"[warn] {os.path.basename(path)}: dropped {n_bad} rows with unparsable date")
        df = df.dropna(subset=[date_col])
    if len(df) == 0:
        raise ValueError(f"{path}: date column is entirely unparsable")

    df = df.sort_values(date_col).reset_index(drop=True)
    if date_col != "date":
        df = df.rename(columns={date_col: "date"})

    for c in df.columns:
        if c == "date":
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce")

    if "close" not in df.columns:
        alias = {"收盘价": "close", "close_price": "close", "收盘": "close"}
        for k, v in alias.items():
            if k in df.columns:
                df = df.rename(columns={k: v})
                break
    if "close" not in df.columns:
        raise ValueError(
            f"{path} is missing a 'close' column. columns (first 30): {list(df.columns)[:30]}"
        )

    close = df["close"].astype(float)
    fut_ret = close.shift(-cfg.PRED_HORIZON) / close - 1.0
    df = df.copy()
    df["y"] = fut_ret.values
    return df


# =====================================================
# Feature construction (feat_cols globally consistent, missing -> 0)
# =====================================================
def build_tech_features(df, feat_cols, cfg=Config):
    if len(feat_cols) == 0:
        raise ValueError("feat_cols is empty, cannot build technical features")

    X = np.zeros((len(df), len(feat_cols)), dtype=np.float64)
    for k, c in enumerate(feat_cols):
        if c in df.columns:
            X[:, k] = df[c].astype(float).values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    win = min(252, len(df))
    if win >= 10:
        rmean = pd.DataFrame(X).rolling(win, min_periods=5).mean().values
        rstd = pd.DataFrame(X).rolling(win, min_periods=5).std().values + 1e-8
        X = (X - rmean) / rstd
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X = np.clip(X, -5, 5)
    return X


def build_factor_exposure(X_tech, cfg=Config):
    T = len(X_tech)
    if T == 0:
        return np.zeros((0, cfg.N_FACTORS))
    F = X_tech.shape[1]
    chunks = np.array_split(np.arange(F), cfg.N_FACTORS)
    out = np.zeros((T, cfg.N_FACTORS))
    for k, idx in enumerate(chunks):
        if len(idx) > 0:
            out[:, k] = X_tech[:, idx].mean(axis=1)
    return out


# =====================================================
# Graph construction
# =====================================================
def build_graphs_on_date(tech_dict, factor_dict, date_idx, stock_ids, cfg=Config):
    N = len(stock_ids)
    adj_fund = np.zeros((N, N))
    adj_risk = np.zeros((N, N))
    adj_sent = np.zeros((N, N))

    def get_rets(sid, end_idx, lookback):
        X = tech_dict[sid]
        if end_idx >= len(X):
            end_idx = len(X) - 1
        start = max(0, end_idx - lookback)
        seg = X[start:end_idx + 1]
        if len(seg) < 5:
            return np.zeros(lookback)
        return np.diff(seg[:, 0])

    # Fundamental subgraph
    F = np.stack([factor_dict[sid] for sid in stock_ids], axis=0)
    norms = np.linalg.norm(F, axis=1, keepdims=True) + 1e-8
    Fn = F / norms
    sim = Fn @ Fn.T
    adj_fund = np.where(sim >= cfg.FUND_SIM_THRESH, sim, 0.0)
    np.fill_diagonal(adj_fund, 0.0)

    # Risk subgraph
    pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
    max_pairs = 200
    if len(pairs) > max_pairs:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(pairs), size=max_pairs, replace=False)
        pairs = [pairs[k] for k in idx]

    for i, j in pairs:
        ri = get_rets(stock_ids[i], date_idx, cfg.RISK_LOOKBACK)
        rj = get_rets(stock_ids[j], date_idx, cfg.RISK_LOOKBACK)
        n = min(len(ri), len(rj))
        if n < 20:
            continue
        up, lo = tail_dependence(ri[-n:], rj[-n:], q=0.1)
        w = cfg.RISK_TAIL_ETA * up + (1 - cfg.RISK_TAIL_ETA) * lo
        if w <= 0:
            continue
        p_ij = granger_cause(ri[-n:], rj[-n:], maxlag=3)
        p_ji = granger_cause(rj[-n:], ri[-n:], maxlag=3)
        if p_ij < cfg.GRANGER_P:
            adj_risk[i, j] = w
        if p_ji < cfg.GRANGER_P:
            adj_risk[j, i] = w
        if p_ij >= cfg.GRANGER_P and p_ji >= cfg.GRANGER_P:
            adj_risk[i, j] = adj_risk[j, i] = 0.5 * w

    # Behavioral subgraph
    def get_attention(sid, end_idx):
        X = tech_dict[sid]
        start = max(0, end_idx - cfg.SENT_LOOKBACK + 1)
        seg = X[start:end_idx + 1]
        if len(seg) == 0:
            return np.zeros(1)
        k = min(3, seg.shape[1] - 1)
        return seg[:, k]

    sent_pairs = pairs[: min(len(pairs), 150)]
    for i, j in sent_pairs:
        ci = get_attention(stock_ids[i], date_idx)
        cj = get_attention(stock_ids[j], date_idx)
        n = min(len(ci), len(cj))
        if n < 5:
            continue
        d = dtw_distance(ci[-n:], cj[-n:], window=max(2, n // 3))
        scale = np.std(np.concatenate([ci, cj])) + 1e-8
        d_norm = d / (scale * np.sqrt(n) + 1e-8)
        if d_norm < cfg.SENT_DTW_THRESH:
            w = np.exp(-(d_norm ** 2) / (2 * (cfg.SENT_DTW_THRESH ** 2)))
            adj_sent[i, j] = adj_sent[j, i] = w

    return adj_fund, adj_risk, adj_sent


# =====================================================
# Dataset
# =====================================================
class ESHGNMDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def _resolve_feature_cols(all_df, cfg):
    union = set()
    inter = None
    for sid, df in all_df.items():
        cols = set(str(c) for c in df.columns)
        union |= cols
        inter = cols if inter is None else (inter & cols)
    inter = inter or set()

    feat_cols = [c for c in cfg.TECH_FEATURES if c in inter]
    if len(feat_cols) < 3:
        feat_cols = [c for c in cfg.TECH_FEATURES if c in union]
    if len(feat_cols) == 0:
        fallback = ["close", "volume_no", "amount", "turnoverRatio"]
        feat_cols = [c for c in fallback if c in union]
    if len(feat_cols) == 0:
        raise ValueError(
            f"No usable feature columns. TECH_FEATURES={cfg.TECH_FEATURES}, "
            f"actual columns (first 30)={list(union)[:30]}"
        )
    print(f"[data] global feature columns ({len(feat_cols)}): {feat_cols}")
    return feat_cols


def build_samples(cfg=Config):
    files = list_csv_files(cfg.DATA_DIR)
    if len(files) == 0:
        raise FileNotFoundError(f"No CSV files found in {cfg.DATA_DIR}")
    files = files[: cfg.MAX_STOCKS]
    print(f"[data] loading {len(files)} stock files")

    all_df = {}
    loader_iter = ascii_bar(files, desc="[data] read csv", disable=not cfg.SHOW_PROGRESS)
    for f in loader_iter:
        sid = os.path.splitext(os.path.basename(f))[0]
        try:
            df = load_single(f, cfg)
        except Exception as e:
            print(f"\n[skip] {f}: {e}")
            continue
        if len(df) < cfg.MIN_HISTORY:
            print(f"\n[skip] {sid}: history {len(df)} < {cfg.MIN_HISTORY}")
            continue
        all_df[sid] = df

    if len(all_df) < 2:
        raise RuntimeError("Fewer than 2 valid stocks; cannot build heterogeneous graph")

    stock_ids = list(all_df.keys())
    N = len(stock_ids)
    print(f"[data] valid stocks: {N}")

    feat_cols = _resolve_feature_cols(all_df, cfg)

    # Common dates
    common = None
    for sid in stock_ids:
        d = set(all_df[sid]["date"])
        common = d if common is None else (common & d)
    common_dates = sorted(common)
    need = cfg.SEQ_LEN + cfg.PRED_HORIZON + 10
    if len(common_dates) < need:
        raise ValueError(f"Common dates {len(common_dates)} < required {need}")
    print(f"[data] common dates: {len(common_dates)}")

    tech_dict, factor_dict, y_dict = {}, {}, {}
    build_iter = ascii_bar(stock_ids, desc="[data] build features",
                           disable=not cfg.SHOW_PROGRESS)
    for sid in build_iter:
        df = all_df[sid].set_index("date").reindex(common_dates)
        df = df.ffill().bfill()
        X_tech = build_tech_features(df.reset_index(), feat_cols, cfg)
        X_fac = build_factor_exposure(X_tech, cfg)
        y = df["y"].values.astype(float) if "y" in df.columns else np.zeros(len(df))
        y = np.nan_to_num(y, nan=0.0)
        tech_dict[sid] = X_tech
        factor_dict[sid] = X_fac
        y_dict[sid] = y

    feat_dims = {sid: tech_dict[sid].shape[1] for sid in stock_ids}
    if len(set(feat_dims.values())) != 1:
        raise RuntimeError(f"Inconsistent feature dims: {feat_dims}")
    print(f"[data] tech_dim={next(iter(feat_dims.values()))}, factor_dim={cfg.N_FACTORS}")

    T_total = len(common_dates)
    train_end = int(T_total * cfg.TRAIN_RATIO)
    val_end = int(T_total * (cfg.TRAIN_RATIO + cfg.VAL_RATIO))

    def split_size(start, end):
        return max(0, end - cfg.PRED_HORIZON - max(start, cfg.SEQ_LEN))

    granger_step = cfg.GRANGER_STEP
    while (split_size(0, train_end) // max(granger_step, 1) < 5
           or split_size(train_end, val_end) // max(granger_step, 1) < 2
           or split_size(val_end, T_total) // max(granger_step, 1) < 2):
        if granger_step <= 1:
            break
        granger_step = max(1, granger_step // 2)
    print(f"[data] adaptive GRANGER_STEP = {granger_step}")

    def make_split(start, end, split_name):
        samples = []
        last_adj = None
        t_range = list(range(max(start, cfg.SEQ_LEN), end - cfg.PRED_HORIZON))
        it = ascii_bar(
            t_range,
            desc=f"[data] build {split_name}",
            disable=not cfg.SHOW_PROGRESS,
        )
        for t in it:
            if (t - start) % granger_step == 0 or last_adj is None:
                adj_f, adj_r, adj_s = build_graphs_on_date(
                    tech_dict,
                    {sid: factor_dict[sid][t] for sid in stock_ids},
                    t, stock_ids, cfg
                )
                last_adj = (adj_f, adj_r, adj_s)
            else:
                adj_f, adj_r, adj_s = last_adj

            # Option A: x_seq contains only technical features; factors provided by f_cur
            x_seq = np.stack([
                tech_dict[sid][t - cfg.SEQ_LEN + 1:t + 1]
                for sid in stock_ids
            ], axis=0)  # (N, T, tech_dim)

            f_cur = np.stack([factor_dict[sid][t] for sid in stock_ids], axis=0)
            y = np.stack([y_dict[sid][t] for sid in stock_ids], axis=0)

            market_ret = np.array([tech_dict[sid][t, 0] for sid in stock_ids])
            mkt_vol = float(np.std(market_ret))
            mkt_mean = float(np.mean(market_ret))
            market_state = np.array(
                [mkt_vol, mkt_mean, mkt_mean / (mkt_vol + 1e-6)],
                dtype=np.float32
            )

            samples.append({
                "x_seq": torch.tensor(x_seq, dtype=torch.float32),
                "f_cur": torch.tensor(f_cur, dtype=torch.float32),
                "y": torch.tensor(y, dtype=torch.float32),
                "adj_fund": torch.tensor(adj_f, dtype=torch.float32),
                "adj_risk": torch.tensor(adj_r, dtype=torch.float32),
                "adj_sent": torch.tensor(adj_s, dtype=torch.float32),
                "market_state": torch.tensor(market_state, dtype=torch.float32),
            })
        return samples

    print("[data] building train/val/test samples ...")
    train = make_split(0, train_end, "train")
    val = make_split(train_end, val_end, "val")
    test = make_split(val_end, T_total, "test")
    print(f"[data] train={len(train)}, val={len(val)}, test={len(test)}")

    if len(train) == 0 or len(val) == 0 or len(test) == 0:
        raise RuntimeError(
            "At least one split is empty. "
            "Lower MIN_HISTORY / SEQ_LEN or provide more data."
        )
    return train, val, test