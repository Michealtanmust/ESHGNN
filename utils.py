# utils.py
import os
import glob
import random
import numpy as np
import pandas as pd
import torch
from scipy import stats
from tqdm import tqdm

from config import Config


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def list_csv_files(data_dir):
    return sorted(glob.glob(os.path.join(data_dir, "*.csv")))


def dtw_distance(x, y, window=None):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, m = len(x), len(y)
    if n == 0 or m == 0:
        return np.inf
    if window is None:
        window = max(n, m)
    INF = 1e18
    D = np.full((n + 1, m + 1), INF)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        lo = max(1, i - window)
        hi = min(m, i + window)
        for j in range(lo, hi + 1):
            cost = (x[i - 1] - y[j - 1]) ** 2
            D[i, j] = cost + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(np.sqrt(D[n, m]))


def tail_dependence(x, y, q=0.1):
    x = np.asarray(x)
    y = np.asarray(y)
    n = min(len(x), len(y))
    if n < 20:
        return 0.0, 0.0
    x, y = x[-n:], y[-n:]
    ux = np.quantile(x, 1 - q)
    uy = np.quantile(y, 1 - q)
    lx = np.quantile(x, q)
    ly = np.quantile(y, q)
    up = np.mean((x >= ux) & (y >= uy)) / max(q, 1e-6)
    lo = np.mean((x <= lx) & (y <= ly)) / max(q, 1e-6)
    return float(np.clip(up, 0, 1)), float(np.clip(lo, 0, 1))


def granger_cause(x, y, maxlag=3):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = min(len(x), len(y))
    if n < maxlag + 10:
        return 1.0
    x, y = x[-n:], y[-n:]
    x = np.diff(x)
    y = np.diff(y)
    n = len(y)
    if n < maxlag + 5:
        return 1.0

    Y = y[maxlag:]
    X_lag = np.column_stack([y[maxlag - k: n - k] for k in range(1, maxlag + 1)])
    X_full = np.column_stack(
        [X_lag] + [x[maxlag - k: n - k] for k in range(1, maxlag + 1)]
    )
    X_lag = np.column_stack([np.ones(len(Y)), X_lag])
    X_full = np.column_stack([np.ones(len(Y)), X_full])

    try:
        beta_r, *_ = np.linalg.lstsq(X_lag, Y, rcond=None)
        res_r = np.sum((Y - X_lag @ beta_r) ** 2)
        beta_f, *_ = np.linalg.lstsq(X_full, Y, rcond=None)
        res_f = np.sum((Y - X_full @ beta_f) ** 2)
    except np.linalg.LinAlgError:
        return 1.0

    df1 = maxlag
    df2 = len(Y) - X_full.shape[1]
    if df2 <= 0 or res_f <= 1e-12:
        return 1.0
    F = ((res_r - res_f) / df1) / (res_f / df2)
    F = max(F, 0.0)
    p = 1.0 - stats.f.cdf(F, df1, df2)
    return float(p)


def ic(y_true, y_pred):
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    if len(y_true) < 3:
        return 0.0
    rho, _ = stats.spearmanr(y_pred, y_true)
    if np.isnan(rho):
        return 0.0
    return float(rho)


def rank_ic(y_true, y_pred):
    return ic(y_true, y_pred)


def mse(y_true, y_pred):
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    return float(np.mean((y_true - y_pred) ** 2))


def mae(y_true, y_pred):
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    return float(np.mean(np.abs(y_true - y_pred)))


def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2) + 1e-12
    return float(1 - ss_res / ss_tot)


def dense_to_sparse_edge_index(adj):
    nz = np.nonzero(adj)
    if len(nz[0]) == 0:
        return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0,), dtype=torch.float)
    vals = adj[nz]
    edge_index = torch.tensor(np.vstack(nz), dtype=torch.long)
    edge_weight = torch.tensor(vals, dtype=torch.float)
    return edge_index, edge_weight


def normalize_adj(A):
    A = np.asarray(A, dtype=np.float64)
    d = A.sum(axis=1)
    d[d == 0] = 1.0
    d_inv_sqrt = 1.0 / np.sqrt(d)
    return A * d_inv_sqrt[:, None] * d_inv_sqrt[None, :]


def ascii_bar(iterable, **kwargs):
    """Wrap tqdm with an ASCII bar to avoid terminal encoding issues."""
    kwargs.setdefault("ascii", True)
    kwargs.setdefault("ncols", 80)
    return tqdm(iterable, **kwargs)