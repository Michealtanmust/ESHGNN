# config.py
import os
import torch


class Config:
    # ---------- Paths ----------
    DATA_DIR = "data"
    CKPT_DIR = "checkpoints"
    LOG_DIR = "logs"
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    # ---------- Data ----------
    SEQ_LEN = 30
    PRED_HORIZON = 5
    TRAIN_RATIO = 0.6
    VAL_RATIO = 0.2
    MIN_HISTORY = 120
    MAX_STOCKS = 120

    N_FACTORS = 8
    TECH_FEATURES = [
        "close", "volume_no", "amount", "turnoverRatio",
        "macd_tt_dif", "macd_tt_dea", "rsi_tt_14", "boll_tt_upper",
        "atr_tt_1_gui1_ma14", "mfi_tt_14", "cci_tt_14",
    ]
    PRICE_COL = "close"

    # ---------- Graph construction ----------
    FUND_SIM_THRESH = 0.65
    SENT_DTW_THRESH = 0.30
    RISK_TAIL_ETA = 0.35
    GRANGER_P = 0.05
    RISK_LOOKBACK = 60
    SENT_LOOKBACK = 20
    GRANGER_STEP = 20

    # ---------- LIF ----------
    TAU_BASE = 2.0
    GAMMA = 0.5
    THETA0 = 1.0
    RHO = 0.5
    V_REST = 0.0
    DT = 0.1
    T_SIM = 10

    # ---------- Model ----------
    HIDDEN_DIM = 64
    GRU_HIDDEN = 32
    N_LAYERS = 2
    DROPOUT = 0.1
    MC_DROPOUT_SAMPLES = 50

    # ---------- Training ----------
    BATCH_SIZE = 16
    EPOCHS = 200
    LR = 5e-4
    WEIGHT_DECAY = 1e-4
    MIN_LR = 1e-6
    PATIENCE = 20
    SEEDS = [42, 1234, 5678]
    AUX_LOSS_WEIGHT = 0.1

    # ---------- Progress ----------
    SHOW_PROGRESS = True          # global switch for tqdm
    GRAPH_PROGRESS = False        # per-pair progress inside graph building (very verbose)

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"