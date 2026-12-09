# -*- coding: utf-8 -*-
"""Shared helpers. Data access + rule-based scoring are adapted from the
prototype (prototype/a-stock-pattern-search/stock_similarity.py)."""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(ROOT, "data", "raw")
DATA_DIR = os.path.join(ROOT, "data")
RES_DIR = os.path.join(ROOT, "results")
CKPT_DIR = os.path.join(ROOT, "checkpoints")
for _d in (RAW_DIR, RES_DIR, CKPT_DIR):
    os.makedirs(_d, exist_ok=True)

START_DATE = "2016-01-01"
END_DATE = "2025-11-30"
TRAIN_END = "2023-12-31"   # train/val windows must end on or before this date
TEST_START = "2024-01-01"  # test windows must start on or after this date
WIN = 60                   # window length in trading days
RES = 64                   # every window is resampled to RES points
SEED = 441


# ---------------------------------------------------------------- baostock
def get_candidate_list():
    """All listed A-share stocks: DataFrame[bs_code, code, name, ipo_date]."""
    import baostock as bs
    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"baostock login failed: {lg.error_msg}")
    try:
        rs = bs.query_stock_basic()
        rows = []
        while (rs.error_code == "0") & rs.next():
            rows.append(rs.get_row_data())
        cols = rs.fields
    finally:
        bs.logout()
    df = pd.DataFrame(rows, columns=cols)
    df = df[(df["type"] == "1") & (df["status"] == "1")].copy()
    df = df.rename(columns={"code": "bs_code", "code_name": "name", "ipoDate": "ipo_date"})
    df["code"] = df["bs_code"].str.split(".").str[-1]
    df["ipo_date"] = pd.to_datetime(df["ipo_date"], errors="coerce")
    return df[["bs_code", "code", "name", "ipo_date"]].reset_index(drop=True)


def fetch_hist_bs(bs_code, start_date, end_date, adjustflag="2"):
    """Daily forward-adjusted close. Caller must be logged in."""
    import baostock as bs
    rs = bs.query_history_k_data_plus(bs_code, "date,close,tradestatus",
                                      start_date=start_date, end_date=end_date,
                                      frequency="d", adjustflag=adjustflag)
    if rs.error_code != "0":  # broken connection etc. -> let caller re-login & retry
        raise RuntimeError(f"baostock error {rs.error_code}: {rs.error_msg}")
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    if rs.error_code != "0":
        raise RuntimeError(f"baostock error {rs.error_code}: {rs.error_msg}")
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["date", "close", "tradestatus"])
    df["date"] = pd.to_datetime(df["date"])
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df[df["tradestatus"] == "1"][["date", "close"]]  # drop suspended days
    df = df.dropna()
    df = df[df["close"] > 0].sort_values("date").reset_index(drop=True)
    return df if len(df) else None


# ---------------------------------------------------------- preprocessing
def resample(x, n=RES):
    """Linear interpolation of 1-D array x to n points."""
    x = np.asarray(x, dtype=np.float64)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)


def to_logpath(prices, n=RES):
    """prices (any length) -> log(p/p0) resampled to n points (float32)."""
    p = np.asarray(prices, dtype=np.float64)
    return resample(np.log(p / p[0]), n).astype(np.float32)


# ------------------------------------------------- rule baseline (prototype)
def vec_pearson(rows, target):
    """Row-wise Pearson between rows (M,K) and target (K,) or (M,K)."""
    rm = rows - rows.mean(axis=-1, keepdims=True)
    tm = target - target.mean(axis=-1, keepdims=True)
    num = (rm * tm).sum(-1)
    den = np.sqrt((rm ** 2).sum(-1) * (tm ** 2).sum(-1))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = num / den
    return np.where(np.isfinite(r), r, -1.0)


def rule_score_matrix(Q, G, w_shape=0.5, w_mag=0.5, mag_alpha=5.0):
    """Prototype's default 'pearson' score for every (query, gallery) pair.
    Q (nq,R), G (ng,R) are log-paths (log(p/p0)). Prototype works on price
    p/p0 = exp(logpath); we reproduce that exactly.
    Returns (nq, ng) float32."""
    Qp = np.exp(Q.astype(np.float64))
    Gp = np.exp(G.astype(np.float64))
    R = Q.shape[1]
    # Pearson on price
    Qc = Qp - Qp.mean(1, keepdims=True); Qc /= np.linalg.norm(Qc, axis=1, keepdims=True) + 1e-12
    Gc = Gp - Gp.mean(1, keepdims=True); Gc /= np.linalg.norm(Gc, axis=1, keepdims=True) + 1e-12
    r = Qc @ Gc.T
    # RMSE between normalised price paths
    sq = (Qp ** 2).sum(1)[:, None] + (Gp ** 2).sum(1)[None, :] - 2 * Qp @ Gp.T
    d = np.sqrt(np.maximum(sq, 0) / R)
    return (w_shape * (r + 1) / 2 + w_mag * np.exp(-mag_alpha * d)).astype(np.float32)
