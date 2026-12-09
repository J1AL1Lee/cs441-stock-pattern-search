# -*- coding: utf-8 -*-
"""Minimal application: given a stock and a date range, find the most similar
price patterns in the whole market over the last year (Dec 2024 - Nov 2025).

    python demo.py --symbol 600519 --start 20250301 --end 20250530 --method cnn_d64
    python demo.py --symbol 600519 --start 20250301 --end 20250530 --method rule
"""
import os
import glob
import time
import argparse
import numpy as np
import pandas as pd

from common import RAW_DIR, DATA_DIR, RES_DIR, RES, resample
from methods import get_scorer

PANEL = os.path.join(DATA_DIR, "demo_panel.npz")
PANEL_START = "2024-12-01"


def load_panel():
    """Last-year close of every downloaded stock (cached)."""
    if os.path.exists(PANEL):
        z = np.load(PANEL)
        return {k: z[k] for k in z.files}
    meta = pd.read_csv(os.path.join(DATA_DIR, "stocks.csv"), dtype={"code": str}).set_index("bs_code")
    closes, days, lo, codes, names = [], [], [0], [], []
    for f in sorted(glob.glob(os.path.join(RAW_DIR, "*.parquet"))):
        bs = os.path.basename(f)[:-8]
        df = pd.read_parquet(f)
        df = df[df["date"] >= PANEL_START]
        if len(df) < 120:
            continue
        closes.append(df["close"].values); days.append(df["date"].values.astype("datetime64[D]"))
        lo.append(lo[-1] + len(df)); codes.append(bs.split(".")[1])
        names.append(meta.loc[bs, "name"] if bs in meta.index else "")
    out = dict(close=np.concatenate(closes).astype(np.float64), days=np.concatenate(days),
               lo=np.array(lo, np.int64), codes=np.array(codes, "U"), names=np.array(names, "U"))
    np.savez_compressed(PANEL, **out)
    return out


def gallery(panel, L, stride=2):
    """All length-L windows (stride) of every stock -> (n, RES) log paths + index."""
    X, sid, st = [], [], []
    lo = panel["lo"]
    lp = np.log(panel["close"])
    for i in range(len(lo) - 1):
        a, b = lo[i], lo[i + 1]
        s = np.arange(a, b - L + 1, stride)
        if len(s) == 0:
            continue
        pos = s[:, None] + np.linspace(0, L - 1, RES)[None]
        i0 = np.floor(pos).astype(int); f = pos - i0; i1 = np.minimum(i0 + 1, b - 1)
        x = lp[i0] * (1 - f) + lp[i1] * f
        X.append((x - x[:, :1]).astype(np.float32)); sid.append(np.full(len(s), i)); st.append(s)
    return np.concatenate(X), np.concatenate(sid), np.concatenate(st)


def search(symbol, start, end, method="cnn_d64", topn=10):
    raw = glob.glob(os.path.join(RAW_DIR, f"*.{symbol}.parquet"))
    if not raw:
        raise SystemExit(f"{symbol} not downloaded")
    q = pd.read_parquet(raw[0])
    q = q[(q["date"] >= pd.to_datetime(start)) & (q["date"] <= pd.to_datetime(end))]
    L = len(q)
    if L < 15:
        raise SystemExit("template too short")
    Q = np.log(q["close"].values / q["close"].values[0])
    Q = resample(Q, RES)[None].astype(np.float32)
    panel = load_panel()
    t0 = time.time()
    G, sid, st = gallery(panel, L)
    S = get_scorer(method).score(Q, G)[0]
    S[panel["codes"][sid] == symbol] = -np.inf
    best = pd.DataFrame({"sid": sid, "s": S, "st": st}).sort_values("s", ascending=False) \
        .drop_duplicates("sid").head(topn)
    rows = []
    for r in best.itertuples():
        rows.append({"code": panel["codes"][r.sid], "name": panel["names"][r.sid], "score": r.s,
                     "from": str(panel["days"][r.st]), "to": str(panel["days"][r.st + L - 1]),
                     "close": panel["close"][r.st:r.st + L]})
    print(f"{method}: searched {len(G)} windows of {len(panel['lo']) - 1} stocks in {time.time() - t0:.1f}s")
    return q, pd.DataFrame(rows)


def plot(q, res, symbol, method, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    t = q["close"].values / q["close"].values[0]
    n = len(res); nc = 5; nr = (n + nc - 1) // nc
    fig, axes = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.5 * nr), squeeze=False)
    for i, ax in enumerate(axes.flat):
        if i >= n:
            ax.axis("off"); continue
        r = res.iloc[i]
        ax.plot(t, color="k", lw=2); ax.plot(r["close"] / r["close"][0], color="#d84315", lw=1.3)
        ax.set_title(f"#{i+1} {r['code']} {r['name']}\n{r['from']}~{r['to']}", fontsize=8)
        ax.tick_params(labelsize=6); ax.grid(alpha=.3)
    fig.suptitle(f"query {symbol} {q['date'].iloc[0].date()}~{q['date'].iloc[-1].date()}  [{method}]")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--method", default="cnn_d64")
    ap.add_argument("--topn", type=int, default=10)
    a = ap.parse_args()
    q, res = search(a.symbol, a.start, a.end, a.method, a.topn)
    print(res.drop(columns="close").to_string(index=False))
    path = os.path.join(RES_DIR, f"demo_{a.symbol}_{a.start}_{a.end}_{a.method}.png")
    plot(q, res, a.symbol, a.method, path)
    print("saved", path)


if __name__ == "__main__":
    main()
