# -*- coding: utf-8 -*-
"""Figures for the report / video (results/fig_*.png) and a markdown results table.

    python make_figures.py --methods rule logreg mlp_d64 cnn_d64
"""
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RES_DIR, SEED
from data import Split
from methods import get_scorer

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def fig_augment(te):
    """What 'similar' means for training/Test A: a window and its copies."""
    rng = np.random.default_rng(SEED + 7)
    idx = rng.choice(np.where(te.ctx_ok)[0], 6, replace=False)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharey=False)
    axes = axes.ravel()
    for ax, i in zip(axes, idx):
        s = te.win[[i]]
        ax.plot(np.exp(te.canonical(s)[0]), "k", lw=2.2, label="original window")
        ax.plot(np.exp(te.views(s, "matched", rng)[0]), color="#1e88e5", lw=1.3, label="matched copy")
        ax.plot(np.exp(te.views(s, "hard", rng)[0]), color="#d84315", lw=1.3, label="hard copy")
        ax.set_title(f"{te.codes[te.win_stock[i]]}", fontsize=9); ax.grid(alpha=.3)
        ax.set_xlabel("resampled day (64 pts)")
    axes[0].set_ylabel("price / first-day price"); axes[0].legend(fontsize=8)
    fig.suptitle("Positive pairs: time warp + zoom + amplitude scale + shift + jitter (test stocks)")
    fig.tight_layout(); fig.savefig(os.path.join(RES_DIR, "fig_augment.png"), dpi=150); plt.close(fig)


def fig_retrieval(te, methods, n_queries=2, topk=5):
    """Top-5 stocks returned by each method for the same queries (best window per stock)."""
    G, gs = te.canonical(te.win), te.win_stock
    rng = np.random.default_rng(SEED + 9)
    qs = rng.choice(len(G), n_queries, replace=False)
    scorers = {m: get_scorer(m) for m in methods}
    for qn, qi in enumerate(qs):
        fig, axes = plt.subplots(len(methods), topk, figsize=(2.6 * topk, 2.0 * len(methods)),
                                 squeeze=False, sharex=True)
        for r, m in enumerate(methods):
            s = scorers[m].score(G[[qi]], G)[0]
            s[gs == gs[qi]] = -np.inf
            seen, k = set(), 0
            for gi in np.argsort(-s):
                if gs[gi] in seen:
                    continue
                seen.add(gs[gi]); ax = axes[r][k]
                ax.plot(np.exp(G[qi]), "k", lw=1.8); ax.plot(np.exp(G[gi]), color="#d84315", lw=1.2)
                ax.set_xticks([]); ax.tick_params(labelsize=6); ax.grid(alpha=.3)
                if k == 0:
                    ax.set_ylabel(m, fontsize=10)
                k += 1
                if k == topk:
                    break
        d0 = pd.to_datetime(te.days[te.win[qi]], unit="D").date()
        fig.suptitle(f"Query {te.codes[gs[qi]]} from {d0} (black) vs. top-{topk} retrieved (red), test stocks 2024-25")
        fig.tight_layout(); fig.savefig(os.path.join(RES_DIR, f"fig_retrieval_{qn}.png"), dpi=130); plt.close(fig)


def table_md():
    p = os.path.join(RES_DIR, "testA_summary.csv")
    if not os.path.exists(p):
        return
    s = pd.read_csv(p)
    w = s.pivot(index="method", columns="copy", values=["hit@1", "hit@10", "mrr"])
    w.columns = [f"{a} ({b})" for a, b in w.columns]
    w["ms/query"] = s[s["copy"] == "matched"].set_index("method")["sec_per_query"] * 1000
    with open(os.path.join(RES_DIR, "testA_table.md"), "w", encoding="utf-8") as fh:
        fh.write(w.round(3).to_markdown())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["rule", "logreg", "mlp_d64", "cnn_d64"])
    a = ap.parse_args()
    te = Split("test")
    fig_augment(te)
    fig_retrieval(te, a.methods)
    table_md()
    print("figures written to", RES_DIR)


if __name__ == "__main__":
    main()
