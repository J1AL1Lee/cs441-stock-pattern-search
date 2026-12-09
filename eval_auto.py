# -*- coding: utf-8 -*-
"""Test A: hidden transformed-copy retrieval on held-out stocks, 2024-2025.

    python eval_auto.py --methods rule logreg mlp_d64 cnn_d64 cnn_nostretch
"""
import os
import time
import json
import argparse
import numpy as np
import pandas as pd

from common import RES_DIR, SEED
from data import Split
from evaluate import hidden_copy_ranks, summarize
from methods import get_scorer
import stats

NQ = 500


def build_task(te):
    rng = np.random.default_rng(SEED + 100)
    ok = np.where(te.ctx_ok)[0]
    # one query per stock (diverse), 500 stocks
    perm = rng.permutation(ok)
    _, first = np.unique(te.win_stock[perm], return_index=True)
    cand = perm[np.sort(first)]
    q_idx = rng.choice(cand, min(NQ, len(cand)), replace=False)
    if len(q_idx) < NQ:
        q_idx = np.r_[q_idx, rng.choice(np.setdiff1d(ok, q_idx), NQ - len(q_idx), replace=False)]
    Q = te.canonical(te.win[q_idx])
    copies = {p: te.views(te.win[q_idx], p, np.random.default_rng(SEED + 200 + i))
              for i, p in enumerate(["matched", "hard"])}
    return q_idx, Q, copies


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+",
                    default=["rule", "logreg", "mlp_d64", "cnn_d64"])
    ap.add_argument("--baseline", default="rule")
    ap.add_argument("--main", default="cnn_d64")
    args = ap.parse_args()

    te = Split("test")
    G, g_stock = te.canonical(te.win), te.win_stock
    q_idx, Q, copies = build_task(te)
    q_stock = te.win_stock[q_idx]
    print(f"gallery={len(G)} windows from {len(np.unique(g_stock))} stocks; queries={len(Q)}")

    rows, ranks = [], {}
    for m in args.methods:
        sc = get_scorer(m)
        for p, C in copies.items():
            t0 = time.time()
            r = hidden_copy_ranks(sc, Q, C, q_stock, G, g_stock)
            ranks[(m, p)] = r
            s = summarize(r)
            rows.append({"method": m, "copy": p, **s, "sec_per_query": (time.time() - t0) / len(Q)})
            print(m, p, json.dumps({k: round(v, 4) for k, v in s.items()}), flush=True)

    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(RES_DIR, "testA_summary.csv"), index=False)
    rk = pd.DataFrame({f"{m}|{p}": r for (m, p), r in ranks.items()})
    rk.insert(0, "query_start_row", te.win[q_idx]); rk.insert(1, "stock", te.codes[q_stock])
    rk.to_csv(os.path.join(RES_DIR, "testA_ranks.csv"), index=False)

    # pairwise significance vs. main method
    sig = []
    for p in copies:
        for m in args.methods:
            if m == args.main or (args.main, p) not in ranks:
                continue
            a, b = ranks[(args.main, p)], ranks[(m, p)]
            mc = stats.mcnemar_exact(a <= 10, b <= 10)
            wx = stats.wilcoxon(1 / a, 1 / b)
            lo, hi = stats.bootstrap_ci((a <= 10).astype(float) - (b <= 10))
            sig.append({"copy": p, "main": args.main, "other": m,
                        "hit10_main": np.mean(a <= 10), "hit10_other": np.mean(b <= 10),
                        "hit10_diff_ci95": f"[{lo:+.3f}, {hi:+.3f}]",
                        "mcnemar_p": mc["p"], "mrr_main": np.mean(1 / a), "mrr_other": np.mean(1 / b),
                        "wilcoxon_rr_p": wx["p"]})
    sig = pd.DataFrame(sig)
    sig.to_csv(os.path.join(RES_DIR, "testA_significance.csv"), index=False)
    print(sig.to_string(index=False))

    # Hit@K curves
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    K = np.arange(1, 101)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, p in zip(axes, copies):
        for m in args.methods:
            r = ranks[(m, p)]
            ax.plot(K, [(r <= k).mean() for k in K], label=m, lw=2 if m == args.main else 1.2)
        ax.set_xscale("log"); ax.set_xlabel("K"); ax.set_title(f"Test A ({p} copies)")
        ax.grid(alpha=.3); ax.axvline(10, color="gray", ls=":")
    axes[0].set_ylabel("Hit@K"); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(RES_DIR, "testA_hitk.png"), dpi=150)


if __name__ == "__main__":
    main()
