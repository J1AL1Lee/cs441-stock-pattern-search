# -*- coding: utf-8 -*-
"""Test B: build the blind human-labelling set.

1. Pick 30 query windows from held-out test stocks (2024-2025), stratified by a
   FIXED shape rule (6 each of uptrend / downtrend / V / inverted-V / sideways),
   chosen before looking at any model output.
2. Every method retrieves its top-5 *stocks* (best window per stock, same as the app).
3. All (query, candidate window) pairs are pooled, de-duplicated and shuffled;
   the method that produced each pair is hidden in key.csv.
4. Writes labelset/label_tool.html (self-contained labelling page).

    python make_labelset.py --methods rule logreg mlp_d64 cnn_d64
"""
import os
import json
import argparse
import numpy as np
import pandas as pd

from common import ROOT, SEED
from data import Split
from methods import get_scorer

OUT = os.path.join(ROOT, "labelset")
TOPK = 5
PER_CLASS = 6


def shape_class(x):
    """Fixed rule on a log-path x (len 64)."""
    tot, lo, hi = x[-1], x.min(), x.max()
    dd = (np.maximum.accumulate(x) - x).max()
    ru = (x - np.minimum.accumulate(x)).max()
    if hi - lo < 0.10:
        return "sideways"
    if 16 <= x.argmin() <= 48 and lo < -0.12 and x[-1] - lo > 0.12:
        return "V"
    if 16 <= x.argmax() <= 48 and hi > 0.12 and hi - x[-1] > 0.12:
        return "inverted_V"
    if tot > 0.15 and dd < 0.10:
        return "uptrend"
    if tot < -0.15 and ru < 0.10:
        return "downtrend"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["rule", "logreg", "mlp_d64", "cnn_d64"])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    te = Split("test")
    G, g_stock = te.canonical(te.win), te.win_stock
    rng = np.random.default_rng(SEED + 300)
    cls = np.array([shape_class(x) for x in G])
    q_idx, used = [], set()
    for c in ["uptrend", "downtrend", "V", "inverted_V", "sideways"]:
        n = 0
        for i in rng.permutation(np.where(cls == c)[0]):
            if g_stock[i] in used:
                continue
            q_idx.append(i); used.add(g_stock[i]); n += 1
            if n == PER_CLASS:
                break
    q_idx = np.array(q_idx)
    Q = G[q_idx]
    print("queries per class:", pd.Series(cls[q_idx]).value_counts().to_dict())

    key = []
    for m in args.methods:
        S = get_scorer(m).score(Q, G)
        for qi in range(len(Q)):
            s = S[qi].copy()
            s[g_stock == g_stock[q_idx[qi]]] = -np.inf
            # best window per stock, then top-K stocks
            order = np.argsort(-s)
            seen, rank = set(), 0
            for gi in order:
                if g_stock[gi] in seen:
                    continue
                seen.add(g_stock[gi]); rank += 1
                key.append({"query_id": qi, "method": m, "rank": rank, "cand_row": int(te.win[gi]),
                            "cand_win": int(gi)})
                if rank == TOPK:
                    break
    key = pd.DataFrame(key)
    items = key[["query_id", "cand_win"]].drop_duplicates().sample(frac=1, random_state=SEED)
    items = items.reset_index(drop=True)
    items["item_id"] = np.arange(len(items))
    key = key.merge(items, on=["query_id", "cand_win"])
    print(f"{len(key)} retrieved pairs -> {len(items)} unique items to label")

    queries = pd.DataFrame({"query_id": np.arange(len(Q)), "shape_class": cls[q_idx],
                            "win": q_idx, "start_row": te.win[q_idx],
                            "stock": te.codes[g_stock[q_idx]],
                            "start_date": pd.to_datetime(te.days[te.win[q_idx]], unit="D").date})
    queries.to_csv(os.path.join(OUT, "queries.csv"), index=False)
    key.to_csv(os.path.join(OUT, "key.csv"), index=False)  # do NOT open while labelling

    def price(gi):
        return np.round(np.exp(G[gi]), 4).tolist()
    tasks = [{"item": int(r.item_id), "q": price(q_idx[r.query_id]), "c": price(r.cand_win)}
             for r in items.itertuples()]
    with open(os.path.join(ROOT, "label_tool_template.html"), encoding="utf-8") as fh:
        html = fh.read().replace("/*__TASKS__*/[]", json.dumps(tasks, separators=(",", ":")))
    with open(os.path.join(OUT, "label_tool.html"), "w", encoding="utf-8") as fh:
        fh.write(html)
    print("wrote", os.path.join(OUT, "label_tool.html"))


if __name__ == "__main__":
    main()
