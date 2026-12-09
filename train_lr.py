# -*- coding: utf-8 -*-
"""M1 baseline: pairwise logistic regression on 6 hand-crafted pair features.
Each training example is f(anchor, copy) - f(anchor, negative); the model
learns weights so the augmented copy outranks the negative.
Negatives: random windows of other stocks plus hard negatives drawn from the
rule baseline's top-K of a 20k pool (HARD_FRAC / HARD_TOPK env vars)."""
import os
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import CKPT_DIR, RES_DIR, SEED, rule_score_matrix
from data import Split
from methods import row_features, FEAT_NAMES, LRScorer
from evaluate import hidden_copy_ranks, summarize

N = 20000
HARD_FRAC = float(os.environ.get("HARD_FRAC", 0.0))  # chosen on validation, see results/lr_sweep.csv
HARD_TOPK = int(os.environ.get("HARD_TOPK", 200))


def main():
    rng = np.random.default_rng(SEED)
    tr = Split("train")
    a_idx = rng.choice(len(tr.win), N, replace=False)
    A = tr.canonical(tr.win[a_idx])
    P = tr.views(tr.win[a_idx], "train", rng)

    # random negatives (other stock)
    r_idx = rng.integers(0, len(tr.win), N)
    bad = tr.win_stock[r_idx] == tr.win_stock[a_idx]
    r_idx[bad] = (r_idx[bad] + len(tr.win) // 2) % len(tr.win)
    Rn = tr.canonical(tr.win[r_idx])

    # hard negatives: one of the rule baseline's top-K from a 20k pool
    pool = rng.choice(len(tr.win), 20000, replace=False)
    Gp = tr.canonical(tr.win[pool]); gs = tr.win_stock[pool]
    H = np.empty_like(A)
    for i in range(0, N, 500):
        s = rule_score_matrix(A[i:i + 500], Gp)
        s[tr.win_stock[a_idx[i:i + 500]][:, None] == gs[None]] = -np.inf
        top = np.argsort(-s, axis=1)[:, :HARD_TOPK]
        pick = top[np.arange(len(top)), rng.integers(0, HARD_TOPK, len(top))]
        H[i:i + 500] = Gp[pick]

    half = int(N * (1 - HARD_FRAC))
    Neg = np.concatenate([Rn[:half], H[half:]])
    # pairwise (RankNet-style) logistic regression: the copy should outrank the negative
    D = row_features(A, P) - row_features(A, Neg)
    X = np.concatenate([D, -D])
    y = np.r_[np.ones(N), np.zeros(N)]
    clf = make_pipeline(StandardScaler(with_mean=False), LogisticRegression(max_iter=2000, fit_intercept=False))
    clf.fit(X, y)
    print("train acc", clf.score(X, y))
    lr = clf.named_steps["logisticregression"]
    for n, w in zip(FEAT_NAMES, lr.coef_[0]):
        print(f"  {n:20s} {w:+.3f}")
    with open(os.path.join(CKPT_DIR, "logreg.pkl"), "wb") as fh:
        pickle.dump(clf, fh)

    # same validation task as train.py, for comparison
    va = Split("val")
    vrng = np.random.default_rng(SEED + 1)
    g_idx = vrng.choice(len(va.win), min(30000, len(va.win)), replace=False)
    G, g_stock = va.canonical(va.win[g_idx]), va.win_stock[g_idx]
    q_idx = vrng.choice(np.where(va.ctx_ok)[0], 300, replace=False)
    Q, q_stock = va.canonical(va.win[q_idx]), va.win_stock[q_idx]
    C = va.views(va.win[q_idx], "matched", vrng)
    from methods import RuleScorer
    for sc in (RuleScorer(), LRScorer()):
        print(sc.name, summarize(hidden_copy_ranks(sc, Q, C, q_stock, G, g_stock)))


if __name__ == "__main__":
    main()
