# -*- coding: utf-8 -*-
"""Hidden-copy retrieval protocol shared by validation (train.py) and Test A."""
import numpy as np


def hidden_copy_ranks(scorer, Q, C, q_stock, G, g_stock, chunk=100):
    """Rank (1 = best) of the transformed copy C[i] for query Q[i] among
    gallery G plus the copy itself. Gallery windows from the query's own stock
    are excluded. Ties count half."""
    ranks = np.empty(len(Q))
    for i in range(0, len(Q), chunk):
        q, c = Q[i:i + chunk], C[i:i + chunk]
        sg = scorer.score(q, G)                       # (b, ng)
        sc = np.diag(scorer.score(q, c))              # (b,)
        same = q_stock[i:i + chunk, None] == g_stock[None, :]
        gt = ((sg > sc[:, None]) & ~same).sum(1)
        eq = ((sg == sc[:, None]) & ~same).sum(1)
        ranks[i:i + chunk] = 1 + gt + 0.5 * eq
    return ranks


def summarize(ranks):
    r = np.asarray(ranks)
    return {"hit@1": float(np.mean(r <= 1)), "hit@10": float(np.mean(r <= 10)),
            "hit@50": float(np.mean(r <= 50)), "mrr": float(np.mean(1.0 / r)),
            "median_rank": float(np.median(r))}
