# -*- coding: utf-8 -*-
"""Uniform scoring interface for all methods.

Each scorer has .score(Q, G) -> (nq, ng) float32 similarity (higher = more similar),
where Q, G are (n, RES) log-paths from data.Split.canonical / views.
"""
import os
import pickle
import numpy as np
import torch

from common import CKPT_DIR, rule_score_matrix
from data import featurize
import models

FEAT_NAMES = ["price_pearson", "return_pearson", "mag_score_exp_rmse",
              "abs_total_ret_diff", "abs_vol_diff", "abs_maxdd_diff"]


# --------------------------------------------------------------- M0 rule
class RuleScorer:
    name = "rule"

    def score(self, Q, G):
        return rule_score_matrix(Q, G)


# ------------------------------------------------------------- M1 LogReg
def _stats(X):
    X = np.asarray(X, np.float64)
    P = np.exp(X)
    Pc = P - P.mean(1, keepdims=True); Pc /= np.linalg.norm(Pc, axis=1, keepdims=True) + 1e-12
    R = np.diff(X, axis=1)
    Rc = R - R.mean(1, keepdims=True); Rc /= np.linalg.norm(Rc, axis=1, keepdims=True) + 1e-12
    maxdd = (np.maximum.accumulate(X, axis=1) - X).max(1)
    return dict(P=P, sq=(P ** 2).sum(1), Pc=Pc, Rc=Rc, tot=X[:, -1], vol=R.std(1), dd=maxdd)


def pair_features(Q, G):
    """(nq, ng, 6) feature tensor for every query/gallery pair."""
    a, b = _stats(Q), _stats(G)
    R = Q.shape[1]
    f = np.empty((len(Q), len(G), 6), np.float32)
    f[..., 0] = a["Pc"] @ b["Pc"].T
    f[..., 1] = a["Rc"] @ b["Rc"].T
    f[..., 2] = np.exp(-5 * np.sqrt(np.maximum(a["sq"][:, None] + b["sq"][None] - 2 * a["P"] @ b["P"].T, 0) / R))
    f[..., 3] = np.abs(a["tot"][:, None] - b["tot"][None])
    f[..., 4] = np.abs(a["vol"][:, None] - b["vol"][None])
    f[..., 5] = np.abs(a["dd"][:, None] - b["dd"][None])
    return f


def row_features(A, B):
    """Features of matched rows (A[i], B[i]) -> (n, 6)."""
    out = [pair_features(A[i:i + 1], B[i:i + 1])[0, 0] for i in range(len(A))]
    return np.stack(out)


class LRScorer:
    name = "logreg"

    def __init__(self, path=os.path.join(CKPT_DIR, "logreg.pkl")):
        with open(path, "rb") as fh:
            self.clf = pickle.load(fh)  # sklearn Pipeline(StandardScaler, LogisticRegression)
        sc, lr = self.clf.named_steps["standardscaler"], self.clf.named_steps["logisticregression"]
        self.w = (lr.coef_[0] / sc.scale_).astype(np.float32)
        self.b = 0.0  # pairwise model: only the weight vector matters for ranking

    def score(self, Q, G, chunk=64):
        out = np.empty((len(Q), len(G)), np.float32)
        for i in range(0, len(Q), chunk):
            out[i:i + chunk] = pair_features(Q[i:i + chunk], G) @ self.w + self.b  # logit
        return out


# ------------------------------------------------- M2/M3 learned embedding
class EmbScorer:
    def __init__(self, tag):
        ck = torch.load(os.path.join(CKPT_DIR, f"{tag}.pt"), map_location="cpu")
        self.args = ck["args"]
        self.net = models.build(self.args["arch"], self.args["dim"], self.args.get("in_ch", 2))
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        self.name = tag
        self._cache = {}

    @torch.no_grad()
    def embed(self, X, bs=8192):
        out = []
        for i in range(0, len(X), bs):
            x = featurize(X[i:i + bs])
            if self.args.get("in_ch", 2) == 1:
                x = x[:, :1]
            out.append(self.net(torch.from_numpy(x)).numpy())
        return np.concatenate(out)

    def score(self, Q, G):
        key = (len(G), float(np.asarray(G[::97], np.float64).sum()))
        if key not in self._cache:  # gallery embeddings are reused across calls
            self._cache = {key: self.embed(G)}
        return self.embed(Q) @ self._cache[key].T


def get_scorer(name):
    if name == "rule":
        return RuleScorer()
    if name == "logreg":
        return LRScorer()
    return EmbScorer(name)
