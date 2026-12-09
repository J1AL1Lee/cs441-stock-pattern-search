# -*- coding: utf-8 -*-
"""Split loader + vectorised window extraction and augmentation ("similar" views)."""
import os
import numpy as np

from common import DATA_DIR, WIN, RES

# ---- augmentation presets: lists of intervals are sampled as a union -----
TRAIN_AUG = dict(stretch=[(0.85, 1.15)], amp=[(0.80, 1.25)], noise=(0.0, 0.005), shift=3)
NOSTRETCH_AUG = dict(stretch=[(1.0, 1.0)], amp=[(0.80, 1.25)], noise=(0.0, 0.005), shift=3)
MATCHED = TRAIN_AUG
HARD = dict(stretch=[(0.70, 0.85), (1.15, 1.40)], amp=[(0.60, 0.80), (1.25, 1.60)],
            noise=(0.005, 0.010), shift=5)
PRESETS = {"train": TRAIN_AUG, "nostretch": NOSTRETCH_AUG, "matched": MATCHED, "hard": HARD}


def _sample_union(rng, intervals, n, log=False):
    k = rng.integers(0, len(intervals), n)
    lo = np.array([intervals[i][0] for i in k]); hi = np.array([intervals[i][1] for i in k])
    if log:
        return np.exp(rng.uniform(np.log(lo), np.log(hi)))
    return rng.uniform(lo, hi)


class Split:
    def __init__(self, name):
        z = np.load(os.path.join(DATA_DIR, f"split_{name}.npz"))
        self.name = name
        for k in z.files:
            setattr(self, k, z[k])
        self.win_seg = self.seg_id[self.win]
        self.win_stock = self.seg_stock[self.win_seg]

    # -------------------------------------------------------------- helpers
    def _interp(self, pos):
        """pos: float array of global row positions -> interpolated logp."""
        i0 = np.floor(pos).astype(np.int64)
        f = pos - i0
        i1 = np.minimum(i0 + 1, len(self.logp) - 1)
        return self.logp[i0] * (1 - f) + self.logp[i1] * f

    def canonical(self, starts, length=WIN):
        """Exact `length`-day windows from global start rows -> (n, RES) log paths."""
        starts = np.asarray(starts)
        pos = starts[:, None] + np.linspace(0, length - 1, RES)[None, :]
        x = self._interp(pos)
        return (x - x[:, :1]).astype(np.float32)

    def views(self, starts, preset, rng):
        """Random 'similar' copies of the windows starting at `starts`."""
        p = PRESETS[preset] if isinstance(preset, str) else preset
        starts = np.asarray(starts)
        n = len(starts)
        k = _sample_union(rng, p["stretch"], n)
        L = WIN * k
        shift = rng.integers(-p["shift"], p["shift"] + 1, n)
        seg = self.seg_id[starts]
        lo, hi = self.seg_lo[seg], self.seg_hi[seg]
        s0 = np.clip(starts + shift, lo, np.maximum(lo, hi - np.ceil(L).astype(np.int64)))
        L = np.minimum(L, hi - s0)  # never read past the segment
        pos = s0[:, None] + np.linspace(0, 1, RES)[None, :] * (L - 1)[:, None]
        x = self._interp(pos)
        x = x - x[:, :1]
        x = x * _sample_union(rng, p["amp"], n, log=True)[:, None]
        sig = rng.uniform(*p["noise"], n) * np.sqrt(L / (RES - 1))
        eps = rng.standard_normal((n, RES - 1)) * sig[:, None]
        x[:, 1:] += np.cumsum(eps, axis=1)
        return x.astype(np.float32)


def featurize(x):
    """(n, RES) log paths -> (n, 2, RES) network input: path + daily change."""
    x = np.asarray(x, dtype=np.float32)
    d = np.diff(x, axis=1, prepend=x[:, :1])
    return np.stack([x * 5.0, d * 40.0], axis=1)
