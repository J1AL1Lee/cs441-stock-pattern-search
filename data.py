# -*- coding: utf-8 -*-
"""Split loader + vectorised window extraction and augmentation ("similar" views)."""
import os
import numpy as np

from common import DATA_DIR, WIN, RES

# ---- augmentation presets ("similar" copies) -------------------------------
# crop : length of the real price segment used, as a multiple of WIN (zoom in/out),
#        centred on the original window
# warp : |c| of the smooth monotone time warp u -> u + c*sin(pi u) + d*sin(2 pi u)
#        (one part runs faster, another slower; a mid-window turning point moves by
#        <= c of the window, so TRAIN keeps it within the 1/10 used by the human rule)
# amp  : amplitude scale of the log path; noise: per-point jitter added to the path,
#        as a fraction of the window's own daily volatility (does not accumulate
#        into a trend); shift: start offset in days.
# Lists of intervals are sampled as a union (HARD lies strictly outside TRAIN).
TRAIN_AUG = dict(crop=[(0.90, 1.10)], warp=[(0.0, 0.10)], warp2=0.03,
                 amp=[(0.80, 1.25)], noise=(0.0, 0.5), shift=2)
NOTIME_AUG = dict(crop=[(1.0, 1.0)], warp=[(0.0, 0.0)], warp2=0.0,
                  amp=[(0.80, 1.25)], noise=(0.0, 0.5), shift=2)
MATCHED = TRAIN_AUG
HARD = dict(crop=[(0.85, 0.90), (1.10, 1.15)], warp=[(0.10, 0.15)], warp2=0.03,
            amp=[(0.65, 0.80), (1.25, 1.55)], noise=(0.5, 1.0), shift=3)
PRESETS = {"train": TRAIN_AUG, "notime": NOTIME_AUG, "matched": MATCHED, "hard": HARD}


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
        L = WIN * _sample_union(rng, p["crop"], n)
        shift = rng.integers(-p["shift"], p["shift"] + 1, n)
        seg = self.seg_id[starts]
        lo, hi = self.seg_lo[seg], self.seg_hi[seg]
        s0 = np.round(starts + (WIN - L) / 2).astype(np.int64) + shift  # centred zoom
        s0 = np.clip(s0, lo, np.maximum(lo, hi - np.ceil(L).astype(np.int64)))
        L = np.minimum(L, hi - s0)  # never read past the segment
        u = np.linspace(0, 1, RES)[None, :]
        c = _sample_union(rng, p["warp"], n) * rng.choice([-1, 1], n)
        d = rng.uniform(-p["warp2"], p["warp2"], n) if p["warp2"] > 0 else np.zeros(n)
        uw = u + c[:, None] * np.sin(np.pi * u) + d[:, None] * np.sin(2 * np.pi * u)
        x = self._interp(s0[:, None] + uw * (L - 1)[:, None])
        x = x - x[:, :1]
        x = x * _sample_union(rng, p["amp"], n, log=True)[:, None]
        vol = np.diff(x, axis=1).std(1)
        sig = rng.uniform(*p["noise"], n) * vol
        x[:, 1:] += rng.standard_normal((n, RES - 1)) * sig[:, None]
        return x.astype(np.float32)


def featurize(x):
    """(n, RES) log paths -> (n, 2, RES) network input: path + daily change."""
    x = np.asarray(x, dtype=np.float32)
    d = np.diff(x, axis=1, prepend=x[:, :1])
    return np.stack([x * 5.0, d * 40.0], axis=1)
