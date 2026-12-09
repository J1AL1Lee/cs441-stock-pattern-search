# -*- coding: utf-8 -*-
"""Split stocks (70/10/20, by stock) and periods (train/val <= 2023, test >= 2024),
cut every stock into gap-free segments and index all 60-day windows.

Output data/split_{train,val,test}.npz with
  logp      float32 (N,)  concatenated log close of all segments
  days      int32   (N,)  date as days since 1970-01-01
  seg_id    int32   (N,)  segment id of every row
  seg_stock int32   (S,)  stock index of every segment
  seg_lo/hi int64   (S,)  [lo, hi) row range of every segment
  codes, names            stock code / name per stock index
  win       int64   (W,)  global start row of every canonical 60-day window (stride 5)
  ctx_ok    bool    (W,)  window has enough context for 'hard' augmentation
"""
import os
import glob
import numpy as np
import pandas as pd

from common import RAW_DIR, DATA_DIR, TRAIN_END, TEST_START, WIN, SEED

STRIDE = 5
GAP_DAYS = 20        # calendar-day gap that breaks a segment (long suspension)
CTX_PRE = 5          # max backward shift used by augmentation
CTX_POST = int(np.ceil(WIN * 1.4)) + 5  # max stretched length + shift
MIN_STD = 1e-3       # drop flat windows (std of daily log return)
MAX_JUMP = 0.25      # |daily log return| above every A-share price limit


def main():
    meta = pd.read_csv(os.path.join(DATA_DIR, "stocks.csv"), dtype={"code": str})
    files = {os.path.basename(f)[:-8]: f for f in glob.glob(os.path.join(RAW_DIR, "*.parquet"))}
    meta = meta[meta["bs_code"].isin(files)].sort_values("bs_code").reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    u = rng.random(len(meta))
    meta["split"] = np.where(u < 0.7, "train", np.where(u < 0.8, "val", "test"))
    meta.to_csv(os.path.join(DATA_DIR, "split_assignment.csv"), index=False, encoding="utf-8-sig")
    print(meta["split"].value_counts().to_dict())

    for split in ("train", "val", "test"):
        sub = meta[meta["split"] == split].reset_index(drop=True)
        logp, days, seg_id, seg_stock, seg_lo, seg_hi = [], [], [], [], [], []
        win, ctx_ok = [], []
        n = 0
        for si, row in sub.iterrows():
            df = pd.read_parquet(files[row["bs_code"]])
            if split == "test":
                df = df[df["date"] >= TEST_START]
            else:
                df = df[df["date"] <= TRAIN_END]
            if len(df) < WIN + 10:
                continue
            d = (df["date"].values.astype("datetime64[D]").astype(np.int64)).astype(np.int32)
            lp = np.log(df["close"].values.astype(np.float64))
            # break at long suspensions and at implausible jumps (bad prints / IPO days)
            breaks = np.where((np.diff(d) > GAP_DAYS) | (np.abs(np.diff(lp)) > MAX_JUMP))[0] + 1
            for a, b in zip(np.r_[0, breaks], np.r_[breaks, len(d)]):
                if b - a < WIN:
                    continue
                s = len(seg_lo)
                lo, hi = n, n + (b - a)
                logp.append(lp[a:b]); days.append(d[a:b])
                seg_id.append(np.full(b - a, s, np.int32))
                seg_stock.append(si); seg_lo.append(lo); seg_hi.append(hi)
                r = np.diff(lp[a:b])
                for st in range(0, b - a - WIN + 1, STRIDE):
                    if r[st:st + WIN - 1].std() < MIN_STD:
                        continue
                    win.append(lo + st)
                    ctx_ok.append(st - CTX_PRE >= 0 and st + CTX_POST <= b - a)
                n = hi
        out = dict(
            logp=np.concatenate(logp).astype(np.float32), days=np.concatenate(days),
            seg_id=np.concatenate(seg_id), seg_stock=np.array(seg_stock, np.int32),
            seg_lo=np.array(seg_lo, np.int64), seg_hi=np.array(seg_hi, np.int64),
            codes=np.array(sub["code"].tolist(), dtype="U"), names=np.array(sub["name"].tolist(), dtype="U"),
            bs_codes=np.array(sub["bs_code"].tolist(), dtype="U"),
            win=np.array(win, np.int64), ctx_ok=np.array(ctx_ok, bool))
        np.savez_compressed(os.path.join(DATA_DIR, f"split_{split}.npz"), **out)
        print(f"{split}: stocks={len(sub)} segments={len(seg_lo)} rows={n} "
              f"windows={len(win)} ctx_ok={int(np.sum(ctx_ok))}")


if __name__ == "__main__":
    main()
