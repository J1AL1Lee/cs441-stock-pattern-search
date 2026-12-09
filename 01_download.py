# -*- coding: utf-8 -*-
"""Download daily forward-adjusted close for all listed A-shares
(2016-01-01 .. 2025-11-30) from baostock into data/raw/<bs_code>.parquet.
Resumable: existing files are skipped.

    python 01_download.py --workers 8
"""
import os
import sys
import time
import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from common import RAW_DIR, DATA_DIR, START_DATE, END_DATE, get_candidate_list, fetch_hist_bs


def _login():
    import baostock as bs
    for attempt in range(6):
        try:
            lg = bs.login()
            if lg.error_code == "0":
                return True
        except Exception:
            pass
        time.sleep(2 + 3 * attempt)
    return False


def _init():
    import random
    time.sleep(random.uniform(0, 5))  # stagger logins
    _login()


def _one(bs_code):
    path = os.path.join(RAW_DIR, f"{bs_code}.parquet")
    if os.path.exists(path):
        return bs_code, "skip"
    for attempt in range(3):
        try:
            df = fetch_hist_bs(bs_code, START_DATE, END_DATE)
            if df is None:
                return bs_code, "empty"
            df.to_parquet(path, index=False)
            return bs_code, "ok"
        except Exception as e:  # reconnect and retry
            err = repr(e)
            time.sleep(1 + attempt)
            _login()
    return bs_code, "fail " + err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reverse", action="store_true", help="fetch in reverse order (run a 2nd process)")
    args = ap.parse_args()

    meta_path = os.path.join(DATA_DIR, "stocks.csv")
    if os.path.exists(meta_path):
        cand = pd.read_csv(meta_path, dtype={"code": str}, parse_dates=["ipo_date"])
    else:
        cand = get_candidate_list()
        cand.to_csv(meta_path, index=False, encoding="utf-8-sig")
    # need history inside the test period at least
    cand = cand[cand["ipo_date"].isna() | (cand["ipo_date"] < "2023-07-01")]
    codes = cand["bs_code"].tolist()
    if args.limit:
        codes = codes[: args.limit]
    if args.reverse:
        codes = codes[::-1]
    print(f"{len(codes)} stocks to fetch -> {RAW_DIR}", flush=True)

    t0 = time.time()
    stats = {}
    with ProcessPoolExecutor(args.workers, initializer=_init) as ex:
        for i, (code, st) in enumerate(ex.map(_one, codes, chunksize=8), 1):
            key = st.split()[0]
            stats[key] = stats.get(key, 0) + 1
            if key == "fail":
                print(code, st, flush=True)
            if i % 200 == 0 or i == len(codes):
                print(f"{i}/{len(codes)} {stats} {time.time()-t0:.0f}s", flush=True)
    print("done", stats)


if __name__ == "__main__":
    sys.exit(main())
