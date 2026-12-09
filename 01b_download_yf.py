# -*- coding: utf-8 -*-
"""Faster fallback source: Yahoo Finance (yfinance) batch download for every
stock in data/stocks.csv that is not in data/raw yet. Same output schema as
01_download.py (date, close). Close is split/dividend adjusted (auto_adjust),
which gives the same price *ratios* as baostock's forward-adjusted close;
suspended days (volume 0) are dropped like baostock's tradestatus filter.
The source of each file is logged to data/sources.csv.

    python 01b_download_yf.py --batch 40
"""
import os
import glob
import time
import argparse
import pandas as pd
import yfinance as yf

from common import RAW_DIR, DATA_DIR, START_DATE, END_DATE


def yf_ticker(bs_code):
    ex, code = bs_code.split(".")
    return code + (".SS" if ex == "sh" else ".SZ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=40)
    args = ap.parse_args()
    meta = pd.read_csv(os.path.join(DATA_DIR, "stocks.csv"), dtype={"code": str}, parse_dates=["ipo_date"])
    meta = meta[meta["ipo_date"].isna() | (meta["ipo_date"] < "2023-07-01")]
    have = {os.path.basename(f)[:-8] for f in glob.glob(os.path.join(RAW_DIR, "*.parquet"))}
    todo = [c for c in meta["bs_code"] if c not in have]
    print(f"{len(have)} already downloaded, {len(todo)} to fetch from Yahoo", flush=True)
    src_path = os.path.join(DATA_DIR, "sources.csv")
    log = []
    end_excl = (pd.Timestamp(END_DATE) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    t0 = time.time()
    for i in range(0, len(todo), args.batch):
        chunk = todo[i:i + args.batch]
        tick = {yf_ticker(c): c for c in chunk}
        for attempt in range(3):
            try:
                d = yf.download(list(tick), start=START_DATE, end=end_excl, auto_adjust=True,
                                progress=False, threads=True, group_by="ticker")
                break
            except Exception as e:
                print("retry", repr(e)[:120], flush=True); time.sleep(5 * (attempt + 1))
        else:
            continue
        for t, bs in tick.items():
            try:
                df = d[t][["Close", "Volume"]].dropna()
            except KeyError:
                continue
            df = df[(df["Volume"] > 0) & (df["Close"] > 0)]
            if len(df) < 20:
                continue
            out = pd.DataFrame({"date": pd.to_datetime(df.index).tz_localize(None).normalize(),
                                "close": df["Close"].astype(float).values})
            out.sort_values("date").reset_index(drop=True).to_parquet(
                os.path.join(RAW_DIR, f"{bs}.parquet"), index=False)
            log.append({"bs_code": bs, "source": "yahoo"})
        print(f"{min(i + args.batch, len(todo))}/{len(todo)} saved={len(log)} {time.time() - t0:.0f}s", flush=True)
    src = pd.DataFrame(log)
    if os.path.exists(src_path):
        src = pd.concat([pd.read_csv(src_path), src]).drop_duplicates("bs_code", keep="last")
    src.to_csv(src_path, index=False)
    print("done; yahoo files:", len(log))


if __name__ == "__main__":
    main()
