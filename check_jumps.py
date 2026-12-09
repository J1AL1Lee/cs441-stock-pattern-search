# -*- coding: utf-8 -*-
"""Flag stocks whose daily move exceeds the exchange price limit
(main board 10% -> |log r| > 0.11; ChiNext/STAR 20% -> |log r| > 0.235),
ignoring the first 6 rows (IPO days have no limit) and resumptions after
>20-day suspensions. Used to catch bad Yahoo prices."""
import os
import glob
import numpy as np
import pandas as pd


def flagged(path):
    b = os.path.basename(path)[:-8]
    d = pd.read_parquet(path)
    r = np.log(d["close"]).diff()
    gap = d["date"].diff().dt.days
    lim = 0.235 if b.split(".")[1][:3] in ("300", "301", "688", "689") else 0.11
    m = (r.abs() > lim) & (gap <= 20)
    m.iloc[:6] = False
    return bool(m.any())


if __name__ == "__main__":
    import sys
    ys = set(pd.read_csv("data/sources.csv").bs_code)
    files = glob.glob("data/raw/*.parquet")
    bs_files = [f for f in files if os.path.basename(f)[:-8] not in ys]
    yf_files = [f for f in files if os.path.basename(f)[:-8] in ys]
    print("baostock flagged", sum(map(flagged, bs_files)), "of", len(bs_files))
    bad = [f for f in yf_files if flagged(f)]
    print("yahoo flagged", len(bad), "of", len(yf_files))
    if "--delete-yahoo" in sys.argv:
        for f in bad:
            os.remove(f)
        s = pd.read_csv("data/sources.csv")
        s[~s.bs_code.isin({os.path.basename(f)[:-8] for f in bad})].to_csv("data/sources.csv", index=False)
        print("deleted", len(bad))
