# -*- coding: utf-8 -*-
"""Test B evaluation: Precision@5 per method from the two annotators' blind labels.

Put labelset/labels_<netid>.csv (exported from label_tool.html) for both
annotators in labelset/, then:   python eval_human.py --main cnn_d64
"""
import os
import glob
import argparse
import numpy as np
import pandas as pd

from common import ROOT, RES_DIR
import stats

LS = os.path.join(ROOT, "labelset")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="cnn_d64")
    ap.add_argument("--merge", default="both", choices=["both", "either"],
                    help="final label: both annotators say similar (default, conservative) or either")
    args = ap.parse_args()

    key = pd.read_csv(os.path.join(LS, "key.csv"))
    queries = pd.read_csv(os.path.join(LS, "queries.csv"))
    files = sorted(glob.glob(os.path.join(LS, "labels_*.csv")))
    if not files:
        raise SystemExit("no labelset/labels_*.csv found")
    lab = {os.path.basename(f)[7:-4]: pd.read_csv(f).set_index("item_id")["label"] for f in files}
    names = list(lab)
    L = pd.DataFrame(lab)
    n_items = key["item_id"].nunique()
    for n in names:
        print(f"{n}: {L[n].notna().sum()}/{n_items} items labelled, {L[n].mean():.3f} similar")
    L = L.dropna()

    report = []
    if len(names) >= 2:
        a, b = L[names[0]].astype(int), L[names[1]].astype(int)
        k = stats.cohen_kappa(a, b)
        agree = float((a == b).mean())
        print(f"agreement={agree:.3f}  Cohen's kappa={k:.3f}  (n={len(L)})")
        report.append(f"Inter-annotator: {names[0]} vs {names[1]}, n={len(L)}, "
                      f"raw agreement={agree:.3f}, Cohen's kappa={k:.3f}")
        final = (L[names].sum(1) == len(names)) if args.merge == "both" else (L[names].sum(1) >= 1)
    else:
        final = L[names[0]] == 1
    key = key.merge(final.rename("similar").astype(int), left_on="item_id", right_index=True)

    # per-query precision@5 per method (+ per-annotator for robustness)
    per_q = key.pivot_table(index="query_id", columns="method", values="similar", aggfunc="mean")
    per_q.to_csv(os.path.join(RES_DIR, "testB_per_query_p5.csv"))
    rows = []
    for m in per_q.columns:
        x = per_q[m].values
        lo, hi = stats.bootstrap_ci(x)
        row = {"method": m, "P@5": x.mean(), "ci95": f"[{lo:.3f}, {hi:.3f}]"}
        for n in names:
            kk = key.merge(L[n].rename("lab_" + n), left_on="item_id", right_index=True)
            row[f"P@5_{n}"] = kk[kk.method == m].groupby("query_id")["lab_" + n].mean().mean()
        rows.append(row)
    summ = pd.DataFrame(rows).sort_values("P@5", ascending=False)
    summ.to_csv(os.path.join(RES_DIR, "testB_summary.csv"), index=False)
    print(summ.to_string(index=False))

    sig = []
    for m in per_q.columns:
        if m == args.main:
            continue
        d = per_q[args.main] - per_q[m]
        lo, hi = stats.bootstrap_ci(d)
        sig.append({"main": args.main, "other": m, "mean_diff": d.mean(),
                    "ci95": f"[{lo:+.3f}, {hi:+.3f}]", "wilcoxon_p": stats.wilcoxon(per_q[args.main], per_q[m])["p"]})
    sig = pd.DataFrame(sig)
    sig.to_csv(os.path.join(RES_DIR, "testB_significance.csv"), index=False)
    print(sig.to_string(index=False))

    by_cls = key.merge(queries[["query_id", "shape_class"]], on="query_id") \
        .pivot_table(index="shape_class", columns="method", values="similar", aggfunc="mean")
    by_cls.to_csv(os.path.join(RES_DIR, "testB_by_shape.csv"))
    print(by_cls.round(3).to_string())
    with open(os.path.join(RES_DIR, "testB_agreement.txt"), "w") as fh:
        fh.write("\n".join(report) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = summ.sort_values("P@5")
    ci = np.array([[float(v) for v in c.strip("[]").split(",")] for c in s["ci95"]])
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh(s["method"], s["P@5"], xerr=[s["P@5"] - ci[:, 0], ci[:, 1] - s["P@5"]],
            color=["#d84315" if m == args.main else "#90a4ae" for m in s["method"]], capsize=4)
    ax.axvline(0.7, ls=":", color="k"); ax.set_xlim(0, 1)
    ax.set_xlabel("Precision@5 (human, blind)  — dotted: 0.7 target")
    fig.tight_layout(); fig.savefig(os.path.join(RES_DIR, "testB_p5.png"), dpi=150)



def fig_failures(method="cnn_d64", n=8):
    """Pairs retrieved by `method` that the annotators labelled NOT similar."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from data import Split
    key = pd.read_csv(os.path.join(LS, "key.csv"))
    q = pd.read_csv(os.path.join(LS, "queries.csv")).set_index("query_id")
    labs = [pd.read_csv(f).set_index("item_id")["label"] for f in sorted(glob.glob(os.path.join(LS, "labels_*.csv")))]
    L = pd.concat(labs, axis=1)
    sim = L.min(axis=1)       # similar only if all annotators agree
    n_yes = L.sum(axis=1)     # 0 = every annotator rejected it
    bad = key[(key.method == method) & key.item_id.map(sim).eq(0)].drop_duplicates("item_id").copy()
    bad["shape"] = bad.query_id.map(q["shape_class"])
    bad["n_yes"] = bad.item_id.map(n_yes)
    # spread over shape classes: unanimous rejections and top ranks first, then round-robin
    bad = bad.sort_values(["n_yes", "rank", "query_id"])
    bad["k"] = bad.groupby("shape").cumcount()
    bad = bad.sort_values(["k", "shape"]).head(n)
    te = Split("test")
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(3 * ((n + 1) // 2), 5), squeeze=False)
    for ax, r in zip(axes.flat, bad.itertuples()):
        qs = int(q.loc[r.query_id, "start_row"])
        ax.plot(np.exp(te.canonical([qs])[0]), "k", lw=2)
        ax.plot(np.exp(te.canonical([r.cand_row])[0]), color="#d84315", lw=1.3)
        ax.set_title(f"{q.loc[r.query_id, 'shape_class']}, rank {r.rank}", fontsize=8)
        ax.set_xticks([]); ax.tick_params(labelsize=6); ax.grid(alpha=.3)
    for ax in list(axes.flat)[len(bad):]:
        ax.axis("off")
    fig.suptitle(f"{method}: retrieved pairs labelled NOT similar (black = query)")
    fig.tight_layout(); fig.savefig(os.path.join(RES_DIR, f"testB_failures_{method}.png"), dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
    fig_failures("cnn_d64")
    fig_failures("rule")
