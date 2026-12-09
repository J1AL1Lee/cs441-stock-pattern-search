# -*- coding: utf-8 -*-
"""Contrastive (InfoNCE) training of a window encoder.

    python train.py --arch cnn --tag cnn_d64
    python train.py --arch mlp --tag mlp_d64
    python train.py --arch cnn --aug nostretch --tag cnn_nostretch
"""
import os
import time
import json
import argparse
import numpy as np
import torch

from common import CKPT_DIR, RES_DIR, SEED
from data import Split, featurize
from evaluate import hidden_copy_ranks, summarize
import models


class _Tmp:  # adapter so evaluate.hidden_copy_ranks can call the live model
    def __init__(self, net, in_ch):
        self.net, self.in_ch = net, in_ch
        self.G = None

    @torch.no_grad()
    def emb(self, X):
        out = []
        for i in range(0, len(X), 8192):
            x = featurize(X[i:i + 8192])[:, :self.in_ch]
            out.append(self.net(torch.from_numpy(x)).numpy())
        return np.concatenate(out)

    def score(self, Q, G):
        if self.G is None or self.G[0] is not G:
            self.G = (G, self.emb(G))
        return self.emb(Q) @ self.G[1].T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="cnn", choices=["cnn", "mlp"])
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--in_ch", type=int, default=2, choices=[1, 2])
    ap.add_argument("--aug", default="train", choices=["train", "nostretch"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    tr, va = Split("train"), Split("val")
    # fixed validation task: 300 queries, gallery = 30k val windows, matched copies
    vrng = np.random.default_rng(SEED + 1)
    g_idx = vrng.choice(len(va.win), min(30000, len(va.win)), replace=False)
    G, g_stock = va.canonical(va.win[g_idx]), va.win_stock[g_idx]
    q_idx = vrng.choice(np.where(va.ctx_ok)[0], 300, replace=False)
    Q, q_stock = va.canonical(va.win[q_idx]), va.win_stock[q_idx]
    C = va.views(va.win[q_idx], "matched", vrng)

    net = models.build(args.arch, args.dim, args.in_ch)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * args.steps)
    print(f"{args.tag}: params={sum(p.numel() for p in net.parameters())} "
          f"train windows={len(tr.win)}", flush=True)

    log, best = [], -1
    for ep in range(1, args.epochs + 1):
        net.train(); t0 = time.time(); tot = 0.0
        for _ in range(args.steps):
            s = tr.win[rng.integers(0, len(tr.win), args.bs)]
            x1 = torch.from_numpy(featurize(tr.views(s, args.aug, rng))[:, :args.in_ch])
            x2 = torch.from_numpy(featurize(tr.views(s, args.aug, rng))[:, :args.in_ch])
            loss = models.info_nce(net(x1), net(x2), args.tau)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
        net.eval()
        m = summarize(hidden_copy_ranks(_Tmp(net, args.in_ch), Q, C, q_stock, G, g_stock))
        row = {"epoch": ep, "loss": tot / args.steps, **{f"val_{k}": v for k, v in m.items()},
               "sec": time.time() - t0}
        log.append(row)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}),
              flush=True)
        score = m["mrr"]
        if score > best:
            best = score
            torch.save({"args": vars(args), "state": net.state_dict(), "epoch": ep, "val": m},
                       os.path.join(CKPT_DIR, f"{args.tag}.pt"))
    import pandas as pd
    pd.DataFrame(log).to_csv(os.path.join(RES_DIR, f"train_log_{args.tag}.csv"), index=False)
    print("best val mrr", best)


if __name__ == "__main__":
    main()
