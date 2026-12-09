# CS 441 Final Project — Finding Stocks with Similar Price Patterns

Jiali Li, Zixuan Zhou. This builds on the prototype in `../prototype/a-stock-pattern-search`,
a rule-based tool that ranks stocks by Pearson correlation plus normalised RMSE with fixed weights.

## Problem
Given a query price window (a stock and a date range), retrieve the windows from other stocks whose
charts a person would call *similar*. We learn an embedding of 60-day windows with a 1-D CNN
trained contrastively (InfoNCE). The positive pairs are a window and a randomly *time-warped
(one part faster, another slower), zoomed (±10% span), amplitude-scaled, shifted and noised* copy of the same window. We compare it with:

| id | method | file |
|---|---|---|
| M0 | prototype rule: 0.5·(r+1)/2 + 0.5·exp(−5·RMSE) | `common.rule_score_matrix` |
| M1 | pairwise logistic regression on 6 hand-crafted pair features | `train_lr.py` |
| M2 | MLP encoder, same contrastive training | `train.py --arch mlp` |
| M3 | **1-D CNN encoder** (main) | `train.py --arch cnn` |

Ablations on M3: no time augmentation (no warp/zoom); embedding dim 16/64/128; path-only input (1 channel).

## Data (collected by us, not an ML dataset)
* Daily adjusted close prices of all 4,884 listed A-shares, 2016-01 to 2025-11: 2,618 from baostock (`01_download.py`)
  and 2,266 from Yahoo Finance (`01b_download_yf.py`). Every Yahoo series passed a price-limit check
  (`check_jumps.py`); series that failed were re-downloaded from baostock.
* Split **by stock** (70/10/20, seed 441) **and by time**. Train and validation use only data up to 2023-12-31.
  The test set uses only held-out stocks, from 2024-01 onward (`02_build_windows.py`).
* Windows are 60 trading days with stride 5, represented as log(p/p0) and resampled to 64 points.

## Evaluation (designed by us)
* **Test A** (`eval_auto.py`): 500 held-out query windows, one per stock. Each query's transformed copy
  is hidden among about 80k test windows. We report the copy's rank as Hit@1/10/50 and MRR, at two
  difficulty levels: *matched* (training augmentation range) and *hard* (outside the training range).
  Pairwise tests use McNemar for Hit@10 and Wilcoxon for the reciprocal rank, with bootstrap 95% CIs.
* **Test B** (`make_labelset.py`, `labelset/label_tool.html`, `eval_human.py`): 30 queries,
  6 per shape class chosen by a fixed rule. Each method returns its top-5 stocks. The pooled and
  shuffled pairs are labelled blind by two annotators. We report Precision@5 with bootstrap CI, a
  Wilcoxon test and Cohen's κ.

## Run
```
python -m venv --system-site-packages .venv && .venv/Scripts/pip install baostock matplotlib scikit-learn scipy pyarrow torch
.venv/Scripts/python 01b_download_yf.py              # fast; then: python check_jumps.py --delete-yahoo
.venv/Scripts/python 01_download.py --workers 6     # baostock for the rest (resumable)
bash run_all.sh                                      # windows, training, Test A, Test B set
# both annotators: open labelset/label_tool.html, label, Export CSV -> labelset/labels_<netid>.csv
.venv/Scripts/python eval_human.py --main cnn_d64
.venv/Scripts/python demo.py --symbol 600519 --start 20250301 --end 20250530 --method cnn_d64
```
Results (tables and figures) are written to `results/`. Numbers and design notes for the report: `REPORT_NOTES.md`.
