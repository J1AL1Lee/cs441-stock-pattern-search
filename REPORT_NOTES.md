# Report material: Finding Stocks with Similar Price Patterns

This file collects facts, numbers, figures and design decisions for the report and the video.
It is **not** the report. Write the report in your own words using the course template.
Make the slides and the video yourselves: the course does not allow AI for slides or video.
All numbers below come from the files in `results/`.

---

## 1. Application (≈1 min in the video)
- **What it does:** the user picks a stock and a date range; the app returns the top-N other stocks
  (with dates) whose price chart over a period of the same length looks most similar.
- **User:** retail and discretionary traders who study chart patterns, typically after the market
  closes or at the weekend. Today they flip through hundreds of charts by hand.
- **Why ML:** "looks similar" is a human judgement. The prototype's fixed formula,
  0.5·(Pearson+1)/2 + 0.5·exp(−5·RMSE), fails when one chart moves slightly faster or slower,
  or with a different amplitude.
- **Demo:** `python demo.py --symbol 600519 --start 20250303 --end 20250530 --method cnn_d64`.
  It searches 443,473 windows from 4,884 stocks in about 5 s on CPU.
  Output: `results/demo_600519_20250303_20250530_{cnn_d64,rule}.png`.

## 2. ML problem
- **Input:** a price window of any length, normalised as log(p/p₀) and linearly resampled to
  64 points. The network sees 2 channels: the path and its daily change.
- **Output:** a 64-d L2-normalised embedding. Similarity is cosine similarity; the app keeps the
  best window per stock and ranks stocks.
- **Learning signal (self-supervised):** positive pair = a window and a randomly transformed copy
  of the same window. Negatives = the other windows in the batch. Loss: InfoNCE / NT-Xent, τ=0.1.

### "Similar copy" definition (`data.py`)
| transform | train / *matched* test | *hard* test (strictly outside train range) |
|---|---|---|
| smooth monotone time warp, u→u+c·sin(πu)+d·sin(2πu) | \|c\| ≤ 0.10, \|d\| ≤ 0.03 | \|c\| ∈ [0.10, 0.15] |
| zoom (span of real days used, centred) | 0.90–1.10 × 60 days | 0.85–0.90 or 1.10–1.15 |
| amplitude scale of log path | 0.80–1.25 | 0.65–0.80 or 1.25–1.55 |
| per-point jitter (× window's daily volatility) | 0–0.5 | 0.5–1.0 |
| start shift | ±2 days | ±3 days |

The training warp keeps a turning point within 1/10 of the window, the same tolerance as the
human labelling rule. Figure: `results/fig_augment.png`.

## 3. Data (collected by us; not an ML dataset)
- Daily adjusted close for **all 4,884 listed A-shares**, 2016-01-04 to 2025-11-28.
  - 2,618 stocks come from **baostock** (forward-adjusted).
  - 2,266 stocks come from **Yahoo Finance** (split/dividend-adjusted).
  - Per-stock source: `data/sources.csv`.
- **Quality control (`check_jumps.py`):** a daily move above the exchange price limit (10%, or
  20% on ChiNext/STAR) outside IPO days is impossible. This flagged 1,155 of 3,421 Yahoo series
  versus only 1 of 1,463 baostock series. The flagged Yahoo series were re-downloaded from
  baostock. Example: sh.601777 on 2020-12-23 is +130% in Yahoo and +4.9% in baostock.
  Agreement check on a clean stock (600000): correlation of daily returns between the two
  sources = 1.000. Series are also split at suspensions over 20 days and at |daily log return| > 0.25.
- **Split by stock (seed 441) and by time:**

| split | stocks | period | 60-day windows (stride 5) |
|---|---|---|---|
| train | 3,440 | 2016-01 – 2023-12 | 948,984 |
| val | 480 | 2016-01 – 2023-12 | 132,345 |
| test | 964 | 2024-01 – 2025-11 | 77,914 |

## 4. Methods
| id | method | notes |
|---|---|---|
| M0 | **Rule (prototype)** | 0.5·(r+1)/2 + 0.5·exp(−5·RMSE) on price/first-day price |
| M1 | **Pairwise logistic regression** | 6 features: price Pearson, return Pearson, exp(−5·RMSE), \|Δ total return\|, \|Δ volatility\|, \|Δ max drawdown\|. Trained on f(anchor, copy) − f(anchor, negative). |
| M2 | **MLP encoder** | 128→512→256→64, same contrastive training |
| M3 | **1-D CNN encoder (main)** | 4 conv blocks (k=5, 3 with stride 2), flatten, then MLP head to 64-d. Flatten instead of global pooling keeps *where* peaks happen. 413k parameters. |

- **Training:** AdamW, lr 1e-3, cosine schedule, batch 512, 30 epochs × 300 steps, CPU only
  (about 60 s per epoch). Model selection uses validation MRR (300 val queries, 30k-window gallery,
  matched copies). Validation saturates (MRR = 1.0 from about epoch 15); this is a limitation to
  mention.
- **LR negative mix, chosen on validation (`results/lr_sweep.csv`):** 0% / 20% / 50% hard
  negatives (drawn from the rule's top-200) gave val MRR 0.285 / 0.191 / 0.114 (rule: 0.269).
  More hard negatives made LR *worse*: the rule's top neighbours are often closer to the anchor
  than the augmented copy is, so they behave like label noise for a linear model.
  An earlier plain (non-pairwise) LR ranked worse than the rule baseline itself.

## 5. Test A: hidden transformed copy (objective, automatic)
- **Setup:** 500 queries from 500 different held-out test stocks (2024–25). For each query, one
  transformed copy is hidden among all 77,914 test windows; windows of the query's own stock
  are removed. The copy's rank gives Hit@K and MRR.
- **Table** (`results/testA_summary.csv`, `testA_table.md`; figure `results/testA_hitk.png`):

| method | Hit@1 matched | Hit@10 matched | MRR matched | Hit@1 hard | Hit@10 hard | MRR hard |
|---|---|---|---|---|---|---|
| Rule (prototype) | 0.104 | 0.262 | 0.158 | 0.000 | 0.000 | 0.002 |
| LogReg (pairwise) | 0.134 | 0.316 | 0.193 | 0.000 | 0.006 | 0.003 |
| MLP + InfoNCE | 0.900 | 0.970 | 0.924 | 0.170 | 0.462 | 0.265 |
| **CNN + InfoNCE (d=64)** | **0.960** | **0.994** | **0.972** | **0.342** | **0.608** | **0.432** |
| CNN, no time aug. | 0.834 | 0.950 | 0.875 | 0.126 | 0.308 | 0.183 |
| CNN d=16 | 0.946 | 0.984 | 0.961 | 0.210 | 0.510 | 0.305 |
| CNN d=128 | 0.964 | 0.992 | 0.975 | 0.388 | 0.642 | 0.470 |
| CNN path-only (1 ch) | 0.960 | 0.988 | 0.971 | 0.342 | 0.638 | 0.432 |

- **Significance** (`results/testA_significance.csv`; McNemar on Hit@10, Wilcoxon on reciprocal
  rank, bootstrap 95% CI of the Hit@10 difference):
  - CNN vs rule / LR / MLP: p < 1e-11 on both tiers.
    - Hard Hit@10 difference vs MLP: +0.146, CI [+0.106, +0.186].
  - No-time-augmentation ablation: hard Hit@10 halves (0.608 → 0.308, p ≈ 1e-32).
    Time warping is the key ingredient.
  - Embedding size: d=16 is worse (p ≈ 1e-6). d=128 is slightly *better* on hard
    (0.642 vs 0.608, McNemar p = 0.03) and no different on matched. The main model (d=64) was
    fixed before testing, so we report d=128 as an ablation and do not swap it in after the fact.
  - Path-only input (1 channel): no significant difference (hard p = 0.05, MRR p = 0.54).
- **Caveat to state:** Test A uses the same *family* of transforms the network was trained on,
  so it favours the learned models. The hard tier partly addresses this because all its
  parameters lie outside the training ranges. Test B is the real test of human-perceived similarity.

## 6. Test B: blind human labels (the data we collected)
**STATUS: PRELIMINARY, one annotator (jialili3).** Re-run `python eval_human.py --main cnn_d64`
once Zixuan's `labels_<netid>.csv` is in `labelset/`. That adds Cohen's κ and the
"both annotators say similar" final label.

- **Queries:** 30 windows from test stocks, 6 per shape class (uptrend, downtrend, V,
  inverted-V, sideways). They were chosen by a fixed rule (`make_labelset.py: shape_class`) and
  random sampling, before looking at any model output.
- Each method's top-5 *stocks* (best window per stock) gives 600 retrieved pairs, which reduce to
  **485 unique items**, shuffled. The method and stock were hidden in `labelset/label_tool.html`.
- **Labelling rule, fixed in advance:** label "similar" only if all three hold:
  1. same overall direction;
  2. main peaks and troughs within about 1/10 of the window;
  3. move sizes within about 2×.
- 440 of 485 items (90.7%) were labelled similar, so there is a ceiling effect: with about 78k
  candidate windows, every method's top-5 usually looks similar.

| method | P@5 (human, blind) | 95% bootstrap CI |
|---|---|---|
| Rule (prototype) | **0.960** | [0.907, 1.000] |
| LogReg (pairwise) | **0.960** | [0.920, 0.993] |
| MLP + InfoNCE | 0.913 | [0.860, 0.960] |
| CNN + InfoNCE | 0.853 | [0.753, 0.933] |

- **Paired comparison** (per query; CNN minus other):
  - vs rule: −0.107, CI [−0.213, −0.013], Wilcoxon p = 0.15. CNN better on 3 queries,
    tied on 18, worse on 9 (sign test p ≈ 0.15).
  - vs LR: −0.107, CI [−0.207, −0.020], p = 0.10.
  - vs MLP: −0.060, CI [−0.160, +0.027], p = 0.52.
  - The bootstrap CI excludes 0 for rule and LR, but the rank tests are not significant at 0.05:
    with 18 of 30 ties, there is little power. Report as **"no evidence the CNN is better; weak
    evidence it is slightly worse"**.
- **By shape** (`results/testB_by_shape.csv`): every method scores 1.0 on uptrends. The CNN loses
  mostly on **sideways** (0.67 vs 0.80 rule), **V** (0.80 vs 1.0) and **downtrend** (0.83 vs 1.0).
- **Failure cases** (`results/testB_failures_cnn_d64.png`, compare `testB_failures_rule.png`):
  1. Turning points displaced in time: the V's trough is shifted by about a quarter of the window.
     The CNN was trained to *ignore* time warps and shifts, so it also tolerates displacements a
     person rejects.
  2. Amplitude or level mismatch, e.g. a downtrend matched to an up-then-down path.
     Sideways windows have tiny amplitude, so jitter-scale differences dominate.

### Main conclusion (Test A + Test B together)
- The learned CNN embedding is far better at the *objective* task of finding a distorted copy of
  a pattern:
  - matched Hit@10: 0.994 vs 0.262 (rule);
  - hard Hit@10: 0.608 vs 0.000.
  - It is also about 5 s for the whole market.
- On *human-judged* top-5 similarity, the simple rule is as good or slightly better
  (P@5 0.96 vs 0.85).
- The invariances we built into the augmentation (time warp, zoom, amplitude) make the model
  robust, but they are partly *looser* than human judgement.
- **Recommendation for the app:** use the CNN for recall, since it is robust to speed and
  amplitude changes and finds patterns the rule misses entirely. Then re-rank the top candidates
  with a tightness score, or train with human-labelled pairs.
  This is future work, not tuned on the test set.
- This matches the proposal's goal of testing whether learning beats fixed rules. The answer:
  learning wins on robustness, not on visual tightness at the top-5.

## 7. Deviations from the proposal (explain briefly)
- Query length 20–80 days → all windows are resampled to 64 points, so any query length works.
  Training uses 60-day windows.
- LR uses vectorised features (no DTW) and is trained pairwise (RankNet-style), because DTW
  over 78k windows × 500 queries was too slow.
- FAISS is not needed: exact cosine search over about 78k (test) or 443k (demo) windows
  takes milliseconds to seconds.
- Human evaluation: 30 queries × top-5 instead of 40 × top-10, to keep labelling to about 485 items.
- Augmentation: "stretch in time" became a smooth time warp plus a small zoom, so that a copy shows
  the *same* days moving faster or slower rather than extra days.
  Noise is scaled to each window's volatility.
- Data: Yahoo Finance was added as a second source to speed up the download, with a price-limit
  quality check.

## 8. Limitations / future work
- Validation saturates on matched copies, so model selection is weak. A harder validation task or
  human-labelled validation pairs would help.
- Test A is synthetic. Human similarity may weight amplitude more than the augmentation assumes.
  A natural next step is a hybrid: CNN recall followed by a rule or learned re-rank on amplitude.
- Some Yahoo series may still contain small errors below the price-limit threshold.
- Only daily close prices are used: no volume, no intraday data.

## 9. Figures for slides
| file | use |
|---|---|
| `results/fig_augment.png` | what "similar" means (input example) |
| `results/fig_retrieval_0.png`, `_1.png` | top-5 per method for the same query (output example) |
| `results/testA_hitk.png` | main quantitative result |
| `results/demo_600519_*` | application demo |
| `results/testB_p5.png` | human evaluation result |
| `results/testB_failures_cnn_d64.png` | failure cases (conclusion slide) |

## 10. Code
Local git repository in `final/`; see `README.md` for how to run it.
Push it to GitHub before submitting: **reports without a valid code link are not graded**.
