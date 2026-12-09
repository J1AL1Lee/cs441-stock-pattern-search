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
  - CNN vs rule / LR: p < 1e-90 on both tiers. CNN vs MLP: p = 0.0005 (matched), 2e-12 (hard).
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
**Final: two independent annotators (jialili3, zixuan55).** Both labelled all 485 items
separately in `labelset/label_tool.html` and did not discuss individual items.
Run `python eval_human.py --main cnn_d64`; the log is `results/testB.log`.

- **Queries:** 30 windows from test stocks, 6 per shape class (uptrend, downtrend, V,
  inverted-V, sideways). They were chosen by a fixed rule (`make_labelset.py: shape_class`) and
  random sampling, before looking at any model output.
- Each method's top-5 *stocks* (best window per stock) gives 600 retrieved pairs, which reduce to
  **485 unique items**, shuffled. The method and stock were hidden from the annotators.
- **Labelling rule, fixed in advance:** label "similar" only if all three hold:
  1. same overall direction;
  2. main peaks and troughs within about 1/10 of the window;
  3. move sizes within about 2×.
- **Final label = similar only if both annotators say similar** (fixed in `eval_human.py --merge both`
  before the second annotator's labels arrived).

### Inter-annotator agreement
| | zixuan55: not similar | zixuan55: similar |
|---|---|---|
| **jialili3: not similar** | 45 | **0** |
| **jialili3: similar** | 278 | 162 |

- Raw agreement 0.427, **Cohen's κ = 0.098** (`results/testB_agreement.txt`). By the usual
  scale this is only "slight" agreement.
- **But the disagreement has a clear structure.** Every item the strict annotator called similar
  (162) the lenient annotator also called similar. There are 0 items the other way.
  - The annotators did not disagree at random. They applied the same rule at **different
    thresholds**: jialili3 said similar for 90.7% of items, zixuan55 for 33.4%.
  - κ penalises such a difference in base rate heavily (the kappa "prevalence/bias paradox").
  - Report κ honestly. Explain that the three-part rule ("about 1/10", "about 2×") still leaves room
    for personal strictness. With calibration examples shown first, agreement would be higher.
- Because the "both" merge equals the strict annotator's labels, the final P@5 equals zixuan55's.
  The lenient annotator's labels are kept as a sensitivity check (next table).

### Results
| method | **P@5 final (both)** | 95% bootstrap CI | P@5 jialili3 (lenient) | P@5 zixuan55 (strict) |
|---|---|---|---|---|
| Rule (prototype) | **0.547** | [0.413, 0.680] | 0.960 | 0.547 |
| LogReg (pairwise) | 0.360 | [0.253, 0.473] | 0.960 | 0.360 |
| MLP + InfoNCE | 0.340 | [0.227, 0.460] | 0.913 | 0.340 |
| CNN + InfoNCE | 0.273 | [0.167, 0.387] | 0.853 | 0.273 |

- **The method ranking is the same for both annotators:** rule ≥ LR > MLP > CNN.
  - The lenient annotator hits a ceiling (85–96%), so the methods differ little there.
  - The strict annotator separates them clearly.
- **Paired comparison on the final labels** (per query, n = 30; CNN minus other;
  `results/testB_significance.csv`):
  - **vs rule: −0.273**, CI [−0.387, −0.167], **Wilcoxon p = 0.0003**. CNN better on 1 query,
    tied on 11, worse on 18.
  - vs LR: −0.087, CI [−0.173, −0.000], p = 0.06 (7 better / 10 tie / 13 worse).
  - vs MLP: −0.067, CI [−0.140, +0.007], p = 0.17 (3 / 17 / 10).
  - Lenient annotator only (sensitivity): CNN − rule = −0.107, CI [−0.213, −0.013],
    p = 0.15. The direction is the same, but it is not significant because of the ceiling.
- **Statement for the report:** "On human-judged top-5 similarity, the CNN is significantly worse
  than the rule baseline (p < 0.001). It is not significantly different from LR or MLP."
- **By shape** (final labels, `results/testB_by_shape.csv`):

  | shape | CNN | LR | MLP | rule |
  |---|---|---|---|---|
  | uptrend | 0.600 | 0.733 | 0.700 | 0.933 |
  | V | 0.367 | 0.400 | 0.500 | 0.667 |
  | inverted-V | 0.267 | 0.300 | 0.300 | 0.433 |
  | downtrend | 0.100 | 0.200 | 0.167 | 0.600 |
  | sideways | 0.033 | 0.167 | 0.033 | 0.100 |

  - Sideways windows are hard for every method: they have tiny amplitude, so noise dominates the
    shape.
  - The CNN's largest gap to the rule is on downtrends (0.10 vs 0.60).
- **Failure cases** (`results/testB_failures_cnn_d64.png`, compare `testB_failures_rule.png`;
  one per shape class, unanimous rejections first):
  1. **Turning points displaced in time.** For example, a V whose trough comes about 10–15% of the
     window earlier, or a downtrend whose bounce comes at a different time. The CNN was trained to *ignore* time
     warps and shifts, so it also tolerates displacements a person rejects.
  2. **Amplitude mismatch.** For example, an inverted-V candidate that rises less than half as much (+22% vs +58%), or a
     downtrend that falls twice as far (−27% vs −15%). Amplitude scaling (0.8–1.25×) was one of the
     training invariances.
  3. The rule's rejected pairs are mostly *close* misses that only the strict annotator rejected.
     The CNN's are visibly different.
- **Caveat:** the labelling rule ("peaks within 1/10, moves within 2×") is close to what the rule
  score measures directly: Pearson correlation plus RMSE on the *aligned, unscaled* path. Test B
  therefore measures the kind of similarity the rule baseline was designed for. That is a fair
  definition of what users of the app want, but it is not neutral between the methods.

### Main conclusion (Test A + Test B together)
- The learned CNN embedding is far better at the *objective* task of finding a distorted copy of
  a pattern:
  - matched Hit@10: 0.994 vs 0.262 (rule);
  - hard Hit@10: 0.608 vs 0.000.
  - It searches the whole market in about 5 s.
- On *human-judged* top-5 similarity, the simple rule is **significantly better**
  (strict final labels: P@5 0.55 vs 0.27, p < 0.001). With lenient labels the gap shrinks
  (0.96 vs 0.85, n.s.) but keeps the same direction.
- The invariances we built into the augmentation (time warp, zoom, amplitude scale) make the model
  robust, but they are *looser* than human judgement. People care about exact timing and size;
  the model was taught not to.
- **Recommendation for the app:** use the CNN for recall, since it is robust to speed and
  amplitude changes and finds patterns the rule misses entirely. Then re-rank the top candidates
  with a tightness score such as the rule score, or train with human-labelled pairs.
  This is future work, not tuned on the test set.
- This answers the proposal's question of whether learning beats fixed rules. Learning wins on
  robustness. It loses on visual tightness at the top-5, which is what a user sees first.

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
- Test A is synthetic. Test B shows that people weight timing and amplitude more than the
  augmentation assumes. A natural next step is a hybrid: CNN recall followed by a re-rank on
  timing and amplitude, either the rule score or a model learned from labels.
- Test B has only two annotators, and κ is low (0.10) because they differ in strictness.
  A calibration round with worked examples and more annotators would make the human labels more
  reliable.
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
