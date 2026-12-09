# CS 441 - Final Project: Finding Stocks with Similar Price Patterns

> **DRAFT.** Fill every `[TODO]`, then rewrite the draft in your own words. Copy it into the course
> report template (Google Doc) and export a PDF for Gradescope. Images point to `../results/`.

| Group Member Names | NetIDs |
|---|---|
| Jiali Li | jialili3 |
| Zixuan Zhou | zixuan55 |

---

## 1. Problem Description

**Motivation.**
Traders who study charts often ask: "Which other stocks have moved like this one?" Answering this
means flipping through hundreds of charts by hand. We built an app that searches the whole
Chinese A-share market (about 4,900 stocks) for price paths that look like a path the user picks.
Our earlier prototype ranked charts with a fixed formula. It often returned charts that did not look
similar to us, especially when one chart moved a little faster or with a bigger swing. So we asked
whether machine learning can do better.

**Use case.**
The users are retail and discretionary traders who study chart patterns. They would use the app
after the market closes or at the weekend. They pick a stock and a date range, for example the last
three months of Kweichow Moutai (600519). The app returns the top-N stocks, with dates, whose chart
over a period of the same length looks most similar. This turns an hour of manual browsing into about
5 seconds. It also helps the user find historical analogues of a pattern they care about.

**Formalize the machine learning problem.**
- **Raw input:** a window of daily adjusted close prices of any length.
- **Normalisation:** we normalise the window as log(p_t / p_0) and resample it to 64 points.
- **Model output:** a 64-dimensional unit vector (an embedding). Cosine similarity between two
  embeddings should be high when a person would say the two charts look similar.
- **Search:** for a query, we score every window of every other stock, keep the best window per
  stock, and return the top-N stocks.
- In short, the problem is *similarity learning for retrieval*. We have no human labels for
  training, so we learn from self-supervised "similar copies" (Section 2) and evaluate with
  self-collected human labels.

---

## 2. ML Approach

**Approach design.**
We compare four methods. All of them score a pair of 64-point windows, so they plug into the same
search code.

*M0 - Rule baseline (our prototype).*
1. **Model and features:** score = 0.5·(Pearson r + 1)/2 + 0.5·exp(−5·RMSE), computed on the price
   path divided by its first value.
2. **Why:** it is what we had before and what many charting tools do. Any learned method must beat it.
3. **Training:** none.
4. **Hyperparameters:** the weights 0.5/0.5 and the scale 5 come from the prototype. We kept them
   fixed so that the baseline is honest.

*M1 - Pairwise logistic regression (learned-weights baseline).*
1. **Model and features:** six hand-made pair features:
   - price Pearson;
   - return Pearson;
   - exp(−5·RMSE);
   - |difference in total return|;
   - |difference in volatility|;
   - |difference in max drawdown|.

   A linear model scores a pair as w·f(query, candidate).
2. **Why:** it tests whether *learning the weights* of classic features is enough, without learning
   the features themselves.
3. **Training:** RankNet-style pairs, 20,000 of them. Each pair is f(anchor, transformed copy) −
   f(anchor, random other window), labelled "copy ranks higher". We use L2-regularised logistic
   regression with no intercept on standardised features.
4. **Hyperparameters:** the share of hard negatives taken from the rule's top-200 neighbours
   (0%, 20%, 50%), chosen by validation MRR. We dropped DTW from the proposal because it was too
   slow for 78k × 500 comparisons.

*M2 - MLP encoder + contrastive learning.*
1. **Model:** a 3-layer MLP (128 → 512 → 256 → 64) on the same 2-channel input as M3. The input
   is the path and its daily change.
2. **Why:** it has the same training as M3 but no convolution. It tells us whether the
   CNN's structure matters.
3. **Training:** the same as M3.
4. **Hyperparameters:** we used the same settings as M3, for a fair comparison.

*M3 - 1-D CNN encoder + contrastive learning (main method).*
1. **Model:** 4 convolution blocks (kernel 5; strides 1, 2, 2, 2; BatchNorm + ReLU; channels
   32-64-128-128), then **flatten**, then a 2-layer head to a 64-d L2-normalised embedding. It has
   413k parameters.
   - **Input:** 2 channels, the log path and its daily change.
2. **Why:** convolutions see local shapes such as a sharp drop or a rebound. They also tolerate
   small shifts in time, which is how people compare charts.
3. **Training:** self-supervised InfoNCE (NT-Xent) loss with temperature 0.1.
   - A positive pair is two random "similar copies" of the same window. The other 1,022 views in the
     batch are negatives.
   - Optimiser: AdamW, lr 1e-3 with a cosine schedule, batch 512, 30 epochs × 300 steps. This takes
     about 50 s per epoch on a laptop CPU.
   - We keep the epoch with the best validation MRR.
4. **Hyperparameters we varied:**
   - embedding size (16 / 64 / 128);
   - with and without time augmentation;
   - input channels (2 vs path only).

   We fixed d=64 with time augmentation and 2 channels as the main model *before* running the test.

**Approach innovation.**
- **A "similar copy" that matches how people see charts.** We do not simply crop extra days. A
  copy keeps the *same* days but plays them a bit faster or slower, using a smooth, monotone time
  warp u → u + c·sin(πu) + d·sin(2πu).
  - The warp, zoom, amplitude scale and jitter are listed below and in Figure 1:

    | transform | training range |
    |---|---|
    | time warp | \|c\| ≤ 0.10 |
    | centred zoom | 0.9–1.1 |
    | amplitude scale | 0.8–1.25 |
    | jitter | scaled to each window's own daily volatility, not accumulated as a random walk |

  - With |c| ≤ 0.10, a turning point moves by at most 1/10 of the window. This is the same tolerance
    we later gave the human annotators.
- **Flatten instead of global pooling.** Global average pooling would throw away *where* a peak
  happens. Flattening keeps the position, so a V-shape with its bottom early is not confused with
  one whose bottom is late.
- **Length-free queries.** Every window is resampled to 64 points, so a user can query 20 days or
  80 days with the same model.
- **Fast exact search.** One matrix product over normalised embeddings searches 443k windows
  (the whole market, last 12 months, stride 2) in about 5 s on CPU. We did not need FAISS.

![Figure 1](../results/fig_augment.png)
*Figure 1. How a "similar copy" is made: one original window and its time-warped, zoomed,
amplitude-scaled and jittered copies.*

---

## 3. Data

**Data design.**
- **Source.** We collected daily adjusted close prices for **all 4,884 listed A-share stocks** from
  2016-01-04 to 2025-11-28.
  - **baostock** (a free Chinese market data API) supplied 2,618 stocks.
  - **Yahoo Finance** (`yfinance`) supplied 2,266 stocks.
  - This is raw market data, not an ML dataset. Every window, positive pair, query and label below
    was defined by us.
- **Cleaning.**
  - We drop suspended days.
  - We split a series wherever there is a gap of more than 20 days or a single-day move above 25%.
  - We run the price-limit check described under "Data innovation/effort".
- **Split by stock *and* by time, so that no test stock or test date is seen in training:**

| split | stocks | period | 60-day windows (stride 5) | use |
|---|---|---|---|---|
| train | 3,440 (70%) | 2016-01 – 2023-12 | 948,984 | contrastive training, LR pairs |
| val | 480 (10%) | 2016-01 – 2023-12 | 132,345 | epoch selection, LR negative mix |
| test | 964 (20%) | 2024-01 – 2025-11 | 77,914 | Test A gallery, Test B queries and gallery |

- **Test A (automatic, built by us).** We drew 500 query windows from 500 different test stocks.
  - For each query, we hide one transformed copy among all 77,914 test windows. The query's own
    stock is removed from the gallery.
  - We made copies at two difficulty levels:
    - *matched*: the training augmentation ranges;
    - *hard*: every parameter strictly outside the training ranges. That means a warp of 0.10–0.15,
      zoom 0.85–0.90 or 1.10–1.15, amplitude 0.65–0.80 or 1.25–1.55, jitter 0.5–1.0× volatility,
      and a shift of ±3 days.
  - The hard tier asks whether the model generalises beyond what it was trained on.
- **Test B (human labels, collected by us).**
  - We picked 30 query windows from test stocks, 6 per shape class: uptrend, downtrend, V,
    inverted-V and sideways. A fixed rule chose them before we looked at any model output.
  - Each of the 4 methods returned its top-5 stocks. The pooled 600 pairs reduce to **485 unique
    items**, which we shuffled and showed with method and stock hidden.
  - **Both team members labelled all 485 items independently**, using a labelling page we built.
  - The labelling rule was written down in advance. "Similar" means all three of these hold:
    1. same overall direction;
    2. main peaks and troughs within about 1/10 of the window;
    3. move sizes within about 2×.
  - The final label is "similar" only if both annotators say so. We fixed this rule before seeing
    the second set of labels.

**Data innovation/effort.**
- **Self-supervision at scale.** No one has labelled which stock charts are similar. Our
  augmentation turns 949k unlabelled training windows into an unlimited supply of positive pairs.
  The augmentation design is the core of the data work. Our first version made copies that did not
  look like the original: crops showed *extra* days, and the noise accumulated like a random walk.
  We found this by plotting the copies, then redesigned and retrained every model.
- **Two data sources, with a quality check we designed.**
  - baostock alone would have taken many hours, so we added Yahoo Finance for speed.
  - A-share prices cannot move more than 10% a day (20% on ChiNext/STAR) except right after an IPO.
    We used this as a validity test.
  - **1,155 of 3,421 Yahoo series failed it**, against 1 of 1,463 baostock series. For example, Yahoo
    shows sh.601777 at +130% on 2020-12-23, while baostock shows +4.9%. We re-downloaded every failed
    series from baostock.
  - Our first threshold also flagged real −20% limit-down days, so we checked the false-positive
    rate on the clean baostock data before using it.
- **Human annotation tool and protocol.**
  - We built a self-contained HTML labelling page. It shows the query and candidate overlaid, takes
    Y/N keyboard shortcuts, saves progress, and exports a CSV.
  - Labelling was blind: shuffled order, with no method or stock shown.
  - Two people labelled 485 items each, 970 labels in total.

---

## 4. Experiments & Analysis

**Experiments.**

*Metrics.*
- Test A uses the rank of the hidden copy: Hit@1, Hit@10 (the share of queries whose copy is in the
  top 10) and MRR.
- Test B uses human Precision@5: the share of a method's top-5 stocks that were labelled similar,
  averaged over the 30 queries.
- Significance tests are paired:
  - McNemar's exact test on Hit@10;
  - Wilcoxon signed-rank test on reciprocal rank (Test A) or per-query P@5 (Test B);
  - 95% bootstrap confidence intervals (CIs) of the difference.
- Inter-annotator agreement uses Cohen's κ.

*Validation (model selection).*
- **LR hard-negative mix** (validation MRR; the rule scores 0.269):

  | hard negatives | validation MRR |
  |---|---|
  | 0% | **0.285** |
  | 20% | 0.191 |
  | 50% | 0.114 |

  The rule's nearest neighbours are often closer to the anchor than the copy is, so they act like
  label noise for a linear model. We used 0%. An earlier non-pairwise LR was worse than the rule
  itself.
- **Encoders.** We kept the epoch with the best validation MRR (300 queries, 30k-window gallery):
  CNN d=64 at epoch 15, MLP at epoch 25. The matched-copy validation task saturated (MRR ≈ 1.0)
  for all CNNs, so it could not separate them well. This is a limitation (see Conclusions).

*Test A: find the hidden copy among 77,914 windows (500 queries).*

| method | Hit@1 matched | Hit@10 matched | MRR matched | Hit@1 hard | Hit@10 hard | MRR hard |
|---|---|---|---|---|---|---|
| M0 Rule (prototype) | 0.104 | 0.262 | 0.158 | 0.000 | 0.000 | 0.002 |
| M1 Pairwise LR | 0.134 | 0.316 | 0.193 | 0.000 | 0.006 | 0.003 |
| M2 MLP + InfoNCE | 0.900 | 0.970 | 0.924 | 0.170 | 0.462 | 0.265 |
| **M3 CNN + InfoNCE (main)** | **0.960** | **0.994** | **0.972** | **0.342** | **0.608** | **0.432** |
| ablation: CNN, no time warp | 0.834 | 0.950 | 0.875 | 0.126 | 0.308 | 0.183 |
| ablation: CNN d=16 | 0.946 | 0.984 | 0.961 | 0.210 | 0.510 | 0.305 |
| ablation: CNN d=128 | 0.964 | 0.992 | 0.975 | 0.388 | 0.642 | 0.470 |
| ablation: CNN path only (1 ch) | 0.960 | 0.988 | 0.971 | 0.342 | 0.638 | 0.432 |

Paired tests, main CNN vs each other method (Hit@10):

| vs | matched: diff [95% CI], McNemar p | hard: diff [95% CI], McNemar p |
|---|---|---|
| Rule | +0.732 [+0.692, +0.770], p < 1e-100 | +0.608 [+0.564, +0.650], p < 1e-90 |
| LR | +0.678 [+0.636, +0.718], p < 1e-100 | +0.602 [+0.558, +0.644], p < 1e-90 |
| MLP | +0.024 [+0.012, +0.038], p = 0.0005 | +0.146 [+0.106, +0.186], p = 2e-12 |
| no time warp | +0.044 [+0.026, +0.064], p = 3e-6 | +0.300 [+0.254, +0.346], p = 1e-32 |
| d=16 | +0.010 [+0.000, +0.022], p = 0.13 | +0.098 [+0.060, +0.136], p = 1e-6 |
| d=128 | +0.002 [−0.004, +0.010], p = 1.0 | −0.034 [−0.064, −0.004], p = 0.03 |
| path only | +0.006 [−0.002, +0.014], p = 0.38 | −0.030 [−0.058, −0.002], p = 0.05 |

![Figure 2](../results/testA_hitk.png)
*Figure 2. Test A: Hit@K of the hidden copy for each method, for matched and hard copies.*

*Test B: blind human labels (30 queries × top-5, 485 items, 2 annotators).*

| method | **P@5 final (both say similar)** | 95% CI | P@5, annotator 1 (lenient) | P@5, annotator 2 (strict) |
|---|---|---|---|---|
| M0 Rule | **0.547** | [0.413, 0.680] | 0.960 | 0.547 |
| M1 Pairwise LR | 0.360 | [0.253, 0.473] | 0.960 | 0.360 |
| M2 MLP | 0.340 | [0.227, 0.460] | 0.913 | 0.340 |
| M3 CNN (main) | 0.273 | [0.167, 0.387] | 0.853 | 0.273 |

- **Paired tests on the final labels, CNN minus other** (per query, n = 30):

  | vs | difference [95% CI] | Wilcoxon p | CNN better / tie / worse |
  |---|---|---|---|
  | Rule | **−0.273** [−0.387, −0.167] | **0.0003** | 1 / 11 / 18 |
  | LR | −0.087 [−0.173, −0.000] | 0.06 | 7 / 10 / 13 |
  | MLP | −0.067 [−0.140, +0.007] | 0.17 | 3 / 17 / 10 |

- **Agreement between annotators:**

  | | annotator 2: not similar | annotator 2: similar |
  |---|---|---|
  | **annotator 1: not similar** | 45 | 0 |
  | **annotator 1: similar** | 278 | 162 |

  - Raw agreement is 0.43 and **Cohen's κ = 0.10**.
  - The disagreement is one-sided. Every item annotator 2 called similar, annotator 1 also called
    similar. The two of us applied the same rule with different strictness: 91% vs 33% "similar".
- **P@5 by query shape** (final labels):

  | shape | CNN | LR | MLP | Rule |
  |---|---|---|---|---|
  | uptrend | 0.600 | 0.733 | 0.700 | 0.933 |
  | V | 0.367 | 0.400 | 0.500 | 0.667 |
  | inverted-V | 0.267 | 0.300 | 0.300 | 0.433 |
  | downtrend | 0.100 | 0.200 | 0.167 | 0.600 |
  | sideways | 0.033 | 0.167 | 0.033 | 0.100 |

![Figure 3](../results/testB_p5.png)
*Figure 3. Test B: human P@5 with 95% bootstrap CIs. The dotted line is the 0.7 target from our
proposal.*

![Figure 4](../results/fig_retrieval_0.png)
*Figure 4. Example input and output: one test query (black) and each method's top-5 (red). The rule
matches the timing and depth of the dip most tightly. The CNN results share the shape but are
shifted or shallower.*

![Figure 5](../results/testB_failures_cnn_d64.png)
*Figure 5. CNN results that the annotators rejected, one or two per shape class. The common
failures are turning points displaced in time and swings of the wrong size.*

**Conclusions.**
1. **Contrastive learning gives a far more robust similarity than the fixed rule or learned weights
   (Test A).**
   - The CNN finds the hidden copy in its top 10 for 99.4% of queries, against 26.2% for the rule.
   - On hard copies, distorted beyond anything seen in training, the CNN gets 60.8% and the rule
     gets 0%.
   - Both gaps are significant against the rule and LR (McNemar p < 1e-90).
   - Learning only the weights of classic features (LR) barely helps: 0.316 vs 0.262 matched. The
     gain comes from learning the representation.
   - This meets our proposal's objective target (Hit@10 > 80%).
2. **Design choices that matter (Test A ablations).**
   - **Time warping is the key ingredient.** Without it, hard Hit@10 halves (0.608 → 0.308,
     p = 1e-32).
   - **The CNN beats the MLP** with the same training (hard Hit@10 +0.146, p = 2e-12). The
     convolutional structure helps with timing distortions.
   - **Embedding size:** d=16 is too small (p = 1e-6). d=128 is slightly better on hard copies
     (p = 0.03). We had fixed d=64 before testing, so we report d=128 as an ablation and do not
     switch to it after the fact.
   - The extra daily-change channel did not help significantly.
3. **But people judge the rule's top-5 as more similar (Test B).**
   - With the final labels, the rule's P@5 is 0.55 and the CNN's is 0.27. The difference is
     significant (p = 0.0003).
   - The CNN is not significantly different from LR or MLP.
   - The lenient annotator gives the same ranking (rule ≥ LR > MLP > CNN) at a ceiling of 0.85–0.96.
   - Figures 4 and 5 show why. The invariances we taught the CNN (timing within 10%, amplitude
     0.8–1.25×) are looser than human judgement. When there are 78k candidates, many of them match
     the query almost exactly in timing and size. The rule ranks those first, while the CNN treats
     them as no better than a slightly warped match.
   - The gap is largest on downtrends (0.10 vs 0.60), where the size of the fall matters most to
     people.
   - No method reached our subjective target (P@k ≥ 0.7) under the strict labels. All methods
     passed it under the lenient labels.
4. **What we would ship.** Use the CNN to *recall* candidates, because it is robust to speed and
   amplitude changes and finds patterns the rule misses entirely. Then *re-rank* the top candidates
   with a tightness score, such as the rule score or a model trained on our human labels. We did not
   tune such a hybrid on the test set, so we leave it as future work.
5. **Limitations.**
   - The validation task saturated, so epoch selection was weak.
   - Test A uses the same family of transforms as training. The hard tier only partly addresses this.
   - The labelling rule is close to what the rule score measures, so Test B is not neutral between
     the methods.
   - κ was low because the two annotators differed in strictness. A short calibration round with
     worked examples would fix this.
   - We use close prices only, with no volume data.

**Experimental Thoroughness and Innovation.**
- **Two complementary tests.**
  - Test A is objective, large (500 queries × 77,914 windows), and has a hard tier that lies
    strictly outside the training distribution.
  - Test B is subjective, blind, uses two annotators, and covers 5 shape classes.
  - Neither test alone would have told the full story. Test A says the CNN is much better; Test B
    says users would prefer the rule's top-5. Together they explain *why*: robustness and visual
    tightness are different goals.
- **Leakage control.** Test stocks and test dates are both disjoint from training. In Test A, the
  query's own stock is removed from the gallery.
- **Decisions fixed in advance.**
  - We fixed the main model (d=64) before testing.
  - We set Test B's queries by a fixed rule before looking at results.
  - We wrote the labelling rule and the label-merge rule before the second annotator's labels came
    in.
  - We report d=128 as an ablation even though it scored slightly higher.
- **Statistics everywhere.**
  - McNemar, Wilcoxon and bootstrap CIs for every comparison.
  - Cohen's κ, plus the full agreement table.
  - A sensitivity analysis with each annotator alone.
  - A per-shape breakdown and failure-case figures.
- **We report a negative result honestly.** The main method loses the human evaluation, and we
  analyse why rather than hide it.

---

## 5. Video

[TODO: video link (YouTube or Google Drive, publicly viewable)]

---

## 6. Acknowledgments / Attribution

**Link to your code (required!!)**
[TODO: GitHub URL of the `final/` repository]

**Link to your data.**
The raw prices are public market data. Anyone can re-download them with `01_download.py` (baostock)
and `01b_download_yf.py` (Yahoo Finance); `data/sources.csv` records the source of each stock. The
repository contains all data we created:
- the stock split (`data/split_assignment.csv`);
- the Test B queries, the blinded items, the answer key and both annotators' labels (`labelset/`);
- all result tables (`results/`).

**Data card.**

| | |
|---|---|
| Content | daily adjusted close prices of 4,884 A-share stocks, 2016-01 to 2025-11 |
| Sources | baostock and Yahoo Finance; we checked every series against the daily price limit |
| Labels | 970 binary similarity labels from 2 annotators on 485 query–candidate pairs |

[TODO: link to the repo's `labelset/` folder or a data-card page]

**External citations or resources.**
- baostock, http://baostock.com — A-share daily prices.
- Yahoo Finance, via the `yfinance` Python package — A-share daily prices.
- A. van den Oord, Y. Li, O. Vinyals. *Representation Learning with Contrastive Predictive Coding.*
  arXiv:1807.03748, 2018 — InfoNCE loss.
- T. Chen, S. Kornblith, M. Norouzi, G. Hinton. *A Simple Framework for Contrastive Learning of
  Visual Representations (SimCLR).* ICML 2020 — NT-Xent loss and augmentation-based positives.
- C. Burges et al. *Learning to Rank using Gradient Descent (RankNet).* ICML 2005 — pairwise
  training of the LR baseline.
- J. Cohen. *A Coefficient of Agreement for Nominal Scales.* 1960 — Cohen's κ.
- Libraries: PyTorch, scikit-learn, SciPy, NumPy, pandas, matplotlib.
- Our own earlier prototype (`a-stock-pattern-search`), which supplied the rule baseline M0.
- AI assistance: [TODO: state how AI tools were used, e.g. "Claude (Anthropic) helped write and
  debug code and process data, as allowed by the course. The slides and video were made without
  AI."]

**Group member contributions.**
- Jiali Li: [TODO, e.g. project idea and prototype, data pipeline, models, Test A, annotation of
  Test B, report]
- Zixuan Zhou: [TODO, e.g. independent annotation of Test B, …, video]

**Did group members contribute roughly equally or unequally?**
[TODO]
