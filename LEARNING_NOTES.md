# LEARNING_NOTES.md — ML Concepts in Plain Language

> Write these in your own words after each stage.
> The goal is not to copy definitions — it's to prove to yourself (and reviewers) that you actually understand the concepts.
> Leave the Stage 0 template entries as prompts to fill in after Stage 1.

---

## How to Use This File

After each stage, add a section explaining what you learned.
Don't use jargon you don't understand. If you can't explain it simply, you haven't learned it yet.

A good test: could you explain this concept to a civil engineer who builds check dams but has never heard of machine learning?

---

## Stage 1 — ML Warm-up

*(Fill these in after completing Stage 1. The questions below are prompts — answer them in your own words.)*

---

### What is a feature?

*Prompt: In this project, what is an example of one feature? Why does the model need multiple features instead of just one?*

---

### What is a label?

*Prompt: What does label = 1 mean in our dataset? What does label = 0 mean? Why is getting the labels right so important?*

---

### What is a train/test split?

*Prompt: If you trained the model on all your data and then tested it on the same data, what would happen? Why is that a problem?*

---

### What is spatial cross-validation and why is it different from regular cross-validation?

*Prompt: Imagine two pixels that are 10 metres apart on a riverbank. If pixel A is in the training set and pixel B (10 metres away) is in the test set, is the test really "unseen"? What does spatial CV do instead?*

---

### What is overfitting?

*Prompt: Give an example of overfitting in plain language. How would you detect it in this project?*

---

### What is a Random Forest?

*Prompt: What is a "decision tree"? What does a Random Forest do with multiple trees that one tree can't do alone?*

---

### What is XGBoost?

*Prompt: How is XGBoost different from a Random Forest? What does "boosting" mean in plain language?*

---

### What is AUC-ROC?

*Prompt: If you flip a coin to decide whether a site is a check dam or not, what AUC would you expect? Why is a higher AUC better? What does it mean in this project?*

---

### What is precision and recall?

*Prompt: Imagine your model says 20 sites are suitable. Only 15 are actually good. And your model missed 5 real good sites. What is the precision? What is the recall? Which matters more in this project?*

---

### What are SHAP values?

*Prompt: If a site gets a suitability score of 0.82, SHAP tells you why. Give an example: "Site X scored 0.82 because [slope was steep] pushed the score up by +0.12, but [distance to road] pushed it down by −0.05..." Why is this useful for a real water department engineer?*

---

### What is the AHP baseline?

*Prompt: AHP stands for Analytic Hierarchy Process. It's a scoring method used by government engineers. How does it work in 2–3 sentences? Why do we include it in the project even though we have ML?*

---

## Stage 1b — Pipeline Refactor & Methodological Learning

### What is circular validation (and why was v1 synthetic data circular)?

In machine learning, **circular validation** happens when the rule or assumptions used to create the data's labels are the exact same assumptions being tested or scored.
In our Stage 1 v1 synthetic generator:
- Sites with label = 1 were manually assigned slopes of 5–12°, clay/loam soils, and low distances to roads.
- Sites with label = 0 were assigned steeper slopes and poor soils.
When our AHP baseline and Random Forest were tested on this data, they achieved 0.92–0.99 AUC. But this didn't prove the models understood real Karnataka hydrology—it only proved they could rediscover the two statistical distributions we hand-coded!
In real world projects, labels come from nature or historical human construction, which always contain noise, historical preferences, and unobserved variables.

### What is an unobserved factor (confounder)?

In the real world, a satellite cannot see everything. For example, satellite data gives us surface slope, land cover, and estimated rainfall. But it cannot see:
1. How deep solid bedrock is beneath the stream bed (essential for a dam's structural foundation).
2. Local subsurface rock fracture permeability (will the stored water seep underground too fast?).
3. Whether local farmers and gram panchayats consented to build the structure.

In our synthetic v2 generator, we explicitly added a latent `unobserved_factor` that influences whether a check dam exists or succeeds. Because the model cannot see this column, the highest AUC a good model can reach is bounded around 0.75–0.90. This teaches us how to evaluate models under realistic uncertainty.

### Why use hard constraints before machine learning?

Beginners often assume machine learning models should be given 100% of the raw data and allowed to figure out everything on their own. In geospatial engineering, this is a dangerous pitfall:
1. **Trivial Negatives:** If you feed the model stream pixels inside existing towns, inside lakes, or on 50° vertical cliffs, the model will achieve 99% accuracy simply by learning "don't build in a lake" or "don't build in a house". This creates an illusion of high predictive power while failing to distinguish good stream sites from mediocre stream sites.
2. **Search Space Reduction:** Civil engineers follow strict statutory and physical guidelines (such as IMSD guidelines in India — note: specific numeric thresholds are assumed expert-style judgements with literature support UNVERIFIED until primary manuals are checked). By applying hard constraints upfront, we restrict the candidate pool to sites where a check dam is legally and physically possible.
3. **Plausible Negatives:** By ensuring that negative samples (label=0) for ML training come *only* from sites that passed physical feasibility, we force the ML model to learn the genuine hydrological, geological, and terrain subtleties that make one plausible location better than another.

### How does AHP (Analytic Hierarchy Process) work in plain language?

When civil engineers or planners evaluate multiple factors (slope, soil, rainfall, distance to road), they need a way to combine them.
Instead of guessing weights directly out of thin air (e.g. "I think slope is 0.23 and rainfall is 0.14"), AHP breaks the decision down into **pairwise comparisons**:
1. You compare just **two factors at a time**: e.g., "Is slope more important than rainfall?" An engineer might say: "Yes, slope is twice as important as rainfall for check dam stability."
2. You place all these 1-on-1 judgements into an $n \times n$ grid (the pairwise matrix).
3. **The Principal Eigenvector:** A mathematical theorem (the Perron-Frobenius theorem) proves that the unique vector representing the true underlying ranking of all factors simultaneously is the principal eigenvector of this matrix.
4. **Consistency Ratio (CR):** Humans can make logically contradictory judgements (e.g. saying A > B, B > C, but C > A). The Consistency Ratio measures how much contradiction exists in your judgements compared to purely random guesses. Saaty established that if $CR < 0.10$ (less than 10% inconsistency), the judgements are mathematically consistent and trustworthy.

### Why do we tune the decision threshold on the training fold instead of the test fold?

Most beginners evaluate binary classification using a fixed 0.50 cutoff: if predicted probability $\ge 0.50$, predict 1, else 0.
However, when classes are imbalanced (e.g. only 30% of stream candidates are good check dam sites), 0.50 is rarely the optimal threshold.
- If you look at the **test fold** to pick the threshold that gives the highest test F1, you are **cheating (data leakage)**! You used the test answers to pick your decision rule.
- Instead, in rigorous machine learning:
  1. We evaluate different thresholds ($0.10, 0.11, \dots, 0.90$) strictly on the **training fold** to find which threshold maximizes training F1.
  2. We freeze that chosen threshold and apply it blindly to the **held-out test block**.
This guarantees an honest estimate of how the decision rule performs on genuinely unseen terrain.

### How does spatial cross-validation prevent geographical data leakage?

If two candidate sites are 100 metres apart along the same valley, they share almost identical elevation, rainfall, soil type, and distance to roads.
- If you use a random 80/20 train/test split, site A might be in the training set and site B in the test set. The model can get high test accuracy simply by "remembering" what the valley looked like around site A.
- **Spatial CV** solves this by cutting the map into distinct spatial blocks. When Block 3 is tested, the model is trained only on Blocks 1, 2, 4, 5, 6, 7, and 8. The model must predict suitability in an entire unfamiliar region without relying on spatial neighbor memory.

### What is "Method A" (ML with AHP score as a feature)?

In pure machine learning, the algorithm tries to discover patterns solely from raw numbers (slope, flow accumulation, rainfall). But civil engineers already have decades of hydrological intuition codified into rule-based scoring systems like AHP.
- **Method A** is a simple hybrid: we calculate the rule-based `ahp_score` upfront (using zero labels) and give it to Random Forest and XGBoost as an **extra feature column**.
- **Why do this?** In small or noisy datasets, the trees might struggle to find the exact interaction between slope, rainfall, and soil. By giving them the pre-computed expert score, the model gets a head start ("inductive bias"). The tree can either trust the AHP score, refine it, or override it when the data disagrees.

### Why do we need PR-AUC (Precision-Recall AUC) alongside AUC-ROC?

- **AUC-ROC (Area Under the Receiver Operating Characteristic curve):** Plots True Positive Rate (Sensitivity) vs False Positive Rate (1 - Specificity). It tells you how well the model separates positives from negatives across all possible thresholds. However, if there are lots of negatives, the False Positive Rate stays tiny even if hundreds of false alarms occur, making the ROC curve look overly optimistic.
- **PR-AUC (Precision-Recall Area Under the Curve):** Plots Precision (out of all sites we flagged as suitable, what fraction was actually suitable?) against Recall (what fraction of all suitable sites did we find?).
- **Why it matters for water conservation:** Civil engineering departments have limited budgets; if an algorithm flags 50 sites and 40 of them are duds (poor precision), time and money are wasted on field inspections. PR-AUC directly reveals whether the top-ranked sites are trustworthy.

### What is the Unified "Top-p%" Threshold Rule?

When comparing different methods, how do you decide whether a site is "suitable" (1) or "unsuitable" (0)?
- An AHP model produces scores between 40 and 80.
- A Random Forest produces probabilities between 0.10 and 0.90.
- If you use a single fixed cutoff like 0.50, AHP would flag 100% of sites as suitable, which is absurd!
- The **Top-p% Rule** provides a completely fair benchmark:
  1. Calculate the percentage $p$ of successful check dams in the training region (e.g., 58%).
  2. For the unseen test region, rank all candidate sites from highest score to lowest score.
  3. Flag the top $p\%$ of sites as "recommended".
  4. Compare how many actual suitable sites each method captured in its top $p\%$.
This tests pure ranking capability without favoring any model's specific score range.

### What is a Paired Cross-Validation Comparison?

Instead of merely comparing global averages across all 8 folds (e.g. RF mean AUC 0.754 vs ML-only 0.736), a **paired comparison** looks at the difference *within each individual fold*:
- Fold 1: did adding AHP improve Fold 1? (+0.02)
- Fold 2: did adding AHP improve Fold 2? (+0.04)
- ...
- We count how many folds out of 8 showed an improvement (e.g., 6 out of 8 folds improved for RF).
- **Comparison to Fold-to-Fold Standard Deviation:** If the average improvement is +0.018, but the standard deviation from block to block is ±0.061, the improvement is smaller than the natural swing caused by geographical terrain differences. This teaches us that terrain variability across valleys is a much stronger factor than whether AHP is fed into the tree.

### What are "AHP-Aligned" vs "AHP-Misaligned" Synthetic Scenarios?

When we build a hybrid model (AHP + ML), an important scientific question arises:
*What happens if the human expert's weights were wrong all along?*
- In an **AHP-aligned** scenario: The true laws of nature match the engineer's beliefs (e.g. slope and stream flow are indeed the most critical factors). In this world, AHP performs decently on its own, and giving the AHP score to Random Forest gives it a slight boost because the expert gave it good advice.
- In an **AHP-misaligned** scenario: The true laws of nature differ from the engineer's beliefs (e.g., subsurface rock permeability and monsoon rainfall matter 5 times more than slope).
  - In this world, AHP's ranking ability drops noticeably (from 0.72 AUC down to 0.67 AUC).
  - But purely data-driven machine learning (Random Forest and XGBoost) barely stumbles: it ignores human bias and learns directly from the data what actually matters, staying above 0.73 AUC.
- **Why this test is crucial:** It shows why we must never blindly trust rule-based formulas without empirical field validation. When we run this code on real Karnataka check dams in Stage 6, the pipeline will automatically reveal whether expert rules match field reality or whether machine learning reveals surprises.

---

### What is Precision@K (Precision at top K%)?

**Why we added this in Step 5c:**
AUC-ROC measures ranking quality across *all* thresholds. But in practice, a field team can only visit a limited number of sites. Precision@K tells us: "Of the top K% of sites that the model recommends, what fraction are truly suitable?"

**Example (30% prevalence, 563 candidates):**
- Top 10% = top 56 sites. If 35 of them are genuinely suitable → Precision@10% = 35/56 = 62.5%.
- Top 20% = top 113 sites. If 65 of them are genuinely suitable → Precision@20% = 65/113 = 57.5%.

**Why it matters more than AUC at realistic prevalence:**
When only 30% of sites are positive (realistic), AUC-ROC can look decent even if the model's top recommendations are mixed. Precision@K directly answers the engineer's question: "If I visit the top 20 recommended sites, how many will be worth building on?"

**Recall@K** is the complement: of *all* truly suitable sites, how many are captured in the top K%? There is always a trade-off: higher K means higher recall but lower precision.

---

### What is Prevalence Calibration?

**The problem:**
In binary classification, **prevalence** = fraction of positive labels in the data. If you have 563 sites and 330 are positive, prevalence = 58.5%. This is unrealistically high for real-world site selection (you would not build a check dam at more than half of all stream locations you survey).

**Why prevalence matters:**
- PR-AUC (Precision-Recall) is very sensitive to prevalence. At 58% prevalence, even a random ranker would have a PR-AUC of 0.58. At 30% prevalence, the random baseline drops to 0.30, making PR-AUC differences between methods more meaningful.
- When comparing two synthetic scenarios (AHP-aligned vs AHP-misaligned), different prevalences would make PR-AUC comparisons unfair.

**The fix (intercept calibration):**
The synthetic label generator uses a logistic model: `P(positive) = sigmoid(intercept + feature_coefficients × features)`. By adjusting only the **intercept** (a single number that shifts all probabilities up or down), we can tune the overall positive rate without changing which features matter or by how much. We binary-searched separate intercepts for each scenario until both yielded ~30% post-constraint prevalence.

---

### What is the AHP/ML Agreement Map?

**The core idea:**
Both AHP and ML produce scores for each candidate site — but they are *different kinds of scores* from *different sources of evidence*:
- **AHP score:** Rule-based, computed entirely from expert-defined weights. No learning from labelled data.
- **ML score:** Data-driven, learned from which sites historically had check dams. No human expert weight input.

If we always combine them into a single number (e.g., 70% AHP + 30% ML), we lose information about *where they agree* and *where they disagree*. Disagreement sites are scientifically interesting: they reveal where human expert rules and empirical data tell different stories.

**The four classes:**
- **both_high:** Top X% by both AHP and ML. High-confidence recommendations. Field teams should visit these first.
- **ml_only_high:** High ML score but low AHP score. The data suggests this site works, but expert rules don't favour it. Possible cases: unusual terrain, non-standard lithology, a site the rules undervalue.
- **ahp_only_high:** High AHP score but low ML score. The rules say this site should work, but historical data doesn't confirm it. Possible cases: poor historical implementation, not yet tried, or rules may be overfit to typical sites.
- **both_low:** Low scores by both methods. Skip these.

**Why use ML-only scores (not ML+AHP)?**
To keep the two scores **independent**. If we used the RF + ahp_score model's probabilities, the ML score would already contain AHP information — so "where they agree" would be trivially high. We must use the ML-only model.

**Spearman correlation and Cohen's kappa:**
- Spearman ρ: measures monotonic rank correlation between AHP score and ML probability (−1 to +1). High ρ means they rank sites similarly.
- Cohen's kappa: measures agreement between binary "top X% by AHP" and "top X% by ML" labels (0 = random agreement, 1 = perfect agreement). Kappa adjusts for the agreement expected by chance.

---

### What is the SCS Curve Number Runoff Cap in Optimization?

A steep or wide valley might geometrically hold a huge volume behind a 4 m wall — *if* enough rain actually drains into it. The **SCS Curve Number (SCS-CN)** method estimates how much rainfall turns into surface runoff ($Q$ in mm) based on soil texture and land cover (higher CN = more impermeable / more runoff). Multiplying $Q$ by the catchment area gives the available runoff volume. Capping reservoir storage at `min(geometric_storage, runoff_volume * capture_fraction)` prevents the optimizer from recommending oversized dams on tiny dry catchments.

---

### What are 95% Wilson Confidence Intervals & Spatial Correlation Caution?

When we report precision (say 68 positives out of 104 sites = `0.6538`), a **95% Wilson score interval** (`[0.5584, 0.7383]`) gives a well-behaved confidence range even for small counts or proportions near 0 or 1. **Important caveat:** Wilson intervals assume every site is independent, whereas sites in the same spatial block share terrain/rainfall patterns, so the true uncertainty is wider.

### Why Do We Run an Equal-Size Comparison for Precision?

Comparing a 104-site `both_high` set against a 169-site top-30% single-score set mixes different selection sizes. Comparing all strategies at the **exact same `n`** (`61`, `104`, `140`) tests whether `both_high` truly beats single-score or rank-average selection in precision, or simply trades recall for a smaller set.

### Pareto Front vs. Weighted Ranking & Why NSGA-II Adds Nothing Here

- **Weighted ranking** collapses 3 objectives into 1 number using subjective weights; changing from `balanced` to `low_cost` changes almost the entire top-10 list.
- **Pareto Front 1** keeps every non-dominated `(site, height)` variant where no other variant beats it on all 3 objectives simultaneously.
- **Why NSGA-II adds nothing at this size:** With only 624 discrete `(site, height)` variants, brute-force `NonDominatedSorting` finds the *exact* 99-variant Front 1 in milliseconds, whereas NSGA-II (`pop 100 × 40 gen`) does ~4,000 evaluations just to approximate the same front. NSGA-II becomes essential only for continuous or combinatorial (multi-site portfolio) search spaces.

---

## Stage 2 — Study Area & Data

*(fill in after Stage 2)*

---

## Stage 3 — Terrain Processing

*(fill in after Stage 3)*

---

### What is TWI (Topographic Wetness Index)?

*Prompt: TWI = ln(A / tan β). What is A? What is β? What does a high TWI value at a location tell you about that location?*

---

### What is flow accumulation?

*Prompt: Imagine rain falling on every cell of a grid. Water flows downhill. After all the rain has flowed, the "flow accumulation" of a cell is the number of cells that drain into it. Why is this useful for finding stream channels?*

---

### What is Strahler stream order?

*Prompt: Start at the tips of a river network (tiny streams). Those are order 1. When two order-1 streams meet, what order is the new segment? Why do we limit candidates to order 1–3 for check dams?*

---

## Stage 4 — Candidates & Feature Table

*(fill in after Stage 4)*

---

## Stage 5 — Labels

*(fill in after Stage 5)*

---

### Why is the labelling problem so hard?

*Prompt: Your model learns from "existing check dams." But those were built by engineers who already evaluated the sites. What bias does this introduce? What happens if check dams were only ever built in easily accessible places?*

---

## Stage 6 — Real Modelling

*(fill in after Stage 6)*

---

## Stage 7 — Optimization

*(fill in after Stage 7)*

---

### What is a Pareto front?

*Prompt: You have two objectives: maximize water storage and minimize cost. Site A stores 10,000 m³ and costs 5 lakh. Site B stores 8,000 m³ and costs 3 lakh. Site C stores 10,000 m³ and costs 6 lakh. Which sites are on the Pareto front? Which site is dominated and why?*

---

### What is NSGA-II?

*Prompt: NSGA-II is a genetic algorithm. What does "genetic" mean here? How does it find the Pareto front without trying every possible combination of sites?*

---

## Stage 8 — Dashboard

*(fill in after Stage 8)*

---

## Stage 9 — Limitations & Honest Assessment

*(fill in after Stage 9)*
