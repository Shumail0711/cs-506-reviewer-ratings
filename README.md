# CS506 Fall 2026 Midterm: Music Review Rating Prediction

**Kaggle username:** Shumail Inam

This project predicts reviewers' 1-5 star ratings of music releases. The metric is **macro-averaged F1**, so all five ratings count equally no matter how often they appear.
I used only classical methods: **no neural networks and no boosting** (no XGBoost, LightGBM, GradientBoosting or AdaBoost).

## Results at a glance

| Version | Main idea | Local validation macro F1 | Kaggle public |
|---|---|---:|---:|
| Dummy baseline | Always predict 5 stars | 0.1311 | – |
| Baseline (Experiments 1-4) | TF-IDF + LinearSVC, tuned `C` and class weights | 0.4503 | – |
| Baseline + album ID | + one-hot album IDs | 0.4640 | – |
| Baseline, Experiment 5 (submitted) | + one-hot reviewer IDs | 0.4717 | 0.47735 |
| v1 | Stacked text models + target encodings + Random Forest | 0.532 | 0.53479 |
| v2 | + reviewer time-neighbour features, more text models, RF + ExtraTrees + LogReg blend | 0.5553-0.5561 | 0.55719 |
| v3 | Extra feature and model experiments (no clear gain on their own, folded into v4) | 0.5563 | – |
| **v4 (final)** | **+ NB-weighted logistic regression, ordinal text models, more SGD variants** | **0.5605** | **0.56106** |

The baseline experiments used a stratified 80/20 split. v1-v4 used a stratified 85/15 holdout (`random_state=42`) that is never used for training or tuning. That holdout tracked Kaggle closely (v1: 0.532 vs 0.535; v2: 0.556 vs 0.557; v4: 0.5605 vs 0.5611), so I relied on it rather than spending Kaggle submissions.

## How to reproduce the final submission

```
pip install -r requirements.txt
# put train.csv and sample_submission.csv from Kaggle into ./data/  (data is not committed)
python train_v4.py --mode final --out submission_v4.csv
```

This trains on all labelled reviews and writes the Kaggle submission (about 15 minutes on a laptop, 4-5 GB RAM; add `--jobs 1` if memory is tight). `python train_v4.py --mode val` instead reports macro F1 on the 15% local holdout. Everything is seeded with `random_state=42`. Intermediate results are saved in `cache/` (not committed) so re-runs are faster.

Earlier versions of the code (`train_model.py`, `train.py`, `train_v2.py`) are in the git history.

---

## 1. Data Exploration

- `train.csv` has **447,583 reviews**. 367,583 have a known `Score`; the other **80,000 have a blank `Score` and are the test rows** listed in `test.csv`. `sample_submission.csv` gives the required `id,Score` format and row order.
- Columns: `reviewerID`, `album_mbid`, `artist_mbid`, `unixReviewTime`, `VotedHelpful`, `TotalVotes`, `summary`, `reviewText`, `genres`, `Score`.
- **Imbalance:** 5 stars 179,113 (49%), 4 stars 80,708 (22%), 3 stars 44,933 (12%), 1 star 39,353 (11%), 2 stars 23,476 (6%). Always predicting 5 gets only 0.1311 macro F1, so the rare ratings (especially 2 and 3) decide the score.
- **Test overlap:** 98% of test albums and 99.5% of test artists appear among labelled reviews, but only **47% of test reviewers** do. Most reviewers have just one review, which is why one-hot reviewer IDs helped the baseline only a little.
- **Reviewers are consistent (the most useful finding):** sorting each reviewer's reviews by time, the score of their previous/next labelled review correlates **0.33** with the current score, and **0.39** when the reviews were written on the same day. A reviewer's average score excluding the current review correlates 0.42.
- Frequent reviewers are harsher: average score 4.05 for one-review reviewers vs 3.61 for reviewers with 50+ reviews.
- 1-star reviews get far more total votes (9.5 on average vs about 3 for 5-star reviews). The average score dips around 2004-2006 and rises after 2010.
- Checked but not useful: summaries like "Five Stars" (only 0.2% of rows), and trends along the `id` order.

## 2. Feature Extraction / Engineering

### Baseline (`train_model.py`)
Summary + review text combined (missing text replaced with an empty string), TF-IDF of words and 2-word phrases (`ngram_range=(1, 2)`, `min_df=5`, `max_features=40_000`). Later experiments added one-hot encoded `album_mbid` and then `reviewerID` (`OneHotEncoder`, `handle_unknown="ignore"`, `min_frequency=3`, each weighted 0.5 relative to the text in a `ColumnTransformer`).

### Final pipeline (`train_v4.py`)

**Leakage rule:** every feature that uses labels is computed **out-of-fold** (5-fold `StratifiedKFold`). A row's features always come from models or averages that never saw that row's own rating. Test rows get the average of the 5 fold models.

**Text representations** (unsupervised; no labels involved):
- Review text: summary repeated twice for extra weight + the first 2,500 characters of the review → hashed word 1-2-grams (`HashingVectorizer`, 2^19 buckets) → TF-IDF with sublinear term frequency. `!` and `?` are kept as tokens.
- Summary only: word 1-2-grams + character 2-5-grams → TF-IDF. Character n-grams catch misspellings and things like "!!!!".

**Level-1 text models** (10 blocks, each producing out-of-fold predictions that become features):

| Block | Model | Input | Macro F1 on its own | Added in |
|---|---|---|---:|---|
| `rt` | Ridge on one-hot class indicators → 5 scores, expected score, P(≥2), P(≥3), P(≥4) | review | 0.416 | v1 |
| `cnb` | Complement Naive Bayes | review | 0.395 | v1 |
| `rs` | Ridge (same outputs as `rt`) | summary | 0.378 | v2 |
| `sgd` | SGD logistic regression, alpha 2e-6 | review | 0.432 | v2 |
| `sgdb` | SGD logistic regression, stronger regularisation (alpha 8e-6) | review | 0.394 | v4 |
| `mh` | SGD with modified-Huber loss | review | 0.435 | v4 |
| `sgds` | SGD logistic regression | summary | 0.362 | v4 |
| `cnbs` | Complement Naive Bayes | summary | 0.372 | v4 |
| `nbs` | **NB-weighted logistic regression:** each word is scaled by its Naive Bayes log-count ratio for one rating vs the rest, then a one-vs-rest SGD logistic model is trained per rating | review | 0.385 | v4 |
| `ord` | **Ordinal models:** four yes/no SGD logistic models for "≥2 stars?", "≥3?", "≥4?", "≥5?" | review | 0.487 | v4 |

The "≥k" and ordinal features use the fact that ratings are ordered: a 4 is closer to a 5 than to a 1.

**Target encodings** for reviewer, album and artist (out-of-fold, shrunk toward the overall average when there are few reviews): mean score, count, mean *residual* (actual score minus the text model's prediction, i.e. how much harsher or kinder than their words suggest), and the smoothed rate of each of the 5 ratings.

**Reviewer time-neighbour features:** the score of the same reviewer's previous and next *labelled* review in time, their average, and the time gaps in days. Only labels from the training folds are used, never the row's own.

**Metadata:** total and helpful votes, helpful ratio, review year, text and summary length, word count, `!` and `?` counts, capital-letter ratio, number of genres, and how many reviews each reviewer, album and artist has across the whole file.

Altogether, the final level-2 model sees **107 features**.

## 3. Model Creation and Assumptions

**Baseline:** a single `LinearSVC` on the TF-IDF features. It assumes the words and short phrases in a review carry the rating information, and that a linear boundary is enough.

**Final:** a two-level **stacked ensemble**.
1. **Level 1:** the 10 text models above, plus encodings, neighbour features and metadata → a 107-column table.
2. **Level 2:** three models trained on that table, with their predicted probabilities averaged:
   - `RandomForestClassifier` (bagged decision trees; 250 trees, `min_samples_leaf=12`, `max_features=0.35`, `max_samples=0.5`)
   - `ExtraTreesClassifier` (bagging with random split thresholds; 250 trees, `min_samples_leaf=8`, `max_features=0.5`)
   - multinomial `LogisticRegression` on standardized features (`C=0.5`)

   All three use `class_weight="balanced"` (or `balanced_subsample`) to counter the imbalance. Random Forest and Extra Trees are bagging methods, not boosting.

**Assumptions:**
- The test rows are a random sample from the same distribution as the labelled rows. The shared reviewers and albums, and the close match between holdout and Kaggle scores, support this.
- A reviewer's rating habits are fairly stable over time, which the neighbour features rely on.
- The text models' errors are partly independent, so blending them helps.

## 4. Model Tuning

### Baseline experiments (LinearSVC, same stratified 80/20 split, 73,517 validation reviews)

| Experiment | Features | Class weights | `C` | What changed | Validation macro F1 | Accuracy | Rating 2 F1 |
|---|---|---|---:|---|---:|---:|---:|
| Dummy | – | – | – | Always predict 5 | 0.1311 | – | 0.00 |
| 1 | text | `balanced` | 1.0 | First run | 0.4422 | 57% | 0.21 |
| 2 | text | `None` | 1.0 | Removed class weights | 0.4293 | 60% | 0.15 |
| 3 | text | `balanced` | 0.5 | Restored weights, lower `C` | 0.4456 | 57% | 0.21 |
| 4 | text | `balanced` | 0.25 | Lowered `C` again | 0.4503 | 58% | 0.21 |
| – | text + album ID | `balanced` | 0.25 | Added one-hot album IDs | 0.4640 | – | – |
| 5 | text + album ID + reviewer ID | `balanced` | 0.25 | Added one-hot reviewer IDs | **0.4717** | 60% | 0.22 |

What I learned:
- **Experiment 2:** removing class weights raised accuracy from 57% to 60% but cut rating-2 recall from 25% to 11%, so macro F1 fell from 0.4422 to 0.4293. Accuracy is the wrong target for this competition, so I kept balanced weights.
- **Experiments 3-4:** lowering `C` (stronger regularisation) helped a little each time.
- **Album and reviewer IDs:** who wrote the review and which album it's about carry information the text doesn't. Album IDs added +0.0137 and reviewer IDs another +0.0077. Experiment 5 became my first Kaggle submission (**0.47735**).
- **Rating 2** stayed the hardest class throughout (F1 0.21-0.22). Since only 47% of test reviewers appear in the training data, one-hot reviewer IDs can't help for the rest. That motivated the target encodings and reviewer-neighbour features in v1-v2.

### From baseline to final (each step validated on the 15% holdout before submitting)

- **v1** (`train.py`): replaced the single classifier with out-of-fold text models (Ridge, Complement NB), reviewer/album/artist target encodings and metadata, combined by a Random Forest. Holdout **0.532**, Kaggle **0.53479**.
- **v2** (`train_v2.py`): added the reviewer time-neighbour features, an SGD logistic model, summary-only Ridge with character n-grams, per-rating rates in the encodings, and the RF + ExtraTrees + LogReg blend. Holdout **0.5553** (0.5561 on my laptop), Kaggle **0.55719**.
- **v3** (experiments): (a) leave-one-out averages of the text model's predictions over all reviews of the same album, artist and reviewer, plus the reviewer's neighbour residual: holdout 0.5563 vs 0.5553 without, within noise, so dropped. (b) Extra SGD and Naive Bayes variants: not validated on their own, folded into v4.
- **v4** (`train_v4.py`, final): added the NB-weighted logistic regression and ordinal SGD models, plus the v3(b) variants. Holdout **0.5605**, Kaggle **0.56106**. Every check improved over v2: holdout raw blend 0.5543 → 0.5566, holdout tuned 0.5553 → 0.5605, out-of-bag 0.5581 → 0.5613.

### Other tuning

- **Class weights for macro F1:** taking the highest predicted probability favours common ratings. I search per-rating multipliers (coordinate search over a log grid) that maximise macro F1 on the out-of-bag / cross-validated predictions of the training rows, never the holdout. Final multipliers ≈ `[0.64, 0.90, 1.05, 1.11, 1.22]` for ratings 1-5. This adds about +0.004 on the holdout.
- Text-model regularisation (Ridge, SGD and NB `alpha`) and forest settings were tuned by hand on 20k-60k-row samples, then confirmed on the full holdout.

### Tried and dropped

| Experiment | Result | Why dropped |
|---|---|---|
| Ridge on TF-IDF + one-hot reviewer/album/artist IDs | didn't converge after 20+ min | target encodings already carry this |
| Album/artist/reviewer averages of text predictions + neighbour residual (v3a) | holdout 0.5563 vs 0.5553 | gain within noise |
| Quantile-transformed features for the level-2 LogReg | 0.548 vs 0.553 | worse |
| Word 1-3-grams on the full untruncated review (2^21 features) | killed at >5.5 GB RAM | didn't fit on an 8 GB machine; code kept as optional blocks `s3`, `o3` |
| Spotify audio features (from sample notebooks) | not applicable | the data has no Spotify track IDs, and the notebooks solved a different task |

## 5. Model Evaluation / Performance

**Validation method:** `--mode val` holds out a stratified 15% of labelled rows (55,138 reviews). Every feature and model is built without them, so they behave like the hidden test set. Kaggle's public leaderboard uses about 70% of the test data, and the final standings use the other 30%.

**Per-rating F1 on the local validation set:**

| Rating | Baseline (Exp. 4) | v1 | v2 | **v4** |
|---|---:|---:|---:|---:|
| 1 | 0.65 | 0.72 | 0.74 | **0.74** |
| 2 | 0.21 | 0.31 | 0.33 | **0.35** |
| 3 | 0.27 | 0.34 | 0.38 | **0.38** |
| 4 | 0.34 | 0.46 | 0.49 | **0.50** |
| 5 | 0.79 | 0.81 | 0.83 | **0.84** |
| **Macro F1** | 0.4503 | 0.532 | 0.555 | **0.5605** |

(Experiment 5 reached 0.4717 macro F1 with rating-2 F1 of 0.22; I have per-rating numbers only for Experiment 4 among the baseline runs.)

v4 precision / recall: rating 1 0.82 / 0.68, rating 2 0.31 / 0.40, rating 3 0.37 / 0.39, rating 4 0.48 / 0.52, rating 5 0.86 / 0.82. Accuracy 66%.

**Level-2 models on the v4 holdout:** LogisticRegression 0.554, RandomForest 0.553, ExtraTrees 0.550. The blend scored 0.557, and 0.5605 after class-weight tuning. The final training run on all labelled data reached an out-of-bag macro F1 of 0.5644.

## 6. Struggles / Issues / Open Questions

- **Ratings 2, 3 and 4 are hard.** Their F1 stays at 0.35-0.50 because a 2-star and a 3-star review often use very similar words. Most of the remaining error is in these middle ratings.
- **Accuracy vs macro F1:** removing class weights raised accuracy (57% → 60%) but lowered macro F1, because the model simply stopped predicting rare ratings. Class weighting and tuned per-rating multipliers were essential.
- **The baseline plateaued around 0.47:** tuning `C` and adding ID features gave diminishing returns (0.4422 → 0.4717). Bigger gains needed a different approach: stacking several text models and using reviewer history, which v1 introduced (+0.06 on Kaggle).
- **Memory and speed:** out-of-fold `LinearSVC` on the full TF-IDF matrix ran out of memory in a 4 GB environment. I switched to `HashingVectorizer` (fixed memory, no vocabulary to store), Ridge with the `sparse_cg` solver, and SGD models. Running parallel jobs once left orphaned worker processes holding about 7 GB, which killed later runs until I cleaned them up.
- **Leakage:** target encodings and stacked predictions look excellent but fail on new data if computed on the same rows they're applied to. Everything had to be out-of-fold, which costs 5× the training time. I added per-model caching to make experiments affordable.
- **Limited Kaggle submissions:** with 5 per day, I relied on the local holdout. Its close agreement with Kaggle on every submission made that safe.

## References

- scikit-learn documentation (https://scikit-learn.org/stable/): [TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html), `HashingVectorizer`, `TfidfTransformer`, [LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html), `Ridge`, `SGDClassifier`, `ComplementNB`, `RandomForestClassifier`, `ExtraTreesClassifier`, `LogisticRegression`, `StratifiedKFold`, [f1_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html).
- Methods not covered in class:
  - **Stacking / stacked generalization:** Wolpert (1992), "Stacked Generalization", *Neural Networks* 5(2). Used for the two-level model with out-of-fold level-1 predictions.
  - **Target (mean) encoding with smoothing:** Micci-Barreca (2001), "A Preprocessing Scheme for High-Cardinality Categorical Attributes", *SIGKDD Explorations* 3(1). Used for the reviewer, album and artist encodings.
  - **Complement Naive Bayes:** Rennie et al. (2003), "Tackling the Poor Assumptions of Naive Bayes Text Classifiers", ICML.
  - **NB-weighted logistic regression (NBSVM):** Wang & Manning (2012), "Baselines and Bigrams: Simple, Good Sentiment and Topic Classification", ACL. Used for the `nbs` block.
  - **Ordinal classification with cumulative binary models:** Frank & Hall (2001), "A Simple Approach to Ordinal Classification", ECML. Used for the `ord` block.
  - **Extremely randomized trees:** Geurts et al. (2006), *Machine Learning* 63(1).
