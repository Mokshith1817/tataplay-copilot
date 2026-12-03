# Tata Play Subscriber Retention & Support Copilot

## Overview

An internal tool built in four connected Parts on fully synthetic, fictional data (all money in INR). The brand name only frames the scenario.

| Part | What it does | Main outputs |
|---|---|---|
| A | Audits and cleans the raw exports, stores them in SQLite, answers four SQL questions | `data/clean/*.csv`, `data/tataplay.db`, `sql/queries.sql` |
| B | Predicts which subscribers cancel in April 2026, with a leakage proof, cross-validated tuning and a cost-based alert threshold | `outputs/churn_model.joblib`, `outputs/test_scores.csv` |
| C | Segments subscribers with K-means, models next-cycle spend (Ridge/Lasso), ranks revenue at risk | `outputs/segments.csv`, `outputs/retention_priority.csv` |
| D | Language-model side: reliable client, ticket classifier, validated extraction, policy RAG assistant, retention-brief writer | `outputs/ticket_classification.csv`, `outputs/ticket_extractions.jsonl`, `outputs/rag_eval.csv`, `outputs/retention_briefs.jsonl` |

**Versions used:** Python 3.12.13, pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9, joblib 1.6.0 (exact list in `requirements.txt`). Embeddings: Chroma's built-in `ONNXMiniLM_L6_V2` (the same all-MiniLM-L6-v2 model, no PyTorch).

`generate_data.py` and `mock_llm.py` are the supplied files and are committed unmodified. Every language-model call goes through the offline `mock_llm.py`. No key, account or network is needed, except a one-time download of about 80 MB for the embedding model on the first run of `rag.py`.

**Live mode.** Setting the environment variable `LLM_MODE=live` makes `call_llm` (in `llm_client.py`) use `requests.post` against the real endpoint instead of the mock. The key is read from the environment variable `LLM_API_KEY` (for example from a `.env` file, which is listed in `.gitignore`). The code never contains a key. No live call is made anywhere in this repository's outputs.

## Reproduce

Run from the repository root, in this order:

1. `python3.12 -m venv .venv && source .venv/bin/activate`
2. `pip install -r requirements.txt`
3. `mkdir -p outputs`
4. `python generate_data.py` (last line: `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`)
5. `python audit.py`
6. `python clean.py`
7. `python db_queries.py`
8. `python part_b_split.py`
9. `python part_b_preprocess.py`
10. `python part_b_models.py`
11. `python part_b_tune.py`
12. `python part_b_threshold.py`
13. `python part_b_final.py`
14. `python part_c_kmeans.py`
15. `python part_c_segments.py`
16. `python part_c_spend.py`
17. `python part_c_priority.py`
18. `python demo_client.py`
19. `python part_d_classify.py`
20. `python part_d_extract.py`
21. `python rag.py`
22. `python rag_eval_retrieval.py`
23. `python rag_answer.py`
24. `python rag_chunksize.py`
25. `python copilot.py`

`features.py` is the shared feature builder imported by Part B and by `copilot.py`. Intermediate files (`outputs/tuned_models.joblib`, `outputs/chosen.joblib`, `outputs/ridge_spend.joblib`) are created by the scripts and are git-ignored.

---

## Part A

### Audit of the raw tables

**subscribers.csv:** shape (2415, 17). Types: text for subscriber_id, city, plan_id, payment_mode, auto_renew, closure_request_logged; integers for tenure_months, add_on_count, monthly_recharge_inr, channels_watched, support_calls_90d, churned; floats for age, the three viewing-hour columns and next_cycle_recharge_inr.

| Column with missing values | Missing | % |
|---|---|---|
| age | 99 | 4.10 |
| payment_mode | 116 | 4.80 |
| next_cycle_recharge_inr | 516 | 21.37 |

All other subscriber columns have 0 missing values.

**recharges.csv:** shape (13055, 6). All six columns are text (recharge_id, subscriber_id, recharge_date, amount_inr, status, channel) and none has missing values (0%).

| Audit figure | Value |
|---|---|
| Subscriber rows / exact duplicate rows / distinct subscriber_id | 2,415 / 15 / 2,400 |
| Blank age / ages outside 10-100 | 99 / 6 |
| Blank payment_mode | 116 |
| Distinct raw city spellings / raw auto_renew spellings | 22 / 6 |
| Blank next_cycle_recharge_inr | 516 |
| Recharge rows / exact duplicate rows / distinct recharge_id | 13,055 / 60 / 12,995 |
| amount_inr values that are not plain numbers | 366 |
| Distinct raw status spellings | 6 |
| Recharge rows whose subscriber does not exist | 10 |

All of these match the brief's reference figures exactly.

### Cleaning rules and how much each changed

| Table | Rule | Changed |
|---|---|---|
| subscribers | Exact duplicate rows removed | 15 rows |
| subscribers | city trimmed, case-folded, mapped to seven cities (Bangalore→Bengaluru, Bombay→Mumbai, Madras→Chennai, Calcutta→Kolkata, New Delhi→Delhi, Hyd→Hyderabad) | 892 values |
| subscribers | auto_renew mapped to Yes / No | 695 values |
| subscribers | Ages outside 10-100 set to missing | 6 values |
| recharges | Exact duplicate rows removed | 60 rows |
| recharges | Rows whose subscriber does not exist removed | 10 rows |
| recharges | status lower-cased | 5,099 values |
| recharges | Text amounts (such as "INR 498") rebuilt as the subscriber's monthly_recharge_inr | 364 values |
| recharges | recharge_date parsed as a date | all rows |

The audit found 366 non-numeric amounts but only 364 needed rebuilding, because 2 of them sat in duplicate rows that were removed first. `plans.csv` is copied unchanged.

**Results after cleaning:** 2,400 subscribers; city Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156; auto_renew No 1,355 / Yes 1,045; 104 missing age and 114 missing payment_mode remain; 514 churned (21.42%). 12,985 recharges: success 11,442, failed 1,422, pending 121; total successful amount INR 6,457,573.

**No missing value was filled in Part A.** Imputation has to be learned from training rows only. If it were done here on the full data, test rows would influence the fill values, which is leakage. It therefore happens inside the Part B pipeline, after the split.

### SQL queries (`sql/queries.sql`, run from `db_queries.py` against `data/tataplay.db`)

**Q1, revenue by plan** (successful recharges only):

| Plan | Revenue | Average | Subscribers |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

A pandas groupby on the Premium plan gives the same figures (1,471,199 and 860.35).

**Q2, subscribers who never recharged successfully:** 76 subscribers, of whom 68 have tenure_months = 0. An INNER JOIN keeps only subscribers that have a matching successful recharge row, so these 76 would silently drop out of the result. Nothing would warn us that some subscribers have never paid.

**Q3, ranking within a city:** subscribers with RANK() = 1: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4. ROW_NUMBER() = 1 is exactly one per city.

| Kolkata, first four rows | Total | RANK | DENSE_RANK | ROW_NUMBER |
|---|---|---|---|---|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For "the top spender per city" I would use ROW_NUMBER(), because it returns exactly one row per city. RANK() and DENSE_RANK() give tied subscribers the same rank 1 and would list several top spenders in a city (two in Kolkata, ten in Bengaluru).

**Q4, running total for TP00010:** 5 rows (498 each), the running total ends at 2,490.

---

## Part B

### Framing

| Question | Answer |
|---|---|
| Decision the prediction drives | Which subscribers get a retention offer before they may cancel in April 2026 |
| Who acts, and what differently | The retention desk contacts or makes offers to flagged subscribers instead of waiting for the cancellation |
| Target column | `churned` (1 = cancelled in April 2026) |
| Target type | A category (binary: stays / churns), so this is classification |
| Cost of a wrong prediction | Missing a subscriber who then leaves: INR 1,200. Offering a deal to a subscriber who would have stayed: INR 300 |

**Class balance:** 514 of 2,400 subscribers churned (21.42%).

### Modelling table and split

Three recharge features are computed from the clean recharges as of 2026-03-31 (`features.py`): `n_success_6m`, `n_failed_6m` (0 for subscribers with no rows) and `recency_days` (missing for the 76 subscribers with no successful recharge). The twelve numeric and four categorical features are those listed in the brief.

The split uses `train_test_split` twice (test 20%, then validation 25% of the rest, stratified, `random_state=42`):

| Set | Rows | Churners |
|---|---|---|
| Train | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

The train set is for fitting models, the validation set is for comparing models and choosing the alert threshold, and the test set is the final exam. It may be used only once, after the model and threshold are fixed.

### Leakage

The data dictionary's "Known when" column shows that two columns do not exist at prediction time: `closure_request_logged` (recorded while the subscriber is leaving) and `next_cycle_recharge_inr` (known only after the next cycle completes, blank if the subscriber left). Neither is used as a feature in any model. To show the damage, a `RandomForestClassifier(n_estimators=100, random_state=42)` was trained twice (blanks left for the pipeline's median imputer):

| Features | Validation accuracy | Churn F1 |
|---|---|---|
| With the two leaky columns | 0.983 | 0.961 |
| Without | 0.823 | 0.509 |

The leaky score is not a model we could ship, because those two columns only exist once the subscriber has already left or the cycle is over. The model is reading the answer, so at real prediction time the inputs would be missing and the score would collapse to the honest level.

### Preprocessing (fitted on training rows only)

One `ColumnTransformer`: numeric columns get a median imputer then `StandardScaler`; categorical columns get a most-frequent imputer then `OneHotEncoder(handle_unknown="ignore")`. Every later model is a `Pipeline` that contains it.

| Item | Value |
|---|---|
| Output columns | 31 (12 numeric + 19 one-hot) |
| Median age learned by the imputer | 38.0 |
| Scaler mean of tenure_months (train) | 22.65 |
| Full-data mean of tenure_months | 22.46 |
| Missing values after the transform | 0 (checked in code) |

The two means differ because the scaler saw only the 1,440 training rows. That is evidence that validation and test rows did not influence the preprocessing.

### Baseline, simple models and overfitting (validation set)

| Model | Accuracy | Precision | Recall | Churn F1 | Train accuracy |
|---|---|---|---|---|---|
| Majority class ("stays") | 0.785 | n/a | 0 | 0.000 | n/a |
| Logistic regression (`max_iter=1000`) | 0.833 | 0.646 | 0.495 | 0.560 | n/a |
| Decision tree, unrestricted | n/a | n/a | n/a | 0.459 | 1.000 |
| Random forest, default | n/a | n/a | n/a | 0.509 | 1.000 |

The majority baseline reaches 78.5% accuracy while catching no churner at all, which is why churn-class F1 and cost are used instead of accuracy.

Decision tree depth sweep:

| max_depth | Train accuracy | Validation F1 |
|---|---|---|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.502 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.461 |
| 10 | 0.957 | 0.440 |

Training accuracy keeps rising while validation F1 peaks at depth 6 (0.545) and then falls to 0.440, so the widening gap means the tree is memorising noise in the training rows instead of learning patterns that carry over. A greedy tree takes the best split at each node with no look-ahead and no penalty for size, so given enough depth it keeps splitting until the leaves fit individual training rows.

### Tuning with cross-validation (training rows only)

`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `GridSearchCV(scoring="f1")`.

| Model | Combinations | Fits | Best parameters | Best mean CV F1 | Std |
|---|---|---|---|---|---|
| Logistic regression, C in {0.01, 0.1, 1, 10, 100} | 5 | 25 | C = 100 | 0.507 | 0.035 |
| Random forest, n_estimators {50, 100, 150} x max_depth {3, 4, 5, 6, 8} x max_features {3, 4, 5} | 45 | 225 | max_depth 8, max_features 5, n_estimators 100 | 0.434 | 0.060 |

For logistic regression the mean F1 per C is 0.415 (0.01), 0.500 (0.1), 0.503 (1), 0.505 (10) and 0.507 (100), so every C of 0.1 or more is within 0.01 of the best. Logistic regression is the more consistent model (std 0.035 against 0.060). A smaller spread across folds means its performance depends less on which rows happen to be in the training folds, so its cross-validated score is a more trustworthy forecast of behaviour on new data.

### Alert threshold by cost, then one test evaluation

Cost = 1,200 x missed churners + 300 x needless offers. Thresholds 0.10 to 0.90 in steps of 0.05 were tried on the **validation** set, and the cheapest was taken for each model.

| Model | Chosen threshold | Validation cost (INR) |
|---|---|---|
| Random forest | 0.30 | 51,900 |
| Logistic regression | 0.20 | 56,400 |

Only after the model and threshold were fixed were both applied once to the test set:

| Test set | TN | FP | FN | TP | Precision | Recall | F1 | Cost (INR) |
|---|---|---|---|---|---|---|---|---|
| Random forest @ 0.30 (selected) | 311 | 66 | 29 | 74 | 0.529 | 0.718 | 0.609 | 54,600 |
| Logistic regression @ 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |
| No action (1,200 x 103 churners) | | | | | | | | 123,600 |
| Offer everybody (300 x 377 stayers) | | | | | | | | 113,100 |

**Model choice.** I selected the random forest because it had the lower validation cost (INR 51,900 against 56,400), and the choice was made before looking at the test set. Logistic regression happens to cost slightly less on the test set (51,000), but the validation cost curve is nearly flat and the gap is small, so I did not switch after seeing the test result. The forest gives higher precision and F1 and sends fewer needless offers. Logistic regression is easier to explain to the retention desk, because each coefficient has a sign and a business meaning. Here the cost on held-out validation data decided the matter.

The selected model meets all three test bars:

| Bar | Required | Selected model |
|---|---|---|
| Cost | at most INR 74,160 (60% of no action) | INR 54,600 (44% of no action) |
| Recall | at least 0.55 | 0.718 |
| F1 | at least 0.50 | 0.609 |

### Explain, persist, score

**Random forest, top five features:**

| Feature | Importance | Business reading |
|---|---|---|
| support_calls_90d | 0.198 | Subscribers who call support often are unhappy, the strongest churn signal |
| recency_days | 0.090 | A long gap since the last successful recharge suggests disengagement |
| tenure_months | 0.082 | Newer subscribers leave more often |
| n_success_6m | 0.079 | Fewer successful recharges means a weaker payment history |
| hd_hours_per_week | 0.067 | Viewing intensity relates to the value the subscriber gets |

**Logistic regression coefficients (standardised features):**

| Feature | Coefficient | Business reading |
|---|---|---|
| support_calls_90d | +1.075 | More support calls raise the odds of churn |
| tenure_months | -0.511 | Longer tenure lowers the odds of churn |
| n_failed_6m | +0.211 | Failed payments raise the odds of churn |
| recency_days | +0.273 | A longer gap since the last recharge raises the odds of churn |

**Persisting.** The selected pipeline was saved with `joblib.dump` to `outputs/churn_model.joblib`, reloaded with `joblib.load`, and reproduces the original test probabilities and labels exactly (checked with `numpy.array_equal`). `outputs/test_scores.csv` has 480 rows with columns `subscriber_id`, `churn_probability`, `churned`.

**Order in which the sets were used:**

1. The data was split once (train 1,440 / validation 480 / test 480, seed 42, stratified).
2. The imputers, scaler and encoder were fitted on the training rows only.
3. The baselines, depth sweep and both grid searches (5-fold CV) used the training rows only.
4. The validation set was used to choose each model's threshold and to select the model.
5. The test set was used once, after the model and threshold were fixed, to report the final numbers.

No imputer, scaler, encoder or threshold search saw test rows.

---

## Part C

### K-means

Inputs: `tenure_months`, `hours_watched_per_week`, `monthly_recharge_inr` for all 2,400 subscribers, standardised with `StandardScaler`. `KMeans(n_clusters=K, n_init=10, random_state=42)`.

| K | Inertia | Drop from previous K | Silhouette |
|---|---|---|---|
| 2 | 3728.2 | | 0.420 |
| 3 | 2813.0 | 915 | 0.346 |
| 4 | 2193.9 | 619 | 0.340 |
| 5 | 1781.1 | 413 | 0.343 |
| 6 | 1502.5 | 279 | 0.344 |
| 7 | 1292.8 | 210 | 0.364 |
| 8 | 1191.4 | 101 | 0.336 |

**Choice: K = 4.** The elbow is soft, with the gains shrinking steadily and no sharp bend. The silhouettes for K = 3, 4 and 5 (0.346, 0.340, 0.343) are practically tied, so business interpretability decided it. K = 4 gives four groups that call for different actions, while K = 3 lumps too much together and K = 5 splits into groups that are harder to treat differently.

K = 8 always has lower inertia than K = 2 because more centres put every point closer to one, so inertia falls as K grows (it would reach zero when K equals the number of points). K = 2 has the best silhouette because the data splits most cleanly into two broad lumps, but two groups are too coarse to act on. Neither number alone picks K: inertia always favours more clusters, silhouette favours the coarsest split, so the elbow and business meaning have to be combined.

### Segment profile (K = 4)

The label `churned` is used only to describe the segments, never to build them. Cluster numbers are only labels and have no order.

| Cluster | Name | Size | Mean tenure (months) | Mean hours/week | Mean monthly recharge (INR) | Churn rate | Recommended action |
|---|---|---|---|---|---|---|---|
| 3 | **At-Risk** | 784 | 6.32 | 14.85 | 513.51 | 33% | Onboarding calls in the first months, auto-renew setup, early retention offers |
| 0 | Budget Regulars | 593 | 23.58 | 7.08 | 301.33 | 22% | Low-cost nudges, light upsell to a slightly better plan, watch for price-driven exits |
| 1 | Engaged Families | 543 | 34.16 | 22.24 | 559.73 | 13% | Family or regional-language packs, keep service quality high |
| 2 | **Premium** | 480 | 34.20 | 33.64 | 942.32 | 11% | Priority support, fast technician visits, loyalty rewards |

Premium is the segment with the highest mean monthly recharge, and At-Risk the one with the highest churn rate. `outputs/segments.csv` has 2,400 rows with columns `subscriber_id`, `segment_id`, `segment_name`.

### Assigning a new subscriber by hand

New subscriber: tenure 4 months, 15 hours per week, monthly recharge INR 520.

1. Scale with the fitted scaler: (-1.206, -0.323, -0.143).
2. Compute the Euclidean distance to each centroid: cluster 0 = 1.708, cluster 1 = 2.094, cluster 2 = 3.117, cluster 3 = 0.153.
3. The nearest centroid is cluster 3, the At-Risk segment (distance 0.153; the next nearest is 1.708).
4. `kmeans.predict` also returns cluster 3, so the hand computation agrees.

### Collinearity

Correlation matrix of the four viewing features:

| | hours | HD hours | sports hours | channels |
|---|---|---|---|---|
| hours_watched_per_week | 1.000 | 0.979 | 0.947 | 0.938 |
| hd_hours_per_week | 0.979 | 1.000 | 0.927 | 0.921 |
| sports_hours_per_week | 0.947 | 0.927 | 1.000 | 0.891 |
| channels_watched | 0.938 | 0.921 | 0.891 | 1.000 |

Pairs with absolute correlation above 0.9: hours-HD 0.979, hours-sports 0.947, hours-channels 0.938, HD-sports 0.927, HD-channels 0.921. Sports-channels (0.891) is below the line.

### Spend model (non-churners only)

Target `next_cycle_recharge_inr`; seven features; `train_test_split(test_size=0.2, random_state=42)` gives 1,508 train and 378 test rows. Each pipeline is `StandardScaler` then the model; alpha chosen by `GridSearchCV(cv=5, scoring="r2")` over {0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100}.

| Model | Best alpha | CV R² | Test R² | MAE | RMSE |
|---|---|---|---|---|---|
| Linear regression | n/a | 0.9941 | 0.9930 | 20.2 | 24.7 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.2 | 24.7 |
| Lasso | 0.1 | 0.9941 | 0.9930 | 20.1 | 24.6 |

The three models predict almost equally well because `monthly_recharge_inr` alone explains nearly everything. Regularisation changes the coefficients, not the accuracy.

**Lasso zero coefficients:** `tenure_months`, `hours_watched_per_week`, `channels_watched` (the others: monthly_recharge_inr 269.6, hd_hours_per_week 30.98, sports_hours_per_week 23.87, support_calls_90d -0.93). Lasso's penalty charges for every unit of coefficient size, so when several features carry the same information it keeps the ones that explain the most and shrinks the redundant ones to exactly zero, since keeping them costs penalty and adds no accuracy. The viewing features are all correlated above 0.9, so hours and channels were the redundant ones dropped.

**Stability experiment.** Five random 80% subsamples of the training rows (`X_train.sample(frac=0.8, random_state=k)`, k = 0 to 4). Standard deviation across the five fits of the `hours_watched_per_week` coefficient (standardised data), **population standard deviation (`np.std`, ddof=0)**:

| Pipeline | Std of the hours coefficient |
|---|---|
| StandardScaler + LinearRegression | 1.95 |
| StandardScaler + Ridge(alpha=30) | 0.90 |

When features are strongly correlated, ordinary regression can shift credit between them from one sample to the next, so one coefficient can swing widely while predictions stay good. Ridge shares weight across the correlated features and is much steadier. Individual coefficients should therefore not be given business meaning when features are correlated.

### Revenue at risk

For the 480 test subscribers, next-cycle recharge was predicted with the Ridge pipeline (for every test subscriber, including those who left) and `revenue_at_risk_inr = churn_probability x predicted_next_recharge_inr`. The top 15 are in `outputs/retention_priority.csv`:

| Subscriber | Churn probability | Predicted next recharge | Revenue at risk | Segment | Churned |
|---|---|---|---|---|---|
| TP00798 | 0.828 | 973.56 | 805.91 | Premium | 1 |
| TP02346 | 0.729 | 1012.07 | 737.67 | Premium | 1 |
| TP02228 | 0.585 | 1194.10 | 698.21 | Premium | 1 |
| TP00923 | 0.525 | 1298.76 | 681.43 | Premium | 1 |
| TP00986 | 0.704 | 908.66 | 639.42 | At-Risk | 1 |
| TP00061 | 0.685 | 866.39 | 593.16 | At-Risk | 1 |
| TP00453 | 0.570 | 1037.07 | 590.93 | At-Risk | 1 |
| TP01620 | 0.648 | 893.39 | 578.53 | At-Risk | 1 |
| TP00188 | 0.647 | 784.09 | 507.38 | Engaged Families | 1 |
| TP01548 | 0.367 | 1320.75 | 484.83 | Premium | 0 |
| TP02317 | 0.432 | 1116.05 | 482.49 | Premium | 1 |
| TP01015 | 0.398 | 1195.13 | 476.12 | Premium | 0 |
| TP00834 | 0.653 | 726.82 | 474.83 | At-Risk | 1 |
| TP02113 | 0.757 | 621.59 | 470.50 | Engaged Families | 1 |
| TP00789 | 0.438 | 1069.05 | 468.49 | Premium | 0 |

The sum of revenue at risk for these 15 is INR 8,689.90, and 12 of the 15 actually churned (the base rate is 21%; the bar was at least 9). This list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.

---

## Part D

### Task 1: reliable client (`llm_client.py`)

`call_llm(messages, temperature=0.0, max_tokens=300)` builds the `Authorization: Bearer` and `Content-Type` headers and the payload (model `openai/gpt-4o-mini`), calls `mock_llm.post` by default, returns the text only on status 200, retries on 429 only (at most 3 retries, waiting `BASE_DELAY x 2**n` seconds before retry n, `BASE_DELAY = 0.05`), raises `LLMError` without retrying for 400, 401 and 404, and prints a note when `finish_reason` is `length`. With `LLM_MODE=live` it uses `requests.post` and reads the key from the environment (see Overview). Demonstrations (`demo_client.py`, `mock_llm.reset()` before each):

| Demonstration | Result |
|---|---|
| (a) No Authorization header | 401 |
| (a) Wrong URL | 404 |
| (b) `max_tokens=3` | reply "I am", `finish_reason` = `length` |
| (c) "What is my name?" alone | "I do not know your name." |
| (c) With the earlier turn "My name is Asha." and an assistant reply | "Your name is Asha." |
| (d) 30 calls after a reset | 3 rate-limited responses recovered, 33 calls to `post` in total |

The model has no memory: each call sees only the messages sent with it, so earlier turns must be sent again every time.

### Task 2: few-shot ticket classification (`part_d_classify.py`)

Chain: `ChatPromptTemplate | function that calls call_llm | StrOutputParser()`, on the 146 readable tickets, `mock_llm.reset()` before each run.

| System prompt | Valid labels | Correct | Accuracy | Rate limits recovered |
|---|---|---|---|---|
| Weak ("TICKET CLASSIFIER. Classify the ticket.") | 0 / 146 | 0 | 0.00% | 18 |
| Strong zero-shot (role, four labels, "only the label", no new labels) | 146 / 146 | 123 | 84.25% | 18 |
| Few-shot (strong + 13 examples) | 146 / 146 | 142 | 97.26% | 18 |

The weak prompt never asks for only the label, so the reply is a sentence and none of the outputs is a valid label. Output: `outputs/ticket_classification.csv`.

The four tickets that few-shot still gets wrong:

| Ticket | True | Predicted | Text |
|---|---|---|---|
| T0041 | plan_change | billing | "...My last recharge went through fine, now I want to move to the Premium plan." |
| T0094 | cancellation | signal | "I want to cancel my subscription because the picture keeps freezing." |
| T0110 | signal | cancellation | "...I do not want to cancel, but there is no signal since last night." |
| T0136 | signal | cancellation | "...I do not want to cancel, but there is no signal since last night. Please help." |

Each ticket mentions two intents: the real request is one, and the other topic is mentioned in passing, which pulls the model toward the wrong label. To fix them I would add few-shot examples of mixed tickets, including negations such as "I do not want to cancel, but...", labelled with the real intent, and instruct the model to label the main request rather than any topic merely mentioned. A second option is to flag tickets that contain two intents for human review.

Chain-of-thought prompting is worth its extra tokens when a task needs several reasoning steps, such as arithmetic, weighing conflicting rules, or deciding which of several intents is primary. It is not needed here because the task is a single choice among four labels, and the extra tokens on 146 tickets would buy almost nothing.

### Task 3: validated extraction with retry (`part_d_extract.py`)

`TicketRecord` has `subscriber_id` (optional string), `category` (Literal of billing, signal, plan_change, cancellation, other), `urgency` (int, `Field(ge=1, le=5)`) and `wants_refund` (bool). What Pydantic does with the three hand-made inputs:

| Input | Result |
|---|---|
| urgency `"3"` | Converted to the integer 3 |
| urgency `9` | `ValidationError`, field `urgency`, error type `less_than_equal` |
| category `"refund"` | `ValidationError`, field `category`, error type `literal_error` |

The chain is a system message starting with `TICKET EXTRACTOR` that embeds `parser.get_format_instructions()` (inserted with `partial`), a human message that is exactly the ticket text, the client function and a `PydanticOutputParser`. All 150 tickets were processed in file order after `mock_llm.reset()`. When parsing fails, up to 2 retries append the bad reply as an assistant message and a user message starting `VALIDATION ERROR:` plus the error text. A ticket that still fails is recorded as `manual_review` and the run continues. Output: `outputs/ticket_extractions.jsonl`.

| Outcome | Tickets |
|---|---|
| Valid on the first attempt | 118 |
| Valid after one retry | 28 |
| manual_review (the four "..." tickets) | 4 |

32 first-attempt failures: 16 where the reply is not valid JSON (12 wrapped in chatty prose and 4 unreadable tickets) and 16 where it is valid JSON that breaks the schema (6 with urgency 7, 10 with a category outside the list). 23 rate-limited responses were recovered. Among the 146 valid records, 31 have `wants_refund` true and 75 have a null `subscriber_id`.

In production, `manual_review` tickets would not be guessed at. They would go to a human queue with the ticket ID and the raw text, and their rate would be logged, since a rising rate points to a prompt or ticket-quality problem. Retry works because the error message and the model's own bad reply are sent back, so the model can see exactly what was wrong. The cap of 2 retries stops an unreadable ticket from looping.

### Task 4: retrieval-augmented policy assistant (`rag.py`, `rag_eval_retrieval.py`, `rag_answer.py`, `rag_chunksize.py`)

**(a) Chunking.** `chunk_text(text, size=400, overlap=60)` starts chunks every 340 characters while `start + overlap < len(text)`. Result: 13 chunks (cancellation 2, plan change 3, recharge and refund 3, retention offers 3, technical support 2).

**(b) Embed and store.** `chromadb.Client()` (in memory), a collection with cosine distance (`metadata={"hnsw:space": "cosine"}`), embedding function **`ONNXMiniLM_L6_V2`** (same all-MiniLM-L6-v2 model, no PyTorch; one-time download of about 80 MB), unique chunk ids and metadata `{source, chunk}`. `retrieve(query, k=3)` returns source, similarity (1 - distance) and text.

**(c) Retrieval evaluation on the 16 questions:**

| Measure | Result |
|---|---|
| Correct file in top 3 (12 answerable questions) | 12 / 12 |
| Correct file top 1 | 12 / 12 |
| Top-1 similarity, answerable | 0.334 to 0.637 (mean 0.514) |
| Top-1 similarity, the 4 unanswerable | 0.069, -0.047, 0.295, 0.304 |
| Keyword baseline top-1 accuracy | 9 / 12 |

The questions are worded differently from the policies (for example "top-up money was deducted" against "recharge ... debited"), so few exact words overlap and common words can decide a keyword count. Embeddings place text with the same meaning close together even when the vocabulary differs, which is why meaning-based search scored 12 of 12 against 9 of 12. The unanswerable question closest to being mistaken for an answerable one is "Is international roaming available on the mobile app?" (0.304), followed by "Does the company offer a student discount?" (0.295). Both are about subscriptions, plans and apps, so they share vocabulary and meaning with the policy text, unlike the cricket and paneer questions.

**(d) Calibrate and ground.** The lowest answerable top-1 similarity is 0.334 and the highest unanswerable is 0.304, so the rejection threshold is their midpoint, **0.32**. The margin is thin: the window between the two ranges is only about 0.03 wide and the nearest questions sit about 0.015 either side of the threshold. A different embedding build could push a borderline question across the line. On my build nothing flipped, which is an observation and not a guarantee. `answer(question)` returns exactly `I don't have enough information to answer that.` without calling the model when the best similarity is below the threshold. Otherwise it sends a system message starting `POLICY ASSISTANT` (answer using only the context) and a user message `CONTEXT:` with the three chunks, each preceded by `[<file name>]`, then `QUESTION:` and the question. Output: `outputs/rag_eval.csv`.

| Measure | Result |
|---|---|
| Grounded answers containing the expected fact | 12 / 12 |
| Unanswerable questions given the fallback sentence | 4 / 4 |
| Distinct ungrounded answers (system message "POLICY ASSISTANT. Answer the question.") | 1: every question got the same confident invented answer |

Without the instruction to use only the context, the model invents a confident answer to everything, including cricket and paneer. Grounding plus the threshold makes it quote the policy or refuse.

**(e) Chunk size matters.**

| Setting | Chunks | Expected fact in top-3 chunks | Grounded answers with the fact |
|---|---|---|---|
| size 400, overlap 60 | 13 | 12 / 12 | 12 / 12 |
| size 200, overlap 30 | 25 | 11 / 12 | 8 / 12 |

At 200 characters a fact is often separated from the words that give it context, so the top-3 chunks can miss the whole fact. The mock answers with a single sentence taken from the context, so a fragment or a missing sentence means the answer loses the fact. The drop from 12 to 8 correct answers is larger than the drop from 12 to 11 in the top-3 chunks, so retrieval is not the whole story: the answer step needs a complete sentence to pick.

### Task 5: Retention Copilot (`copilot.py`)

For each of the 15 subscribers in `outputs/retention_priority.csv`, `build_brief(subscriber_id)`:

1. reads the subscriber and recharge rows from `data/tataplay.db` with SQL and rebuilds the full feature row with `build_features` from `features.py`, the same function used in Part B (SQLite `None` values are converted to `NaN` before scoring);
2. takes `churn_probability` from the file and re-scores the subscriber with `outputs/churn_model.joblib`, asserting agreement to 4 decimals (passed for all 15);
3. derives `risk_band` (High at 0.40 or more, Medium at 0.20 or more, otherwise Low) and reads the segment from `outputs/segments.csv`;
4. retrieves the top 3 policy chunks with the query `retention offer for a {risk_band} risk subscriber with {tenure_months} months tenure and {n_failed} failed recharges`;
5. calls the model with a `RETENTION BRIEF` system message and the `FACTS:` / `POLICY CONTEXT:` user message (tenure and failures cast to `int`);
6. validates the reply with the Pydantic model `RetentionBrief` with up to 2 retries, plus consistency checks (the returned `subscriber_id` and `risk_band` equal the ones sent, and `policy_source` is a real policy file).

Output: `outputs/retention_briefs.jsonl`.

| Result | Count |
|---|---|
| Valid briefs | 15 / 15 |
| High / Medium risk | 13 / 2 |
| Auto-renew setup call and 7 day grace extension | 4 |
| Loyalty discount of 15 percent on the next three recharges | 4 |
| Free add-on pack for 2 months | 5 |
| "No retention offer applies" | 2 |

TP01015 has a churn probability of 0.398, just under the 0.40 cut-off, so it is Medium on my build, as is TP01548 (0.367). Every brief carries `retention_offers_policy.txt` as its source.

Rule verified from the policy text, and the briefs that follow it (all 15 follow it):

| Rule | Briefs |
|---|---|
| High with 3 or more failed recharges: auto-renew setup call and grace extension | 4 |
| Otherwise High with tenure of 12 months or more: loyalty discount of 15 percent | 4 |
| Otherwise High: free add-on pack for 2 months | 5 |
| Medium or Low: no offer | 2 |

---

## Limitations and Next Steps

1. **Synthetic data, single window.** All data is generated by a script and covers one observation window (October 2025 to March 2026) with churn measured in one month. Real subscribers would be messier, and seasonality and drift cannot be assessed from one window.
2. **Deterministic mock instead of a real model.** The ticket classifier, extractor, policy assistant and brief writer run against `mock_llm.py`, whose behaviour is rule-based and whose slips are scripted. A real hosted model would behave differently (different errors, different cost and latency), so the Part D accuracy figures are not predictions of real-world quality. The `LLM_MODE=live` switch exists but was not exercised.
3. **Priority list built on test-set subscribers.** The retention priority list uses subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation. The real test is scoring subscribers before their churn is known and checking later.
4. **Thin retrieval-threshold margin.** The rejection threshold of 0.32 sits only about 0.015 from the closest answerable and unanswerable questions. A different embedding build could flip a borderline question, and a larger evaluation set is needed to set the threshold with confidence.
5. **Flat cost curve and a single test set.** The validation cost curve is nearly flat, so the chosen thresholds (0.30 and 0.20) are fragile, and on another library build they could move. The test set has only 103 churners, so the test costs carry real uncertainty (logistic regression was cheaper than the forest on test even though validation preferred the forest).
6. **Segments and costs are simplified.** K = 4 was chosen partly on interpretability, since the silhouette scores for K = 3, 4 and 5 are practically tied. The costs (INR 1,200 per missed churner, INR 300 per offer) are fixed assumptions, and the spend model is easy because `monthly_recharge_inr` explains almost all of next-cycle spend.

**Next steps:** score subscribers prospectively and track the realised cost; compare calibrated probabilities and cost-sensitive training; run the pipelines against a real hosted model and a larger policy set; add monitoring for the manual-review rate and for drift in the features.