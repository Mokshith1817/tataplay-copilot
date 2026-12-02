# Tata Play Subscriber Retention & Support Copilot

## Overview
A four-part tool built on synthetic data (all values in INR): Part A cleans the raw exports and stores them in SQLite, Part B predicts churn, Part C builds segments and a revenue-at-risk list, Part D adds the language-model features (ticket classifier, extraction, policy RAG, retention briefs).
Libraries: Python 3.12.13, pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9, joblib 1.6.0.

## Reproduce
1. `python -m venv .venv && source .venv/bin/activate`
2. `pip install -r requirements.txt`
3. `python generate_data.py`
4. `python audit.py`
5. `python clean.py`
6. `python db_queries.py`

## Part A

### Audit (raw data)
| Table | Shape | Notes |
|---|---|---|
| subscribers | 2415 x 17 | 15 exact duplicates, 2400 distinct IDs, 99 blank age (4.10%), 6 ages outside 10-100, 116 blank payment_mode (4.80%), 22 raw city spellings, 6 raw auto_renew spellings, 516 blank next_cycle_recharge_inr (21.37%) |
| recharges | 13055 x 6 | 60 exact duplicates, 12995 distinct recharge_id, 366 non-numeric amount_inr, 6 raw status spellings, 10 rows with unknown subscriber_id; no missing values |

### Cleaning rules and how much each changed
| Table | Rule | Changed |
|---|---|---|
| subscribers | Exact duplicate rows removed | 15 |
| subscribers | City standardised to 7 cities | 892 |
| subscribers | auto_renew mapped to Yes/No | 695 |
| subscribers | Ages outside 10-100 set to missing | 6 |
| recharges | Exact duplicate rows removed | 60 |
| recharges | Rows with non-existent subscriber removed | 10 |
| recharges | status lower-cased | 5,099 |
| recharges | Text amounts rebuilt from monthly_recharge_inr | 364 |
| recharges | recharge_date parsed as date | all rows |

Of the 366 raw non-numeric amounts, 364 were rebuilt because 2 sat in duplicate rows that were removed first.

Results: 2,400 subscribers; city Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156; auto_renew No 1,355 / Yes 1,045; 514 churned (21.42%); 12,985 recharges (success 11,442, failed 1,422, pending 121); total successful amount INR 6,457,573.

**No missing value was filled in Part A** (104 ages, 114 payment modes, 516 next-cycle amounts remain blank). Imputation must be learned from training rows only, otherwise test rows would influence the fill values (leakage), so it happens inside the Part B pipeline.

### SQL queries (sql/queries.sql)
- **Q1 revenue by plan:** Premium 1,471,199 / 860.35 / 339; Standard 1,323,622 / 492.60 / 559; Standard HD 1,283,471 / 645.61 / 407; Premium Plus 1,262,398 / 1,075.30 / 228; Basic 782,554 / 326.61 / 493; Basic Lite 334,329 / 224.83 / 298. A pandas groupby confirms Premium (1,471,199 / 860.35).
- **Q2 never recharged:** 76 subscribers, 68 with tenure 0. An INNER JOIN keeps only subscribers with a matching successful recharge, so these 76 would silently disappear. You would never learn that some subscribers have never paid.
- **Q3 ranking in city:** subscribers with RANK() = 1: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4; ROW_NUMBER() = 1 is exactly 1 per city. Kolkata: TP00074 (6,876; 1/1/1), TP00917 (6,876; 1/1/2), TP00143 (6,582; 3/2/3), TP01355 (6,582; 3/2/4). I would use ROW_NUMBER() for the top spender per city, because RANK() and DENSE_RANK() give ties the same rank 1 and would list several "top" spenders.
- **Q4 running total, TP00010:** 5 rows, ending at 2,490.

## Part B
TODO

## Part C
TODO

## Part D
TODO

## Limitations and Next Steps
TODO
