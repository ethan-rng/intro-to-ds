# Kiva Loans — Will a loan get approved & backed?

EDA, cleaning, feature engineering and class rebalancing for predicting whether a Kiva loan is **fully funded** by lenders. No model is trained yet.

## Notebooks
| Notebook | What it does |
|---|---|
| `notebooks/01_eda.ipynb` | Missing values, target definition, right-censoring check, distributions, approval rate by sector / country / gender / timing, leakage audit |
| `notebooks/02_cleaning_feature_engineering.ipynb` | Creates the `approved` target, cleans the data, engineers posting-time features, screens them (mutual information, univariate AUC, Cramér's V, redundancy), and saves train/test plus undersampled/oversampled training sets |

## Target
`approved = funded_amount >= loan_amount`. Loans posted in the last 35 days of the snapshot are dropped because their outcome is unknown.

Excluded as leakage: `funded_amount`, `funded_time`, `lender_count`, `tags`, raw `disbursed_time`.

## Setup
```bash
uv sync
# put the Kaggle "Data Science for Good: Kiva Crowdfunding" CSVs in datasets/
uv run jupyter lab
```
Processed outputs are written to `datasets/processed/` (git-ignored).
