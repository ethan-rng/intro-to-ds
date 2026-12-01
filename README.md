# Kiva Loans: Will a loan get approved & backed?

EDA, data cleaning, feature engineering and class rebalancing for predicting whether a Kiva microloan gets **fully funded** by lenders. No model is trained yet; this stage prepares the data and shortlists features.

| Notebook | What it covers |
|---|---|
| [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) | Dataset overview, missing values, target definition, right-censoring, distributions, approval rates by segment, leakage audit |
| [`notebooks/02_cleaning_feature_engineering.ipynb`](notebooks/02_cleaning_feature_engineering.ipynb) | Target creation, cleaning, feature engineering, encoding, feature screening, train/test split, rebalancing |

# Slide deck: key findings

Each slide below is laid out in the same way:
- **Headline:** the one-sentence takeaway (use as the slide title or subtitle)
- **Visual:** the chart to put on the slide (files in [`docs/figures/`](docs/figures))
- **On the slide:** the bullets / table that go on the slide itself
- **Speaker notes:** extra detail to say out loud or put in the notes

| # | Slide | Section |
|---|---|---|
| 1 | The dataset as a whole | EDA |
| 2 | Missing values & data-quality issues | EDA |
| 3 | Creating the target column: `approved` | EDA |
| 4 | Right-censoring: the last weeks aren't failures | EDA |
| 5 | Loan size & term | EDA |
| 6 | Sector & repayment schedule | EDA |
| 7 | Country | EDA |
| 8 | Borrower gender & posting time | EDA |
| 9 | Leakage audit: what we can't use | Cleaning |
| 10 | Data cleaning pipeline | Cleaning |
| 11 | Creating new features | Feature engineering |
| 12 | Encoding categorical columns (one-hot, target, frequency) | Feature engineering |
| 13 | Initial feature selection | Feature selection |
| 14 | Removing redundancy & the shortlist | Feature selection |
| 15 | Handling class imbalance | Class imbalance |
| 16 | Summary & next steps | Wrap-up |

---

## Slide 1: The dataset as a whole

**Headline:** 671k Kiva loans across 87 countries, 2014–2017. $565M requested, 93% of it funded.

**Visual:** none, or a stat-tile layout of the numbers in the table below.

**On the slide:**

| | |
|---|---|
| Rows × columns | **671,205 loans × 20 columns** |
| Time span | **Jan 2014 → Jul 2017** (3.5 years) |
| Money | **$565M requested**, $528M funded |
| Coverage | **87 countries**, 67 currencies, 366 field partners |
| Categories | 15 sectors, 163 activities |
| Typical loan | **$500** median, **13 months**, **13 lenders** |

- Top sectors: Agriculture 27%, Food 20%, Retail 19%
- Top countries: Philippines (24% of loans), Kenya, El Salvador, Cambodia, Pakistan
- 80% of borrowers are women

**Speaker notes:**
- Source: Kaggle *Data Science for Good: Kiva Crowdfunding*, file `kiva_loans.csv`. One row = one loan posted on Kiva.
- Column types: 14 text/categorical, 4 float, 2 integer; 3 timestamp columns (`posted_time`, `disbursed_time`, `funded_time`) are stored as text and parsed. ~276 MB in memory.
- No duplicate rows or duplicate loan IDs.
- Loan amounts: IQR $275–$1,000, max $100,000. Very right-skewed.
- 12,695 distinct region names, so region is very high-cardinality.
- Philippines alone has 160k loans; Kenya 76k, El Salvador 40k, Cambodia 35k, Pakistan 27k.
- 73% of loans are to all-female borrowers or all-female groups.

---

## Slide 2: Missing values & data-quality issues

**Headline:** Missing data is limited, but two "missing" columns are really the answer in disguise.

**Visual:** `docs/figures/missing_values.png`

![Missing values](docs/figures/missing_values.png)

**On the slide:**

| Column | Missing | Action |
|---|---|---|
| `tags` | 25.5% | Leakage, dropped |
| `region` | 8.5% | Fill `"Unknown"` |
| `funded_time` | 7.2% | Encodes the target, dropped |
| `partner_id` | 2.0% | Fill `-1` + `has_partner` flag |
| `use`, `borrower_genders` | 0.6% | Fill empty string |
| `disbursed_time` | 0.4% | Reduced to a flag |

**Speaker notes:**
- `funded_time` is missing **exactly** when a loan wasn't funded, so using it would hand the model the answer.
- `partner_id` is missing for direct loans (no field partner); the `has_partner` flag keeps that information.
- Hidden issue: Namibia's ISO code is the string `"NA"`, which pandas reads as missing by default. We load with `keep_default_na=False` and restore it for the 8 affected rows.

---

## Slide 3: Creating the target column: `approved`

**Headline:** There is no "approved" column, so we build one: a loan counts as approved & backed when lenders cover the full amount.

**Visual:** the code snippet below, plus a simple 93% / 7% bar or donut.

**On the slide:**

```python
df["approved"] = (df["funded_amount"] >= df["loan_amount"]).astype("int8")
```

- **1 = approved & backed:** fully funded by lenders
- **0 = not approved:** expired partially funded or unfunded
- **92.8% approved / 7.2% not approved**, an imbalanced target

**Speaker notes:**
- Cross-check: `approved == 1` lines up with a non-null `funded_time` in every row except 3. That gives us confidence the definition is right.
- Those 3 inconsistent rows, plus 2 rows where `funded_amount > loan_amount`, are dropped (3 rows in total because of overlap).
- The 93/7 split means accuracy is a misleading metric. Slide 15 covers how we handle it.

---

## Slide 4: Right-censoring: the last weeks aren't failures

**Headline:** Approval appears to crash in mid-2017 only because those loans were still fundraising when the data was pulled.

**Visual:** `docs/figures/monthly_approval.png`

![Monthly approval](docs/figures/monthly_approval.png)

**On the slide:**
- Approval holds at **~90–98%** every quarter, then drops to **~35%** in Jul 2017.
- Kiva listings run ~30 days, so recent loans had no final outcome yet.
- **Fix:** drop loans posted in the last **35 days** (9,685 rows).
- After the fix: **661,517 loans, 93.4% approved**.

**Speaker notes:**
- Snapshot ends 26 Jul 2017; the cut-off is 21 Jun 2017.
- Only 51% of the dropped loans were funded at snapshot time, far below normal, which confirms they were mid-fundraise.
- Funded loans take a median of 9.6 days; 90% finish within 33 days.
- Caveat: ~5% of funded loans took more than 35 days, so a handful of loans just before the cut-off may still be labelled unfunded. On 661k rows the effect is negligible.
- The chart also shows seasonality, which comes back on Slide 8.

---

## Slide 5: Loan size & term

**Headline:** Bigger and longer loans are funded less often. Size is one of the clearest signals.

**Visual:** `docs/figures/approval_by_amount.png` (main) and `docs/figures/numeric_distributions.png` (optional)

![Approval by amount](docs/figures/approval_by_amount.png)
![Numeric distributions](docs/figures/numeric_distributions.png)

**On the slide:**
- Approval falls from **99.7%** (loans ≤ $175) to **~84–86%** (loans > $1,100).
- Median request: **$450 approved vs $1,000 not approved**.
- Median term: **12 months approved vs 14 not approved**.

**Speaker notes:**
- `loan_amount` is heavily right-skewed, so we log-transform it and cap the top and bottom 0.1% (Slide 10).
- Term clusters at 8, 14 and 20 months, matching common partner products.
- `lender_count` also differs (median 13 vs 10 lenders) but overlaps heavily. More importantly, it is only known *after* fundraising, so it is leakage (Slide 9).

---

## Slide 6: Sector & repayment schedule

**Headline:** How a loan is repaid matters more than what it's for. Bullet loans fail most.

**Visual:** `docs/figures/approval_by_sector_repayment.png`

![Sector and repayment](docs/figures/approval_by_sector_repayment.png)

**On the slide:**

| Repayment interval | Loans | Approval |
|---|---|---|
| Irregular | 257k | **97.4%** |
| Monthly | 343k | 90.9% |
| Bullet (one lump sum) | 71k | **85.3%** |
| Weekly | 602 | 100% |

- Sector range: **87–89%** (Entertainment, Housing, Transportation) up to **97–99%** (Education, Arts, Manufacturing)

**Speaker notes:**
- Bullet loans repay everything at the end, which lenders likely see as riskier.
- The largest sectors (Agriculture 92%, Food 94%, Retail 92%) sit near the overall average, so sector is a weaker signal than repayment type.
- Weekly is too small (602 loans) to draw conclusions from.

---

## Slide 7: Country

**Headline:** Where a loan comes from is one of the strongest predictors: approval ranges from 64% to over 99% by country.

**Visual:** `docs/figures/approval_by_country.png`

![Approval by country](docs/figures/approval_by_country.png)

**On the slide:**
- Lowest (countries with 1,000+ loans): **United States 64%**, Armenia 79%, Colombia 82%, El Salvador 82%
- Highest: **Turkey and Laos >99%**, Madagascar 99%, Zimbabwe and Haiti 98%
- Overall baseline: 93%

**Speaker notes:**
- Country is tangled up with **field partner** and **currency**: each country usually has a handful of partners and one currency. That's why `partner_id`, `country` and `currency` all score well in feature selection (Slide 13) and why some of them end up redundant (Slide 14).
- US loans are larger on average and are not partner-backed in the same way, which may explain their low rate.

---

## Slide 8: Borrower gender & posting time

**Headline:** All-female loans are funded 11 points more often than all-male loans, and approval dips every summer.

**Visual:** `docs/figures/approval_by_gender.png` and `docs/figures/approval_by_timing.png`

![Approval by gender](docs/figures/approval_by_gender.png)
![Approval by timing](docs/figures/approval_by_timing.png)

**On the slide:**
- **All-female 95.3%** · mixed groups 92.2% · **all-male 84.4%**
- Approval peaks **Feb–Mar (~97–98%)** and dips **Jun–Jul (~87%)**
- **93%** of loans are paid to the borrower *before* being posted on Kiva

**Speaker notes:**
- The gender gap is one of the largest single effects in the data. Gender is parsed from the `borrower_genders` string (e.g. `"female, female, male"`).
- Group loans do well partly because most groups are all-female.
- Seasonality: summer is likely when lender activity is lowest relative to supply. It motivates the posting-month and marketplace-supply features (Slide 11).
- Pre-disbursal: the field partner usually pays out first and Kiva lenders backfill. So `disbursed_time` does **not** mean "approved". Pre-disbursed loans are funded only slightly more often (93.0% vs 90.6%).

---

## Slide 9: Leakage audit: what we can't use

**Headline:** The model may only see what's known when a loan is posted. Four tempting columns fail that test.

**Visual:** none; the table is the visual.

**On the slide:**

| Column | Why it's excluded |
|---|---|
| `funded_amount` | Defines the target |
| `funded_time` | Only exists if the loan was funded |
| `lender_count` | Builds up during fundraising |
| `tags` | Added by lenders while the loan is live |
| `disbursed_time` (raw) | Can happen after funding. Only the "pre-disbursed" flag is kept |
| `id`, `date`, `country_code` | Identifiers or duplicates of other columns |

**Speaker notes:**
- Tags look predictive, but in an unexpected direction: untagged loans are approved 98% of the time vs 90–93% for tagged ones. Loans that sit on the site longer collect more tags (such as `user_favorite`). Either way, tags describe what happened *during* fundraising.
- Including any of these would inflate model scores in testing and fail in real use, where the information doesn't exist yet.

---

## Slide 10: Data cleaning pipeline

**Headline:** Seven steps take the raw 671k rows to a clean 661k-row dataset.

**Visual:** a numbered flow or funnel diagram of the steps below.

**On the slide:**
1. **Load safely:** keep Namibia's `"NA"`; parse timestamps
2. **Create target:** `approved` (Slide 3)
3. **Drop right-censored loans:** −9,685 rows (Slide 4)
4. **Drop inconsistent rows:** −3 rows
5. **Cap outliers:** loan amount to $50–$10,000; term to 3–86 months
6. **Fill missing values:** region, partner, use, gender
7. **Remove leakage columns** (Slide 9)

**→ 661,517 clean rows**

**Speaker notes:**
- Outlier capping (winsorising at the 0.1% / 99.9% percentiles) affects 456 rows for loan amount and 1,088 for term. Only the feature versions are capped; raw columns are kept.
- Missing-value fills: `region → "Unknown"`, `partner_id → -1` plus a `has_partner` flag, `use` and `borrower_genders → ""`.
- Inconsistent rows: funded amount larger than requested, or marked approved with no funding time.

---

## Slide 11: Creating new features

**Headline:** From 20 raw columns we engineer ~45 features, each tied to something the EDA showed.

**Visual:** the table below, or a grouped diagram of the feature families.

**On the slide:**

| Group | Example features | Why (from EDA) |
|---|---|---|
| Loan size | `log_loan_amount`, `log_amount_per_borrower`, `log_amount_per_month` | Bigger loans fail more |
| Relative size | `amount_vs_sector_median`, `amount_vs_country_median` | $1,000 is large in one country and normal in another |
| Borrowers | `n_borrowers`, `pct_female`, `all_female`, `is_group` | Large gender gap |
| Posting time | `post_month`, `post_hour`, `post_dayofweek` | Summer dip |
| Marketplace supply | `loans_posted_same_day`, `log_amount_posted_same_week` | Competition for lenders |
| Partner / country | `log_partner_volume`, `has_partner` | Established partners are more visible |
| Disbursal | `pre_disbursed`, `days_pre_disbursed` | Known at posting time |
| Description | `use_n_words`, keyword flags (`school`, `farm`, `water`, `solar`, …) | Content of the pitch |

**Speaker notes:**
- Example of parsing borrowers from the raw string:
  ```python
  g = df["borrower_genders"]            # e.g. "female, female, male"
  n_borrowers = g.str.count(",") + (g != "")
  pct_female  = g.str.count(r"\bfemale\b") / n_borrowers
  ```
- Other features: `is_round_amount` (multiple of $500), `term_in_months` (capped), `post_quarter`, `post_year`, `is_december`, `log_country_volume`, `use_n_chars`, `use_missing`, `usd_denominated`.
- Every feature can be computed at the moment a loan is posted. That was the rule for inclusion.

---

## Slide 12: Encoding categorical columns

**Headline:** Small categoricals get one-hot encoding; large ones get target and frequency encoding, fit only on training data.

**Visual:** the table below.

**On the slide:**

| Column | Levels | Encoding |
|---|---|---|
| `repayment_interval` | 4 | **One-hot** |
| `sector` | 15 | **One-hot** + target + frequency |
| `activity` | 163 | Target + frequency |
| `country` | 86 | Target + frequency |
| `currency` | 67 | Target + frequency |
| `partner_id` | 360 | Target + frequency |
| `region` | 11,721 | Target + frequency |

- Split **80% train / 20% test** (stratified) **before** encoding
- Result: **71 numeric features**

**Speaker notes:**
- **One-hot:** one 0/1 column per level (e.g. `repayment_interval__bullet`), 19 columns in total. Simple and interpretable, and it never uses the target. Not practical for `region`, where it would add 11k sparse columns.
- **Target encoding:** replace each level with its smoothed approval rate, `(approved_count + prior × 20) / (n + 20)`. Smoothing stops rare levels from getting extreme values. It is computed **out-of-fold (5-fold)** on the training set so a row never sees its own label, then fit on the full training set to encode the test set.
- **Frequency encoding:** replace each level with its share of training rows. It captures how common or established a partner or country is without using the target at all.
- Splitting first guarantees nothing about the test set leaks into the encoders.

---

## Slide 13: Initial feature selection

**Headline:** Partner, region and loan size relative to local norms are the strongest individual signals.

**Visual:** `docs/figures/feature_scores.png`

![Feature scores](docs/figures/feature_scores.png)

**On the slide:**

| Feature | AUC (alone) | Effect |
|---|---|---|
| `partner_id_te` | **0.77** | partner's past approval rate ↑ → approved |
| `region_te` | 0.77 | |
| `log_amount_per_borrower` | 0.76 | bigger → not approved |
| `amount_vs_sector_median` | 0.76 | bigger than sector norm → not approved |
| `country_te` | 0.74 | |
| `term_in_months` | 0.74 | longer → not approved |
| `pct_female` | 0.65 (**top mutual information**) | more female → approved |

**Speaker notes:**
- No model is used. Three statistics are computed on the training split only:
  - **Mutual information:** captures any dependence on `approved`, including non-linear.
  - **Univariate ROC-AUC:** how well one feature alone ranks approved vs not (0.5 = no signal, 1.0 = perfect). Reported as max(AUC, 1−AUC) so direction doesn't matter.
  - **Cramér's V** for raw categoricals: region 0.26, partner 0.25, country 0.23, currency 0.19, repayment 0.15, activity 0.15, sector 0.09.
- Region's Cramér's V is inflated by its 11k levels; its target-encoded AUC is the fairer measure.

---

## Slide 14: Removing redundancy & the shortlist

**Headline:** After removing duplicates and no-signal features, 28 of 71 features make the shortlist.

**Visual:** `docs/figures/feature_correlation.png`

![Feature correlation](docs/figures/feature_correlation.png)

**On the slide:**

| Tier | Rule | Count |
|---|---|---|
| 1 – strong | AUC ≥ 0.60 or MI ≥ 0.02 | **17** |
| 2 – useful | AUC ≥ 0.55 or MI ≥ 0.005 | **11** |
| 3 – weak | AUC ≥ 0.52 | 2 |
| Dropped: redundant | ρ ≥ 0.85 with a stronger feature | 8 |
| Dropped: no signal | | 33 |

**→ 28 features shortlisted (tiers 1–2)**

**Speaker notes:**
- Redundant pairs (we keep the stronger one):

  | Dropped | Kept | ρ |
  |---|---|---|
  | `log_country_volume` | `country_freq` | 1.00 |
  | `log_partner_volume` | `partner_id_freq` | 1.00 |
  | `all_female`, `n_male` | `pct_female` | 0.99 / −0.95 |
  | `post_quarter` | `post_month` | 0.97 |
  | `use_n_chars` | `use_n_words` | 0.97 |
  | `log_loan_amount` | `amount_vs_sector_median` | 0.96 |
  | `currency_te` | `country_te` | 0.89 |

- Most description keyword flags, day-of-week and several one-hot sector columns showed no standalone signal.
- Caveat: this screen looks at one feature at a time, so it misses interactions (e.g. amount × country). Tier-3 and dropped features are worth re-testing once a baseline model exists.
- Saved to `datasets/processed/selected_features.csv`, with full scores in `feature_screen.csv`.

---

## Slide 15: Handling class imbalance

**Headline:** At 14 approved loans per unapproved one, "always approve" scores 93% accuracy. We prepare three ways to correct for that.

**Visual:** `docs/figures/class_rebalancing.png`

![Class rebalancing](docs/figures/class_rebalancing.png)

**On the slide:**

| Option | Train rows | Ratio | Trade-off |
|---|---|---|---|
| Class weights | 529,213 | 14 : 1 | Keeps all data; model must support weights |
| Undersampling | 69,730 | 1 : 1 | Fast, but discards 93% of approved loans |
| Oversampling | 988,696 | 1 : 1 | Keeps all data; risk of overfitting duplicates |

- **Test set is never rebalanced**: 132,304 rows at the real 93/7 ratio
- **Evaluate with PR-AUC and recall on "not approved"**, not accuracy

**Speaker notes:**
- Training split: 494,348 approved vs 34,865 not approved.
- Class weights: `{not approved: 7.59, approved: 0.54}`, so each unapproved loan counts ~14× more in training.
- Undersampling randomly drops approved loans down to 34,865. Oversampling randomly duplicates unapproved loans up to 494,348.
- **Why not SMOTE:** most of the signal is in encoded categoricals (partner, country, region). SMOTE creates synthetic rows by interpolating between neighbours, which produces loans that couldn't exist (e.g. halfway between two partners).
- All three versions are saved to `datasets/processed/` so the modelling stage can compare them directly.

---

## Slide 16: Summary & next steps

**Headline:** The data is clean, leakage-free and shortlisted. Next comes the first model.

**Visual:** none; a two-column "learned / next" layout works well.

**On the slide:**

**What we learned**
- 93% of loans get fully funded.
- Failures concentrate in **large, long-term, bullet-repayment, all-male** loans, certain countries (US, Armenia, Colombia, El Salvador), and **summer** postings.
- **Partner** and **loan size relative to local norms** are the strongest signals.

**Next steps**
1. Baseline models (logistic regression, gradient boosting) on the 28 features, comparing the three imbalance strategies
2. Time-based check: train on 2014–16, test on 2017
3. Re-test weak features and interactions; try text embeddings of `use`

**Speaker notes:**
- Ready-to-use outputs in `datasets/processed/`: `train.parquet`, `test.parquet`, `train_undersampled.parquet`, `train_oversampled.parquet`, `class_weight.json`, `feature_screen.csv`, `selected_features.csv`.
- A time-based split is a tougher, more realistic test than the random split used so far, because the model would be used on future loans.

---

## Setup

```bash
uv sync
# download the Kaggle "Data Science for Good: Kiva Crowdfunding" CSVs into datasets/
uv run jupyter lab
```

Processed outputs are written to `datasets/processed/` (git-ignored).
