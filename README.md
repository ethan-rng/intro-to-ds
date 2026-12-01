# Who gets seen? Predicting which Kiva loans expire

Data prep for a **day-one risk score**: flag the loans likely to expire so Kiva can promote them before time runs out. Covers EDA, cleaning, feature engineering, feature screening and class rebalancing. No model has been trained yet.

| | |
|---|---|
| [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) | Exploratory and preliminary analysis |
| [`notebooks/02_cleaning_feature_engineering.ipynb`](notebooks/02_cleaning_feature_engineering.ipynb) | Target, cleaning, features, encoding, screening, rebalancing |
| [`scripts/make_slide_figures.py`](scripts/make_slide_figures.py) | Builds the slide charts below in the deck's style |

---

## 1 · Defining the target, and which loans we can trust

![Target and censoring](docs/slides/01_target_censoring.png)

- The data (671k loans, 2014–2017) has no "funded" column. We built one: **`approved = funded_amount ≥ loan_amount`**.
- **Assumption:** only full funding counts. A loan that reaches 95% still leaves the borrower short, so it's labelled expired.
- **Assumption:** loans posted in the final 35 days were still fundraising, so we dropped them (9,685 loans).
- **Result:** 661,517 loans, of which **6.6% expired (43,581 borrowers)**.

**Impact:** without the cut-off, the model would learn "new = risky" and flag every fresh loan, which is the opposite of useful on day one.

---

## 2 · Cleaning and encoding the data

![Cleaning and encoding](docs/slides/02_data_prep.png)

- **Duplicates:** we checked exact rows, loan IDs, and loans identical in every field except ID, and found **none**. We did remove **8 duplicate features**: pairs that moved together (correlation ≥ 0.85), keeping the stronger one.
- **Cleaning:** fixed Namibia's code ("NA" was read as missing), dropped 9,685 still-fundraising loans and 3 contradictory rows, capped extreme amounts and terms, and filled missing region and partner values.
- **Encoding:** small categories get **one-hot** encoding (one 0/1 column per value). Large ones like partner (360) and region (11,721) get **target encoding**, where each value becomes its smoothed past funded rate.
- **Assumption:** we split 80/20 *before* encoding, and target encoding is computed out-of-fold, so no loan ever sees its own outcome.

**Impact:** the model trains on clean, honest data. No double-counted loans, no future information, and partner history condensed into one number Kiva can also track on a partner dashboard.

---

## 3 · Building day-one features

![Feature families](docs/slides/03_feature_families.png)

| New feature | How we built it | Assumption |
|---|---|---|
| Amount vs. sector / country norm | loan ÷ median loan in its sector or country | Lenders judge size against local norms |
| Amount per borrower / per month | log(amount ÷ borrowers), log(amount ÷ term) | Lenders weigh exposure per person and per month |
| Gender mix | parsed `"female, female, male"` → count, % female | The borrowers listed are who lenders see |
| Partner / region track record | smoothed past funded rate, computed out-of-fold | Past performance carries forward; new partners start at the average |
| Pre-disbursed, posting month / hour | from timestamps | Known when the loan goes live |

- **Excluded as leakage:** `lender_count`, `tags`, `funded_time`, `funded_amount`. None of them exist until after a loan is posted.

**Impact:** every feature is available the moment a loan is submitted, so the score works on day one. Size and length are things a partner can still change.

---

## 4 · What drives expiry

![Effect sizes](docs/slides/04_effect_sizes.png)

- Amount over $1,000, term over 14 months, and all-male borrowers each cut the funded rate by **~10 points**. That roughly **triples** the expiry rate, from 4% to 14%.
- Bullet repayment costs 8 points. Posting in Jun–Jul costs 4.
- Failures are concentrated: **25 of 366 partners account for 64%** of expiries.

**Impact:** the biggest levers (amount, length, repayment schedule) are set by the partner at submission, so advice can change outcomes. Gender can't be changed, so promotion has to make up the gap.

---

## 5 · Risks compound

![Compounding](docs/slides/05_compounding.png)

- Loans of **$250 or less are funded ~99% of the time** whatever the borrower or terms.
- Above $2,000 the gaps open up: all-male **69%** vs all-female 89%, bullet **59%** vs irregular 94%, terms over 20 months **74%** vs 98% for 8 months or less.

**Impact:** "big **and** male / bullet / long" is where loans die, so guidance can be targeted, e.g. a $2,000 loan over 8 months funds like a small one. This is also why we plan tree-based models, which pick up these interactions.

---

## 6 · Many expired loans were close

![Near misses](docs/slides/06_near_misses.png)

- Only **3%** of expired loans raised nothing. The median one reached **50%** of its target.
- **18%** reached 75% or more, with a median gap of just **$175**.
- Topping those up would cost about **$545k a year** and fund about **2,300 more borrowers a year**.

**Impact:** many expiries come down to visibility, not lender interest. Front-page placement or matching in the final days is the cheapest fix, which supports promoting flagged loans.

---

## 7 · The feature shortlist

![Top features](docs/slides/07_top_features.png)

- We scored all 71 features on how well each one, by itself, separates funded from expired loans, using the training set only.
- After dropping duplicate features (slide 2) and features with no signal, **28 made the shortlist**.
- **Assumption:** the screen scores one feature at a time. Combinations (slide 5) get re-tested once a model exists.

**Impact:** partner track record and relative loan size top the list. Both point to actions Kiva can take: partner coaching and size guidance.

---

## 8 · Handling class imbalance

![Class imbalance](docs/slides/08_class_imbalance.png)

- We split the 661,517 loans **80 / 20** before anything else. The model learns from the **training set (529k)**. The **test set (132k) is held out** and used once to measure real-world performance. It's smaller by design: 20% still holds 8,716 expired loans, enough to measure recall to about ±1 point.
- With **14 funded loans per expired one**, a model learns that "funded" is almost always right and stops looking for expiries.
- To push it back toward expiries we built three training options: **class weights** (each expired loan counts ~14×), an **undersampled** 1:1 copy (70k rows), and an **oversampled** 1:1 copy (989k rows). We'll compare all three.
- The test set stays at the **real 14 : 1 ratio**, so results reflect what Kiva would actually see.

**Impact:** a missed expiry (a borrower gets nothing) costs more than a false alarm (one loan gets extra promotion), so training is tilted toward catching expiries.

---

## 9 · Measuring success: the confusion matrix

![Confusion matrix](docs/slides/09_confusion_matrix.png)

- **Accuracy is misleading here.** "Always predict funded" scores **93%** while catching **zero** expiries. The 4-question rule scores only 80% but finds over half of them.
- So we read every model through its **confusion matrix** and judge it on the expired class:
  - **Recall** = expiries caught ÷ all expiries. Our **main metric**, because every miss is a borrower who gets nothing.
  - **Precision** = expiries caught ÷ loans flagged. Keeps false alarms in check, since every flag uses up a promotion slot.
  - **F1** combines the two into one number for comparing models.
- **Plan:** use class weights / resampling to raise recall, then pick each model's **probability threshold** on validation data. A lower threshold catches more expiries but adds false alarms.

**Impact:** the metric matches the decision. Kiva can choose how many loans it can afford to promote (precision) and see how many failures that prevents (recall).

---

## 10 · The 4-question rule: a baseline Kiva can use today

![Risk flags](docs/slides/10_risk_flags.png)

- Four yes/no questions at submission: amount > $1,000? all-male? bullet repayment? term > 14 months?
- Loans with **2+ yeses** are **21% of loans but 54% of expiries** (recall 54%, precision 17%).
- No model needed. It came straight from the EDA (slides 4–5).

**Impact:** Kiva could start promoting flagged loans today. It also gives the models a concrete target: catch more than **54% of expiries while flagging the same 21% of loans**.

---

## 11 · Next steps: models that have to beat the rule

![Next steps](docs/slides/11_next_steps.png)

| Model | How it improves on the rule | Settings we'll tune |
|---|---|---|
| Logistic regression | Learns a weight for each flag instead of 1 point each, plus 24 more features | regularisation `C`, L1 vs L2, class weights |
| Decision tree | Learns its own cut-offs (is $1,000 the right line?) and combinations | max depth, min samples per leaf |
| Random forest | Averages many trees, so it's more stable than one tree | number of trees, max depth, features per split |
| Gradient boosting | Adds trees one at a time, each fixing the last one's mistakes | number of trees, learning rate, max depth |
| SVM | Finds the widest-margin boundary between funded and expired | `C`, kernel (linear vs RBF); trained on the 70k undersampled set for speed |
| Basic neural network (MLP) | Learns non-linear patterns; hardest to explain | hidden layer sizes, regularisation, learning rate |

- **Regression:** predict the **% of its target** a loan will raise, to find near-misses (slide 6).
- **K-means clustering:** group partners by loan size, term and repayment mix, so coaching fits each group.
- **Validation:** 5-fold cross-validation on the training set to tune settings, then **one** final confusion matrix on the held-out test set.

**Impact:** we keep a model only if it beats the rule's 54% recall at the same 21% flag rate. Among models that pass, the simplest one wins, because partners need advice they can act on.

---

### Setup

```bash
uv sync
# put the Kaggle "Data Science for Good: Kiva Crowdfunding" CSVs in datasets/
uv run jupyter lab                         # run 01 then 02
uv run python scripts/make_slide_figures.py
```

Charts use the **Figtree** font (bundled in `assets/fonts/`, SIL Open Font License).
