# Kiva Loans: Reducing the chance a loan request goes unfunded

We take the perspective of **Kiva, the platform**. Every loan that expires unfunded is a borrower who doesn't get capital, a field partner who has usually already paid out the money and now absorbs the shortfall, and a lender marketplace that worked less well than it could have. This project uses 671k historical loans to understand **which loans go unfunded, why, and what the site can do about it**, and prepares the data for a model that flags at-risk loans when they are posted.

No model is trained yet. This stage covers EDA, preliminary analysis, cleaning, feature engineering, feature screening and class rebalancing.

| Notebook | What it covers |
|---|---|
| [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) | Dataset overview, missing values, target definition, right-censoring, distributions, approval by segment, leakage audit, **deeper analysis** (near-misses, partner/country concentration, interactions, risk flags, funding speed, marketplace supply, poverty, effect sizes) |
| [`notebooks/02_cleaning_feature_engineering.ipynb`](notebooks/02_cleaning_feature_engineering.ipynb) | Target creation, cleaning, feature engineering, encoding, feature screening, train/test split, rebalancing |

# Slide deck

Every slide uses the same layout:
- **Headline:** the one-sentence takeaway (slide title / subtitle)
- **Visual:** the chart to put on the slide (in [`docs/figures/`](docs/figures))
- **On the slide:** bullets / tables for the slide itself
- **Speaker notes:** supporting detail to say out loud
- **Why it matters for Kiva:** the implication for reducing unfunded loans

| # | Slide | Part |
|---|---|---|
| 1 | The problem: why unfunded loans matter | Context |
| 2 | The dataset as a whole | Context |
| 3 | Missing values & data quality | Context |
| 4 | Creating the target column: `approved` | Context |
| 5 | Right-censoring: recent loans aren't failures | Context |
| 6 | Loan size & term | EDA |
| 7 | Sector & repayment schedule | EDA |
| 8 | Country | EDA |
| 9 | Borrower gender & group loans | EDA |
| 10 | Timing, seasonality & marketplace supply | EDA |
| 11 | Near-misses: most failures are a "last mile" problem | Preliminary analysis |
| 12 | Concentration: a few partners & countries drive most failures | Preliminary analysis |
| 13 | Risk factors compound | Preliminary analysis |
| 14 | Four flags at submission identify the high-risk loans | Preliminary analysis |
| 15 | Funding speed: close calls are visible early | Preliminary analysis |
| 16 | Poverty & mission | Preliminary analysis |
| 17 | Effect sizes: what moves approval most | Preliminary analysis |
| 18 | Leakage audit: what we can't use | Data preparation |
| 19 | Data cleaning pipeline | Data preparation |
| 20 | Creating new features | Data preparation |
| 21 | Encoding categorical columns | Data preparation |
| 22 | Initial feature selection | Data preparation |
| 23 | Removing redundancy & the shortlist | Data preparation |
| 24 | Handling class imbalance | Data preparation |
| 25 | Modelling plan: models & parameters | Next steps |
| 26 | Evaluation plan & how Kiva would use the model | Next steps |
| 27 | Summary & recommendations | Wrap-up |

---

# Part 1: Context

## Slide 1: The problem: why unfunded loans matter

**Headline:** 1 in 15 Kiva loans expires unfunded, a $34M shortfall over 3.5 years. We want to predict and prevent those failures.

**Visual:** `docs/figures/problem_overview.png`

![Problem overview](docs/figures/problem_overview.png)

**On the slide:**
- **6.6%** of loans with a known outcome expired unfunded (**43,581 loans**)
- Total shortfall: **$34.0M** (median **$450** per loan)
- **93%** of loans are paid to the borrower *before* appearing on Kiva, so the field partner fronts the money
- **Goal:** identify at-risk loans **at posting time** and act before they expire

**Speaker notes:**
- How Kiva works: a field partner (microfinance institution) makes a loan locally, often pays it out first, then posts it on Kiva. Lenders contribute $25+ each over a ~30-day window. If the full amount isn't raised, the loan expires and lenders are refunded.
- We're asking two questions: (1) what distinguishes loans that fail? (2) which of those factors can the site influence?
- "Approved & backed" in this project means **fully funded by lenders**.

**Why it matters for Kiva:**
- **Borrowers:** an unfunded loan may mean no capital, or capital at worse terms.
- **Field partners:** they carry the shortfall on pre-disbursed loans. Repeated failures strain the partners Kiva depends on.
- **Platform:** fewer failures mean more impact per lender dollar and a healthier marketplace. Every percentage point of approval is ~1,900 more funded loans per year.

---

## Slide 2: The dataset as a whole

**Headline:** 671k loans across 87 countries, 2014–2017. $565M requested, 93% of it funded.

**Visual:** `docs/figures/dataset_overview.png`

![Dataset overview](docs/figures/dataset_overview.png)

**On the slide:**

| | |
|---|---|
| Rows × columns | **671,205 loans × 20 columns** |
| Time span | **Jan 2014 → Jul 2017** (3.5 years) |
| Money | **$565M requested**, $528M funded |
| Coverage | **87 countries**, 67 currencies, **366 field partners** |
| Categories | 15 sectors, 163 activities |
| Typical loan | **$500** median, **13 months**, **13 lenders** |

- Top sectors: Agriculture 27%, Food 20%, Retail 19%
- Top countries: Philippines 24% of loans, then Kenya, El Salvador, Cambodia, Pakistan
- **80%** of borrowers are women; 73% of loans go to all-female borrowers or groups

**Speaker notes:**
- Source: Kaggle *Data Science for Good: Kiva Crowdfunding*, `kiva_loans.csv`. One row = one loan.
- 14 text/categorical, 4 float and 2 integer columns; 3 timestamps (`posted_time`, `disbursed_time`, `funded_time`) parsed from text. ~276 MB in memory.
- No duplicate rows or duplicate loan IDs.
- Loan amount is very right-skewed: IQR $275–$1,000, max $100,000.
- 12,695 distinct region names, so region is extremely high-cardinality (relevant for encoding, Slide 21).
- Supplementary file `kiva_mpi_region_locations.csv` gives a regional poverty index (MPI), used on Slide 16.

**Why it matters for Kiva:**
- 3.5 years of history across every major market is enough to learn stable patterns and to test whether they hold over time.
- Kiva's portfolio is concentrated: the Philippines alone is a quarter of loans. Any intervention has to work for the big markets and not just average them away.

---

## Slide 3: Missing values & data quality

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
- `funded_time` is missing **exactly** when a loan wasn't funded, so using it would hand a model the answer.
- `partner_id` is missing for direct loans without a field partner; the `has_partner` flag keeps that signal.
- Hidden issue: Namibia's ISO code is the string `"NA"`, which pandas reads as missing by default. We load with `keep_default_na=False` and restore it (8 rows).
- `region` missing for 8.5%. Region names are also inconsistent free text, another reason to prefer partner/country-level features.

**Why it matters for Kiva:**
- The core loan fields (amount, term, sector, country, repayment) are **complete**. These are what a borrower or partner fills in at submission, so a risk score can always be computed.
- Inconsistent region naming is a data-entry issue Kiva could fix upstream with a dropdown, which would make region-level insights reliable.

---

## Slide 4: Creating the target column: `approved`

**Headline:** There's no "approved" column, so we build one: a loan counts as approved & backed when lenders cover the full amount.

**Visual:** the code snippet below, plus `docs/figures/target_balance.png`

![Target balance](docs/figures/target_balance.png)

**On the slide:**

```python
df["approved"] = (df["funded_amount"] >= df["loan_amount"]).astype("int8")
```

- **1 = approved & backed:** fully funded by lenders
- **0 = not approved:** expired partially funded or unfunded
- Raw split: **92.8% approved / 7.2% not approved**

**Speaker notes:**
- Cross-check: `approved == 1` lines up with a non-null `funded_time` in every row except 3. The definition is consistent.
- Those 3 rows, plus 2 rows where `funded_amount > loan_amount`, are dropped (3 rows in total because of overlap).
- The 93/7 split makes accuracy misleading: "always approved" scores 93%. Slide 24 covers how we handle it.

**Why it matters for Kiva:**
- This is the exact outcome Kiva wants to move. A loan that raises 95% still fails the borrower, so the target is "fully funded", not "mostly funded".
- Because failures are rare, the value of a model lies in **finding the 7%**, not in overall accuracy.

---

## Slide 5: Right-censoring: recent loans aren't failures

**Headline:** Approval appears to crash in mid-2017 only because those loans were still fundraising when the data was pulled.

**Visual:** `docs/figures/monthly_approval.png`

![Monthly approval](docs/figures/monthly_approval.png)

**On the slide:**
- Approval holds at **~90–98%** each quarter, then drops to **~35%** in Jul 2017
- Listings run ~30 days, so recent loans had no final outcome yet
- **Fix:** drop loans posted in the last **35 days** (9,685 rows)
- After the fix: **661,517 loans, 93.4% approved**

**Speaker notes:**
- Snapshot ends 26 Jul 2017; the cut-off is 21 Jun 2017.
- Only 51% of the dropped loans were funded at snapshot time, far below normal, which confirms they were mid-fundraise.
- Funded loans take a median of 9.6 days; 90% finish within 33 days.
- Caveat: ~5% of funded loans took more than 35 days, so a handful just before the cut-off may still be labelled unfunded. The effect on 661k rows is negligible.
- The chart also shows a recurring mid-year dip (Slide 10).

**Why it matters for Kiva:**
- Without this fix a model would learn that "recent = risky" and over-flag every new loan.
- It also matters in production: a loan's risk should be judged **while it is live**. Funding progress at day 10–15 is a strong extra signal (Slide 15).

---

# Part 2: Exploratory data analysis

## Slide 6: Loan size & term

**Headline:** Bigger and longer loans fail more often. Loan size is the clearest single lever.

**Visual:** `docs/figures/approval_by_amount.png` (main), `docs/figures/numeric_distributions.png` (backup)

![Approval by amount](docs/figures/approval_by_amount.png)
![Numeric distributions](docs/figures/numeric_distributions.png)

**On the slide:**
- Approval falls from **99.7%** (≤ $175) to **~84–86%** (> $1,100)
- Median request: **$450 approved vs $1,000 unfunded**
- Median term: **12 months approved vs 14 unfunded**
- Loans > $1,000: **85.5%** approved vs **95.7%** for smaller loans

**Speaker notes:**
- The decline is smooth and monotonic. There's no threshold where things suddenly break, so each extra dollar adds risk.
- Amount is very right-skewed; we log-transform it and cap the extreme 0.1% for features.
- Term clusters at 8, 14 and 20 months, matching common partner products. Terms over 14 months: 85.8% approved vs 95.7%.
- `lender_count` also differs (median 13 vs 10) but overlaps heavily and is only known after fundraising, so it is leakage (Slide 18).

**Why it matters for Kiva:**
- Amount and term are **chosen at submission**, which makes them the most actionable variables in the dataset.
- Kiva could show partners the estimated funding probability as they set the amount, suggest splitting large requests, or post a first tranche and a follow-on.
- Lenders appear to weigh total exposure and how long their money is locked up. Shorter terms or partial early repayment could be promoted for larger loans.

---

## Slide 7: Sector & repayment schedule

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

- Sector range: **87–89%** (Entertainment, Housing, Transportation) to **97–99%** (Education, Arts, Manufacturing)

**Speaker notes:**
- Bullet loans repay everything at the end, which lenders likely see as riskier. Bullet is common in agriculture (repay after harvest).
- Irregular repayment is concentrated in the Philippines and other high-approval partners, so part of its advantage is a country/partner effect. The interaction chart (Slide 13) shows the bullet penalty holds within loan sizes.
- The biggest sectors (Agriculture 92%, Food 94%, Retail 92%) sit near the average, so sector is a weaker signal than repayment type.
- Weekly (602 loans) is too small to draw conclusions from.

**Why it matters for Kiva:**
- Repayment schedule is set by the partner's product design. Kiva can share evidence with partners that bullet structures, especially on large loans (59% approved above $2k), are hard to fund.
- The loan page could explain *why* a bullet schedule makes sense (e.g. "repays after the harvest") to address lender hesitancy.
- Housing and Transportation are among the hardest sectors. These are often large, long-term loans, so curated lender campaigns could target them.

---

## Slide 8: Country

**Headline:** Approval ranges from 64% to over 99% depending on country. Middle-income Latin American markets struggle most.

**Visual:** `docs/figures/approval_by_country.png`

![Approval by country](docs/figures/approval_by_country.png)

**On the slide:**
- Lowest (1,000+ loans): **United States 64%**, Armenia 79%, Colombia 82%, El Salvador 82%, Myanmar 84%
- Highest: **Turkey & Laos > 99%**, Madagascar 99%, Zimbabwe & Haiti 98%
- Baseline: 93%

**Speaker notes:**
- Country is entangled with **field partner** and **currency**: each country usually has a few partners and one currency. That's why partner, country and currency all score highly in feature selection and partly overlap (Slides 22–23).
- Low-approval countries tend to have larger average loans: US loans are direct, not partner-backed, and much bigger.
- Philippines has 159k loans at 98.4%. Its size pulls the overall average up and hides problems elsewhere.

**Why it matters for Kiva:**
- Country-level approval tells Kiva **where to focus** lender acquisition and marketing. A "Latin America spotlight" campaign or matching fund would target the biggest gaps.
- For Kiva US specifically, a 64% approval rate signals a product–market fit problem worth its own investigation.
- Absolute numbers matter more than rates for impact; Slide 12 shows where the most unfunded loans are.

---

## Slide 9: Borrower gender & group loans

**Headline:** All-male loans are funded 11 points less often than all-female loans, the largest borrower-level effect in the data.

**Visual:** `docs/figures/approval_by_gender.png`

![Approval by gender](docs/figures/approval_by_gender.png)

**On the slide:**
- **All-female 95.3%** · mixed groups 92.2% · **all-male 84.4%**
- Failure rate: **4.7%** for all-female vs **15.6%** for all-male, more than 3×
- Group loans: 94.2% vs 93.3% for individual loans

**Speaker notes:**
- Gender is parsed from the `borrower_genders` string (e.g. `"female, female, male"`).
- The gap grows with loan size: for loans over $2,000, all-female 89% vs all-male 69% (Slide 13).
- Group loans do slightly better, mostly because groups are mostly female.
- This reflects lender preferences on the platform. It says nothing about creditworthiness. Male borrowers are not riskier repayers in this data; we don't observe repayment.

**Why it matters for Kiva:**
- Lender preference is creating an **equity gap**: men, who are 20% of borrowers, have a much harder time getting funded, especially for larger loans.
- Kiva can counter this deliberately: show male-borrower loans in featured slots, frame stories around the business rather than the borrower, or support them with matching funds.
- A model must **not** be used to deprioritise male borrowers. It should flag them for extra support. Slide 26 covers this.

---

## Slide 10: Timing, seasonality & marketplace supply

**Headline:** Approval dips every summer. The bottleneck is lender activity, not too many listings.

**Visual:** `docs/figures/approval_by_timing.png` and `docs/figures/supply_vs_approval.png`

![Approval by timing](docs/figures/approval_by_timing.png)
![Supply vs approval](docs/figures/supply_vs_approval.png)

**On the slide:**
- Approval peaks **Feb–Mar (~97–98%)** and dips **Jun–Jul (~87%)**
- Posting in Jun–Jul: **90.1%** approved vs **94.1%** otherwise
- Busier weeks are funded **more**, not less: 92.2% in the quietest weeks vs **94.9%** in the busiest (ρ = +0.16)
- **93%** of loans are pre-disbursed by the partner before posting

**Speaker notes:**
- We expected that more listings would compete for a fixed pool of lender money (crowding out). The data shows the opposite: lender money rises in the same weeks demand does, likely during campaigns and holidays.
- So the summer dip is a **lender-side** slowdown (holidays, less engagement), not oversupply.
- Pre-disbursed loans are funded slightly more often (93.0% vs 90.6%). `disbursed_time` does **not** signal approval, because the partner pays out first and Kiva lenders backfill.
- Day-of-week effects are small. Hour of posting does correlate with approval (univariate AUC 0.60), but it most likely stands in for the partner's time zone, and therefore country, rather than being a real timing effect.

**Why it matters for Kiva:**
- Holding back listings wouldn't help. Kiva should **boost lender demand in Jun–Jul** with summer matching campaigns, re-engagement emails and lending-credit promotions.
- Summer failures hit partners who have already paid out, so this is when they most need Kiva's support.

---

# Part 3: Preliminary analysis

## Slide 11: Near-misses: most failures are a "last mile" problem

**Headline:** Only 3% of unfunded loans raised nothing. The typical one got halfway, and $1.9M would have rescued every loan that reached 75%.

**Visual:** `docs/figures/near_misses.png`

![Near misses](docs/figures/near_misses.png)

**On the slide:**

| Unfunded loans that raised… | Loans | Share of unfunded | Total gap | Median gap |
|---|---|---|---|---|
| ≥ 50% of target | 22,557 | 52% | $9.2M | $300 |
| ≥ 75% of target | 7,929 | 18% | **$1.9M** | **$175** |
| ≥ 90% of target | 1,516 | 3.5% | $163k | $75 |

- Raised $0: only **3.1%**
- Median unfunded loan raised **50%** of its target

**Speaker notes:**
- Total shortfall across all 43,581 unfunded loans: $34.0M; the median gap is $450.
- $1.9M over 3.5 years is **~$540k/year** to fully fund every loan that reached 75%, rescuing ~2,300 loans a year.
- These loans already convinced many lenders. They ran out of time, not interest.
- Note: `funded_amount` is used here for analysis only. It is never a model feature (leakage).

**Why it matters for Kiva:**
- This is the **highest-ROI intervention** in the analysis. A matching fund that tops up loans reaching 75–90% in their final days could cut failures by up to 18% at modest cost.
- Product ideas: an "almost funded" homepage section, "X hours left, $Y to go" emails to past lenders, and default lending credit targeting near-miss loans.
- Supports the case for **live risk scoring**: a loan's progress mid-campaign is visible and actionable.

---

## Slide 12: Concentration: a few partners & countries drive most failures

**Headline:** 10 field partners account for 40% of unfunded loans, and 5 countries for 46%.

**Visual:** `docs/figures/unfunded_by_country.png` and `docs/figures/partner_concentration.png`

![Unfunded by country](docs/figures/unfunded_by_country.png)
![Partner concentration](docs/figures/partner_concentration.png)

**On the slide:**
- **Top 10 partners = 40%** of unfunded loans; **top 25 = 64%** (of 366)
- Top countries by **number** unfunded:

| Country | Unfunded | Approval | Share of all unfunded |
|---|---|---|---|
| El Salvador | 6,735 | 82.8% | **15.5%** |
| Kenya | 4,772 | 93.6% | 10.9% |
| Colombia | 3,670 | 83.0% | 8.4% |
| Philippines | 2,534 | 98.4% | 5.8% |
| Uganda | 2,191 | 89.2% | 5.0% |

- Of 183 partners with 200+ loans: **23 below 85%** approval, **53 at 99%+**

**Speaker notes:**
- Rates and counts tell different stories. Kenya and the Philippines have good rates but contribute many failures because they're so large. El Salvador and Colombia combine high volume with low rates.
- United States (2,141 unfunded, 64.5%), Tajikistan, Armenia and Pakistan round out the top 9.
- Most large partners are near-perfect (53 of 183 at 99%+), while a tail of 23 sits below 85%.

**Why it matters for Kiva:**
- Kiva doesn't need a platform-wide fix. **Working closely with ~25 partners addresses two thirds of the problem.**
- Partner-level actions: coaching on loan size and repayment structure, help writing better loan pages, a dedicated relationship manager, or partner-specific matching funds.
- Partner approval rate should be a **monitored KPI**. A partner trending down is an early warning before failures pile up.

---

## Slide 13: Risk factors compound

**Headline:** A small loan gets funded almost regardless. As loans grow, the penalties for all-male borrowers, bullet repayment and long terms multiply.

**Visual:** `docs/figures/interactions.png`

![Interactions](docs/figures/interactions.png)

**On the slide:**
- **≤ $250:** 98–100% approved in almost every combination
- **> $2,000:**
  - all-female **89%** vs all-male **69%**
  - irregular **94%** vs bullet **59%**
  - term ≤ 8 months **98%** vs > 20 months **74%**

**Speaker notes:**
- Each heatmap shows approval by loan-amount band (columns) and a second factor (rows).
- Short-term loans (≤ 8 months) stay at 98%+ at *any* size. Lenders seem to accept big loans if repayment is fast.
- Irregular repayment holds at 94% even for > $2k. Combined with Slide 7, irregular-schedule partners have found a format lenders trust.
- These interactions are why a tree-based model (which captures interactions natively) is planned over a purely linear one (Slide 25).

**Why it matters for Kiva:**
- **Loan size is the multiplier.** The most effective advice to partners is targeted: "for male borrowers or bullet loans, keep requests under $1,000 or shorten the term".
- The term finding gives a concrete design lever: a $2,000 loan over 8 months funds at 98%, the same amount over 20+ months at 74%.
- Guidance at submission should be **combination-aware**. Generic advice like "smaller loans fund better" misses where the real risk is.

---

## Slide 14: Four flags at submission identify the high-risk loans

**Headline:** Four simple yes/no checks, visible when a loan is submitted, put 54% of failures into one fifth of loans.

**Visual:** `docs/figures/risk_flags.png`

![Risk flags](docs/figures/risk_flags.png)

**On the slide:**
- Flags: **amount > $1,000 · all-male · bullet repayment · term > 14 months**

| Flags | Share of loans | Approval | Share of unfunded |
|---|---|---|---|
| 0 | 51% | **98.0%** | 16% |
| 1 | 28% | 93.1% | 30% |
| 2 | 15% | 87.1% | 29% |
| 3 | 6% | 74.2% | 22% |
| 4 | 0.3% | **35.4%** | 3% |

- **2+ flags:** 21% of loans → **54% of unfunded loans**

**Speaker notes:**
- This isn't a model, just a count of four conditions taken straight from the EDA. Each flag alone drops approval to ~85–86%.
- Approval falls steeply with each extra flag: 98% → 93% → 87% → 74% → 35%.
- This sets a **baseline any model must beat**: "flag 2+ loans" catches 54% of failures while reviewing 21% of loans.

**Why it matters for Kiva:**
- Kiva could deploy this **tomorrow**, before any machine learning: flag 2+ loans for extra promotion, show partners a warning at submission, or route them to matching funds.
- It makes the model's value concrete. If a model catches 70% of failures in the same 21% of loans, that's ~7,000 more at-risk loans identified over the period.

---

## Slide 15: Funding speed: close calls are visible early

**Headline:** 1 in 5 funded loans needed 25+ days, so slow early progress flags trouble in time to act.

**Visual:** `docs/figures/funding_speed.png`

![Funding speed](docs/figures/funding_speed.png)

**On the slide:**

| Loan amount | Median days to fund | 90th percentile |
|---|---|---|
| ≤ $250 | **6** | 18 |
| $250–500 | 10 | 32 |
| $500–1k | 13 | 34 |
| $1k–2k | **16** | 35 |
| > $2k | 14 | 35 |

- **22.5%** of funded loans took 25+ days (close calls)

**Speaker notes:**
- Days-to-fund is measured on funded loans only.
- Larger loans take 2–3× longer even when they succeed. The 90th percentile for anything over $250 sits right at the ~30-day expiry, so many "successes" nearly failed.
- Close calls and near-misses (Slide 11) are the same population: loans that attract interest but slowly.
- Days-to-fund is *not* a feature for the at-posting model (it's an outcome), but it motivates a second, **in-flight** model.

**Why it matters for Kiva:**
- Kiva can watch funding velocity: a loan below its expected trajectory at day 10–15 has two weeks left for intervention, which is enough time to promote it, email lenders or apply matching.
- This suggests a two-stage system: a **posting-time score** for partner guidance and an **in-flight score** for marketplace promotion.

---

## Slide 16: Poverty & mission

**Headline:** Lenders don't avoid the poorest countries. Unfunded loans cluster in middle-income markets with larger loans.

**Visual:** `docs/figures/poverty_vs_approval.png`

![Poverty vs approval](docs/figures/poverty_vs_approval.png)

**On the slide:**
- Country poverty (MPI) vs approval: **weak positive** relationship (ρ = +0.12, 39 countries)
- Poorest quarter of countries: **94% average approval** (Madagascar 99.8%, Liberia 99.6%, Burkina Faso 99.1%)
- Lowest approval: **El Salvador & Colombia (83%)**, among the *least* poor countries in the data
- Exception: **Uganda** is both poor and below average (89%)

**Speaker notes:**
- MPI = Multidimensional Poverty Index from `kiva_mpi_region_locations.csv`, averaged per country (higher = poorer). Only the 39 countries with 500+ loans *and* MPI data are shown; some low-approval countries (US, Armenia) have no MPI and are missing.
- Poorest-quarter range is 89% (Uganda) to 99.8% (Madagascar), so the pattern isn't uniform.
- The relationship is weak, and country-level averaging hides within-country variation. Treat it as directional.
- Mechanism: middle-income countries have larger loans (Slide 6), and size drives approval, not poverty itself.

**Why it matters for Kiva:**
- Good news for the mission: lenders aren't skipping the poorest borrowers.
- It also warns against naive optimisation. If Kiva simply promoted "likely-to-fund" loans, it would push lender money toward already-successful markets. A risk score must be used to **help borderline loans**, not bury them.
- Poverty could be a tie-breaker in where matching funds go: rescue near-miss loans in poorer regions first.

---

## Slide 17: Effect sizes: what moves approval most

**Headline:** Five borrower-facing factors each shift approval by 7–10 points on a 93% baseline, roughly tripling or halving the failure rate.

**Visual:** `docs/figures/effect_sizes.png`

![Effect sizes](docs/figures/effect_sizes.png)

**On the slide:**

| Comparison | Group | Rest | Difference |
|---|---|---|---|
| All-male vs rest | 85.3% | 95.5% | **−10.3 pts** |
| Amount > $1,000 vs ≤ | 85.5% | 95.7% | **−10.2 pts** |
| Term > 14 months vs ≤ | 85.8% | 95.7% | **−9.9 pts** |
| Bullet vs other repayment | 86.1% | 94.3% | −8.2 pts |
| Posted Jun–Jul vs rest | 90.1% | 94.1% | −3.9 pts |
| Group vs individual | 94.2% | 93.3% | +0.9 pts |
| Pre-disbursed vs not | 93.6% | 91.1% | +2.5 pts |
| Irregular vs other repayment | 97.7% | 90.7% | **+7.0 pts** |
| All-female vs rest | 95.9% | 86.9% | **+9.0 pts** |

**Speaker notes:**
- All 95% confidence intervals are ±0.1–0.3 points. With 660k loans, every difference is statistically certain; the question is practical size.
- A 10-point drop from ~96% to ~86% means the failure rate goes from ~4% to ~14%, about 3.5×.
- These are raw, one-at-a-time differences and overlap (e.g. large loans are often long-term). A model will separate their individual contributions.

**Why it matters for Kiva:**
- It ranks the levers. **Amount, term and repayment structure are set by the partner** and are the top controllable factors. Gender is not controllable, but promotion can compensate for it.
- Seasonality (−4 pts) is smaller but **entirely in Kiva's control** through lender campaigns.

---

# Part 4: Data preparation

## Slide 18: Leakage audit: what we can't use

**Headline:** A model may only see what's known when a loan is posted. Five tempting columns fail that test.

**Visual:** the table.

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
- Tags look predictive, but in an unexpected direction: untagged loans are approved 98% of the time vs 90–93% for tagged ones. Slow loans sit on the site longer and collect more tags (such as `user_favorite`).
- Including these would produce excellent test scores and a useless model, because the information doesn't exist when the decision is needed.

**Why it matters for Kiva:**
- The model's job is to help **before** a loan fails. Anything that only exists afterwards is useless for prevention.
- Some excluded fields (lender count, funding progress) are legitimate inputs for the **in-flight** model (Slide 15). The two models simply use different information.

---

## Slide 19: Data cleaning pipeline

**Headline:** Seven steps take the raw 671k rows to a clean 661k-row dataset.

**Visual:** `docs/figures/cleaning_funnel.png`

![Cleaning funnel](docs/figures/cleaning_funnel.png)

**On the slide:**
1. **Load safely:** keep Namibia's `"NA"`; parse timestamps
2. **Create target:** `approved` (Slide 4)
3. **Drop right-censored loans:** −9,685 rows (Slide 5)
4. **Drop inconsistent rows:** −3 rows
5. **Cap outliers:** amount to $50–$10,000; term to 3–86 months
6. **Fill missing values:** region, partner, use, gender
7. **Remove leakage columns** (Slide 18)

**→ 661,517 clean rows, 93.4% approved**

**Speaker notes:**
- Capping (winsorising at the 0.1% / 99.9% percentiles) affects 456 rows for amount and 1,088 for term. Only the feature versions are capped; raw columns are kept.
- Fills: `region → "Unknown"`, `partner_id → -1` + `has_partner`, `use` and `borrower_genders → ""`.
- Inconsistent rows: funded more than requested, or approved with no funding time.

**Why it matters for Kiva:**
- Each step protects a decision the model will make. Censoring would over-flag new loans; outliers would distort size effects; the Namibia bug would silently drop a country.
- The pipeline is scripted and repeatable, so it can run on new loans in production.

---

## Slide 20: Creating new features

**Headline:** From 20 raw columns we engineer ~45 features, each tied to an EDA finding and all available at posting time.

**Visual:** `docs/figures/feature_families.png` (best single-feature AUC in each family)

![Feature families](docs/figures/feature_families.png)

**On the slide:**

| Group | Example features | Why (EDA link) |
|---|---|---|
| Loan size | `log_loan_amount`, `log_amount_per_borrower`, `log_amount_per_month` | Bigger loans fail more (Slide 6) |
| Relative size | `amount_vs_sector_median`, `amount_vs_country_median` | $1,000 is large in one market and normal in another |
| Borrowers | `n_borrowers`, `pct_female`, `all_female`, `is_group` | Gender gap (Slide 9) |
| Posting time | `post_month`, `post_hour`, `post_dayofweek` | Summer dip (Slide 10) |
| Marketplace | `loans_posted_same_day`, `log_amount_posted_same_week` | Lender activity varies by week |
| Partner / country | `log_partner_volume`, `has_partner` | Concentration (Slide 12) |
| Disbursal | `pre_disbursed`, `days_pre_disbursed` | Known at posting |
| Description | `use_n_words`, keyword flags (`school`, `farm`, `water`, `solar`, …) | Content of the pitch |

**Speaker notes:**
- Parsing borrowers from the raw string:
  ```python
  g = df["borrower_genders"]            # e.g. "female, female, male"
  n_borrowers = g.str.count(",") + (g != "")
  pct_female  = g.str.count(r"\bfemale\b") / n_borrowers
  ```
- Also: `is_round_amount`, `term_in_months` (capped), `post_quarter`, `post_year`, `is_december`, `log_country_volume`, `use_n_chars`, `use_missing`, `usd_denominated`.
- Inclusion rule: computable at the moment of posting.
- The chart ranks each family by its strongest feature: partner/country/region (0.77) and loan size (0.76) lead; sector/activity, borrowers and repayment form a middle tier (0.64–0.66); description text, disbursal and marketplace supply carry little standalone signal (≤ 0.54).

**Why it matters for Kiva:**
- **Relative size** turns "loan amount" into actionable guidance: "this loan is 2.5× the typical size for this sector in this country".
- Features that map to partner decisions (amount, term, repayment, description) are the ones that can produce **advice**, not just a score.

---

## Slide 21: Encoding categorical columns

**Headline:** Small categoricals get one-hot encoding; large ones get target and frequency encoding, all fit only on training data.

**Visual:** `docs/figures/encoding_cardinality.png`

![Encoding cardinality](docs/figures/encoding_cardinality.png)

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

- **80% train / 20% test** stratified split, made **before** encoding
- Result: **71 numeric features**

**Speaker notes:**
- **One-hot:** one 0/1 column per level (e.g. `repayment_interval__bullet`), 19 columns in total. Interpretable and never uses the target. Not practical for region (11k sparse columns).
- **Target encoding:** each level becomes its smoothed approval rate, `(approved + prior × 20) / (n + 20)`. Smoothing keeps rare levels from getting extreme values. Computed **out-of-fold (5-fold)** on train so a row never sees its own label; refit on all of train to encode test.
- **Frequency encoding:** each level becomes its share of training rows, a target-free measure of how common or established a partner or country is.

**Why it matters for Kiva:**
- `partner_id_te` is effectively a **partner track record score**, the single strongest feature (Slide 22). Kiva could show it on its internal partner dashboard.
- New partners have no history; smoothing pulls them toward the average instead of guessing. This matters for fairness to new partners.

---

## Slide 22: Initial feature selection

**Headline:** Partner track record, region and loan size relative to local norms are the strongest individual signals.

**Visual:** `docs/figures/feature_scores.png`

![Feature scores](docs/figures/feature_scores.png)

**On the slide:**

| Feature | AUC (alone) | Effect |
|---|---|---|
| `partner_id_te` | **0.77** | better partner track record → funded |
| `region_te` | 0.77 | |
| `log_amount_per_borrower` | 0.76 | bigger → unfunded |
| `amount_vs_sector_median` | 0.76 | bigger than sector norm → unfunded |
| `country_te` | 0.74 | |
| `term_in_months` | 0.74 | longer → unfunded |
| `pct_female` | 0.65 (**top mutual information**) | more female → funded |

**Speaker notes:**
- No model is used; three statistics are computed on the training split only:
  - **Mutual information:** any dependence on `approved`, including non-linear.
  - **Univariate ROC-AUC:** how well the feature alone ranks funded vs unfunded (0.5 = none, 1.0 = perfect), reported as max(AUC, 1−AUC).
  - **Cramér's V** for raw categoricals: region 0.26, partner 0.25, country 0.23, currency 0.19, repayment 0.15, activity 0.15, sector 0.09.
- Region's Cramér's V is inflated by 11k levels; its target-encoded AUC is the fairer measure.

**Why it matters for Kiva:**
- Two of the top six (amount per borrower, term) are **directly controllable** at submission. The model will be able to recommend changes, not just predict.
- Partner and region dominate. Much of the risk sits at the partner level, which matches the concentration finding (Slide 12).

---

## Slide 23: Removing redundancy & the shortlist

**Headline:** After removing duplicate and no-signal features, 28 of 71 make the shortlist.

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

**→ 28 features shortlisted**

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

- Most description keyword flags, day-of-week and several sector one-hots showed no standalone signal.
- Caveat: the screen looks at one feature at a time and misses interactions, which Slide 13 shows are important. Tier-3 and dropped features will be re-tested with a model.
- Saved: `datasets/processed/selected_features.csv` and `feature_screen.csv`.

**Why it matters for Kiva:**
- A compact feature set means a model that is **faster, easier to explain to partners and easier to maintain**.
- The loan *description* barely matters on its own. Kiva's effort is better spent on loan structure than on copywriting guidance, though richer text analysis is a next step.

---

## Slide 24: Handling class imbalance

**Headline:** With 14 funded loans per unfunded one, "always funded" scores 93% accuracy. We prepare three ways to correct for that.

**Visual:** `docs/figures/class_rebalancing.png`

![Class rebalancing](docs/figures/class_rebalancing.png)

**On the slide:**

| Option | Train rows | Ratio | Trade-off |
|---|---|---|---|
| Class weights | 529,213 | 14 : 1 | Keeps all data; needs model support |
| Undersampling | 69,730 | 1 : 1 | Fast, but discards 93% of funded loans |
| Oversampling | 988,696 | 1 : 1 | Keeps all data; risk of overfitting duplicates |

- **Test set never rebalanced:** 132,304 rows at the real 93/7 ratio
- **Evaluate with PR-AUC and recall on "unfunded"**, not accuracy

**Speaker notes:**
- Training split: 494,348 funded vs 34,865 unfunded.
- Class weights `{unfunded: 7.59, funded: 0.54}` make each unfunded loan count ~14× more.
- **Why not SMOTE:** most signal is in encoded categoricals (partner, country, region). SMOTE interpolates between neighbours and creates loans that can't exist (e.g. halfway between two partners).
- All three versions are saved so the modelling stage can compare them directly.

**Why it matters for Kiva:**
- Kiva cares about **finding the unfunded loans**. Missing one costs a borrower their loan; flagging a safe loan just costs a little promotion. Rebalancing tells the model to weight those costs accordingly.
- Evaluating on the natural ratio gives realistic numbers for planning, such as how many loans Kiva would need to promote each week.

---

# Part 5: Next steps

## Slide 25: Modelling plan: models & parameters

**Headline:** Start with an interpretable baseline, then move to gradient-boosted trees that capture the interactions we found.

**Visual:** the table.

**On the slide:**

| Model | Role | Key parameters to tune |
|---|---|---|
| **Risk-flag rule** (Slide 14) | Non-ML baseline to beat | — (catches 54% of failures in 21% of loans) |
| **Logistic regression** | Interpretable baseline | `penalty` L1/L2 · `C` ∈ {0.01, 0.1, 1, 10} · `class_weight` = balanced/none |
| **Random forest** | Non-linear check | `n_estimators` 300–500 · `max_depth` {10, 20, None} · `min_samples_leaf` {50, 200} · `max_features` sqrt · `class_weight` balanced_subsample |
| **LightGBM / XGBoost** | **Primary candidate** | `learning_rate` 0.03–0.1 · `num_leaves` 31–255 · `min_child_samples` 100–1000 · `feature_fraction` & `bagging_fraction` 0.7–0.9 · `lambda_l2` · `scale_pos_weight` ≈ 14 · early stopping on PR-AUC |
| **CatBoost** | Native categorical handling | `depth` 6–8 · `learning_rate` ~0.05 · `l2_leaf_reg` 3–10 · `auto_class_weights` Balanced |

- Model "unfunded" as the positive class
- Tune with randomised / Bayesian search (Optuna)
- Compare each model on class weights vs undersampled vs oversampled data

**Speaker notes:**
- **Why gradient boosting is the front-runner:** Slide 13 showed strong interactions (amount × gender × repayment × term). Trees capture these natively, while logistic regression needs hand-built interaction terms.
- **Why keep logistic regression:** coefficients are easy to explain to partners and regulators, and it shows how much the extra complexity buys.
- **Why CatBoost:** it target-encodes categoricals internally with ordered statistics, which removes our manual encoding step and its leakage risk. It is a good cross-check of our pipeline.
- `scale_pos_weight` ≈ 494k / 35k ≈ 14 is the boosting equivalent of class weights.
- Early stopping on a validation fold prevents overfitting without hand-tuning `n_estimators`.

**Why it matters for Kiva:**
- The choice is **accuracy vs explainability**. Kiva needs both: accuracy to target interventions, and explanations to give partners concrete advice.
- Plan: boosted trees for the score, with SHAP values to explain each prediction (Slide 26).

---

## Slide 26: Evaluation plan & how Kiva would use the model

**Headline:** Judge the model by how many unfunded loans it catches per loan reviewed, validated on future data, then turn its predictions into concrete help.

**Visual:** a two-column layout: *How we evaluate* | *How Kiva uses it*.

**On the slide:**

**How we evaluate**
- **PR-AUC** and **recall at fixed review budget** (e.g. % of unfunded caught in the riskiest 10% / 20% of loans)
- Must beat the risk-flag rule: **54% of failures in 21% of loans**
- **Time-based validation:** train 2014–16, test 2017; rolling quarterly folds
- **Calibration** (Brier score, reliability curve) so "30% risk" really means 30%
- **Fairness check:** error rates by gender, country and partner

**How Kiva uses it**
1. **At submission:** risk score + top reasons shown to the partner ("amount is 2.4× the sector norm; shortening to 8 months raises funding odds")
2. **On the marketplace:** promote high-risk loans in featured / "almost funded" slots
3. **Matching funds:** target near-miss, high-risk loans in the final days
4. **Partner dashboard:** track each partner's predicted vs actual approval

**Speaker notes:**
- Random splits can overstate performance because the same partners and seasons appear in both sets. Time-based validation mimics real deployment.
- Calibration matters because Kiva will set thresholds against budgets (e.g. "match all loans with > 40% risk").
- **SHAP** values give per-loan explanations; aggregated, they show which partner practices drive risk.
- Second-stage model: add live signals (funding progress, lender count at day 7/14) for an in-flight score (Slide 15).
- Further work: richer text features (embeddings of `use`), partner-level features from `loan_themes_by_region.csv` (rural %, theme), and region-level MPI.

**Why it matters for Kiva:**
- A score only matters if it changes outcomes. Each use above is a concrete intervention tied to an EDA finding.
- **Guardrail:** the model must be used to *add* support to at-risk loans (often male, larger, Latin American borrowers), never to hide them. Otherwise it would widen the gaps it's meant to close.

---

## Slide 27: Summary & recommendations

**Headline:** Unfunded loans are predictable, concentrated and often close to the finish line. Kiva has levers for each.

**Visual:** a three-column layout: *What we found* | *What Kiva can do now* | *What the model adds*.

**On the slide:**

**What we found**
- 6.6% of loans fail ($34M shortfall); half of them raised ≥ 50% of the target
- Risk is driven by **loan size, term, repayment structure and borrower gender**, and these **compound**
- **25 partners** account for **64%** of failures; El Salvador, Kenya and Colombia lead by count
- The summer dip is a **lender-side** problem, not oversupply

**What Kiva can do now (no model needed)**
1. **Last-mile matching fund** for loans ≥ 75% funded near expiry (~$540k/yr → ~2,300 loans/yr)
2. **Partner coaching** for the 25 highest-failure partners on loan size, term and repayment design
3. **Submission-time warnings** using the 4 risk flags (catches 54% of failures)
4. **Summer lender campaigns** in Jun–Jul
5. **Promote male-borrower and large loans** to counter the equity gap

**What the model adds**
- More precise targeting than the flags, with per-loan explanations and advice
- An in-flight score to catch slow loans while there is still time

**Speaker notes:**
- Data ready in `datasets/processed/`: `train.parquet`, `test.parquet`, `train_undersampled.parquet`, `train_oversampled.parquet`, `class_weight.json`, `feature_screen.csv`, `selected_features.csv`.
- Immediate next step: baseline models from Slide 25, evaluated as in Slide 26.

**Why it matters for Kiva:**
- Each percentage point of approval is ~1,900 more borrowers funded per year, and partners who aren't left holding unfunded loans.
- The analysis turns "some loans don't get funded" into a **targeted, budgetable plan**.

---

## Setup

```bash
uv sync
# download the Kaggle "Data Science for Good: Kiva Crowdfunding" CSVs into datasets/
uv run jupyter lab
```

Processed outputs are written to `datasets/processed/` (git-ignored).
