"""Build the 8 slide charts in the team deck's style (Figtree, Kiva greens, cream cards).

Run from the repo root after both notebooks:  uv run python scripts/make_slide_figures.py
Reads datasets/kiva_loans.csv and datasets/processed/feature_screen.csv; writes docs/slides/*.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "slides"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- theme
for f in (ROOT / "assets" / "fonts").glob("Figtree-*.ttf"):
    font_manager.fontManager.addfont(str(f))

BG, CARD = "#F3F1EF", "#FDFCFB"
GREEN, DARK, TEXT, MUTED = "#3A6946", "#27372A", "#4E5B51", "#6B776E"
TRACK, LIGHT, PALE = "#ECF7F0", "#BED3C5", "#D8E6DC"
RED, MUSTARD = "#9A4A39", "#E9B754"

plt.rcParams.update({
    "font.family": "Figtree", "font.size": 12, "text.color": TEXT,
    "axes.edgecolor": "none", "axes.labelcolor": MUTED, "axes.facecolor": CARD,
    "xtick.color": MUTED, "ytick.color": TEXT, "axes.grid": False,
    "xtick.major.size": 0, "ytick.major.size": 0, "savefig.facecolor": BG,
})


def card(w=10, h=5.2, title="", caption=""):
    """Figure with the deck's rounded cream card, title and small green caption."""
    fig = plt.figure(figsize=(w, h), facecolor=BG)
    fig.patches.append(FancyBboxPatch((0.015, 0.03), 0.97, 0.94, transform=fig.transFigure,
                                      boxstyle="round,pad=0,rounding_size=0.035", mutation_aspect=w / h,
                                      facecolor=CARD, edgecolor="none", zorder=-10))
    fig.text(0.05, 0.875, title, fontsize=19, color=DARK)
    if caption:
        fig.text(0.05, 0.81, caption, fontsize=11, color=GREEN, fontweight="bold")
    return fig


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(fig)
    print("saved", name)


def progress_bars(ax, labels, values, vmin, vmax, fmt, colors=None, lw=11):
    """Deck-style rounded progress bars: pale track + green fill, value on the right."""
    n = len(labels)
    for i, (lab, v) in enumerate(zip(labels, values)):
        y = n - 1 - i
        ax.plot([vmin, vmax], [y, y], color=TRACK, lw=lw, solid_capstyle="round", zorder=1)
        ax.plot([vmin, v], [y, y], color=(colors[i] if colors else GREEN), lw=lw, solid_capstyle="round", zorder=2)
        ax.text(vmin - (vmax - vmin) * .03, y, lab, ha="right", va="center", fontsize=12.5, color=DARK)
        ax.text(vmax + (vmax - vmin) * .03, y, fmt(v), ha="left", va="center", fontsize=12.5, color=DARK, fontweight="bold")
    ax.set_xlim(vmin, vmax); ax.set_ylim(-.7, n - .3); ax.axis("off")


# ---------------------------------------------------------------- data
raw = pd.read_csv(ROOT / "datasets" / "kiva_loans.csv", keep_default_na=False, na_values=[""],
                  usecols=["funded_amount", "loan_amount", "term_in_months", "repayment_interval",
                           "borrower_genders", "posted_time"])
raw["posted_time"] = pd.to_datetime(raw["posted_time"])
raw["approved"] = (raw["funded_amount"] >= raw["loan_amount"]).astype(int)
cutoff = raw["posted_time"].max() - pd.Timedelta(days=35)
df = raw[raw["posted_time"] <= cutoff].copy()

g = df["borrower_genders"].fillna("")
n = g.str.count(",") + (g != "")
pf = g.str.count(r"\bfemale\b") / n.replace(0, np.nan)
df["gender"] = np.select([pf == 1, pf == 0], ["all female", "all male"], "other")
df["amt_band"] = pd.cut(df["loan_amount"], [0, 250, 500, 1000, 2000, np.inf],
                        labels=["≤$250", "$250–500", "$500–1k", "$1k–2k", ">$2k"])

# ---------------------------------------------------------------- 1. target + censoring
m = raw.set_index("posted_time").resample("ME")["approved"].mean()
m.index = m.index.tz_localize(None)
fig = card(title="Recent loans look like failures only because they're unfinished",
           caption="SHARE OF LOANS FULLY FUNDED, BY MONTH POSTED")
ax = fig.add_axes([0.07, 0.12, 0.88, 0.62])
cut = cutoff.tz_localize(None)
ax.axvspan(cut, m.index.max() + pd.Timedelta(days=20), color=TRACK, zorder=0)
keep = m[m.index <= cut + pd.Timedelta(days=31)]
ax.plot(keep.index, keep.values, color=GREEN, lw=2.8)
ax.plot(m[m.index >= keep.index[-1]].index, m[m.index >= keep.index[-1]].values, color=RED, lw=2.8, ls=(0, (2, 1.5)))
ax.scatter(m.index[-1], m.iloc[-1], color=RED, s=40, zorder=3)
ax.text(m.index[-1] - pd.Timedelta(days=12), m.iloc[-1], f"{m.iloc[-1]:.0%}  ", ha="right", va="center", color=RED, fontweight="bold")
ax.text(cut - pd.Timedelta(days=12), .52, "Dropped: posted in the last 35 days,\nstill fundraising when data was pulled  →",
        color=GREEN, fontsize=11, va="center", ha="right", fontweight="bold")
ax.axhline(raw.loc[raw["posted_time"] <= cutoff, "approved"].mean(), color=LIGHT, lw=1, ls="--", zorder=0)
ax.set_ylim(.25, 1.02); ax.set_yticks([.4, .6, .8, 1.0])
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.xaxis.set_major_locator(plt.matplotlib.dates.YearLocator())
ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y"))
ax.tick_params(axis="both", colors=MUTED, pad=8)
save(fig, "01_target_censoring")

# ---------------------------------------------------------------- 2. feature families (deck progress bars)
screen = pd.read_csv(ROOT / "datasets" / "processed" / "feature_screen.csv", index_col=0)


def family(f):
    rules = [("partner", "Partner / place track record"), ("country", "Partner / place track record"),
             ("region", "Partner / place track record"), ("currency", "Partner / place track record"),
             ("usd_", "Partner / place track record"), ("amount", "Loan size & length"), ("term", "Loan size & length"),
             ("female", "Borrower gender mix"), ("male", "Borrower gender mix"), ("borrower", "Borrower gender mix"),
             ("is_group", "Borrower gender mix"), ("repayment", "Repayment schedule"), ("activity", "Sector / activity"),
             ("sector", "Sector / activity"), ("post_", "Posting date & time"), ("december", "Posting date & time"),
             ("use_", "Loan description text"), ("disburs", "Pre-disbursed by partner"), ("same_", "Marketplace busyness")]
    return next((fam for k, fam in rules if k in f), "Other")


fam = screen.assign(family=[family(f) for f in screen.index]).groupby("family")["uni_auc"].max().sort_values(ascending=False)
fig = card(h=5.6, title="Partner track record and loan size carry the most signal",
           caption="BEST SINGLE-FEATURE AUC IN EACH ENGINEERED FAMILY  (0.5 = NO SIGNAL)")
ax = fig.add_axes([0.36, 0.06, 0.52, 0.68])
progress_bars(ax, fam.index, fam.values, .5, .8, lambda v: f"{v:.2f}",
              colors=[GREEN if v >= .6 else LIGHT for v in fam.values])
save(fig, "03_feature_families")

# ---------------------------------------------------------------- 3. effect sizes
def diff(mask):
    return (df.loc[mask, "approved"].mean() - df.loc[~mask, "approved"].mean()) * 100


eff = pd.Series({
    "All-female borrowers": diff(df["gender"] == "all female"),
    "Irregular repayment": diff(df["repayment_interval"] == "irregular"),
    "Posted in Jun–Jul": diff(df["posted_time"].dt.month.isin([6, 7])),
    "Bullet repayment": diff(df["repayment_interval"] == "bullet"),
    "Term over 14 months": diff(df["term_in_months"] > 14),
    "Amount over $1,000": diff(df["loan_amount"] > 1000),
    "All-male borrowers": diff(df["gender"] == "all male"),
})
fig = card(h=5.4, title="Size, length, repayment and gender each move funding ~10 points",
           caption="CHANGE IN FUNDED RATE VS. ALL OTHER LOANS, PERCENTAGE POINTS  (BASELINE 93%)")
ax = fig.add_axes([0.30, 0.06, 0.62, 0.68])
for i, (lab, v) in enumerate(eff.items()):
    y = len(eff) - 1 - i
    c = GREEN if v > 0 else RED
    ax.plot([0, v], [y, y], color=c, lw=13, solid_capstyle="round")
    ax.text(v + (.6 if v > 0 else -.6), y, f"{v:+.0f}", va="center", ha="left" if v > 0 else "right", fontweight="bold", color=c)
    ax.text(-13.5, y, lab, va="center", ha="right", fontsize=12.5, color=DARK)
ax.axvline(0, color=LIGHT, lw=1.2); ax.set_xlim(-13, 12); ax.set_ylim(-.7, len(eff) - .3); ax.axis("off")
save(fig, "04_effect_sizes")

# ---------------------------------------------------------------- 4. compounding (single heatmap)
rows = {
    "All-female": df["gender"] == "all female",
    "All-male": df["gender"] == "all male",
    "Irregular repayment": df["repayment_interval"] == "irregular",
    "Bullet repayment": df["repayment_interval"] == "bullet",
    "Term ≤ 8 months": df["term_in_months"] <= 8,
    "Term > 20 months": df["term_in_months"] > 20,
}
grid = pd.DataFrame({k: df[v].groupby("amt_band", observed=True)["approved"].mean() for k, v in rows.items()}).T
cmap = LinearSegmentedColormap.from_list("kiva", [(0, RED), (.35, "#E4A982"), (.62, "#F4F0E2"), (.8, PALE), (1, GREEN)])
fig = card(w=10, h=5.6, title="Small loans get funded regardless. Big ones expose every weakness",
           caption="SHARE FULLY FUNDED, BY LOAN AMOUNT")
ax = fig.add_axes([0.25, 0.08, 0.70, 0.64])
ax.imshow(grid.values, cmap=cmap, vmin=.55, vmax=1, aspect="auto")
for (r, c), v in np.ndenumerate(grid.values):
    ax.text(c, r, f"{v:.0%}", ha="center", va="center", fontsize=13, fontweight="bold",
            color="white" if v < .63 or v > .955 else DARK)
ax.set_xticks(range(grid.shape[1]), grid.columns, fontsize=12, color=MUTED)
ax.set_yticks(range(grid.shape[0]), grid.index, fontsize=12.5, color=DARK)
ax.xaxis.tick_top()
for y in (1.5, 3.5):
    ax.axhline(y, color=CARD, lw=5)
save(fig, "05_compounding")

# ---------------------------------------------------------------- 5. near misses
unf = df[df["approved"] == 0]
frac = (unf["funded_amount"] / unf["loan_amount"]).clip(0, 1)
gap = unf["loan_amount"] - unf["funded_amount"]
bins = np.linspace(0, 1, 21)
counts, _ = np.histogram(frac, bins=bins)
fig = card(h=5.2, title="Most expired loans got part of the way. Many were close",
           caption="EXPIRED LOANS BY SHARE OF TARGET RAISED BEFORE THE DEADLINE")
ax = fig.add_axes([0.07, 0.13, 0.62, 0.6])
ax.bar(bins[:-1] + .025, counts, width=.04, color=[MUSTARD if b >= .75 else LIGHT for b in bins[:-1]])
ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
ax.set_yticks([]); ax.tick_params(axis="x", colors=MUTED)
near = frac >= .75
fig.text(0.73, 0.62, f"{near.mean():.0%}", fontsize=34, color=GREEN)
fig.text(0.73, 0.555, "reached 75%+ of target", fontsize=12, color=TEXT)
fig.text(0.73, 0.40, f"${gap[near].median():,.0f}", fontsize=34, color=GREEN)
fig.text(0.73, 0.335, "median amount still missing", fontsize=12, color=TEXT)
fig.text(0.73, 0.18, f"${gap[near].sum() / 3.5 / 1e3:,.0f}k / yr", fontsize=34, color=GREEN)
fig.text(0.73, 0.115, f"would fund all ~{near.sum() / 3.5:,.0f} of them", fontsize=12, color=TEXT)
save(fig, "06_near_misses")

# ---------------------------------------------------------------- 6. top features (deck progress bars)
names = {
    "partner_id_te": "Partner's past funded rate", "region_te": "Region's past funded rate",
    "log_amount_per_borrower": "Amount per borrower", "amount_vs_sector_median": "Amount vs. sector norm",
    "country_te": "Country's past funded rate", "term_in_months": "Loan length (months)",
    "amount_vs_country_median": "Amount vs. country norm", "log_amount_per_month": "Amount per month",
    "activity_te": "Activity's past funded rate", "pct_female": "% female borrowers",
    "repayment_interval__irregular": "Irregular repayment", "repayment_interval__bullet": "Bullet repayment",
    "n_female": "# female borrowers", "post_hour": "Hour posted",
}
top = screen[screen["tier"].str.startswith(("1", "2"))].sort_values("uni_auc", ascending=False).head(10)
fig = card(h=6, title="28 of 71 features made the shortlist. The top 10:",
           caption="SINGLE-FEATURE AUC ON THE TRAINING SET  (0.5 = NO SIGNAL)")
ax = fig.add_axes([0.36, 0.05, 0.52, 0.71])
progress_bars(ax, [names.get(f, f) for f in top.index], top["uni_auc"].values, .5, .8, lambda v: f"{v:.2f}", lw=10)
save(fig, "07_top_features")

# ---------------------------------------------------------------- 7. class imbalance
# (label, funded rows, expired rows, y position, label weight)
sets = [("Training set · 80%", 494_348, 34_865, 5.2, "bold"),
        ("–  undersampled copy", 34_865, 34_865, 4.2, "normal"),
        ("–  oversampled copy", 494_348, 494_348, 3.2, "normal"),
        ("Test set · 20%, held out", 123_588, 8_716, 1.35, "bold")]
fig = card(h=5.8, title="14 funded loans for every expired one",
           caption="ROWS BY CLASS · 80 / 20 SPLIT OF 661,517 LOANS")
ax = fig.add_axes([0.30, 0.04, 0.62, 0.72])
for lab, f, e, y, wt in sets:
    ax.barh(y, f, color=GREEN, height=.6)
    ax.barh(y, e, left=f, color=RED, height=.6)
    ax.text(-25_000, y, lab, ha="right", va="center", fontsize=12.5, color=DARK, fontweight=wt)
    ratio = "1 : 1" if f == e else f"{f / e:.0f} : 1"
    ax.text(f + e + 18_000, y, f"{(f + e) / 1e3:,.0f}k rows · {ratio}", va="center", fontweight="bold", color=DARK)
ax.text(-500_000, 6.05, "USED TO TRAIN THE MODEL", fontsize=10, color=GREEN, fontweight="bold", va="center")
ax.plot([-500_000, 1_250_000], [2.35, 2.35], color=LIGHT, lw=1, clip_on=False)
ax.text(-500_000, 2.0, "USED ONCE, FOR THE FINAL SCORE", fontsize=10, color=GREEN, fontweight="bold", va="center")
ax.text(0, 0.62, "Same 14 : 1 ratio as real life. Never rebalanced, never seen during training.",
        fontsize=10.5, color=MUTED, va="center")
ax.set_xlim(0, 1_250_000); ax.set_ylim(.3, 6.4); ax.axis("off")
for x, lab, c in [(0.74, "funded", GREEN), (0.84, "expired", RED)]:
    fig.patches.append(FancyBboxPatch((x, 0.806), 0.013, 0.028, transform=fig.transFigure,
                                      boxstyle="round,pad=0,rounding_size=0.004", facecolor=c, edgecolor="none"))
    fig.text(x + 0.02, 0.82, lab, color=c, fontsize=11.5, va="center")
save(fig, "08_class_imbalance")

# ---------------------------------------------------------------- 8. risk-flag baseline
flags = ((df["loan_amount"] > 1000).astype(int) + (df["gender"] == "all male").astype(int)
         + (df["repayment_interval"] == "bullet").astype(int) + (df["term_in_months"] > 14).astype(int))
seg = df.groupby(flags).agg(rate=("approved", "mean"), loans=("approved", "size"),
                            expired=("approved", lambda s: (s == 0).sum()))
seg["share_loans"] = seg["loans"] / seg["loans"].sum()
seg["share_expired"] = seg["expired"] / seg["expired"].sum()
fig = card(h=5.2, title="A 4-question rule already finds half the expiries",
           caption="FUNDED RATE BY NUMBER OF RISK FLAGS:  AMOUNT > $1K · ALL-MALE · BULLET · TERM > 14 MO")
ax = fig.add_axes([0.07, 0.14, 0.55, 0.58])
cols = [GREEN, "#6E9A78", MUSTARD, "#C27A55", RED]
ax.bar(seg.index, seg["rate"], color=cols, width=.65)
for x, r in seg.iterrows():
    ax.text(x, r["rate"] + .02, f"{r['rate']:.0%}", ha="center", fontweight="bold", color=DARK)
    share = f"{r['share_loans']:.0%}" if r["share_loans"] >= .01 else f"{r['share_loans']:.1%}"
    ax.text(x, .04, f"{share}\nof loans", ha="center", fontsize=9.5, color=DARK if x == 2 else "white")
ax.set_xticks(seg.index, [f"{i} flag{'s' if i != 1 else ''}" for i in seg.index], color=MUTED)
ax.set_ylim(0, 1.1); ax.set_yticks([])
hi = seg.loc[seg.index >= 2]
fig.text(0.67, 0.58, f"{hi['share_loans'].sum():.0%}", fontsize=34, color=GREEN)
fig.text(0.67, 0.515, "of loans have 2+ flags…", fontsize=12, color=TEXT)
fig.text(0.67, 0.34, f"{hi['share_expired'].sum():.0%}", fontsize=34, color=RED)
fig.text(0.67, 0.275, "…but hold this share of all expiries", fontsize=12, color=TEXT)
save(fig, "10_risk_flags")

# ---------------------------------------------------------------- 2. cleaning & encoding
steps = [
    ("Checked for duplicate loans", "exact rows, loan IDs, identical content ignoring ID", "0 found"),
    ("Fixed Namibia's country code", 'its code "NA" was being read as missing', "8 rows"),
    ("Dropped still-fundraising loans", "posted in the last 35 days, no final outcome", "−9,685"),
    ("Dropped contradictory rows", "funded > requested, or funded with no date", "−3"),
    ("Capped extreme values", r"amount to \$50–\$10k · term to 3–86 months", "1,544 rows"),
    ("Filled missing values", "region → Unknown · partner → −1 + has-partner flag", "4 columns"),
    ("Removed leakage columns", "lender_count, tags, funded_time, funded_amount", "4 columns"),
    ("Removed duplicate features", "correlation ≥ 0.85 with a stronger feature", "8 features"),
]
fig = card(w=12, h=6.8, title="Cleaning and encoding the data",
           caption="671,205 RAW ROWS  →  661,517 CLEAN LOANS  →  71 NUMERIC FEATURES")
fig.text(0.045, 0.735, "CLEANING STEPS", fontsize=10, color=MUTED, fontweight="bold")
for i, (lab, detail, val) in enumerate(steps):
    y = 0.665 - i * 0.078
    fig.text(0.058, y, str(i + 1), ha="center", va="center", fontsize=10.5, color="white", fontweight="bold",
             bbox=dict(boxstyle="circle,pad=0.32", fc=GREEN if i else MUSTARD, ec="none"))
    fig.text(0.085, y + 0.012, lab, va="center", fontsize=12.5, color=DARK, fontweight="semibold")
    fig.text(0.085, y - 0.022, detail, va="center", fontsize=10, color=MUTED)
    fig.text(0.515, y, val, va="center", ha="right", fontsize=12.5, color=RED if val.startswith("−") else DARK,
             fontweight="bold")
fig.lines.append(plt.Line2D([0.555, 0.555], [0.08, 0.75], transform=fig.transFigure, color=PALE, lw=1.2))

fig.text(0.59, 0.735, "ENCODING CATEGORY COLUMNS", fontsize=10, color=MUTED, fontweight="bold")
enc = pd.DataFrame({"levels": [4, 15, 67, 86, 163, 360, 11_721],
                    "method": ["one-hot", "one-hot + target", "target", "target", "target", "target", "target"]},
                   index=["Repayment", "Sector", "Currency", "Country", "Activity", "Partner", "Region"])
ecol = {"one-hot": MUSTARD, "one-hot + target": "#8FB59A", "target": GREEN}
ax = fig.add_axes([0.70, 0.27, 0.22, 0.43])
ys = np.arange(len(enc))[::-1]
ax.barh(ys, enc["levels"], color=[ecol[m] for m in enc["method"]], height=.62)
for y, (lab, r) in zip(ys, enc.iterrows()):
    ax.text(r["levels"] * 1.15, y, f"{r['levels']:,}", va="center", fontsize=10.5, color=DARK, fontweight="bold")
ax.set_yticks(ys, enc.index, fontsize=11.5, color=DARK); ax.set_xscale("log"); ax.set_xlim(1, 60_000)
ax.set_xticks([]); ax.minorticks_off(); ax.set_facecolor(CARD)
fig.text(0.70, 0.235, "distinct values (log scale)", fontsize=9.5, color=MUTED)
lx = 0.59
for lab, c in [("one-hot", MUSTARD), ("one-hot + target", "#8FB59A"), ("target encoding", GREEN)]:
    fig.patches.append(FancyBboxPatch((lx, 0.168), 0.011, 0.024, transform=fig.transFigure,
                                      boxstyle="round,pad=0,rounding_size=0.003", facecolor=c, edgecolor="none"))
    fig.text(lx + 0.016, 0.18, lab, fontsize=10, color=TEXT, va="center")
    lx += 0.016 + len(lab) * 0.0058 + 0.022
fig.text(0.59, 0.105, "One-hot: a 0/1 column per value. Target: each value → its smoothed past\nfunded rate, computed out-of-fold. Split 80/20 before encoding.",
         fontsize=10, color=MUTED, va="center", linespacing=1.4)
save(fig, "02_data_prep")

# ---------------------------------------------------------------- 10. next steps: models vs the rule
rule_recall = hi["share_expired"].sum()          # from section 8: share of expiries with 2+ flags
budget = hi["share_loans"].sum()
models = [
    ("4-question rule", "today: 4 yes/no checks, each worth 1 point", True),
    ("Logistic regression", "learns a weight for each flag, plus 24 more features", False),
    ("Decision tree", "picks its own cut-offs and combinations from data", False),
    ("Random forest", "averages many trees, so it's more stable", False),
    ("Gradient boosting", "adds trees that fix the previous ones' mistakes", False),
    ("SVM", "finds the widest-margin boundary between classes", False),
    ("Basic neural network", "learns non-linear patterns; hardest to explain", False),
]
fig = card(w=12, h=6.6, title="Next steps: every model has to beat the 4-question rule",
           caption=f"SHARE OF EXPIRIES CAUGHT WHEN FLAGGING THE RISKIEST {budget:.0%} OF LOANS")
ax = fig.add_axes([0.25, 0.20, 0.30, 0.56])
nrow = len(models)
for i, (name, why, done) in enumerate(models):
    y = nrow - 1 - i
    ax.plot([0, 1], [y, y], color=TRACK, lw=12, solid_capstyle="round", zorder=1)
    if done:
        ax.plot([0, rule_recall], [y, y], color=MUSTARD, lw=12, solid_capstyle="round", zorder=2)
        ax.text(1.04, y, f"{rule_recall:.0%}", va="center", fontsize=13, color=DARK, fontweight="bold")
    else:
        ax.text(1.04, y, "to test", va="center", fontsize=11, color=MUTED)
    ax.text(-0.05, y, name, va="center", ha="right", fontsize=12.5, color=DARK, fontweight="semibold" if done else "normal")
    fig.text(0.635, 0.20 + 0.56 * (y + .6) / (nrow - .1 + .6), why,
             va="center", fontsize=10.5, color=MUTED if not done else TEXT)
ax.axvline(rule_recall, color=MUSTARD, lw=1.6, ls=(0, (3, 2)), zorder=3)
ax.text(rule_recall, nrow - .35, "bar to beat", ha="center", va="center", fontsize=10, color="#B8862B", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc=CARD, ec="none"), zorder=4)
ax.set_xlim(0, 1); ax.set_ylim(-.6, nrow - .1); ax.axis("off")
fig.text(0.635, 0.765, "HOW IT IMPROVES ON THE RULE", fontsize=10, color=MUTED, fontweight="bold")
fig.lines.append(plt.Line2D([0.045, 0.955], [0.155, 0.155], transform=fig.transFigure, color=PALE, lw=1.2))
fig.text(0.045, 0.105, "ALSO FROM CLASS", fontsize=10, color=GREEN, fontweight="bold", va="center")
fig.text(0.175, 0.105, "Regression: predict the % of its target a loan will raise   ·   K-means: group partners for coaching\n"
                       "Validation: 5-fold cross-validation to tune, then one final score on the held-out test set",
         fontsize=10.5, color=TEXT, va="center", linespacing=1.5)
save(fig, "11_next_steps")

# ---------------------------------------------------------------- 9. confusion matrices: why accuracy fails
from matplotlib.patches import Rectangle
exp_ = df["approved"] == 0
flag_ = flags >= 2


def cm(pred_expired):
    tp = int((exp_ & pred_expired).sum()); fn = int((exp_ & ~pred_expired).sum())
    fp = int((~exp_ & pred_expired).sum()); tn = int((~exp_ & ~pred_expired).sum())
    acc = (tp + tn) / len(df); rec = tp / (tp + fn)
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, acc=acc, rec=rec, prec=prec, f1=f1)


panels = [("Always predict \"funded\"", cm(pd.Series(False, index=df.index))),
          ("4-question rule (flag 2+)", cm(flag_))]
fig = card(w=12, h=7, title="Why we don't judge on accuracy",
           caption=f"CONFUSION MATRICES ON ALL {len(df):,} LOANS WITH A KNOWN OUTCOME")
cw, ch = 0.15, 0.135
for k, (name, m) in enumerate(panels):
    x0, y0 = 0.20 + k * 0.45, 0.33
    fig.text(x0 + cw, 0.68, name, ha="center", fontsize=14, color=DARK, fontweight="semibold")
    fig.text(x0 + cw / 2, 0.625, "flagged as expiring", ha="center", fontsize=10, color=MUTED)
    fig.text(x0 + 1.5 * cw, 0.625, "predicted funded", ha="center", fontsize=10, color=MUTED)
    fig.text(x0 - 0.01, y0 + 1.5 * ch, "actually\nexpired", ha="right", va="center", fontsize=10.5, color=DARK)
    fig.text(x0 - 0.01, y0 + 0.5 * ch, "actually\nfunded", ha="right", va="center", fontsize=10.5, color=DARK)
    cells = [(0, 1, m["tp"], "caught", GREEN, "white"), (1, 1, m["fn"], "missed: borrower gets nothing", RED, "white"),
             (0, 0, m["fp"], "false alarm: extra promotion", "#F3DFAE", DARK), (1, 0, m["tn"], "correctly left alone", TRACK, DARK)]
    for c, r, val, lab, fc, tc in cells:
        fig.patches.append(Rectangle((x0 + c * cw, y0 + r * ch), cw - 0.004, ch - 0.007, transform=fig.transFigure,
                                     facecolor=fc, edgecolor="none"))
        fig.text(x0 + c * cw + cw / 2, y0 + r * ch + ch * .58, f"{val:,}", ha="center", va="center", fontsize=17,
                 color=tc, fontweight="bold")
        fig.text(x0 + c * cw + cw / 2, y0 + r * ch + ch * .26, lab, ha="center", va="center", fontsize=8.6, color=tc)
    for j, (lab, v, col) in enumerate([("accuracy", m["acc"], MUTED), ("recall", m["rec"], GREEN),
                                       ("precision", m["prec"], GREEN), ("F1", m["f1"], GREEN)]):
        xx = x0 - 0.02 + j * 0.088
        fig.text(xx, 0.215, f"{v:.0%}", fontsize=22, color=col)
        fig.text(xx, 0.17, lab, fontsize=10.5, color=TEXT)
fig.text(0.5, 0.085, f"Accuracy rewards the useless model ({panels[0][1]['acc']:.0%} vs {panels[1][1]['acc']:.0%}). "
         "Recall, precision and F1 show the rule is the one that actually finds expiries.",
         ha="center", fontsize=11, color=DARK, fontweight="semibold")
save(fig, "09_confusion_matrix")
