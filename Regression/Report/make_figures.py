"""Draw the nine figures of the Linear Regression and Random Forest report sections into figures/ (next to this file).

    python Regression/Report/make_figures.py

Nothing is trained: the models come from artifacts/pretrained (python main.py collect-pretrained).
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from scipy.special import boxcox, inv_boxcox
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))   # the saved forests use functions from src/
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
MODELS = ROOT / "artifacts/pretrained/regression"

BLUE, ORANGE, RED = "#257de0", "#f47230", "#ec4647"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
WIDTH = 6.5   # inches, close to the text width, so the text is not shrunk much on the page

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7.5, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


# ---------- data and models ----------
train = pd.read_csv(ROOT / "Regression/Data/train.csv", dtype={"Agent": str})   # ADR is Box-Cox transformed here
test = pd.read_csv(ROOT / "Regression/Data/test.csv", dtype={"Agent": str})
LAMBDA = json.loads((ROOT / "Regression/Data/target_transform.json").read_text())["lambda"]
test_adr = inv_boxcox(test["ADR"], LAMBDA).to_numpy()
linear = joblib.load(MODELS / "LinearRegression/baseline.joblib")
ridge = joblib.load(MODELS / "LinearRegression/tuned.joblib")
forest = joblib.load(MODELS / "RandomForest/baseline.joblib")
forest_tuned = joblib.load(MODELS / "RandomForest/tuned.joblib")
for model in (forest, forest_tuned):
    model.regressor_.named_steps["model"].n_jobs = 2


# ---------- 1. Spearman and eta squared ----------
def eta_squared(cat, y):
    groups = y.groupby(cat)
    return (groups.count() * (groups.mean() - y.mean()) ** 2).sum() / ((y - y.mean()) ** 2).sum()


labels = ["ArrivalDateYear", "HasCompany", "HasAgent", "ArrivalWeekday", "BookedMonth", "BookedWeekday"]
X = train.drop(columns="ADR")
numeric = X.select_dtypes("number").columns.drop(labels)
categorical = X.columns.drop(numeric)
rho = X[numeric].corrwith(train["ADR"], method="spearman")
rho = rho.reindex(rho.abs().sort_values().index)
eta2 = pd.Series({c: eta_squared(X[c], train["ADR"]) for c in categorical}).sort_values()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 3.5))
for ax, values, weak, title in [(ax1, rho, rho.abs() < 0.05, "Number columns: Spearman $\\rho$ with ADR"),
                                (ax2, eta2, eta2 < 0.01, "Category columns: $\\eta^2$ with ADR")]:
    ax.barh(values.index, values, height=0.65, color=np.where(weak, ORANGE, BLUE))
    for i, v in enumerate(values):
        ax.annotate(f"{v:.3f}".replace("-", "\u2212"), (v, i), xytext=(3 if v >= 0 else -3, 0),
                    textcoords="offset points", va="center", ha="left" if v >= 0 else "right", fontsize=6.5)
    ax.axvline(0, color="#999999", lw=0.7)
    ax.set_title(title, loc="left")
    ax.grid(axis="x")
    ax.margins(x=0.2)
ax1.set_xlim(-0.37, 0.58)
ax2.set_xlim(0, 0.36)
fig.legend(handles=[Patch(color=BLUE, label="kept by this check"), Patch(color=ORANGE, label="dropped: too weak")],
           loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.05))
fig.tight_layout()
save(fig, "lr_weak_predictors.png")


# ---------- 2. Cramer's V ----------
def cramers_v(a, b):
    counts = pd.crosstab(a, b)
    chi2 = chi2_contingency(counts, correction=False)[0]
    return np.sqrt(chi2 / (counts.to_numpy().sum() * (min(counts.shape) - 1)))


cats = X[[c for c in categorical if eta2[c] >= 0.01]].copy()
cats["IsRepeatedGuest"] = X["IsRepeatedGuest"]
cats["HasPreviousBookings"] = X["PreviousBookingsNotCanceled"] > 0
cats["HasPreviousCancellations"] = X["PreviousCancellations"] > 0
V = pd.DataFrame({a: {b: 1.0 if a == b else cramers_v(cats[a], cats[b]) for b in cats} for a in cats})

fig, ax = plt.subplots(figsize=(6.2, 5.6))
ramp = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
shown = V.where(np.tril(np.ones(V.shape, dtype=bool), k=-1)).iloc[1:, :-1]   # each pair once
image = ax.imshow(shown, cmap=ramp, vmin=0, vmax=1)
for r in range(shown.shape[0]):
    for c in range(shown.shape[1]):
        v = shown.iloc[r, c]
        if not np.isnan(v):
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if v > 0.6 else INK,
                    fontweight="bold" if v > 0.6 else "normal")
ax.set_xticks(range(shown.shape[1]), shown.columns, rotation=45, ha="right")
ax.set_yticks(range(shown.shape[0]), shown.index)
ax.tick_params(length=0)
ax.spines[:].set_visible(False)
bar = fig.colorbar(image, ax=ax, shrink=0.6, pad=0.02, label="Cram\u00e9r's V")
bar.outline.set_visible(False)
ax.set_title("Cram\u00e9r's V between category columns (bold: above 0.6)", loc="left")
fig.tight_layout()
save(fig, "lr_cramers_v.png")


# ---------- 3. effects of the linear model in euros ----------
pipe = linear.regressor_
prep, reg = pipe.named_steps["prep"], pipe.named_steps["model"]
lam = float(linear.transformer_.lambdas_[0])
kept = train[train["MonthIdx"] >= 2]
typical_price = np.median(inv_boxcox(kept["ADR"], LAMBDA))
typical = boxcox(typical_price, lam)
coef = pd.Series(reg.coef_, index=prep.get_feature_names_out())
scaler = prep.named_transformers_["num"]
slope = {c: coef[c] / s for c, s in zip(scaler.feature_names_in_, scaler.scale_)}   # per unit, not per deviation
encoder = prep.named_transformers_["cat"]


def euros(step):
    """Price change of the typical booking when its Box-Cox prediction moves by `step`."""
    return inv_boxcox(typical + step, lam) - typical_price


effects = {}
for col, levels in zip(encoder.feature_names_in_, encoder.categories_):
    values = pd.Series({str(v): 0.0 if i == 0 else euros(coef[f"{col}_{v}"]) for i, v in enumerate(levels)})
    if col == "ArrivalDateMonth":
        values = values.reindex(MONTHS).rename(lambda m: m[:3])
    elif col == "BookedMonth":
        values = values.sort_index(key=lambda s: s.astype(int)).rename(lambda m: MONTHS[int(m) - 1][:3])
    elif col == "BookedWeekday":
        values = values.rename(dict(zip("0123456", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])))
    else:
        values = values.sort_values()
        if col == "CustomerType":   # long names: every second one a line lower
            values.index = [name if i % 2 == 0 else "\n" + name for i, name in enumerate(values.index)]
    effects[col] = (values, str(levels[0]))
REFERENCE = {"ArrivalDateMonth": "Apr", "BookedMonth": "Jan", "BookedWeekday": "Mon", "Agent": "no agent"}

fig = plt.figure(figsize=(WIDTH, 8.6))
grid = fig.add_gridspec(6, 6, hspace=0.95, wspace=1.3)
numbers = [("LeadTime", grid[0, :2], "days"), ("OnBooks", grid[0, 2:4], "bookings"), ("MonthIdx", grid[0, 4:], "months since July 2015"),
           ("Adults", grid[1, :2], "adults"), ("Children", grid[1, 2:4], "children")]
for col, place, unit in numbers:
    ax = fig.add_subplot(place)
    x = np.arange(kept[col].min(), kept[col].max() + 1)
    y = euros(slope[col] * (x - x[0]))
    few = len(x) < 6
    ax.plot(x, y, color=BLUE, lw=1.8, marker="o" if few else None, ms=4)
    ax.annotate(f"{y[-1]:+.0f}".replace("-", "\u2212"), (x[-1], y[-1]), xytext=(0, 4) if y[-1] > 0 else (-2, 6),
                textcoords="offset points", ha="center" if y[-1] > 0 else "left", fontsize=7)
    ax.axhline(0, color="#999999", lw=0.7)
    ax.set_title(col, loc="left")
    ax.set_xlabel(unit, fontsize=7, labelpad=1)
    if few:
        ax.set_xticks(x)
    ax.margins(y=0.22)
    ax.grid(axis="y")
bars = [("Meal", grid[1, 4:]), ("ReservedRoomType", grid[2, :2]), ("CustomerType", grid[2, 2:4]), ("BookedWeekday", grid[2, 4:]),
        ("ArrivalDateMonth", grid[3, :3]), ("BookedMonth", grid[3, 3:]), ("Country", grid[4, :]), ("Agent", grid[5, :])]
for col, place in bars:
    ax = fig.add_subplot(place)
    values, reference = effects[col]
    ax.bar(values.index, values, width=0.7, color=np.where(values < 0, RED, BLUE))
    ax.axhline(0, color="#999999", lw=0.7)
    ax.set_title(f"{col} (vs {REFERENCE.get(col, reference)})", loc="left")
    ax.tick_params(axis="x", length=0, rotation=90 if len(values) > 12 else 0,
                   labelsize=6 if len(values) > 6 or col == "CustomerType" else 7)
    ax.grid(axis="y")
    ax.margins(x=0.02)
fig.supylabel(f"change in price (EUR) for a typical {typical_price:.0f} EUR booking", fontsize=8, x=0.035)
save(fig, "lr_effects.png")


# ---------- 4. and 5. predicted vs actual on the test months ----------
def predicted_vs_actual(model, title, name):
    predicted = model.predict(test[list(model.feature_names_in_)])
    errors = predicted - test_adr
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 2.7))
    top = 520
    ax1.scatter(test_adr, predicted, s=3, alpha=0.2, color=BLUE, linewidths=0, rasterized=True)
    ax1.plot([0, top], [0, top], color=INK, lw=0.9, ls="--")
    ax1.annotate("perfect prediction", (395, 395), xytext=(-4, 4), textcoords="offset points", ha="right", fontsize=7, color=MUTED)
    ax1.set(xlim=(0, top), ylim=(0, top), xlabel="actual ADR (EUR)", ylabel="predicted ADR (EUR)")
    ax1.set_title(f"{title}, test months", loc="left")
    ax1.grid()
    inside = np.abs(errors) <= 100
    ax2.hist(errors[inside], bins=np.arange(-100, 101, 5), color=BLUE, edgecolor="white", linewidth=0.5)
    ax2.axvline(0, color=INK, lw=0.9)
    ax2.axvline(errors.mean(), color=ORANGE, lw=1.6)
    ax2.annotate(f"mean {errors.mean():.1f}".replace("-", "\u2212"), (errors.mean(), 1), xycoords=("data", "axes fraction"),
                 xytext=(-4, -8), textcoords="offset points", ha="right", fontsize=7)
    ax2.set(xlabel="prediction \u2212 actual (EUR)", ylabel="bookings", xlim=(-100, 100))
    ax2.set_title(f"Errors ({(~inside).sum()} beyond \u00b1100 EUR not shown)", loc="left")
    ax2.grid(axis="y")
    fig.tight_layout()
    save(fig, name)
    print(f"   MAE {np.abs(errors).mean():.3f}, mean error {errors.mean():.3f}, highest prediction {predicted.max():.0f}")


predicted_vs_actual(ridge, "Tuned Ridge", "ridge_tuned_test.png")
predicted_vs_actual(forest_tuned, "Tuned Random Forest", "rf_tuned_test.png")


# ---------- 6. Ridge coefficients ----------
names = ridge.regressor_.named_steps["prep"].get_feature_names_out()
weights = pd.Series(ridge.regressor_.named_steps["model"].coef_, index=names)
weights = weights.reindex(weights.abs().sort_values().index).tail(15)
fig, ax = plt.subplots(figsize=(4.8, 3.3))
ax.barh([n.replace("_", " ") for n in weights.index], weights.abs(), height=0.65, color=np.where(weights < 0, RED, BLUE))
ax.set_xlabel("size of the coefficient (Box-Cox scale)")
ax.set_title("Tuned Ridge: 15 largest effects", loc="left")
ax.grid(axis="x")
ax.legend(handles=[Patch(color=BLUE, label="raises the price"), Patch(color=RED, label="lowers the price")], loc="lower right")
fig.tight_layout()
save(fig, "ridge_coefficients.png")


# ---------- 7. and 8. forest importance ----------
def importance(model, title, name, top):
    inner = model.regressor_
    share = pd.Series(inner.named_steps["model"].feature_importances_, index=inner.named_steps["prep"].get_feature_names_out())
    share = share.sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(4.8, 0.2 * top + 0.75))
    ax.barh(share.index, share, height=0.65, color=BLUE)
    for i, v in enumerate(share):
        ax.annotate(f"{v:.2f}", (v, i), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7)
    ax.set_xlabel("importance (share of the error reduction)")
    ax.set_title(title, loc="left")
    ax.set_xlim(0, 0.32)   # same scale in both figures
    ax.grid(axis="x")
    fig.tight_layout()
    save(fig, name)
    print("  ", share.iloc[::-1].head(5).round(3).to_dict())


importance(forest, "Baseline Random Forest: top 10 features", "rf_importance_baseline.png", 10)
importance(forest_tuned, "Tuned Random Forest: top 15 features", "rf_tuned_importance.png", 15)


# ---------- 9. the randomized search ----------
tried = pd.read_csv(ROOT / "outputs/tables/regression/RandomForest/rf_cv_results.csv")
mae = -tried["mean_test_score"]
best = int(mae.idxmin())
fig, ax = plt.subplots(figsize=(5.6, 2.5))
ax.plot(mae.index, mae.cummin(), drawstyle="steps-post", color=ORANGE, lw=1.8, label="best so far", zorder=2)
ax.scatter(mae.index, mae, s=18, color=BLUE, edgecolor="white", linewidth=0.6, label="combination", zorder=3)
ax.annotate(f"best {mae[best]:.2f} (combination {best})", (best, mae[best]), xytext=(4, -11), textcoords="offset points", fontsize=7)
ax.set(xlabel="combination tried", ylabel="CV MAE (EUR)", ylim=(mae.min() - 0.4, mae.max() + 0.25))
ax.set_title("Random Forest: randomized search", loc="left")
ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
ax.grid()
fig.tight_layout()
save(fig, "rf_search.png")
print(f"   {len(tried)} combinations, best {mae[best]:.3f}")

# ---------- numbers quoted in the report ----------
print("rho", rho.round(3).to_dict())
print("eta2", eta2.round(3).to_dict())
pairs = V.where(np.triu(np.ones(V.shape, dtype=bool), k=1)).stack()
print("V > 0.6:", {f"{a}/{b}": round(v, 2) for (a, b), v in pairs[pairs > 0.6].sort_values(ascending=False).items()})
print("effects:", {"room G": effects["ReservedRoomType"][0]["G"], "half board": effects["Meal"][0]["HB"],
                   "January": effects["ArrivalDateMonth"][0]["Jan"], **{f"+1 {c}": euros(slope[c]) for c in ("Adults", "Children", "MonthIdx")},
                   "100 days": euros(100 * slope["LeadTime"])})
