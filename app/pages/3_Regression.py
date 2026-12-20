import pandas as pd
import streamlit as st

import config
from forms import booking_form
from inference import load_regression_reference, regression_frame, regression_raw_frame
from utils import (load_csv, load_model, regression_importance, regression_models, regression_results,
                   regression_tuning, show_figures)

st.set_page_config(page_title="Regression", layout="wide")
st.title("Regression: ADR")

results = regression_results()


@st.cache_resource
def reference():
    return load_regression_reference()


def source_of(family):
    if config.reg_trained_by_script(family):
        return "main.py run"
    return "pretrained models"


predict_tab, compare_tab, tuning_tab, importance_tab, figures_tab = st.tabs(
    ["Predict", "Model comparison", "Hyperparameter tuning", "Feature importance", "Figures"])

# ---------- predict ----------
with predict_tab:
    st.write("The prediction point is the moment the booking is made: only fields known then are used "
             "(no assigned room, booking changes, special requests or reservation status).")
    models = regression_models()
    deployed = None
    for name, path in models.items():
        if path == config.deployed_regressor():
            deployed = name
    names = list(models)
    choice = st.selectbox("Model", names, index=names.index(deployed) if deployed in names else 0,
                          help="Any saved regressor can be used; the deployed one is selected by default.")
    st.caption(f"Model file: `{models[choice].relative_to(config.ROOT).as_posix()}`")
    ref = reference()
    st.session_state.setdefault("onbooks_default", ref["onbooks_median"])
    booking = booking_form("reg_form", extras=("regression",))
    if booking is not None:
        model = load_model(models[choice])
        try:
            if hasattr(model, "get_booster"):   # XGBoost: engineered columns with the training categories
                X = regression_frame(booking, list(model.feature_names_in_), ref)
            else:                               # Linear / Random Forest pipeline: raw train.csv columns
                X = regression_raw_frame(booking, list(model.feature_names_in_), ref)
        except ValueError as err:
            st.error(str(err))
        else:
            adr = float(model.predict(X)[0])
            nights = booking["StaysInWeekendNights"] + booking["StaysInWeekNights"]
            a, b, c = st.columns(3)
            a.metric("Predicted ADR", f"{adr:.2f} €")
            b.metric("Nights", nights)
            c.metric("Estimated stay revenue", f"{adr * nights:.2f} €")
            if not pd.Timestamp("2015-07-01").date() <= booking["arrival_date"] <= pd.Timestamp("2017-08-31").date():
                st.warning("The arrival date is outside the training period (Jul 2015 to Aug 2017): "
                           "the price trend is extrapolated.")
            with st.expander("Model input (engineered features)"):
                st.dataframe(X.T.rename(columns={0: "value"}).astype(str), width="stretch")

# ---------- comparison ----------
with compare_tab:
    st.write("CV = expanding time-based folds on the training months; Test = the most recent months "
             "(time-based split, evaluated once). Lower MAE/RMSE and higher R² are better.")
    st.write(f"**Deployed** = the model the app predicts with ({config.REG_SELECTION_RULE}). "
             "Source = where each row comes from: the `main.py` training run if there is one, else the pretrained models.")
    view = results.drop(columns=["Family", "Version"]).copy()
    view.insert(1, "Role", view["Model"].map(lambda m: "★ Deployed" if m == config.DEPLOYED_REGRESSOR_NAME else ""))
    st.dataframe(view, hide_index=True, width="stretch", height=35 * (len(view) + 1) + 3,
                 column_config={"Model": st.column_config.TextColumn(pinned=True)})
    if bool(results["Test MAE"].isna().any()):
        st.info("Empty test cells: those models were only evaluated with cross-validation in their notebooks.")

    st.subheader("MAE (€) by model: CV vs test")
    st.bar_chart(results.set_index("Model")[["CV MAE", "Test MAE"]], stack=False, horizontal=True)

    st.subheader("Baseline vs tuned")
    rows = []
    for family, group in results.groupby("Family", sort=False):
        b = group[group["Version"] == "Baseline"].iloc[0]
        t = group[group["Version"] == "Tuned"].iloc[0]
        for metric in ["CV MAE", "CV R2", "Test MAE", "Test R2"]:
            if pd.notna(b[metric]) and pd.notna(t[metric]):
                rows.append({"Family": family, "Metric": metric, "Baseline": b[metric], "Tuned": t[metric],
                             "Change": t[metric] - b[metric]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ["Baseline", "Tuned", "Change"]})

# ---------- tuning ----------
with tuning_tab:
    family = st.radio("Model family", list(config.REG_FAMILIES), horizontal=True, key="tune_family")
    info, source = regression_tuning(family)
    st.caption(f"Source: {source_of(family)}. CV = expanding time-based folds on the training months; "
               "the test set (latest months) was not used for tuning.")
    a, b = st.columns(2)
    a.markdown(f"**Search:** {info.get('search_method', '-')}  \n"
               f"**Optimization metric:** {info.get('optimization_metric', '-')}  \n"
               f"**Best CV MAE:** {info['best_cv_mae']:.3f} €  \n"
               f"**Random state:** {info.get('random_state', '-')}")
    a.markdown("**Search space**")
    a.json(info["search_space"])
    b.markdown("**Best configuration**")
    b.json(info["best_params"])
    if "fixed_params" in info:
        b.markdown("**Fixed settings**")
        b.json(info["fixed_params"])
    if "search_time_s" in info:
        b.markdown(f"**Search time:** {info['search_time_s']} s")
    elif "search_time" in info:
        b.markdown(f"**Search time:** {info['search_time']}")

    # every setting tried, best first (only written by main.py)
    cv_path = config.reg_dir("results", family) / f"{config.REG_FAMILIES[family]}_cv_results.csv"
    if source == "main.py" and cv_path.exists():
        cv = load_csv(cv_path)
        if "value" in cv.columns:   # Optuna trials: value = mean CV MAE
            top = cv[cv["state"] == "COMPLETE"].sort_values("value").head(10).copy()
            top["CV MAE"] = top["value"]
            keep = ["number", "CV MAE"]
            for col in top.columns:
                if col.startswith("params_") or col.startswith("user_attrs_"):
                    keep.append(col)
        else:   # sklearn search scored with neg_mean_absolute_error: scores are negative errors
            top = cv.sort_values("rank_test_score").head(10).copy()
            top["CV MAE"] = -top["mean_test_score"]
            keep = ["rank_test_score", "CV MAE", "std_test_score", "mean_fit_time"]
            for col in top.columns:
                if col.startswith("param_"):
                    keep.append(col)
        st.markdown("**Top 10 configurations (CV MAE in €)**")
        st.dataframe(top[keep], hide_index=True, width="stretch")

# ---------- importance ----------
with importance_tab:
    imp_choice = st.selectbox("Model", names, index=names.index(deployed) if deployed in names else 0, key="imp_model")
    model = load_model(models[imp_choice])
    kind = "gain"
    if hasattr(model, "get_booster"):
        kind = st.radio("Importance type", ["gain", "weight", "cover"], horizontal=True,
                        help="gain = average loss reduction of the splits on a feature; weight = number of splits.")
    elif hasattr(model.regressor_.named_steps["model"], "feature_importances_"):
        st.caption("Impurity importance: how much the splits on a feature reduce the error, over all trees.")
    else:
        st.caption("Size of each coefficient (Box-Cox scale, numbers per standard deviation). "
                   "Category columns are compared with the category that was left out.")
    scores = regression_importance(model, kind).sort_values(ascending=False)
    if len(scores) > 30:
        st.caption(f"Top 30 of {len(scores)} columns.")
    st.bar_chart(scores.head(30).sort_values(), horizontal=True)

# ---------- figures ----------
with figures_tab:
    family = st.radio("Model family", list(config.REG_FAMILIES), horizontal=True, key="fig_family")
    if config.reg_trained_by_script(family):
        show_figures(config.reg_dir("images", family))
    else:
        st.info("No saved figures yet: this family uses the pretrained models. "
                "Train it on the **Train** page to save predicted-vs-actual and importance plots here.")
