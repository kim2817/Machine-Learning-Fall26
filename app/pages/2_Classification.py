from datetime import date

import pandas as pd
import streamlit as st

import config
from forms import booking_form
from inference import classification_frame
from utils import (all_classification_models, classification_results, load_csv, load_json, load_model, mean_of,
                   show_figures)

st.set_page_config(page_title="Classification", layout="wide")
st.title("Classification: IsCanceled")
st.caption(f"Deployed model: **{config.DEPLOYED_CLASSIFIER_NAME}**, chosen by {config.CLF_SELECTION_RULE}.")

results = classification_results()
predict_tab, compare_tab, tuning_tab, dimred_tab, figures_tab = st.tabs(
    ["Predict", "Model comparison", "Hyperparameter tuning", "PCA & LDA", "Figures"])

# ---------- predict ----------
with predict_tab:
    models = all_classification_models()
    deployed = next(k for k, p in models.items() if p == config.deployed_classifier())
    choice = st.selectbox(
        "Model", list(models), index=list(models).index(deployed),
        help="'pretrained' = the notebook models (artifacts/pretrained); 'trained in app' = models from the Train page "
             "(artifacts/trained). The deployed model is selected by default.")
    booking = booking_form("clf_form", extras=("classification",))
    if booking is not None:
        path = models[choice]
        model = load_model(path)
        X = classification_frame(booking, model.feature_names_in_, load_json(config.clf_schema()))
        prob = float(model.predict_proba(X)[0, 1])
        label = int(model.predict(X)[0])
        a, b = st.columns(2)
        a.metric("Prediction", "Canceled" if label else "Not canceled")
        b.metric("Cancellation probability", f"{prob:.1%}")
        st.progress(prob)

        # the same model from the other source (pretrained vs trained in app), if both exist
        new_root, old_root = config.CLF_DIRS["models"]
        other_root = old_root if path.is_relative_to(new_root) else new_root
        other = other_root / path.parent.name / path.name
        if other.exists():
            other_model = load_model(other)
            other_X = classification_frame(booking, other_model.feature_names_in_, load_json(config.clf_schema()))
            other_prob = float(other_model.predict_proba(other_X)[0, 1])
            other_source = "pretrained" if other_root == old_root else "trained in app"
            st.info(f"Same model, **{other_source}** version: "
                    f"{'Canceled' if other_model.predict(other_X)[0] else 'Not canceled'} ({other_prob:.1%})")
        if not date(2015, 7, 1) <= booking["arrival_date"] <= date(2017, 8, 31):
            st.warning("The arrival date is outside the training period (Jul 2015 to Aug 2017): "
                       "the model has never seen this year, so the prediction is an extrapolation.")
        with st.expander("Model input (after deriving IsDomestic, CountryGroup, HasAgent, AgentGroup)"):
            st.dataframe(X.T.rename(columns={0: "value"}).astype(str), width="stretch")

# ---------- comparison ----------
with compare_tab:
    st.write("Every model family, baseline and tuned. CV = 5-fold stratified CV on the training set; "
             "Test = the held-out 20% test set, evaluated once.")
    st.write(f"**Deployed** = the model the app predicts with by default ({config.CLF_SELECTION_RULE}). "
             "Every other model is still saved and can be picked in the Predict tab.")
    view = results.drop(columns="Family").copy()
    view.insert(1, "Role", view["Model"].map(lambda m: "★ Deployed" if m == config.DEPLOYED_CLASSIFIER_NAME else ""))
    st.dataframe(view, hide_index=True, width="stretch", height=35 * (len(view) + 1) + 3,
                 column_config={"Model": st.column_config.TextColumn(pinned=True)})

    main = results[~results["Model"].str.contains("PCA|LDA")].copy()
    main["CV Accuracy (mean)"] = main["CV Accuracy"].map(mean_of)
    st.subheader("Accuracy by model (without dimensionality reduction)")
    st.bar_chart(main.set_index("Model")[["CV Accuracy (mean)", "Test Acc"]], stack=False, horizontal=True)

    st.subheader("Baseline vs tuned")
    rows = []
    for family, group in main.groupby("Family", sort=False):
        base = group[group["Model"].str.contains("Baseline")]
        tuned = group[group["Model"].str.endswith("(Tuned)")]
        if len(base) and len(tuned):
            b, t = base.iloc[0], tuned.iloc[0]
            for metric in ["CV Accuracy (mean)", "Test Acc", "Test F1", "Test ROC-AUC"]:
                rows.append({"Family": family, "Metric": metric, "Baseline": b[metric], "Tuned": t[metric],
                             "Change": t[metric] - b[metric]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.4f") for c in ["Baseline", "Tuned", "Change"]})

# ---------- tuning ----------
with tuning_tab:
    family = st.radio("Model family", list(config.CLF_FAMILIES), horizontal=True, key="tune_family")
    prefix = config.CLF_FAMILIES[family]
    best = load_json(config.clf_dir("results", family) / f"{prefix}_best_config.json")
    a, b = st.columns(2)
    a.markdown(f"**Search:** {best.get('search_method', '-')}  \n"
               f"**Optimization metric:** {best.get('optimization_metric', '-')}  \n"
               f"**Random state:** {best.get('random_state', '-')}")
    best_params = best.get("best_params") or next(
        (m["best_params"] for m in best.get("models", {}).values() if "best_params" in m), {})
    b.markdown("**Best configuration**")
    b.json(best_params)
    if "search_space" in best:
        st.markdown("**Search space**")
        st.json(best["search_space"], expanded=False)
    if "models" in best:
        with st.expander("Settings of every saved variant"):
            st.json(best["models"])
    if "search_time" in best:
        st.markdown("**Search cost** (fit time summed over all candidates and folds, and the final refit)")
        st.dataframe(pd.DataFrame(best["search_time"]).T, width="stretch")

    cv_path = config.clf_dir("results", family) / f"{prefix}_cv_results.csv"
    if cv_path.exists():
        cv = load_csv(cv_path)
        if "Search" not in cv:
            cv.insert(0, "Search", f"{prefix}_tuned")
        st.markdown("**Top 10 configurations per search (CV score)**")
        keep = ["Search", "rank_test_score", "mean_test_score", "std_test_score", "mean_fit_time"] + \
               [c for c in cv.columns if c.startswith("param_")]
        top = cv.sort_values(["Search", "rank_test_score"]).groupby("Search").head(10)[keep]
        st.dataframe(top.dropna(axis=1, how="all"), hide_index=True, width="stretch")

# ---------- PCA / LDA ----------
with dimred_tab:
    st.write("Original features vs PCA vs LDA, all fitted inside the pipeline on the training folds only.")
    dimred = results[results["Family"].isin(["LogReg", "MLP"])]
    st.dataframe(dimred[["Family", "Model", "CV Accuracy", "CV F1", "CV ROC-AUC", "Test Acc", "Test F1", "Test ROC-AUC"]],
                 hide_index=True, width="stretch")
    lr = load_json(config.clf_dir("results", "LogReg") / "logreg_best_config.json")["models"]
    mlp = load_json(config.clf_dir("results", "MLP") / "mlp_best_config.json")["models"]
    st.markdown(
        f"- **PCA components kept:** Logistic Regression {lr['PCA + LR (Baseline)']['pca_n_components']} "
        f"(share of variance), MLP {mlp['PCA + MLP (Tuned)']['pca_n_components']} components\n"
        f"- **LDA components:** {lr['LDA + LR (Baseline)']['lda_n_components']} "
        "(at most number of classes − 1 for a binary target)")
    a, b, c = st.columns(3)
    for col, (family, name) in zip((a, b, c), [("LogReg", "logreg_pca_explained_variance"),
                                               ("MLP", "mlp_pca_explained_variance"),
                                               ("LogReg", "logreg_lda_projection")]):
        path = config.clf_dir("images", family) / f"{name}.png"
        if path.exists():
            col.image(str(path), caption=name.replace("_", " "))

# ---------- figures ----------
with figures_tab:
    family = st.radio("Model family", list(config.CLF_FAMILIES), horizontal=True, key="fig_family")
    show_figures(config.clf_dir("images", family))
