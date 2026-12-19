from datetime import date

import pandas as pd
import streamlit as st

import config
from forms import booking_form
from inference import classification_frame
from utils import (all_classification_models, classification_configs, classification_results, load_csv, load_json,
                   load_model, mean_of, show_figures)

st.set_page_config(page_title="Classification", layout="wide")
st.title("Classification: IsCanceled")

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
    configs = classification_configs(family)
    tuned = [name for name, info in configs.items() if "best_params" in info]
    name = st.radio("Model", tuned, horizontal=True, key="tune_model")
    info = configs[name]
    best_cv = {k: v for k, v in info.items() if k.startswith("best_cv")}
    a, b = st.columns(2)
    a.markdown(f"**Source:** {info['Source']}" + (f" ({info['trained_at'].replace('T', ' ')})" if "trained_at" in info else "") + "  \n"
               f"**Search:** {info.get('search_method') or '-'}  \n"
               f"**Optimization metric:** {info['optimization_metric']}  \n"
               + "  \n".join(f"**{k.replace('_', ' ').capitalize()}:** {v:.4f}" for k, v in best_cv.items()))
    b.markdown("**Best configuration**")
    b.json(info["best_params"])
    extra = {k: v for k, v in info.items() if k in ("best_threshold", "pca_n_components", "lda_n_components")}
    if extra:
        b.json(extra)
    if "search_space" in info:
        st.markdown("**Search space**")
        st.json(info["search_space"], expanded=False)
    if "search_time" in info:
        st.markdown("**Search cost** (fit time summed over all candidates and folds, and the final refit)")
        st.dataframe(pd.DataFrame([info["search_time"]]), hide_index=True, width="stretch")

    cv_path = info["results_dir"] / f"{prefix}_cv_results.csv"
    if cv_path.exists() and (info.get("search") or info["Source"] == "pretrained"):   # none for hyperparameters set directly
        cv = load_csv(cv_path)
        if "Search" in cv and info.get("search"):
            cv = cv[cv["Search"] == info["search"]]
        if len(cv):
            st.markdown("**Top 10 configurations (CV score)**")
            keep = ["rank_test_score", "mean_test_score", "std_test_score", "mean_fit_time"] + \
                   [c for c in cv.columns if c.startswith("param_")]
            top = cv.sort_values("rank_test_score").head(10)[keep]
            st.dataframe(top.dropna(axis=1, how="all"), hide_index=True, width="stretch")

# ---------- PCA / LDA ----------
with dimred_tab:
    dimred = results[results["Family"].isin(["LogReg", "MLP"])]
    st.dataframe(dimred[["Family", "Model", "Source", "CV Accuracy", "CV F1", "CV ROC-AUC", "Test Acc", "Test F1",
                         "Test ROC-AUC"]], hide_index=True, width="stretch")
    lr, mlp = classification_configs("LogReg"), classification_configs("MLP")

    def pca_kept(info):
        """'35 components', '0.95 of the variance' or '24 components (0.9 of the variance)'."""
        k, share = info.get("pca_n_components"), info.get("best_params", {}).get("reduce__n_components")
        if isinstance(k, int):
            return f"{k} components" + (f" ({share} of the variance)" if share is not None else "")
        share = k if k is not None else share
        return None if share is None else f"{share} of the variance"

    lines = [f"- **{name}:** {kept}" for cfg in (lr, mlp) for name, info in cfg.items()
             if name.startswith("PCA") and (kept := pca_kept(info))]
    lines.append("- **LDA components:** 1 (at most number of classes − 1 for a binary target)")
    st.markdown("\n".join(lines))
    a, b, c = st.columns(3)
    for col, (family, name) in zip((a, b, c), [("LogReg", "logreg_pca_explained_variance"),
                                               ("MLP", "mlp_pca_explained_variance"),
                                               ("LogReg", "logreg_lda_projection")]):
        path = config.clf_path("images", family, f"{name}.png")
        if path.exists():
            col.image(str(path), caption=name.replace("_", " "))

# ---------- figures ----------
with figures_tab:
    family = st.radio("Model family", list(config.CLF_FAMILIES), horizontal=True, key="fig_family")
    new, old = (root / family for root in config.CLF_DIRS["images"])
    folder = old
    if new.exists() and any(new.glob("*.png")):
        folder = new if st.radio("Figures of", ["trained in app", "pretrained"], horizontal=True,
                                 key="fig_source") == "trained in app" else old
    show_figures(folder)
