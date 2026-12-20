import json
import sys

import joblib
import pandas as pd
import streamlit as st

import config

# the main.py Linear / Random Forest regressors call functions from src.regression when they predict,
# so the project root must be importable when they are loaded
if str(config.ROOT) not in sys.path:
    sys.path.append(str(config.ROOT))


@st.cache_data
def load_csv(path, **kwargs):
    return pd.read_csv(path, **kwargs)


@st.cache_data
def load_json(path):
    with open(path) as f:
        return json.load(f)


@st.cache_resource
def load_model(path):
    """Load a saved artifact once per session. XGBoost models trained on a GPU are moved to the CPU."""
    model = joblib.load(path)
    last = model[-1] if hasattr(model, "steps") else model
    if hasattr(last, "get_xgb_params"):
        last.set_params(device="cpu")
    return model


def show_figures(folder, cols=2):
    """Show every png in a folder."""
    files = sorted(folder.glob("*.png")) if folder.exists() else []
    if not files:
        st.write(f"No figures in {folder.name}/")
        return
    grid = st.columns(cols)
    for i, f in enumerate(files):
        grid[i % cols].image(str(f), caption=f.stem.replace("_", " "), width="stretch")


def mean_of(value):
    """'0.8588 ± 0.0036' -> 0.8588 (the classification tables store CV results as text)."""
    if isinstance(value, str):
        return float(value.split("±")[0])
    return value


SOURCES = ("pretrained", "trained in app")


def _clf_results_dirs(family):
    new, old = config.CLF_DIRS["results"]
    return {"pretrained": old / family, "trained in app": new / family}


@st.cache_data
def classification_results():
    """Every classification model's row of its comparison table, with Family and Source columns.
    A model retrained in the app shows its new row; the others keep their pretrained row."""
    frames = []
    for family, prefix in config.CLF_FAMILIES.items():
        rows = [pd.read_csv(path).assign(Family=family, Source=source)
                for source, folder in _clf_results_dirs(family).items()
                if (path := folder / f"{prefix}_comparison.csv").exists()]
        if rows:
            both = pd.concat(rows, ignore_index=True)
            order = {m: i for i, m in enumerate(dict.fromkeys(both["Model"]))}   # pretrained order first
            frames.append(both.drop_duplicates("Model", keep="last")
                          .sort_values("Model", key=lambda s: s.map(order), kind="stable"))
    return pd.concat(frames, ignore_index=True)


# search names in the pretrained cv_results files (the notebooks' naming)
PRETRAINED_SEARCH = {"LR (Tuned)": "logreg_tuned", "PCA + LR (Tuned)": "pca_tuned", "LDA + LR (Tuned)": "lda_tuned",
                     "Random Forest (Tuned)": "rf_tuned", "XGBoost (Tuned)": "xgboost_tuned",
                     "MLP (Tuned)": "mlp_tuned", "MLP (Tuned + Threshold)": "mlp_tuned"}


@st.cache_data
def classification_configs(family):
    """Model name -> its best-configuration entry (search, best parameters, ...) with Source and the folder of
    its results, from the app-trained run if that model was retrained, else from the pretrained run."""
    prefix = config.CLF_FAMILIES[family]
    out = {}
    for source, folder in _clf_results_dirs(family).items():
        path = folder / f"{prefix}_best_config.json"
        if not path.exists():
            continue
        with open(path) as f:
            data = json.load(f)
        top = {k: v for k, v in data.items() if k != "models"}
        for name, info in data.get("models", {}).items():
            info = dict(info)
            if source == "pretrained" and "best_params" in info:   # older files keep the search at the top level
                info.setdefault("search_method", top.get("search_method"))
                info.setdefault("search", PRETRAINED_SEARCH.get(name))
                if "search_space" in top and "search_space" not in info:
                    info["search_space"] = top["search_space"]
                    info.update({k: v for k, v in top.items() if k.startswith("best_cv")})
            out[name] = {**info, "Source": source, "results_dir": folder,
                         "optimization_metric": top.get("optimization_metric", "-")}
    return out


@st.cache_data
def regression_results() -> pd.DataFrame:
    """Baseline and tuned rows of every regression family, with Family, Version and Source columns:
    the main.py run if there is one, else the results of the pretrained models."""
    pretrained = pd.read_csv(config.REG_RESULTS / "regression_comparison.csv")
    frames = []
    for family, prefix in config.REG_FAMILIES.items():
        if config.reg_trained_by_script(family):
            frame = pd.read_csv(config.reg_dir("results", family) / f"{prefix}_comparison.csv")
            versions = []
            for name in frame["Model"]:
                if "(Baseline)" in name:
                    versions.append("Baseline")
                else:
                    versions.append("Tuned")
            frame = frame.assign(Family=family, Version=versions, Source="main.py")
        else:
            frame = pretrained[pretrained["Family"] == family].assign(Source="pretrained")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def regression_models():
    """'Family / file' -> path of every regression model the Predict tab can use.

    main.py models for the families it has trained, otherwise the pretrained ones.
    """
    models = {}
    for family in config.REG_FAMILIES:
        if config.reg_trained_by_script(family):
            for path in sorted(config.reg_dir("models", family).glob("*.joblib")):
                models[f"{family} / {path.stem}"] = path
        else:
            for name in ["baseline", "tuned"]:
                path = config.REG_MODELS / family / f"{name}.joblib"
                if path.exists():
                    models[f"{family} / {name} (pretrained)"] = path
    return models


def regression_importance(model, kind="gain"):
    """Share of each feature in one saved regressor, as a Series (feature -> share, adds up to 1).
    XGBoost: its own importance of the given kind; Random Forest: impurity importance;
    Linear Regression / Ridge: |coefficient| on the Box-Cox scale, numbers per standard deviation."""
    if hasattr(model, "get_booster"):
        scores = pd.Series(model.get_booster().get_score(importance_type=kind))
    else:
        pipe = model.regressor_
        last = pipe.named_steps["model"]
        values = last.feature_importances_ if hasattr(last, "feature_importances_") else abs(last.coef_)
        scores = pd.Series(values, index=pipe.named_steps["prep"].get_feature_names_out())
    return scores / scores.sum()


def regression_tuning(family):
    """(best configuration, source) of one regression family."""
    if config.reg_trained_by_script(family):
        prefix = config.REG_FAMILIES[family]
        return load_json(config.reg_dir("results", family) / f"{prefix}_best_config.json"), "main.py"
    return load_json(config.REG_RESULTS / "regression_tuning.json")[family], "pretrained"


@st.cache_data
def clustering_results():
    """(scores, cluster profiles) of the selected clustering model."""
    folder = config.CLU_DIRS["results"][0] / config.DEPLOYED_CLUSTERER
    scores = pd.read_csv(folder / f"{config.DEPLOYED_CLUSTERER}_comparison.csv", index_col=0).loc["tuned"]
    profile = pd.read_csv(folder / f"{config.DEPLOYED_CLUSTERER}_profile.csv", index_col=0)
    return scores, profile


def all_classification_models():
    """Every saved classification pipeline from both sources, newest source first per family:
    'Family / file · source' -> path. Lets the Predict tab compare an app-trained model with the pretrained one."""
    from datetime import datetime
    new_root, old_root = config.CLF_DIRS["models"]
    models = {}
    for family in config.CLF_FAMILIES:
        for root, source in ((new_root, "trained in app"), (old_root, "pretrained")):
            for p in sorted((root / family).glob("*.joblib")):
                when = datetime.fromtimestamp(p.stat().st_mtime).strftime("%b %d %H:%M")
                models[f"{family} / {p.stem} · {source} ({when})"] = p
    return models


def clear_caches():
    """Forget loaded data and models so freshly trained files are read."""
    st.cache_data.clear()
    load_model.clear()


def artifact_table():
    """Every model file under artifacts/ (pretrained and trained), plus the three deployed models."""
    rows = [{"Source": "deployed", "Task": "classification", "Group": config.DEPLOYED_CLASSIFIER_NAME,
             "path": config.deployed_classifier()},
            {"Source": "deployed", "Task": "regression", "Group": config.DEPLOYED_REGRESSOR_NAME,
             "path": config.deployed_regressor()},
            {"Source": "deployed", "Task": "clustering", "Group": config.DEPLOYED_CLUSTERER_NAME,
             "path": config.deployed_clusterer()}]
    for source in ("pretrained", "trained"):
        for p in sorted((config.ARTIFACTS / source).glob("*/*/*")):
            if p.suffix in (".joblib", ".npy"):
                rows.append({"Source": source, "Task": p.parent.parent.name, "Group": p.parent.name, "path": p})
    return pd.DataFrame([{
        **{k: v for k, v in row.items() if k != "path"},
        "File": row["path"].relative_to(config.ROOT).as_posix(),
        "Found": row["path"].exists(),
        "Size (MB)": round(row["path"].stat().st_size / 1e6, 2) if row["path"].exists() else None,
    } for row in rows])
