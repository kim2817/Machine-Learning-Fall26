import json

import joblib
import pandas as pd
import streamlit as st

import config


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
    """Every model file under artifacts/ (pretrained and trained), plus the two deployed models."""
    rows = [{"Source": "deployed", "Task": "classification", "Group": config.DEPLOYED_CLASSIFIER_NAME,
             "path": config.deployed_classifier()},
            {"Source": "deployed", "Task": "regression", "Group": config.DEPLOYED_REGRESSOR_NAME,
             "path": config.DEPLOYED_REGRESSOR}]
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
