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
    files = sorted(folder.glob("*.png"))
    if not files:
        st.caption(f"No figures in {folder.name}/")
        return
    grid = st.columns(cols)
    for i, f in enumerate(files):
        grid[i % cols].image(str(f), caption=f.stem.replace("_", " "), width="stretch")


def mean_of(value):
    """'0.8588 ± 0.0036' -> 0.8588 (the classification tables store CV results as text)."""
    if isinstance(value, str):
        return float(value.split("±")[0])
    return value


@st.cache_data
def classification_results():
    """All classification comparison tables in one frame, with Family and Source columns."""
    frames = []
    for family, prefix in config.CLF_FAMILIES.items():
        path = config.clf_dir("results", family) / f"{prefix}_comparison.csv"
        if path.exists():
            source = "trained in app" if config.clf_trained_by_script(family) else "pretrained"
            frames.append(pd.read_csv(path).assign(Family=family, Source=source))
    return pd.concat(frames, ignore_index=True)


def classification_models():
    """'Family / file' -> path of every classification pipeline the app uses."""
    return {f"{family} / {p.stem}": p
            for family in config.CLF_FAMILIES
            for p in sorted(config.clf_dir("models", family).glob("*.joblib"))}


@st.cache_data
def regression_results() -> pd.DataFrame:
    """Baseline and tuned rows of every regression family, with Family, Version and Source columns:
    the main.py run if there is one, else the rows copied from the notebooks."""
    notebook = pd.read_csv(config.REG_RESULTS / "regression_comparison.csv")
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
            frame = notebook[notebook["Family"] == family].assign(Source="notebook")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def regression_models():
    """'Family / file' -> path of every regression model the Predict tab can use.

    main.py models for the families it has trained; otherwise the pretrained copies of the notebook models
    (only XGBoost saved models; the Linear Regression and Random Forest notebooks saved none).
    """
    models = {}
    for family in config.REG_FAMILIES:
        if config.reg_trained_by_script(family):
            for path in sorted(config.reg_dir("models", family).glob("*.joblib")):
                models[f"{family} / {path.stem}"] = path
        elif family == "XGBoost":
            for name in ["baseline", "tuned"]:
                path = config.REG_MODELS / family / f"{name}.joblib"
                if path.exists():
                    models[f"{family} / {name} (notebook)"] = path
    return models


def regression_tuning(family):
    """(best configuration, source) of one regression family."""
    if config.reg_trained_by_script(family):
        prefix = config.REG_FAMILIES[family]
        return load_json(config.reg_dir("results", family) / f"{prefix}_best_config.json"), "main.py"
    return load_json(config.REG_RESULTS / "regression_tuning.json")[family], "notebook"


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
             "path": config.deployed_regressor()}]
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
