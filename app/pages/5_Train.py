import copy
import importlib
from pathlib import Path

import streamlit as st

import pandas as pd

import config
import jobs   # also puts the project root on sys.path, so src/ can be imported
from utils import classification_configs, classification_results, clear_caches, regression_results

st.set_page_config(page_title="Train", layout="wide")
st.title("Train models")

FAMILY_OF = {"logreg": "LogReg", "random_forest": "RandomForest", "xgboost": "XGBoost", "mlp": "MLP",
             "linear": "LinearRegression", "kmeans": "K-Means", "agglo": "Agglomerative", "gmm": "Gaussian Mixture",
             "dbscan": "DBSCAN", "hdbscan": "HDBSCAN"}
DURATION = {
    "classification": {"logreg": "minutes", "random_forest": "tens of minutes",
                       "xgboost": "the longest (64-setting grid)", "mlp": "tens of minutes"},
    "regression": {"linear": "about a minute", "random_forest": "minutes",
                   "xgboost": "the longest (50 Optuna trials)"},
    "clustering": {"kmeans": "minutes", "agglo": "minutes", "gmm": "tens of minutes (144 settings)",
                   "dbscan": "minutes", "hdbscan": "tens of minutes"},
}

running = jobs.is_running()


def fresh(module_path):
    """A module from src/, reloaded when its file changes (the app server keeps imported modules in memory)."""
    module = importlib.import_module(module_path)
    mtime = Path(module.__file__).stat().st_mtime
    if getattr(module, "_loaded_mtime", None) != mtime:
        module = importlib.reload(module)
        module._loaded_mtime = mtime
    return module


def family_module(module_path):
    # shared helpers first, so a reloaded script finds their new names
    fresh(module_path.rsplit(".", 1)[0] + ".common")
    return fresh(module_path)


search_space = fresh("src.tuning.search_space")


def search_defaults(module_path):
    """The script's own search space (deep-copied, so nothing in the app can change it)."""
    return copy.deepcopy(search_space.defaults(family_module(module_path)))


def model_ids(task, name):
    """Model name -> id (saved file name) of every model one family can train (as main.py --variants takes them)."""
    return {model: Path(file).stem for model, file in getattr(family_module(jobs.TASKS[task][name]), "MODEL_FILES", {}).items()}


def current_params(name, model):
    """Hyperparameters of the version of this model the app uses now, as {param (any prefix): value}.
    Models saved without their own (the pretrained PCA / LDA + MLP reused the tuned MLP's) take the family's
    first tuned model's, plus their own PCA components."""
    configs = classification_configs(FAMILY_OF[name])
    info = configs.get(model, {})
    best = info.get("best_params") or next((i["best_params"] for i in configs.values() if i.get("best_params")), {})
    params = {}
    for key, value in best.items():
        if isinstance(value, str):   # older files store every value as text
            try:
                value = search_space.parse_one(value)
            except ValueError:
                pass
        params[key] = tuple(value) if isinstance(value, list) else value
    if isinstance(info.get("pca_n_components"), int):
        params.setdefault("reduce__n_components", info["pca_n_components"])
    return params


def param_editor(task, name, model):
    """One value per hyperparameter of a tuned model, trained on directly (no search).
    Returns ({param: text} for main.py, errors)."""
    module = family_module(jobs.TASKS[task][name])
    grid = search_defaults(jobs.TASKS[task][name])[next(s for s in module.TUNED_BY[model] if s.startswith("PARAM_GRID"))]
    current = current_params(name, model)
    prefix = f"hp_{task}_{name}_{model}_"
    texts = {}
    cols = st.columns(3)
    for j, (key, first) in enumerate(search_space.grid_params(grid).items()):
        default = current.get(key, current.get(key.split("__", 1)[-1], first))   # the model in use, else the grid's first value
        label = key.split("__", 1)[-1] + (" (PCA)" if key.startswith("reduce__") and "PCA" in model else
                                          " (LDA)" if key.startswith("reduce__") else "")
        col = cols[j % 3]
        if key in search_space.CHOICES:
            options = search_space.CHOICES[key]
            value = col.selectbox(label, options, index=options.index(default) if default in options else 0,
                                  format_func=str, key=prefix + key, disabled=running)
            texts[key] = search_space.format_values([value])
        else:
            texts[key] = col.text_input(label, search_space.format_values([default]), key=prefix + key,
                                        disabled=running, help=f"{key}: one value")
    try:
        search_space.parse_fixed(texts)
        return texts, []
    except ValueError as err:
        return texts, [f"{model}: {err}"]


# ---------- start a run ----------
left, right = st.columns(2)
task = left.selectbox("Task", list(jobs.TASKS), disabled=running)
families = list(jobs.TASKS[task])
family = right.selectbox("Model family", ["all"] + families, disabled=running,
                         format_func=lambda m: "all model families" if m == "all" else
                         f"{FAMILY_OF.get(m, m)} ({DURATION[task].get(m, '')})")
selected = families if family == "all" else [family]
ids = {fam: model_ids(task, fam) for fam in selected}
options = [m for fam in selected for m in ids[fam]]
if task == "classification":
    chosen = st.multiselect("Models", options, default=options, key=f"models_{task}_{family}", disabled=running)
    variants = None if set(chosen) == set(options) else [ids[fam][m] for fam in selected for m in ids[fam] if m in chosen]
else:   # the regression / clustering scripts always train every model of their family
    chosen, variants = options, None
    if options:
        st.caption("Models: " + ", ".join(options))

all_overrides, all_errors = {}, []
tuned = {fam: [m for m in chosen if m in ids[fam] and m in getattr(family_module(jobs.TASKS[task][fam]), "TUNED_BY", {})]
         for fam in selected}
if any(tuned.values()):
    with st.expander("Hyperparameters", expanded=True):
        for fam in [f for f in selected if tuned[f]]:
            for model in tuned[fam]:
                st.markdown(f"**{model}**")
                texts, errors = param_editor(task, fam, model)
                all_errors += errors
                all_overrides.setdefault(fam, {"fixed": {}})["fixed"][model] = texts
        if st.button("Reset to the values of the models in use", disabled=running):
            for key in [k for k in st.session_state if k.startswith("hp_")]:
                del st.session_state[key]
            st.rerun()

for err in all_errors:
    st.error(err)
if st.button("Start training", type="primary", disabled=running or bool(all_errors) or (task == "classification" and not chosen)):
    jobs.start(task, family, variants, all_overrides or None)
    st.rerun()

# ---------- current run ----------
st.subheader("Current run")


@st.fragment(run_every="2s" if running else None)
def monitor():
    s = jobs.status()
    if s is None:
        st.write("No run yet.")
        return
    minutes, seconds = divmod(int(s["elapsed"]), 60)
    a, b, c = st.columns([2, 1, 1])
    a.markdown(f"`{s['command']}`")
    b.metric("State", s["state"])
    c.metric("Elapsed", f"{minutes} min {seconds:02d} s")

    if s["state"] == "running":
        if st.button("Stop training"):
            jobs.stop()
            st.rerun(scope="app")
    elif jobs.mark_reloaded():   # the run just ended: read the new files everywhere, refresh once
        clear_caches()
        st.rerun(scope="app")
    elif s["state"] == "failed":
        st.error(f"Training failed (exit code {s['returncode']}); see the log below.")

    st.code(jobs.tail(s["log"]) or "(waiting for output...)", language="text")


monitor()

# ---------- results ----------
status = jobs.status()
clf_results = classification_results()
clf_cols = ["Family", "Model", "Source", "CV Accuracy", "CV F1", "Test Acc", "Test F1", "Test ROC-AUC",
            "Train Time (s)", "CV Fit Time (s)"]
reg_results = regression_results()
reg_cols = ["Family", "Model", "Source", "CV MAE", "CV R2", "Test MAE", "Test RMSE", "Test R2", "Fit time (s)",
            "CV fit time (s)"]
if status and status["state"] in ("finished", "stopped") and status["task"] != "clustering":   # clustering: see its page
    run_families = list(jobs.TASKS[status["task"]]) if status["model"] == "all" else [status["model"]]
    if status["task"] == "classification":
        results, cols = clf_results, clf_cols
        trained = [m for fam in run_families for m, v in model_ids("classification", fam).items()
                   if status["variants"] is None or v in status["variants"]]
        new = results[results["Model"].isin(trained) & (results["Source"] == "trained in app")]
    else:
        results, cols = reg_results, reg_cols
        trained = [FAMILY_OF[m] for m in run_families]
        new = results[results["Family"].isin(trained) & (results["Source"] == "main.py")]
    if len(new):
        st.subheader("New results")
        st.dataframe(new[[c for c in cols if c in new]], hide_index=True, width="stretch")

st.subheader("Results the app is using")
st.markdown("**Classification**")
st.dataframe(clf_results[[c for c in clf_cols if c in clf_results]], hide_index=True, width="stretch",
             height=35 * (len(clf_results) + 1) + 3)
st.markdown("**Regression**")
st.dataframe(reg_results[[c for c in reg_cols if c in reg_results]], hide_index=True, width="stretch",
             height=35 * (len(reg_results) + 1) + 3)

st.markdown("**Where each family's files come from**")
using = []
for family in config.CLF_FAMILIES:   # per model: the app-trained file if there is one, else the pretrained one
    sources = set(clf_results.loc[clf_results["Family"] == family, "Source"])
    using.append({"Task": "classification", "Family": family,
                  "Source": " + ".join(s for s in ("trained in app", "pretrained") if s in sources) or "-",
                  "Models": " | ".join(d.relative_to(config.ROOT).as_posix() + "/" + family
                                       for d in config.CLF_DIRS["models"]),
                  "Tables": " | ".join(d.relative_to(config.ROOT).as_posix() + "/" + family
                                       for d in config.CLF_DIRS["results"])})
for family in config.REG_FAMILIES:
    if config.reg_trained_by_script(family):
        source, models, tables = "trained in app", config.reg_dir("models", family), config.reg_dir("results", family)
    else:
        source, models, tables = "pretrained", config.REG_MODELS / family, config.REG_RESULTS
    using.append({"Task": "regression", "Family": family, "Source": source,
                  "Models": models.relative_to(config.ROOT).as_posix(),
                  "Tables": tables.relative_to(config.ROOT).as_posix()})
for algo in config.CLU_ALGOS:
    trained_here = config.clu_trained_by_script(algo)
    using.append({"Task": "clustering", "Family": config.CLU_NAMES[algo],
                  "Source": "trained in app" if trained_here else "pretrained",
                  "Models": config.clu_dir("models", algo).relative_to(config.ROOT).as_posix(),
                  "Tables": config.clu_dir("results", algo).relative_to(config.ROOT).as_posix() if trained_here else "-"})
st.dataframe(pd.DataFrame(using), hide_index=True, width="stretch")

logs = jobs.past_logs()
if logs:
    with st.expander(f"Earlier training logs ({len(logs)})"):
        chosen_log = st.selectbox("Log", logs, format_func=lambda p: p.name)
        st.code(jobs.tail(chosen_log, lines=200), language="text")
