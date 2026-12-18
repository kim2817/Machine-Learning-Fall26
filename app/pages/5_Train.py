import pandas as pd
import streamlit as st

import config
import jobs
from utils import classification_results, clear_caches

st.set_page_config(page_title="Train", layout="wide")
st.title("Train models")
st.write(
    "Runs the training scripts (`python main.py train ...`) in the background: every chosen model family is trained "
    "in its baseline and tuned versions with the same split, folds and metrics, and the fitted pipelines, tables "
    "and figures are saved. When the run finishes, the rest of the app switches to the new results automatically."
)

FAMILY_OF = {"logreg": "LogReg", "random_forest": "RandomForest", "xgboost": "XGBoost", "mlp": "MLP"}
DURATION = {"logreg": "minutes", "random_forest": "tens of minutes", "xgboost": "the longest (64-setting grid)",
            "mlp": "tens of minutes"}

running = jobs.is_running()

# ---------- start a run ----------
left, right = st.columns(2)
task = left.selectbox("Task", list(jobs.TASKS), disabled=running)
models = list(jobs.TASKS[task])
model = right.selectbox("Model", ["all"] + models, disabled=running,
                        format_func=lambda m: "all model families" if m == "all" else
                        f"{FAMILY_OF.get(m, m)} ({DURATION.get(m, '')})")

st.caption(
    f"Settings from config.yaml (seed, split, CV folds, XGBoost device). Output: "
    f"`artifacts/trained/{task}/<family>`, `outputs/tables/{task}/<family>`, `outputs/figures/{task}/<family>`. "
    "Existing files there are replaced; the pretrained models in artifacts/pretrained are never touched.")
if st.button("Start training", type="primary", disabled=running):
    jobs.start(task, model)
    st.rerun()

# ---------- current run ----------
st.subheader("Current run")


@st.fragment(run_every="2s" if running else None)
def monitor():
    s = jobs.status()
    if s is None:
        st.info("No training run started since the app was launched.")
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
    elif s["state"] == "finished":
        st.success("Training finished; the app now uses the new models and results.")
    elif s["state"] == "failed":
        st.error(f"Training failed (exit code {s['returncode']}); see the log below.")
    else:
        st.warning("Training was stopped. Families that had finished before the stop keep their new results.")

    st.code(jobs.tail(s["log"]) or "(waiting for output...)", language="text")


monitor()

# ---------- results of the trained families ----------
status = jobs.status()
if status and status["state"] in ("finished", "stopped") and status["task"] == "classification":
    st.subheader("New results")
    trained = [FAMILY_OF[m] for m in (list(jobs.TASKS["classification"]) if status["model"] == "all" else [status["model"]])]
    results = classification_results()
    new = results[results["Family"].isin(trained) & (results["Source"] == "trained in app")]
    if len(new):
        cols = ["Model", "CV Accuracy", "CV F1", "Test Acc", "Test F1", "Test ROC-AUC", "Train Time (s)", "CV Fit Time (s)"]
        st.dataframe(new[[c for c in cols if c in new]], hide_index=True, width="stretch")

# ---------- which results the app is using ----------
st.subheader("Results the app is using")
st.dataframe(pd.DataFrame([{
    "Family": family,
    "Source": "trained in app" if config.clf_trained_by_script(family) else "pretrained",
    "Models": config.clf_dir("models", family).relative_to(config.ROOT).as_posix(),
    "Tables": config.clf_dir("results", family).relative_to(config.ROOT).as_posix(),
} for family in config.CLF_FAMILIES]), hide_index=True, width="stretch")

logs = jobs.past_logs()
if logs:
    with st.expander(f"Earlier training logs ({len(logs)})"):
        chosen = st.selectbox("Log", logs, format_func=lambda p: p.name)
        st.code(jobs.tail(chosen, lines=200), language="text")
