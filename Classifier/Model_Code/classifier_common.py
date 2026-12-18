
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             classification_report, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET = "IsCanceled"
CLASS_NAMES = ["Not canceled", "Canceled"]

# paths are based on this file's location, so they work whatever folder the notebook runs from
CLASSIFIER_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = CLASSIFIER_DIR / "H2_Cleaned_classification.csv"

# metrics reported in cross validation
SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def output_dirs(model_name):
    #Create and return (results, model, image) folders: Results/<model>, Model/<model>, Images/<model>
    dirs = tuple(CLASSIFIER_DIR / kind / model_name for kind in ("Results", "Model", "Images"))
    for output_dir in dirs:
        output_dir.mkdir(parents=True, exist_ok=True)
    return dirs


def load_data():
    #Load the cleaned data and split columns into target, inputs, numeric and categorical
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=[TARGET])  # inputs
    y = df[TARGET]  # target
    categorical = X.select_dtypes(include=["object", "category", "string", "bool"]).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]  # everything thats not categorical
    print(f"Total features: {X.shape[1]} ({len(numeric)} numeric, {len(categorical)} categorical)")
    return df, X, y, numeric, categorical


def split_data(X, y):
    #80/20 stratified train/test split (same for every model)
    return train_test_split(X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)


def make_cv():
    #5 stratified cross validation folds (same for every model)
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def make_preprocess(numeric, categorical):
    #Fresh, unfitted preprocessing: each column group goes through its own pipeline
    return ColumnTransformer([
        # name, transformer pipeline, columns
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),  # fill missing numbers with the column median
            ("sc", StandardScaler()),  # rescale each column to mean 0 std 1
        ]), numeric),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),  # fill missing values with the most common category
            ("oh", OneHotEncoder(  # turn each category into its own 0/1 column
                handle_unknown="infrequent_if_exist",  # new categories go into the infrequent column instead of crashing
                min_frequency=0.005,  # categories with less than 0.5% merged into a single infrequent column
                sparse_output=False,  # dense output required for PCA and LDA
            )),
        ]), categorical),
    ])


def make_evaluator(n_jobs=-1):
    #Return (evaluate_classifier, results_log, fitted_models)
    #results_log gets one row per evaluated model, fitted_models maps name -> fitted estimator
    #Calling this again starts with empty ones, so re-running the notebook starts clean
    #n_jobs is passed to cross_validate (XGBoost uses -2 to leave a core free)
    
    results_log = []
    fitted_models = {}

    def evaluate_classifier(name, estimator, X_tr, y_tr, X_te, y_te, cv_splitter, plot_cm=True):
        cv_res = cross_validate(estimator, X_tr, y_tr, cv=cv_splitter, scoring=SCORING, n_jobs=n_jobs)  # cv on training set only

        estimator.fit(X_tr, y_tr)
        fitted_models[name] = estimator

        y_pred = estimator.predict(X_te)
        y_prob = estimator.predict_proba(X_te)[:, 1]  # probability of canceled

        train_acc = estimator.score(X_tr, y_tr)  # compare with test acc to see overfitting
        test_acc = accuracy_score(y_te, y_pred)

        results_log.append({
            "Model": name,
            "CV Accuracy": f"{cv_res['test_accuracy'].mean():.4f} ± {cv_res['test_accuracy'].std():.4f}",
            "CV F1": f"{cv_res['test_f1'].mean():.4f} ± {cv_res['test_f1'].std():.4f}",
            "CV ROC-AUC": f"{cv_res['test_roc_auc'].mean():.4f} ± {cv_res['test_roc_auc'].std():.4f}",
            "Train Acc": round(train_acc, 4),
            "Test Acc": round(test_acc, 4),
            "Test Precision": round(precision_score(y_te, y_pred), 4),
            "Test Recall": round(recall_score(y_te, y_pred), 4),
            "Test F1": round(f1_score(y_te, y_pred), 4),
            "Test ROC-AUC": round(roc_auc_score(y_te, y_prob), 4),
            "Test PR-AUC": round(average_precision_score(y_te, y_prob), 4),
        })

        print(f"=== {name} ===")
        print(f"Train Accuracy: {train_acc:.4f} | Test Accuracy: {test_acc:.4f}")
        print(classification_report(y_te, y_pred, target_names=CLASS_NAMES))

        if plot_cm:
            cm = confusion_matrix(y_te, y_pred)
            fig, ax = plt.subplots(figsize=(4.5, 3.8))
            ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, cmap="Blues", values_format="d")
            ax.set_title(f"Confusion Matrix: {name}")
            plt.tight_layout()
            plt.show()

        return estimator

    return evaluate_classifier, results_log, fitted_models
