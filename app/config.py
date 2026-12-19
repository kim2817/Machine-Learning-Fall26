import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# every model the app loads lives under artifacts/:
#   pretrained/  copies of the notebook models  (python main.py collect-pretrained)
#   trained/     models trained with main.py or the Train page (config.yaml paths.artifacts)
ARTIFACTS = ROOT / "artifacts"
PRETRAINED = ARTIFACTS / "pretrained"
TRAINED = ARTIFACTS / "trained"


def ensure_pretrained():
    """Create artifacts/pretrained from the notebook folders the first time the app runs (e.g. after a fresh clone)."""
    if not PRETRAINED.exists():
        if str(ROOT) not in sys.path:
            sys.path.append(str(ROOT))
        from src.pretrained import collect
        collect(verbose=False)


ensure_pretrained()

RAW_DATA = ROOT / "DatasetML.csv"
CLEAN_DATA = ROOT / "H2_cleaned.csv"
EDA_FIGS = ROOT / "figures"

# classification
CLF_DATA = ROOT / "Classifier/H2_Cleaned_classification.csv"
# family -> file prefix used in <results>/<family>/<prefix>_comparison.csv etc.
CLF_FAMILIES = {"LogReg": "logreg", "RandomForest": "rf", "XGBoost": "xgboost", "MLP": "mlp"}

# where each kind of output lives: (trained with main.py / the Train page, pretrained notebook run)
CLF_DIRS = {
    "models": (TRAINED / "classification", PRETRAINED / "classification"),
    "results": (ROOT / "outputs/tables/classification", ROOT / "Classifier/Results"),
    "images": (ROOT / "outputs/figures/classification", ROOT / "Classifier/Images"),
}


def clf_path(kind, family, filename):
    """One file of a model family: the app-trained version if that file was retrained, else the pretrained one."""
    new, old = CLF_DIRS[kind]
    path = new / family / filename
    return path if path.exists() else old / family / filename


def clf_schema():
    new = CLF_DIRS["models"][0] / "feature_schema.json"
    return new if new.exists() else CLF_DIRS["models"][1] / "feature_schema.json"


DEPLOYED_CLASSIFIER_FAMILY = "XGBoost"
DEPLOYED_CLASSIFIER_NAME = "XGBoost (Tuned)"


def deployed_classifier():
    return clf_path("models", DEPLOYED_CLASSIFIER_FAMILY, "xgboost_tuned.joblib")


CLF_SELECTION_RULE = ("highest mean 5-fold CV accuracy on the training set, the same metric the tuning optimized "
                      "(the test set was not used to choose)")

# regression
REG_DATA = ROOT / "Regression/Data"
REG_TRAIN_CSV = REG_DATA / "train.csv"
REG_CATEGORIES = REG_DATA / "regression_categories.json"
REG_RESULTS = ROOT / "Regression/Results"
REG_MODELS = PRETRAINED / "regression"
DEPLOYED_REGRESSOR = REG_MODELS / "XGBoost/tuned.joblib"
DEPLOYED_REGRESSOR_NAME = "XGBoost (Tuned)"
REG_SELECTION_RULE = "lowest mean CV MAE on the time-based validation folds (the test set was not used to choose)"

# clustering
CLU_DATA = ROOT / "Clustering/data/H2_Cleaned_clustering.csv"     # scaled model input
CLU_PROFILE_DATA = ROOT / "Clustering/data/H2_notdropped.csv"     # same rows, original units
CLU_FIGS = ROOT / "Clustering/figs/preprocessing"
CLU_MODELS = PRETRAINED / "clustering"                            # <algo>/<algo>_{baseline,tuned}.joblib
CLU_ALGOS = ["kmeans", "agglo", "gmm", "dbscan", "hdbscan"]
CLU_NAMES = {"kmeans": "K-Means", "agglo": "Agglomerative", "gmm": "Gaussian Mixture",
             "dbscan": "DBSCAN", "hdbscan": "HDBSCAN"}
