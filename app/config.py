from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_DATA = ROOT / "DatasetML.csv"
CLEAN_DATA = ROOT / "H2_cleaned.csv"
EDA_FIGS = ROOT / "figures"

# classification
CLF_DATA = ROOT / "Classifier/H2_Cleaned_classification.csv"
CLF_MODELS = ROOT / "Classifier/Model"
CLF_RESULTS = ROOT / "Classifier/Results"
CLF_IMAGES = ROOT / "Classifier/Images"
CLF_FAMILIES = ["LogReg", "XGBoost", "MLP"]

DEPLOYED_CLASSIFIER = CLF_MODELS / "XGBoost/xgboost_tuned.joblib"

# regression 
REG_MODELS = ROOT / "Regression/Model"
REG_RESULTS = ROOT / "Regression/Results"
DEPLOYED_REGRESSOR = None  

# clustering
CLU_DATA = ROOT / "Clustering/data/H2_Cleaned_clustering.csv"
CLU_ALGOS = ["kmeans", "gmm", "dbscan", "hdbscan"]

# training scripts
TRAIN_SCRIPTS = {
    "Classification - MLP": "Classifier/Model_Code/train_mlp.py",
}
