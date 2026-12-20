"""Copy the models saved by the notebooks into artifacts/pretrained/, the folder the app loads them from.

    python main.py collect-pretrained

The originals in Classifier/, Regression/ and Clustering/ are only read, never changed. Models trained with
main.py (or the app's Train page) go to artifacts/trained/ instead, so the two never overwrite each other.

The Linear Regression and Random Forest notebooks saved no models (the forests are too big for GitHub), so
those are fitted here once, with the best settings in Regression/Results/regression_tuning.json (no search).
"""
import json
import shutil

from src.config import ROOT

PRETRAINED = ROOT / "artifacts" / "pretrained"

# (source folder pattern, destination under artifacts/pretrained, file patterns)
SOURCES = [
    ("Classifier/Model/*", "classification/{name}", ["*.joblib"]),
    ("Regression/*", "regression/{name}", ["*.joblib"]),
    ("Clustering/*/model", "clustering/{parent}", ["*.joblib", "*.npy"]),
]
EXTRA_FILES = [("Classifier/Results/MLP/feature_schema.json", "classification/feature_schema.json")]

# regression models fitted by fit_regression() instead of copied
FITTED_REGRESSION = [PRETRAINED / "regression" / family / f"{version}.joblib"
                     for family in ("LinearRegression", "RandomForest") for version in ("baseline", "tuned")]


def regression_missing():
    return any(not path.exists() for path in FITTED_REGRESSION)


def fit_regression(verbose=True):
    """Fit the baseline and tuned Linear Regression and Random Forest on the training months and save them to
    artifacts/pretrained/regression/<family>/{baseline,tuned}.joblib. Returns the number of files written."""
    import joblib
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression, Ridge

    from src.config import RANDOM_STATE
    from src.regression import linear, random_forest
    from src.regression.preprocess import TARGET, build_split

    with open(ROOT / "Regression/Results/regression_tuning.json", encoding="utf-8") as f:
        tuning = json.load(f)
    train, _, _ = build_split()
    X, y = train.drop(columns=[TARGET]), train[TARGET]

    keep = X["MonthIdx"] >= linear.FIRST_MONTH   # same training rows as src/regression/linear.py
    X_linear, y_linear = X[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
    X_forest = X.drop(columns=random_forest.DROP)
    text_cols = [c for c in X_forest.select_dtypes(exclude="number").columns if c != "ArrivalDateMonth"]

    def forest(**params):
        return random_forest.make_model(RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, **params), text_cols)

    alpha = tuning["LinearRegression"]["best_params"]["alpha"]
    models = [(linear.make_model(LinearRegression()), X_linear, y_linear),
              (linear.make_model(Ridge(alpha=alpha)), X_linear, y_linear),
              (forest(), X_forest, y),
              (forest(**tuning["RandomForest"]["best_params"]), X_forest, y)]
    for path, (model, features, target) in zip(FITTED_REGRESSION, models):
        model.fit(features, target)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")   # renamed when complete, so a stopped run leaves no broken model
        joblib.dump(model, part, compress=3)
        part.replace(path)
        if verbose:
            print(f"fitted {path.relative_to(ROOT).as_posix()}")
    return len(models)


def collect(verbose=True):
    """Copy every notebook artifact into artifacts/pretrained/ and fit the regressors the notebooks did not save.
    Returns the number of files written."""
    copied = 0
    for pattern, dest, file_patterns in SOURCES:
        for folder in sorted(ROOT.glob(pattern)):
            if not folder.is_dir():
                continue
            target = PRETRAINED / dest.format(name=folder.name, parent=folder.parent.name)
            for file_pattern in file_patterns:
                for src in sorted(folder.glob(file_pattern)):
                    target.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, target / src.name)   # copy2 keeps the original modification time
                    copied += 1
                    if verbose:
                        print(f"{src.relative_to(ROOT).as_posix():60s} -> {(target / src.name).relative_to(ROOT).as_posix()}")
    for src, dest in EXTRA_FILES:
        if (ROOT / src).exists():
            (PRETRAINED / dest).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / src, PRETRAINED / dest)
            copied += 1
    copied += fit_regression(verbose)
    if verbose:
        print(f"Wrote {copied} files into {PRETRAINED.relative_to(ROOT).as_posix()}/")
    return copied
