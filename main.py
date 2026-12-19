"""Command-line entry point.

    python main.py train --task classification --model logreg
    python main.py train --task classification --model all
    python main.py train --task classification --model mlp --variants mlp_tuned,mlp_tuned_pca
    python main.py train --task classification --model random_forest --params my_search.json
    python main.py train --task regression --model xgboost
    python main.py train --task clustering --model kmeans
    python main.py collect-pretrained

Each training run trains every model of a family (baseline, tuned, PCA / LDA versions), or only the ones named
in --variants (their saved file names), and writes artifacts/trained/<task>/<family>,
outputs/tables/<task>/<family> and outputs/figures/<task>/<family>. Models that were not retrained keep their
earlier results there.
collect-pretrained copies the notebook models into artifacts/pretrained/.
"""
import argparse
import importlib
import json
import time
from pathlib import Path

CLASSIFICATION_MODELS = {
    "logreg": "src.classification.logreg",
    "random_forest": "src.classification.random_forest",
    "xgboost": "src.classification.xgboost_model",
    "mlp": "src.classification.mlp",
}
REGRESSION_MODELS = {
    "linear": "src.regression.linear",
    "random_forest": "src.regression.random_forest",
    "xgboost": "src.regression.xgboost",
}
CLUSTERING_MODELS = {
    "kmeans": "src.clustering.kmeans",
    "agglo": "src.clustering.agglo",
    "gmm": "src.clustering.gmm",
    "dbscan": "src.clustering.dbscan",
    "hdbscan": "src.clustering.hdbscan",
}
TASKS = {"classification": CLASSIFICATION_MODELS, "regression": REGRESSION_MODELS, "clustering": CLUSTERING_MODELS}


def variants_of(module):
    """Model name -> id (its file name without .joblib) of every model a training module can train."""
    return {name: Path(file).stem for name, file in getattr(module, "MODEL_FILES", {}).items()}


def train(task, model, params=None, variants=None):
    """Train one model family (or all). variants: ids such as ["mlp_tuned", "mlp_tuned_pca"] to train only those
    models (None = every model). params: optional JSON file with, per family, search-space overrides and/or
    hyperparameters to train on directly without a search (written by the app's Train page):
    {"<family>": {"PARAM_GRID": {"clf__...": "v1, v2"}, "N_ITER": 10,
                  "fixed": {"<model name>": {"clf__...": "value"}}}}  (see src/tuning/search_space.py)."""
    from src.tuning import search_space

    models = TASKS[task]
    names = list(models) if model == "all" else [model]
    for name in names:
        if name not in models:
            raise SystemExit(f"Unknown {task} model {name!r}; choose from {', '.join(models)} or all")
    modules = {name: importlib.import_module(models[name]) for name in names}
    if variants is not None:
        known = {v for module in modules.values() for v in variants_of(module).values()}
        unknown = [v for v in variants if v not in known]
        if unknown or not variants:
            raise SystemExit(f"Unknown models {unknown}; choose from {', '.join(sorted(known))}")
    overrides = {}
    if params:
        with open(params, encoding="utf-8") as f:
            overrides = json.load(f)
    for name, module in modules.items():
        chosen = None if variants is None else [v for v in variants_of(module).values() if v in variants]
        if chosen == []:
            continue
        print(f"\n===== Training {task} / {name} =====")
        trained = [m for m, v in variants_of(module).items() if chosen is None or v in chosen]
        if trained:
            print("Models: " + ", ".join(trained))
        family = dict(overrides.get(name, {}))
        fixed = {model: search_space.parse_fixed(texts) for model, texts in family.pop("fixed", {}).items()
                 if model in trained}
        settings = search_space.apply(module, family) if family else search_space.defaults(module)
        for model_name, params in fixed.items():
            print(f"{model_name}: no search, hyperparameters set directly:")
            for key, value in params.items():
                print(f"  {key} = {value!r}")
        used = search_space.settings_for(module, [m for m in trained if m not in fixed])
        if used:
            print("Search space (" + ("changed for this run" if family else "script defaults") + "):")
        for setting in used:
            print(f"  {setting} = {settings[setting]}")
        start = time.perf_counter()
        if task != "classification":   # regression / clustering scripts always train every model of their family
            if chosen is not None or fixed:
                raise SystemExit("--variants and fixed hyperparameters are only supported for classification")
            module.train()
        else:
            module.train(chosen, fixed)
        print(f"===== {name} done in {time.perf_counter() - start:.0f} s =====")


def main():
    parser = argparse.ArgumentParser(description="City Hotel (H2) booking demand: ML pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    train_cmd = sub.add_parser("train", help="train baseline and tuned models and save the artifacts")
    train_cmd.add_argument("--task", choices=list(TASKS), required=True)
    train_cmd.add_argument("--model", default="all",
                           help=f"classification: {', '.join(CLASSIFICATION_MODELS)}; "
                                f"regression: {', '.join(REGRESSION_MODELS)}; "
                                f"clustering: {', '.join(CLUSTERING_MODELS)}; or all (default)")
    train_cmd.add_argument("--variants", help="comma-separated models to train, by saved file name "
                                              "(e.g. mlp_tuned,mlp_tuned_pca); default: every model of the family "
                                              "(classification only)")
    train_cmd.add_argument("--params", help="JSON file with search-space overrides (written by the app's Train page)")

    sub.add_parser("collect-pretrained",
                   help="copy the notebook models into artifacts/pretrained/ (the originals are not changed)")

    args = parser.parse_args()
    if args.command == "train":
        variants = [v.strip() for v in args.variants.split(",") if v.strip()] if args.variants else None
        train(args.task, args.model, args.params, variants)
    elif args.command == "collect-pretrained":
        from src.pretrained import collect
        collect()


if __name__ == "__main__":
    main()
