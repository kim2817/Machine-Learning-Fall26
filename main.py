"""Command-line entry point.

    python main.py train --task classification --model logreg
    python main.py train --task classification --model all
    python main.py train --task regression --model xgboost

Each run trains the baseline and tuned versions of a model and writes
artifacts/<task>/<model>, outputs/tables/<task>/<model> and outputs/figures/<task>/<model>.
"""
import argparse
import importlib
import time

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
TASKS = {"classification": CLASSIFICATION_MODELS, "regression": REGRESSION_MODELS}


def train(task, model):
    models = TASKS[task]
    names = list(models) if model == "all" else [model]
    for name in names:
        if name not in models:
            raise SystemExit(f"Unknown {task} model {name!r}; choose from {', '.join(models)} or all")
        print(f"\n===== Training {task} / {name} =====")
        start = time.perf_counter()
        importlib.import_module(models[name]).train()
        print(f"===== {name} done in {time.perf_counter() - start:.0f} s =====")


def main():
    parser = argparse.ArgumentParser(description="City Hotel (H2) booking demand: ML pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    train_cmd = sub.add_parser("train", help="train baseline and tuned models and save the artifacts")
    train_cmd.add_argument("--task", choices=list(TASKS), required=True)
    train_cmd.add_argument("--model", default="all",
                           help=f"classification: {', '.join(CLASSIFICATION_MODELS)}; "
                                f"regression: {', '.join(REGRESSION_MODELS)}; or all (default)")

    args = parser.parse_args()
    if args.command == "train":
        train(args.task, args.model)


if __name__ == "__main__":
    main()
