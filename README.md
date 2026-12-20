# Machine-Learning-Fall26
github repo link: https://github.com/kim2817/Machine-Learning-Fall26

## Team members and contributions

| Members | Task | Work done |
|---|---|---|
| Karma, Eyad | Classification | Classification preprocessing and Logistic Regression model |
| Jasmin | EDA and Clustering | Exploratory data analysis and K-Means clustering |
| Yahia, Hamza | Regression | Regression preprocessing and Linear Regression model |

## Running the app

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

## Training (command line)

Settings (random seed, split, CV folds, paths) are in `config.yaml`.

```bash
python main.py train --task classification --model all       # logreg, random_forest, xgboost, mlp
python main.py train --task classification --model xgboost   # a single model family
python main.py train --task classification --model mlp --variants mlp_tuned,mlp_tuned_pca   # only these models
python main.py train --task classification --model random_forest --params outputs/logs/params_<...>.json
```

`--variants` takes the models' saved file names (e.g. `logreg_lda_tuned`, `mlp_tuned_threshold`, `rf_baseline`).
A run replaces only the models it trains; the others keep their earlier results, and the app uses, per model,
the app-trained version if there is one and the pretrained one otherwise.

From the command line, tuned models are found by a search over the grids defined in each script (`PARAM_GRID...`,
`N_ITER...`; `TUNED_BY` says which model uses which). The app's **Train** page does not search: it trains each chosen
tuned model on the one value per hyperparameter entered there (solvers, activations and class weights are picked from
the values the estimators accept; the form starts from the settings of the model in use). It writes them to a
`params_*.json` file next to the training log, which `--params` reads (`"fixed"` entries).

Saved models live under `artifacts/` (not committed, not in the ZIP):

- `artifacts/pretrained/` - copies of the models saved by the notebooks. Rebuild with
  `python main.py collect-pretrained` (the app also does this on first start if the folder is missing).
  The Linear Regression and Random Forest regressors are too big for GitHub, so they are fitted once at this step
  (best settings from `Regression/Results/regression_tuning.json`, no search) and loaded from disk afterwards.
- `artifacts/trained/` - models trained with `main.py train` or the app's **Train** page.

Each training run saves the fitted pipelines to `artifacts/trained/classification/<family>/`, the comparison tables,
CV results and best configurations (one entry per model) to `outputs/tables/classification/<family>/`, and the figures
to `outputs/figures/classification/<family>/`.
