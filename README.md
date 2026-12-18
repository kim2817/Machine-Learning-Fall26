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
```

Saved models live under `artifacts/` (not committed, not in the ZIP):

- `artifacts/pretrained/` - copies of the models saved by the notebooks. Rebuild with
  `python main.py collect-pretrained` (the app also does this on first start if the folder is missing).
- `artifacts/trained/` - models trained with `main.py train` or the app's **Train** page.

Each training run saves the fitted pipelines to `artifacts/trained/classification/<model>/`, the comparison tables,
CV results and best configurations to `outputs/tables/classification/<model>/`, and the figures to
`outputs/figures/classification/<model>/`.
