"""Hyperparameter search spaces that can be changed for one training run.

Every training module keeps its search space in module-level settings:
    PARAM_GRID...  a dict {parameter: [values]} or a list of such dicts (sub-grids searched together)
    N_ITER...      number of random combinations tried (RandomizedSearchCV only); N_ITER_PCA goes with PARAM_GRID_PCA
    TUNED_BY       {model name: [the settings its search uses]}, so only the chosen models' settings are shown

Overrides come from a JSON file (python main.py train ... --params file.json), written by the app's Train page:
    {"random_forest": {"PARAM_GRID": {"clf__n_estimators": "200, 400"}, "N_ITER": 10}, ...}
Values are text ("200, 400", "None, 15", "(64,), (128, 64)") so tuples and None survive JSON.
Only the values of existing parameters can change; parameter names stay as the script defines them.
"""
import ast
import math
import re


def defaults(module):
    """The search settings a training module defines: {"PARAM_GRID...": grid, "N_ITER...": n}."""
    return {name: getattr(module, name) for name in dir(module) if name.startswith(("PARAM_GRID", "N_ITER"))}


def settings_for(module, model_names):
    """Search settings used by the given models, in the order the module's TUNED_BY lists them."""
    used = []
    for name in model_names:
        for setting in getattr(module, "TUNED_BY", {}).get(name, []):
            if setting not in used:
                used.append(setting)
    return used


def n_iter_for(grid_setting):
    """PARAM_GRID_PCA -> N_ITER_PCA (the number of random candidates of that grid's search)."""
    return "N_ITER" + grid_setting[len("PARAM_GRID"):]


def format_values(values):
    """[None, 15, 'sqrt', (64, 32)] -> "None, 15, sqrt, (64, 32)" for a text box."""
    return ", ".join(v if isinstance(v, str) else repr(v) for v in values)


def _split_top_level(text):
    parts, depth, current = [], 0, ""
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += ch
    parts.append(current)
    return parts


def parse_values(text):
    """"None, 15, sqrt, (64, 32)" -> [None, 15, 'sqrt', (64, 32)]. Raises ValueError on empty input."""
    values = []
    for token in _split_top_level(text):
        token = token.strip()
        if not token:
            raise ValueError(f"empty value in {text!r}")
        try:
            values.append(ast.literal_eval(token))
        except (ValueError, SyntaxError):
            word = token.strip("'\"")
            if not re.fullmatch(r"[A-Za-z_][\w.-]*", word):   # a bare word such as sqrt or balanced
                raise ValueError(f"cannot read {token!r} (use numbers, None, words or tuples like (64, 32))")
            values.append(word)
    if not values:
        raise ValueError("at least one value is needed")
    return values


def parse_override(default, override):
    """Text override for one PARAM_GRID / N_ITER setting -> the Python value, checked against the default."""
    if isinstance(default, int):            # N_ITER
        value = int(override)
        if value < 1:
            raise ValueError("N_ITER must be at least 1")
        return value
    if isinstance(default, dict):
        unknown = set(override) - set(default)
        if unknown:
            raise ValueError(f"unknown parameters {sorted(unknown)}")
        return {key: parse_values(override[key]) if key in override else values for key, values in default.items()}
    if len(override) != len(default):       # list of sub-grids
        raise ValueError("the number of sub-grids cannot change")
    return [parse_override(d, o) for d, o in zip(default, override)]


def apply(module, overrides):
    """Set a module's search settings from text overrides; returns the settings now in use."""
    current = defaults(module)
    for name, override in overrides.items():
        if name not in current:
            raise ValueError(f"{module.__name__} has no setting {name}")
        setattr(module, name, parse_override(current[name], override))
    return defaults(module)


def n_combinations(grid):
    """Number of settings in a grid (a list of sub-grids adds up)."""
    if isinstance(grid, list):
        return sum(n_combinations(g) for g in grid)
    return math.prod(len(v) for v in grid.values())


# ---------- hyperparameters set directly (no search) ----------
# The app's Train page trains each chosen tuned model on one value per hyperparameter:
#     {"mlp": {"fixed": {"PCA + MLP (Tuned)": {"reduce__n_components": "0.95", "clf__activation": "relu", ...}}}}

# values a parameter may take, where the estimator only accepts a fixed set
CHOICES = {
    "clf__solver": ["lbfgs", "liblinear", "newton-cg", "newton-cholesky", "sag", "saga"],   # LogisticRegression
    "clf__activation": ["identity", "logistic", "tanh", "relu"],                           # MLPClassifier
    "reduce__solver": ["svd", "eigen"],     # LDA ('lsqr' cannot transform, so it cannot feed a classifier)
    "clf__class_weight": [None, "balanced"],
}


def grid_params(grid):
    """Parameter -> starting value: the first value in the first sub-grid; a parameter that only later sub-grids
    use (e.g. LDA shrinkage, only with the eigen solver) starts at None, the estimator's default."""
    grids = grid if isinstance(grid, list) else [grid]
    params = {key: values[0] for key, values in grids[0].items()}
    for sub in grids[1:]:
        for key in sub:
            params.setdefault(key, None)
    return params


def parse_one(text):
    values = parse_values(text)
    if len(values) != 1:
        raise ValueError(f"enter one value, not {len(values)}")
    return values[0]


def check_fixed(params):
    """Reject combinations the estimators refuse, before a run is started. Returns a list of messages."""
    problems = []
    for key, value in params.items():
        if key in CHOICES and value not in CHOICES[key]:
            problems.append(f"{key}: choose one of {CHOICES[key]}")
    solver, l1 = params.get("clf__solver"), params.get("clf__l1_ratio")
    if solver is not None and l1 is not None:
        if not isinstance(l1, (int, float)) or not 0 <= l1 <= 1:
            problems.append("l1_ratio must be between 0 and 1")
        elif l1 not in (0, 1) and solver != "saga":
            problems.append(f"l1_ratio {l1} (elastic net) needs solver saga")
        elif l1 == 1 and solver not in ("saga", "liblinear"):
            problems.append("l1_ratio 1 (L1 penalty) needs solver saga or liblinear")
    if params.get("reduce__solver") == "svd" and params.get("reduce__shrinkage") is not None:
        problems.append("the svd LDA solver takes no shrinkage (use None, or solver eigen)")
    shrink = params.get("reduce__shrinkage")
    if shrink is not None and shrink != "auto" and not (isinstance(shrink, (int, float)) and 0 <= shrink <= 1):
        problems.append("shrinkage must be None, auto or a number between 0 and 1")
    n = params.get("reduce__n_components")
    if n is not None and not (isinstance(n, float) and 0 < n < 1 or isinstance(n, int) and n >= 1):
        problems.append("n_components must be a share of the variance (0 to 1) or a number of components (1 or more)")
    for key in ("clf__C", "clf__alpha", "clf__learning_rate_init", "clf__learning_rate"):
        if key in params and not (isinstance(params[key], (int, float)) and params[key] > 0):
            problems.append(f"{key.split('__')[-1]} must be a positive number")
    for key in ("clf__n_estimators", "clf__batch_size", "clf__min_samples_leaf"):
        if key in params and not (isinstance(params[key], int) and params[key] >= 1):
            problems.append(f"{key.split('__')[-1]} must be a whole number of at least 1")
    if "clf__max_depth" in params and not (params["clf__max_depth"] is None or isinstance(params["clf__max_depth"], int)):
        problems.append("max_depth must be None or a whole number")
    hidden = params.get("clf__hidden_layer_sizes")
    if hidden is not None and not (isinstance(hidden, tuple) and hidden and all(isinstance(h, int) and h > 0 for h in hidden)):
        problems.append("hidden_layer_sizes must be a tuple of layer sizes such as (128,) or (128, 64)")
    return problems


def parse_fixed(texts):
    """{"param": "text"} -> {"param": value}; raises ValueError with every problem found."""
    params, problems = {}, []
    for key, text in texts.items():
        try:
            params[key] = parse_one(text)
            if key.endswith("hidden_layer_sizes") and isinstance(params[key], int):
                params[key] = (params[key],)   # 128 -> one hidden layer of 128
        except ValueError as err:
            problems.append(f"{key.split('__')[-1]}: {err}")
    problems += check_fixed(params) if not problems else []
    if problems:
        raise ValueError("; ".join(problems))
    return params
