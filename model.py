"""XGBoost gradient-boosted trees for a table row's answer: the only model-specific code here.
The kit (`trainingobjects_kit`) reads the data, calls `fit` and `predict`, and writes the rest.

`X` holds a float column per prepared number (NaN when missing, which XGBoost routes itself) and a
`category` column per choice left as its value or ordinal code, which XGBoost splits natively.
"""

from pathlib import Path

import numpy
import xgboost

from trainingobjects_kit import report_progress

MODEL_FILE = "model.ubj"


class _Progress(xgboost.callback.TrainingCallback):
    def after_iteration(self, model, epoch, evals_log):
        report_progress(epoch + 1)
        return False


def _matrix(X, y=None, weights=None) -> xgboost.DMatrix:
    # By position: a one-hot column is named after its option, which may hold characters XGBoost
    # refuses in a feature name. The kit keeps the names and maps importance back to them.
    named = X.set_axis([f"f{n}" for n in range(X.shape[1])], axis=1)
    label = None if y is None else (y.cat.codes if hasattr(y, "cat") else y)
    return xgboost.DMatrix(named, label=label, weight=weights, enable_categorical=True,
                           missing=numpy.nan)


def fit(X, y, params, *, weights=None, val=None):
    booster_params = {
        "tree_method": "hist",
        "max_depth": params["max_depth"],
        "learning_rate": params["learning_rate"],
        "min_child_weight": params["min_child_weight"],
        "subsample": params["subsample"],
        "colsample_bytree": params["colsample_bytree"],
        "reg_lambda": params["reg_lambda"],
        "reg_alpha": params["reg_alpha"],
        "gamma": params["gamma"],
        "max_cat_to_onehot": params["max_cat_to_onehot"],
        "seed": params["seed"],
        "nthread": 0,
    }
    if hasattr(y, "cat"):
        classes = len(y.cat.categories)
        if classes == 2:
            booster_params |= {"objective": "binary:logistic", "eval_metric": "logloss"}
        else:
            booster_params |= {"objective": "multi:softprob", "num_class": classes,
                               "eval_metric": "mlogloss"}
    else:
        booster_params |= {"objective": "reg:squarederror", "eval_metric": "rmse"}

    train = _matrix(X, y, weights if params["class_weights"] else None)
    evals, stopping = [], None
    # Val may pick when to stop (spec §3.2 forbids that only of test).
    if val is not None and params["early_stopping_rounds"] > 0:
        evals, stopping = [(_matrix(*val), "val")], params["early_stopping_rounds"]
    return xgboost.train(
        booster_params,
        train,
        num_boost_round=params["trees"],
        evals=evals,
        early_stopping_rounds=stopping,
        callbacks=[_Progress()],
        verbose_eval=False,
    )


def predict(booster, X):
    """Numbers for a number answer; for a choice, probabilities of shape (rows, classes), or of
    the second option alone for a two-option choice, which the kit expands."""
    found = _matrix(X)
    # Early stopping keeps every tree but records the best round, which survives save and load.
    best = booster.attr("best_iteration")
    if best is not None:
        return booster.predict(found, iteration_range=(0, int(best) + 1))
    return booster.predict(found)


def importance(booster, columns):
    """Total gain per column, in the kit's column order."""
    gains = booster.get_score(importance_type="total_gain")
    return [gains.get(f"f{n}", 0.0) for n in range(len(columns))]


def save(booster, folder: Path):
    booster.save_model(folder / MODEL_FILE)


def load(folder: Path):
    booster = xgboost.Booster()
    booster.load_model(folder / MODEL_FILE)
    return booster
