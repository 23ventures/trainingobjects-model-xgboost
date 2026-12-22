"""`metrics.json` (model spec §4.2): a list of `{key, label, value, higherIsBetter}` measured on the
val split, the headline score first. The keys depend on the answer's type only, never on the model,
so every model answering the same field is compared on the same scores:

- a number: `rmse` (headline), `mae`, `r2`
- a choice: `accuracy` (headline), `f1` (macro), and `auc` when the model gives probabilities and
  val holds more than one class (binary: of the second option; more: the macro one-vs-rest mean)
"""

import math

import numpy
import pandas


def metric(key: str, label: str, value: float, higher_is_better: bool) -> dict:
    value = float(value)
    if not math.isfinite(value):
        raise SystemExit(f"The {label} came out as {value}, which metrics.json can't hold")
    return {"key": key, "label": label, "value": round(value, 6), "higherIsBetter": higher_is_better}


def regression(truth: numpy.ndarray, guess: numpy.ndarray) -> list[dict]:
    truth, guess = numpy.asarray(truth, dtype=float), numpy.asarray(guess, dtype=float)
    errors = guess - truth
    spread = ((truth - truth.mean()) ** 2).sum()
    # R² is undefined when every val row has the same answer; 0 says the model explains nothing.
    r2 = 1 - (errors**2).sum() / spread if spread else 0.0
    return [
        metric("rmse", "RMSE", math.sqrt((errors**2).mean()), False),
        metric("mae", "MAE", numpy.abs(errors).mean(), False),
        metric("r2", "R²", r2, True),
    ]


def classification(
    truth: numpy.ndarray, guess: numpy.ndarray, probabilities: numpy.ndarray | None
) -> list[dict]:
    """`truth` and `guess` are class indexes; `probabilities` is (rows, classes) or None."""
    truth, guess = numpy.asarray(truth), numpy.asarray(guess)
    scores = []
    # F1 over the classes val has or the model gave, each counting once: the built-in's formula.
    for label in numpy.union1d(truth, guess):
        hits = ((guess == label) & (truth == label)).sum()
        given, real = (guess == label).sum(), (truth == label).sum()
        scores.append(2 * hits / (given + real))
    found = [
        metric("accuracy", "Accuracy", (guess == truth).mean(), True),
        metric("f1", "F1 (macro)", numpy.mean(scores), True),
    ]
    area = auc(truth, probabilities) if probabilities is not None else None
    if area is not None:
        found.append(metric("auc", "AUC", area, True))
    return found


def _binary_auc(positive: numpy.ndarray, score: numpy.ndarray) -> float | None:
    """ROC AUC as the Mann-Whitney U statistic, ties counting half."""
    positives = int(positive.sum())
    negatives = len(positive) - positives
    if not positives or not negatives:
        return None
    ranks = pandas.Series(score).rank(method="average").to_numpy()
    return (ranks[positive].sum() - positives * (positives + 1) / 2) / (positives * negatives)


def auc(truth: numpy.ndarray, probabilities: numpy.ndarray) -> float | None:
    probabilities = numpy.asarray(probabilities, dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        return None
    if probabilities.shape[1] == 2:
        return _binary_auc(truth == 1, probabilities[:, 1])
    areas = [
        _binary_auc(truth == label, probabilities[:, label])
        for label in range(probabilities.shape[1])
    ]
    areas = [area for area in areas if area is not None]
    return float(numpy.mean(areas)) if areas else None
