"""The TrainingObjects model kit: everything a model needs to meet the TrainingObjects model
specification (1.1) except the model itself. A model author writes `fit` and `predict` in a module
of their own; the kit reads the prepared data, calls them, saves the model, and writes what the
platform reads back (`metrics.json`, `importance.json`, `progress.json`, `labels.jsonl`).

    # train.py
    import model
    from trainingobjects_kit import train
    train(model)

    # predict.py
    import model
    from trainingobjects_kit import predict
    predict(model)

The author's module:

    def fit(X, y, params, *, weights=None, val=None):   # weights and val are optional
        return <anything>
    def predict(model, X):
        return <numbers, or class probabilities of shape (rows, classes)>
    # optional: save(model, folder), load(folder), importance(model, columns)

`X` is a pandas DataFrame: one float column per prepared number (missing is NaN) and a
`category` column per choice the recipe left as its value or ordinal code. `y` is a pandas Series:
floats for a number answer, a Categorical whose categories are the field's options for a choice.
The kit depends on numpy, pandas and PyYAML only; the model may use any library.
"""

from trainingobjects_kit.progress import report_progress
from trainingobjects_kit.runner import predict, train

__all__ = ["predict", "report_progress", "train"]
__version__ = "0.1.0"
