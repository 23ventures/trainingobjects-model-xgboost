"""Linear least squares in plain NumPy: proof that the kit cares only about `fit` and `predict`.

The manifest asks the platform for gaps filled, numbers scaled and choices one-hot encoded, so `X`
arrives all numbers. The model still fills any gap with train's mean and leaves out a category
column, so it runs on any preparation.
"""

import numpy


def _numbers(X, columns):
    return X[columns].to_numpy(dtype=float)


def fit(X, y, params):
    columns = [name for name in X.columns if X[name].dtype != "category"]
    values = _numbers(X, columns)
    means = numpy.nan_to_num(numpy.nanmean(values, axis=0)) if len(values) else numpy.zeros(0)
    values = numpy.where(numpy.isnan(values), means, values)
    design = numpy.hstack([values, numpy.ones((len(values), 1))])
    # Ridge: a little weight on the identity keeps collinear one-hot columns solvable.
    penalty = params["ridge"] * numpy.eye(design.shape[1])
    penalty[-1, -1] = 0.0
    coefficients = numpy.linalg.solve(design.T @ design + penalty, design.T @ y.to_numpy(float))
    return {"columns": columns, "means": means, "coefficients": coefficients}


def predict(model, X):
    values = _numbers(X, model["columns"])
    values = numpy.where(numpy.isnan(values), model["means"], values)
    return numpy.hstack([values, numpy.ones((len(values), 1))]) @ model["coefficients"]


def importance(model, columns):
    """The size of each column's coefficient; scaled inputs make them comparable."""
    weights = dict(zip(model["columns"], numpy.abs(model["coefficients"][:-1])))
    return [float(weights.get(name, 0.0)) for name in columns]
