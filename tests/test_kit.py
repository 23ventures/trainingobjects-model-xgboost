"""The kit's pieces on their own: hyperparameters, metrics, answers."""

import itertools

import numpy
import pytest

from trainingobjects_kit import metrics
from trainingobjects_kit.manifest import hyperparameters
from trainingobjects_kit.runner import answers_of

MANIFEST = {
    "hyperparameters": {
        "trees": {"type": "integer", "default": 100, "minimum": 1, "maximum": 1000},
        "rate": {"type": "number", "default": 0.1, "minimum": 0.0, "maximum": 1.0},
        "weighted": {"type": "boolean", "default": True},
        "booster": {"type": "choice", "default": "gbtree", "choices": ["gbtree", "dart"]},
    }
}


def test_hyperparameters_as_sagemaker_passes_them():
    found = hyperparameters(
        MANIFEST, ["--trees", "250", "--weighted", "False", "--booster", "dart", "--model_dir", "x"]
    )
    assert found == {"trees": 250, "rate": 0.1, "weighted": False, "booster": "dart"}
    assert hyperparameters(MANIFEST, ["--weighted", "TRUE"])["weighted"] is True
    assert hyperparameters(MANIFEST, ["--trees", "300.0"])["trees"] == 300


@pytest.mark.parametrize(
    "argv", [["--trees", "0"], ["--trees", "2.5"], ["--rate", "nan"], ["--booster", "linear"],
             ["--weighted", "maybe"]]
)
def test_a_value_outside_its_definition_is_refused(argv):
    with pytest.raises(SystemExit):
        hyperparameters(MANIFEST, argv)


def brute_auc(positive, score):
    pairs = [(p, n) for p, n in itertools.product(score[positive], score[~positive])]
    return sum(1.0 if p > n else 0.5 if p == n else 0.0 for p, n in pairs) / len(pairs)


def test_auc_matches_counting_pairs():
    rng = numpy.random.default_rng(1)
    truth = rng.integers(0, 2, 200)
    score = numpy.round(rng.random(200), 1)  # ties on purpose
    probabilities = numpy.stack([1 - score, score], axis=1)
    assert metrics.auc(truth, probabilities) == pytest.approx(brute_auc(truth == 1, score))


def test_auc_is_left_out_when_val_has_one_class():
    keys = [m["key"] for m in metrics.classification(numpy.zeros(5), numpy.zeros(5),
                                                       numpy.full((5, 2), 0.5))]
    assert keys == ["accuracy", "f1"]


def test_regression_metrics():
    found = {m["key"]: m["value"] for m in metrics.regression([1, 2, 3], [1, 2, 4])}
    assert found == {"rmse": pytest.approx(0.57735, abs=1e-5), "mae": pytest.approx(0.333333),
                     "r2": 0.5}


CHOICE = {"key": "y", "type": "single_select", "options": [{"value": "no"}, {"value": "yes"}]}


def test_every_way_predict_may_answer_a_choice():
    guess, probabilities = answers_of(numpy.array([0.2, 0.9]), CHOICE)
    assert list(guess) == [0, 1] and probabilities.shape == (2, 2)
    guess, probabilities = answers_of(numpy.array([[0.7, 0.3], [0.1, 0.9]]), CHOICE)
    assert list(guess) == [0, 1]
    guess, probabilities = answers_of(numpy.array(["yes", "no"]), CHOICE)
    assert list(guess) == [1, 0] and probabilities is None
    guess, probabilities = answers_of(numpy.array([1, 0]), CHOICE)
    assert list(guess) == [1, 0] and probabilities is None
