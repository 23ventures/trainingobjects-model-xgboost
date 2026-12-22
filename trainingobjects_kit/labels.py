"""`labels.jsonl` (model spec §5): one label document per item, in the label document format
(`trainingobjects.label/1.1`). Each names the schema version, carries its item as `type` and `ref`
only, says it came from a model, and gives the answer in `fields` with its score in `scores` when
the model gave probabilities."""

import math

import numpy

from trainingobjects_kit import table

LABEL_SPEC = "trainingobjects.label/1.1"
LABELS_FILE = "labels.jsonl"


def answers(
    guess: numpy.ndarray, probabilities: numpy.ndarray | None, target: dict
) -> list[tuple[object, float | None]]:
    """Each row's answer as the field holds it, and how sure the model is of a choice."""
    if target["type"] == "integer":
        return [(None if math.isnan(v) else int(round(v)), None) for v in guess]
    if target["type"] == "number":
        return [(None if math.isnan(v) else float(v), None) for v in guess]
    choices = table.options(target)
    scores = (
        [None] * len(guess)
        if probabilities is None
        else [round(float(row.max()), 6) for row in probabilities]
    )
    return [(choices[int(index)], score) for index, score in zip(guess, scores)]


def schema_ref(schema: dict) -> dict:
    found = {key: schema[key] for key in ("id", "name") if schema.get(key)}
    return {**found, "version": schema["version"]}


def label(
    schema: dict, item: dict, target: dict, answer: object, score: float | None, model_name: str
) -> dict:
    document = {
        "spec": LABEL_SPEC,
        "schema": schema_ref(schema),
        "item": {"type": item["type"], "ref": {"id": item["ref"]["id"]}},
        # The platform overwrites this with the catalog's name and version.
        "source": {"type": "model", "name": model_name},
    }
    # A label that finds nothing still is one: no answer, but written.
    if answer is not None:
        document["fields"] = {target["key"]: answer}
        if score is not None:
            document["scores"] = {target["key"]: score}
    return document
