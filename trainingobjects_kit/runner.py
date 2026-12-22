"""The two entrypoints: `train(model)` runs a training job (model spec §4), `predict(model)` a
prediction (§5). `model` is the author's module (or any object) with `fit` and `predict`."""

import argparse
import inspect
import json
import os
import pickle
import sys
from pathlib import Path

import numpy

from trainingobjects_kit import labels, metrics, progress, table
from trainingobjects_kit.manifest import MANIFEST, hyperparameters, read_manifest

KIT_FILE = "kit.json"
PICKLE_FILE = "model.pkl"
# Copied beside the model so a prediction can replay how the training's rows were prepared.
PREPARATION_FILES = ("schema.json", "recipe.json", "fitted.json")


def model_folder() -> Path:
    """The model folder's root: the working directory, as the platform runs entrypoints, else the
    nearest folder holding the manifest above the script being run."""
    if (Path.cwd() / MANIFEST).is_file():
        return Path.cwd()
    start = Path(sys.argv[0]).resolve().parent
    for folder in (start, *start.parents):
        if (folder / MANIFEST).is_file():
            return folder
    raise SystemExit(f"No {MANIFEST} in the working directory or above {start}")


# --- The author's module -----------------------------------------------------------------------


def _call_fit(model, X, y, params: dict, weights, val) -> object:
    accepted = inspect.signature(model.fit).parameters
    takes_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in accepted.values())
    extras = {}
    if "weights" in accepted or takes_any:
        extras["weights"] = weights
    if "val" in accepted or takes_any:
        extras["val"] = val
    return model.fit(X, y, params, **extras)


def save(model, fitted: object, folder: Path) -> None:
    if hasattr(model, "save"):
        model.save(fitted, folder)
    else:
        with (folder / PICKLE_FILE).open("wb") as file:
            pickle.dump(fitted, file)


def load(model, folder: Path) -> object:
    if hasattr(model, "load"):
        return model.load(folder)
    with (folder / PICKLE_FILE).open("rb") as file:
        return pickle.load(file)  # noqa: S301 - the model this same code saved


def importances(model, fitted: object, columns: list[str]) -> list[float] | None:
    """Each column's importance from the author's `importance(model, columns)` (a list in column
    order, or a mapping from column name), else the fitted object's `feature_importances_`."""
    found = None
    if hasattr(model, "importance"):
        found = model.importance(fitted, columns)
    elif hasattr(fitted, "feature_importances_"):
        found = fitted.feature_importances_
    if found is None:
        return None
    if isinstance(found, dict):
        found = [found.get(column, 0.0) for column in columns]
    found = [float(value) for value in found]
    if len(found) != len(columns):
        raise SystemExit(f"importance gave {len(found)} values for {len(columns)} columns")
    return found


def answers_of(raw: object, target: dict) -> tuple[numpy.ndarray, numpy.ndarray | None]:
    """What the author's `predict` returned, as answers: floats for a number; for a choice, class
    indexes and the (rows, classes) probabilities when it gave them. A choice may come back as
    probabilities, as one probability per row of the second option (two options only), as class
    indexes, or as option values."""
    if target["type"] in table.NUMBER_TYPES:
        return numpy.asarray(raw, dtype=float).reshape(-1), None
    choices = table.options(target)
    found = numpy.asarray(raw)
    if found.ndim == 2 and found.shape[1] == 1:
        found = found[:, 0]
    if found.ndim == 2:
        if found.shape[1] != len(choices):
            raise SystemExit(f"predict gave {found.shape[1]} scores per row for {len(choices)} options")
        probabilities = found.astype(float)
        return probabilities.argmax(axis=1), probabilities
    if found.dtype.kind in "OUS":
        unknown = next((value for value in found if value not in choices), None)
        if unknown is not None:
            raise SystemExit(f"predict gave {unknown!r}, which is not an option")
        return numpy.array([choices.index(value) for value in found]), None
    values = found.astype(float)
    if len(choices) == 2 and ((values % 1) != 0).any():
        probabilities = numpy.stack([1 - values, values], axis=1)
        return probabilities.argmax(axis=1), probabilities
    return values.astype(int), None


def _codes(y) -> numpy.ndarray:
    return y.cat.codes.to_numpy() if hasattr(y, "cat") else numpy.asarray(y, dtype=float)


# --- Train -------------------------------------------------------------------------------------


def _write_json(path: Path, document: object) -> None:
    # NaN isn't JSON: a value that came out as one fails the job rather than its file.
    path.write_text(json.dumps(document, allow_nan=False, ensure_ascii=False), encoding="utf-8")


def importance_document(gains: list[float], columns: list[str], schema: dict) -> dict:
    """Each prepared column's gain, and each field's share: the sum of the columns made from it
    over all, so a one-hot field counts once. Most important first. The built-in's format."""
    total = sum(gains) or 1.0
    by_field: dict[str, float] = {}
    for column, gain in zip(columns, gains):
        key = table.field_of(column, schema)
        by_field[key] = by_field.get(key, 0.0) + gain
    return {
        "columns": sorted(
            ({"column": c, "gain": round(g, 6)} for c, g in zip(columns, gains)),
            key=lambda entry: -entry["gain"],
        ),
        "fields": sorted(
            ({"field": key, "share": round(gain / total, 6)} for key, gain in by_field.items()),
            key=lambda entry: -entry["share"],
        ),
    }


def train(model, argv: list[str] | None = None) -> None:
    """A training job: reads SM_CHANNEL_DATASET, fits on train, scores on val, and leaves the
    model, metrics.json and importance.json in SM_MODEL_DIR."""
    folder = model_folder()
    manifest = read_manifest(folder)
    params = hyperparameters(manifest, argv)
    dataset_dir = Path(os.environ["SM_CHANNEL_DATASET"])
    model_dir = Path(os.environ["SM_MODEL_DIR"])
    model_dir.mkdir(parents=True, exist_ok=True)

    data = table.read_dataset(dataset_dir)
    target = data.layout.target
    print(
        f"Training {manifest['name']} on {len(data.train.y)} rows, {len(data.layout.columns)} "
        f"columns, answering {target['key']} ({target['type']}); validating on {len(data.val.y)}",
        flush=True,
    )
    progress.start()
    fitted = _call_fit(model, data.train.X, data.train.y, params, data.train.weights,
                       (data.val.X, data.val.y))

    guess, probabilities = answers_of(model.predict(fitted, data.val.X), target)
    if target["type"] in table.NUMBER_TYPES:
        scores = metrics.regression(_codes(data.val.y), guess)
    else:
        scores = metrics.classification(_codes(data.val.y), guess, probabilities)

    save(model, fitted, model_dir)
    layout = {**data.layout.to_json(), "kit": "trainingobjects_kit/0.1", "model": manifest["name"]}
    _write_json(model_dir / KIT_FILE, layout)
    for name in PREPARATION_FILES:
        if (dataset_dir / name).is_file():
            (model_dir / name).write_bytes((dataset_dir / name).read_bytes())

    gains = importances(model, fitted, data.layout.names)
    if gains is not None:
        document = importance_document(gains, data.layout.names, data.schema)
        _write_json(model_dir / "importance.json", document)
        # Also where SageMaker uploads checkpoints as the job runs, so the platform reads it
        # without unpacking the model archive (as the built-in does).
        checkpoints = progress.checkpoint_dir()
        if checkpoints is not None:
            _write_json(checkpoints / "importance.json", document)

    _write_json(model_dir / "metrics.json", scores)
    print("metrics: " + ", ".join(f"{m['key']}={m['value']}" for m in scores), flush=True)


# --- Predict -----------------------------------------------------------------------------------


def predict(model, argv: list[str] | None = None) -> None:
    """`predict.py --model-dir <folder> --items <folder> --output <folder>`: one label document
    per item in `<output>/labels.jsonl`."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args, _ = parser.parse_known_args(argv)

    kit = table.read_json(args.model_dir / KIT_FILE)
    layout = table.Layout.from_json(kit)
    schema, items = table.read_items(args.items)
    args.output.mkdir(parents=True, exist_ok=True)
    found: list[tuple[object, float | None]] = []
    if items:
        cells = table.prepared_items(args.items, args.model_dir, schema, items)
        X = table.features(cells, layout)
        fitted = load(model, args.model_dir)
        guess, probabilities = answers_of(model.predict(fitted, X), layout.target)
        if len(guess) != len(items):
            raise SystemExit(f"predict gave {len(guess)} answers for {len(items)} items")
        found = labels.answers(guess, probabilities, layout.target)
    with (args.output / labels.LABELS_FILE).open("w", encoding="utf-8") as out:
        for item, (answer, score) in zip(items, found):
            document = labels.label(schema, item, layout.target, answer, score, kit["model"])
            out.write(json.dumps(document, allow_nan=False, ensure_ascii=False) + "\n")
    print(f"Wrote {len(found)} labels to {args.output / labels.LABELS_FILE}", flush=True)
