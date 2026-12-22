"""Runs train.py and predict.py as the platform does, against fixtures cut from real TrainingObjects
table preparations (tests/fixtures/README.md), and checks every output against the specification's
JSON Schemas (tests/spec/, copied from docs/model-spec and docs/schema-spec)."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
SPEC = ROOT / "tests" / "spec"
LINEAR = ROOT / "examples" / "linear-from-scratch"
# The instance types the platform allows today (annotate-api app/trainings/instances.py).
ALLOWED_INSTANCES = {"ml.g4dn.2xlarge": True, "ml.c4.2xlarge": False}


def validator(name: str) -> Draft202012Validator:
    return Draft202012Validator(json.loads((SPEC / name).read_text(encoding="utf-8")))


METRICS = validator("metrics.schema.json")
PROGRESS = validator("progress.schema.json")
LABEL = validator("label.schema.json")
MANIFEST = validator("manifest.schema.json")


def run(folder: Path, script: str, args: list[str], env: dict | None = None):
    found = subprocess.run(
        [sys.executable, script, *args],
        cwd=folder,
        env={**os.environ, "PYTHONPATH": "", **(env or {})},
        capture_output=True,
        text=True,
        timeout=300,
    )
    return found


def train(tmp_path: Path, fixture: str, folder: Path = ROOT, args: list[str] = ()) -> Path:
    dataset = tmp_path / "dataset"
    shutil.copytree(FIXTURES / fixture, dataset, ignore=shutil.ignore_patterns("items"))
    model_dir, checkpoints = tmp_path / "model", tmp_path / "checkpoints"
    checkpoints.mkdir()
    found = run(
        folder,
        "train.py",
        list(args),
        {
            "SM_CHANNEL_DATASET": str(dataset),
            "SM_MODEL_DIR": str(model_dir),
            "SM_OUTPUT_DATA_DIR": str(tmp_path / "output"),
            "SM_CHECKPOINT_DIR": str(checkpoints),
        },
    )
    assert found.returncode == 0, found.stderr
    return model_dir


def predict(tmp_path: Path, model_dir: Path, items: Path, folder: Path = ROOT):
    output = tmp_path / "predictions"
    found = run(
        folder,
        "predict.py",
        ["--model-dir", str(model_dir), "--items", str(items), "--output", str(output)],
    )
    return found, output


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def check_metrics(model_dir: Path, keys: list[str]) -> list[dict]:
    metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    assert not list(METRICS.iter_errors(metrics))
    assert [entry["key"] for entry in metrics] == keys  # OUT-02 too: no key twice
    return metrics


def check_labels(output: Path, items_dir: Path, model_name: str) -> list[dict]:
    schema = json.loads((items_dir / "schema.json").read_text(encoding="utf-8"))
    items = read_lines(items_dir / "items.jsonl")
    labels = read_lines(output / "labels.jsonl")
    assert len(labels) == len(items)
    assert [label["item"]["ref"]["id"] for label in labels] == [i["ref"]["id"] for i in items]
    target = next(f for f in schema["fields"] if f["key"] in schema["itemFields"]
                  and f.get("role", "answer") == "answer")
    for label in labels:
        assert not list(LABEL.iter_errors(label)), label
        assert label["schema"] == {k: schema[k] for k in ("id", "name", "version")}
        assert label["item"] == {"type": "table_row", "ref": {"id": label["item"]["ref"]["id"]}}
        assert label["source"] == {"type": "model", "name": model_name}
        answer = label["fields"][target["key"]]
        if target["type"] == "single_select":
            assert answer in [option["value"] for option in target["options"]]
            assert 0 <= label["scores"][target["key"]] <= 1
        elif target["type"] == "integer":
            assert isinstance(answer, int)
        else:
            assert isinstance(answer, float)
    return labels


# --- XGBoost -----------------------------------------------------------------------------------

FAST = ["--trees", "80", "--early_stopping_rounds", "10"]


def test_regression_trains_and_predicts(tmp_path):
    model_dir = train(tmp_path, "house-prices", args=FAST)
    metrics = check_metrics(model_dir, ["rmse", "mae", "r2"])
    assert metrics[2]["value"] > 0.5  # the trees learn something real on house prices
    for name in ("model.ubj", "kit.json", "schema.json", "recipe.json", "fitted.json"):
        assert (model_dir / name).is_file()
    progress = json.loads((tmp_path / "checkpoints" / "progress.json").read_text())
    assert not list(PROGRESS.iter_errors(progress))

    importance = json.loads((model_dir / "importance.json").read_text())
    assert importance == json.loads((tmp_path / "checkpoints" / "importance.json").read_text())
    fields = [entry["field"] for entry in importance["fields"]]
    assert "sale_price" not in fields and "ms_zoning" in fields  # one-hot columns fold into a field
    assert abs(sum(entry["share"] for entry in importance["fields"]) - 1) < 1e-3

    found, output = predict(tmp_path, model_dir, FIXTURES / "house-prices" / "items")
    assert found.returncode == 0, found.stderr
    check_labels(output, FIXTURES / "house-prices" / "items", "xgboost")


def test_classification_with_ordinal_choices_and_class_weights(tmp_path):
    # What the platform gave the built-in: its recipe plus the `ordinal` step `categories: native`
    # added for `job`, and the `y__weight` column of a `class_weights` step.
    model_dir = train(tmp_path, "bank-marketing", args=FAST)
    check_metrics(model_dir, ["accuracy", "f1", "auc"])
    kit = json.loads((model_dir / "kit.json").read_text())
    columns = {column["name"]: column for column in kit["columns"]}
    assert columns["job"]["kind"] == "category"
    assert "y" not in columns and "y__weight" not in columns

    found, output = predict(tmp_path, model_dir, FIXTURES / "bank-marketing" / "items")
    assert found.returncode == 0, found.stderr
    check_labels(output, FIXTURES / "bank-marketing" / "items", "xgboost")


def test_choices_left_as_their_values_are_categories(tmp_path):
    model_dir = train(tmp_path, "bank-marketing-raw-choices", args=FAST)
    check_metrics(model_dir, ["accuracy", "f1", "auc"])
    kit = json.loads((model_dir / "kit.json").read_text())
    job = next(column for column in kit["columns"] if column["name"] == "job")
    assert job["kind"] == "category" and "housemaid" in job["categories"]
    found, output = predict(tmp_path, model_dir, FIXTURES / "bank-marketing-raw-choices" / "items")
    assert found.returncode == 0, found.stderr
    check_labels(output, FIXTURES / "bank-marketing-raw-choices" / "items", "xgboost")


def test_predict_without_prepared_items_needs_the_recipe_library(tmp_path):
    model_dir = train(tmp_path, "house-prices", args=FAST)
    items = tmp_path / "items"
    shutil.copytree(FIXTURES / "house-prices" / "items", items)
    (items / "prepared.csv").unlink()
    found, _ = predict(tmp_path, model_dir, items)
    try:
        import recipes  # noqa: F401 - the platform's library, on PYTHONPATH in its own checkout
    except ImportError:
        assert found.returncode != 0
        assert "recipe library" in found.stderr
    else:
        pytest.skip("the platform's recipes library is importable; see test_recipe_replay")


def test_no_items_writes_an_empty_labels_file(tmp_path):
    model_dir = train(tmp_path, "house-prices", args=FAST)
    items = tmp_path / "items"
    items.mkdir()
    shutil.copyfile(FIXTURES / "house-prices" / "items" / "schema.json", items / "schema.json")
    (items / "items.jsonl").write_text("")
    found, output = predict(tmp_path, model_dir, items)
    assert found.returncode == 0, found.stderr
    assert (output / "labels.jsonl").read_text() == ""


def test_a_hyperparameter_out_of_bounds_fails_the_job(tmp_path):
    dataset = tmp_path / "dataset"
    shutil.copytree(FIXTURES / "house-prices", dataset)
    found = run(ROOT, "train.py", ["--max_depth", "99"], {
        "SM_CHANNEL_DATASET": str(dataset), "SM_MODEL_DIR": str(tmp_path / "model")})
    assert found.returncode != 0
    assert "max_depth" in found.stderr
    assert not (tmp_path / "model" / "metrics.json").exists()


# --- The NumPy example -------------------------------------------------------------------------


def test_linear_example_uses_the_same_kit(tmp_path):
    model_dir = train(tmp_path, "house-prices", folder=LINEAR)
    check_metrics(model_dir, ["rmse", "mae", "r2"])
    assert (model_dir / "model.pkl").is_file()  # no save(): the kit pickles
    assert (model_dir / "importance.json").is_file()
    found, output = predict(tmp_path, model_dir, FIXTURES / "house-prices" / "items", LINEAR)
    assert found.returncode == 0, found.stderr
    check_labels(output, FIXTURES / "house-prices" / "items", "linear-from-scratch")


# --- Manifests ---------------------------------------------------------------------------------


@pytest.mark.parametrize("folder", [ROOT, LINEAR], ids=["xgboost", "linear-from-scratch"])
def test_manifest_meets_the_spec(folder):
    manifest = yaml.safe_load((folder / "trainingobjects.yaml").read_text(encoding="utf-8"))
    assert not list(MANIFEST.iter_errors(manifest))  # MAN-01..03
    assert (folder / "requirements.txt").is_file()  # MAN-07
    for entrypoint in manifest["entrypoints"].values():
        assert (folder / entrypoint).is_file()
    for setting in manifest.get("hyperparameters", {}).values():  # MAN-04..06
        if "minimum" in setting and "maximum" in setting:
            assert setting["minimum"] <= setting["maximum"]
        if setting["type"] in ("integer", "number"):
            assert setting.get("minimum", setting["default"]) <= setting["default"]
            assert setting["default"] <= setting.get("maximum", setting["default"])
    allowed = [t for t in manifest["compute"]["instanceTypes"] if t in ALLOWED_INSTANCES]
    assert allowed  # MAN-08
