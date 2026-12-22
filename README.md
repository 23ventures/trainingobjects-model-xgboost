# trainingobjects-model-xgboost

XGBoost for TrainingObjects: gradient-boosted trees that answer a table row's number or choice.
It is the reference **outside model** for the TrainingObjects model catalog, and a template: copy
it, replace `model.py`, and you have a model the platform can train, evaluate and predict with.

It meets the TrainingObjects model specification 1.1 (`trainingobjects.yaml`, the training
contract and the prediction contract) through `trainingobjects_kit/`, a small library-agnostic
package that does everything except the model. **A model author writes `fit` and `predict`.**

## What is in the folder

| File | What it is |
| --- | --- |
| `trainingobjects.yaml` | the manifest: what the model accepts, its data format, entrypoints, hyperparameters, compute and data requirements |
| `requirements.txt` | pinned dependencies, installed with `pip` before either entrypoint runs |
| `train.py` | the training entrypoint: three lines that hand `model.py` to the kit |
| `predict.py` | the prediction entrypoint: the same, for predictions |
| `model.py` | **the only model-specific code**: `fit`, `predict`, and optionally `save`, `load`, `importance` |
| `trainingobjects_kit/` | the kit, vendored for now (also installable, see `pyproject.toml`) |
| `examples/linear-from-scratch/` | a second model on the same kit: least squares in plain NumPy |
| `tests/` | runs both entrypoints on fixtures cut from real TrainingObjects preparations |

The manifest, `requirements.txt` and the two entrypoints are the four files the specification
asks for. Everything else is yours to arrange.

## Wrap your own model

1. Copy this repository (or use it as a template).
2. Replace `model.py`:

   ```python
   def fit(X, y, params, *, weights=None, val=None):
       """Return a fitted model: any object."""

   def predict(model, X):
       """Return numbers for a number answer; for a choice, probabilities of shape
       (rows, classes) (best: they give scores and AUC), one probability per row for a
       two-option choice, class indexes, or option values."""

   # Optional:
   def save(model, folder): ...          # default: pickle to folder/model.pkl
   def load(folder): ...                 # default: unpickle it
   def importance(model, columns): ...   # a number per column, or {column: number}
   ```

   - `X` is a pandas DataFrame with the prepared columns, by name: a float column per number
     (NaN where missing) and a `category` column per choice the recipe left as its value or as an
     ordinal code. Use `X.to_numpy(float)` if your library only takes arrays and your manifest
     asks for `categories: one_hot`.
   - `y` is a pandas Series: floats for a `number` or `integer` answer, a Categorical whose
     categories are the field's options, in the schema's order, for a `single_select` one
     (`y.cat.codes` gives class indexes).
   - `params` holds every hyperparameter in your manifest, cast to its type, at its default unless
     the training set it.
   - `weights` (optional) is the recipe's class weight for each row when its recipe has a
     `class_weights` step, else None. `val` (optional) is `(X_val, y_val)`, for early stopping:
     the val split may pick when to stop; the test split is never yours.
   - For long fits, call `trainingobjects_kit.report_progress(epoch)` after each epoch or round,
     and the platform shows how far the training got.

3. Edit `trainingobjects.yaml`: `name`, `description`, `licence`, `accepts.fields`, your
   `hyperparameters` (each with a type, default and bounds), `compute`, and `requires`, which says
   how the platform prepares the data before your model sees it (fill gaps, scale numbers, encode
   choices as one-hot or ordinal). The linear example asks for everything filled, scaled and
   one-hot; this XGBoost model asks for nothing, since trees handle gaps and categories natively.
4. Put your libraries, pinned, in `requirements.txt`, beside the kit's (numpy, pandas, PyYAML).
5. Run the tests (below) on your folder, then register it.

`examples/linear-from-scratch/` is the smallest complete case: about thirty lines of NumPy.

## What the kit does

| Step | The kit |
| --- | --- |
| hyperparameters | parses the `--<name> <value>` flags SageMaker passes (booleans case-insensitively), fills defaults, refuses a value outside its definition |
| data | reads `train.csv` and `val.csv` from `SM_CHANNEL_DATASET` (the `csv` data format), picks the schema's first answered number, integer or single-select field as the answer (as the built-in table model does), and leaves out `item_id` and every column made from an answer |
| fit | calls your `fit` on train, passing `weights` and `val` if your `fit` takes them |
| save | your `save`, or a pickle; plus `kit.json` (the columns and their categories, so predict builds the same frame), and copies of `schema.json`, `recipe.json`, `fitted.json` |
| `metrics.json` | measured on val with keys by answer type, the headline first: number `rmse`, `mae`, `r2`; choice `accuracy`, `f1` (macro), `auc` (when your `predict` gives probabilities) |
| `importance.json` | when your model has importances: each column's gain and each field's share, one-hot columns folded into their field; in `SM_MODEL_DIR` and the checkpoint folder |
| `progress.json` | written atomically to the checkpoint folder by `report_progress` |
| predict | reads `--items`, builds the prepared rows, calls your `predict`, and writes one label document per item to `labels.jsonl` (`trainingobjects.label/1.1`), with scores for a choice |

Prepared rows at prediction time come from `prepared.csv` in the items folder, which the platform
writes for a `csv` model (the items prepared by the training's own recipe, in `train.csv`'s columns, answers empty); otherwise
the kit replays the saved `recipe.json` and `fitted.json` with the platform's recipe library
(`recipes`) when the job carries it. The two give identical labels on every fixture here.

## Run it locally

```bash
python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
```

```bash
.venv/bin/python -m pytest
```

To train on a preparation you downloaded from TrainingObjects, point the SageMaker variables at it:

```bash
SM_CHANNEL_DATASET=path/to/preparation SM_MODEL_DIR=out/model .venv/bin/python train.py --trees 300
```

```bash
.venv/bin/python predict.py --model-dir out/model --items path/to/items --output out/predictions
```

## Register it on TrainingObjects

In TrainingObjects, open **Models → Register → GitHub** and give:

- **Repo**: `23ventures/trainingobjects-model-xgboost` (or your copy, `owner/name`)
- **Ref**: `main`, a tag or a commit. The platform pins the version to the commit the ref points
  at; **Resync** later makes a new version when the ref has moved.
- **Path**: empty for this model (the manifest is at the repo's root).

Through the API, the same is `POST /models` with
`{"scope": ..., "name": "xgboost", "description": ..., "github": {"repo": "23ventures/trainingobjects-model-xgboost", "ref": "main", "path": ""}}`.
The version starts `pending` and becomes `ready` once the platform has fetched and validated it
against the specification, or `rejected` with the rule it broke.

The linear example imports the kit from two folders up, so registered alone with path
`examples/linear-from-scratch` its folder would lack the kit: copy `trainingobjects_kit/` into
your model's folder (as this repo does at its root), or add the kit to its `requirements.txt` as
`trainingobjects-kit @ git+https://github.com/23ventures/trainingobjects-model-xgboost@<commit>`.

## Tests

`tests/test_contract.py` runs `train.py` and `predict.py` as the platform does, on fixtures cut
from real TrainingObjects table preparations (`tests/fixtures/README.md`): a house prices
regression, and a bank marketing classification with ordinal-coded and raw choices and class
weights. It checks `metrics.json` and `progress.json` against the model specification's JSON
Schemas, `labels.jsonl` against the label document schema, and both manifests against
`manifest.schema.json` and the rules it can check without the platform. `tests/test_kit.py`
covers hyperparameters, metrics (AUC against counting pairs) and the ways `predict` may answer.
