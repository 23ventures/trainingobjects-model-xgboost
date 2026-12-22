"""A `table_row` model's data: the `csv` format of model spec §3.2 as the platform prepares it.

The training's dataset folder holds `train.csv`, `val.csv` (and `test.csv`, which a training never
reads), `schema.json`, `recipe.json` and `fitted.json`. Each CSV leads with `item_id`, then the
columns the recipe made of the fields: a number, `true`/`false`, a choice left as its value or its
ordinal code, or empty for missing. A column made from an answer (the answer itself, or its
`<key>__weight` from a `class_weights` step) is never a feature.

The kit converts cells and nothing more: filling, encoding and scaling are the recipe's job, so
prediction repeats them exactly. What a column is (a number or a category, and which categories)
is learnt from train and saved with the model, so predict builds the same frame.
"""

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy
import pandas

ID_COLUMN = "item_id"
NUMBER_TYPES = ("number", "integer")
CHOICE_TYPES = ("single_select",)
TARGET_TYPES = (*NUMBER_TYPES, *CHOICE_TYPES)
SPLIT_FILES = {"train": "train.csv", "val": "val.csv", "test": "test.csv"}
# What the platform writes for a boolean cell (`tables.prepared_csv`).
BOOLEAN_CELLS = {"true": 1.0, "false": 0.0}


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


# --- The schema --------------------------------------------------------------------------------


def item_fields(schema: dict) -> list[dict]:
    return [found for found in schema["fields"] if found["key"] in schema["itemFields"]]


def is_answer(found: dict) -> bool:
    return found.get("role", "answer") == "answer"


def options(found: dict) -> list[str]:
    return [option["value"] for option in found.get("options", [])]


def target_field(schema: dict) -> dict:
    """The schema's first answered number, integer or single-select field with two or more
    options: the field the built-in table model answers too, so both learn the same thing."""
    for found in item_fields(schema):
        if not is_answer(found) or found["type"] not in TARGET_TYPES:
            continue
        if found["type"] in CHOICE_TYPES and len(options(found)) < 2:
            continue
        return found
    raise SystemExit("The schema has no number, integer or single-select field to answer")


def field_of(column: str, schema: dict) -> str:
    """The field a prepared column was made from: its own name, `key=option` or `key__part`."""
    keys = sorted((found["key"] for found in item_fields(schema)), key=len, reverse=True)
    for key in keys:
        if column == key or column.startswith((f"{key}=", f"{key}__")):
            return key
    return column


def answer_keys(schema: dict) -> set[str]:
    return {found["key"] for found in item_fields(schema) if is_answer(found)}


# --- Cells -------------------------------------------------------------------------------------


def cell(value: object) -> str:
    """A value as the platform writes it to a prepared CSV: empty for missing, `true`/`false`, a
    whole float without its `.0`, JSON for a list."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        if value.is_integer():
            return str(int(value))
    return str(value)


def _number(text: str) -> float | None:
    """A cell as a number, NaN when empty, None when it is not a number at all."""
    if text == "":
        return math.nan
    if text in BOOLEAN_CELLS:
        return BOOLEAN_CELLS[text]
    try:
        return float(text)
    except ValueError:
        return None


# --- Columns -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Column:
    name: str
    # "number": a float, NaN when missing. "category": one of `categories`, missing otherwise.
    kind: str
    categories: tuple[str, ...] = ()

    def to_json(self) -> dict:
        found = {"name": self.name, "kind": self.kind}
        if self.kind == "category":
            found["categories"] = list(self.categories)
        return found

    @classmethod
    def from_json(cls, found: dict) -> "Column":
        return cls(found["name"], found["kind"], tuple(found.get("categories", ())))


@dataclass(frozen=True)
class Layout:
    """What a frame of features is: its columns, in order, and the field the model answers."""

    columns: tuple[Column, ...]
    target: dict

    @property
    def names(self) -> list[str]:
        return [column.name for column in self.columns]

    def to_json(self) -> dict:
        return {"columns": [column.to_json() for column in self.columns], "target": self.target}

    @classmethod
    def from_json(cls, found: dict) -> "Layout":
        return cls(tuple(Column.from_json(c) for c in found["columns"]), found["target"])


def feature_names(header: list[str], schema: dict) -> list[str]:
    """Every prepared column but the row's id and those made from an answer."""
    answers = answer_keys(schema)
    return [name for name in header if name != ID_COLUMN and field_of(name, schema) not in answers]


def _sorted_categories(values: set[str]) -> tuple[str, ...]:
    numbers = {value: _number(value) for value in values}
    if all(number is not None for number in numbers.values()):
        return tuple(sorted(values, key=lambda value: numbers[value]))
    return tuple(sorted(values))


def learn_layout(train: pandas.DataFrame, schema: dict, recipe: dict | None) -> Layout:
    """Each feature column's kind from train: a category when an `ordinal` step made it or any
    cell is not a number, a number otherwise."""
    ordinal = {
        step["field"] for step in (recipe or {}).get("steps", []) if step.get("step") == "ordinal"
    }
    columns = []
    for name in feature_names(list(train.columns), schema):
        present = {text for text in train[name] if text != ""}
        if name in ordinal or any(_number(text) is None for text in present):
            columns.append(Column(name, "category", _sorted_categories(present)))
        else:
            columns.append(Column(name, "number"))
    if not columns:
        raise SystemExit("The prepared table has no column to learn from")
    return Layout(tuple(columns), target_field(schema))


def features(cells: pandas.DataFrame, layout: Layout) -> pandas.DataFrame:
    """The frame a model is given: `cells` (prepared cells as text) converted by the layout."""
    missing = [name for name in layout.names if name not in cells.columns]
    if missing:
        raise SystemExit(f"The prepared rows have no column {missing[0]!r} the model learnt from")
    data = {}
    for column in layout.columns:
        texts = cells[column.name]
        if column.kind == "number":
            values = [_number(text) for text in texts]
            bad = next((text for text, value in zip(texts, values) if value is None), None)
            if bad is not None:
                raise SystemExit(
                    f"Column {column.name} holds {bad!r}, not a number: its recipe must encode it"
                )
            data[column.name] = numpy.array(values, dtype=float)
        else:
            known = set(column.categories)
            values = [text if text in known else None for text in texts]
            data[column.name] = pandas.Categorical(values, categories=list(column.categories))
    return pandas.DataFrame(data, index=cells.index, columns=layout.names)


def answers(cells: pandas.Series, target: dict) -> pandas.Series:
    """The answers as a model learns them: floats, or a Categorical of the field's options. A
    missing or unknown answer is NaN."""
    if target["type"] in NUMBER_TYPES:
        values = [_number(text) for text in cells]
        return pandas.Series(
            [math.nan if value is None else value for value in values],
            index=cells.index,
            dtype=float,
            name=target["key"],
        )
    choices = options(target)
    values = [text if text in choices else None for text in cells]
    return pandas.Series(
        pandas.Categorical(values, categories=choices), index=cells.index, name=target["key"]
    )


# --- Splits ------------------------------------------------------------------------------------


def read_cells(path: Path) -> pandas.DataFrame:
    """A prepared CSV as text, exactly as written: no type guessing, empty stays empty."""
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        header = next(reader, None)
        if header is None:
            raise SystemExit(f"{path.name} is empty")
        rows = list(reader)
    return pandas.DataFrame(rows, columns=header, dtype=object)


@dataclass
class Split:
    ids: list[str]
    X: pandas.DataFrame
    y: pandas.Series
    weights: numpy.ndarray | None


def split(cells: pandas.DataFrame, layout: Layout) -> Split:
    """A split's features, answers and the recipe's class weights (None without a
    `class_weights` step), leaving out rows whose answer is missing."""
    key = layout.target["key"]
    if key not in cells.columns:
        raise SystemExit(f"The prepared table has no column {key!r} for the answer")
    y = answers(cells[key], layout.target)
    kept = y.notna().to_numpy()
    cells, y = cells[kept].reset_index(drop=True), y[kept].reset_index(drop=True)
    weight_column = f"{key}__weight"
    weights = None
    if weight_column in cells.columns:
        weights = numpy.array([_number(text) for text in cells[weight_column]], dtype=float)
        weights = numpy.where(numpy.isnan(weights), 1.0, weights)
    ids = list(cells[ID_COLUMN]) if ID_COLUMN in cells.columns else [str(n) for n in range(len(y))]
    return Split(ids, features(cells, layout), y, weights)


@dataclass
class Dataset:
    schema: dict
    recipe: dict | None
    fitted: dict | None
    layout: Layout
    train: Split
    val: Split


def read_dataset(folder: Path) -> Dataset:
    """The training's dataset folder, train and val only: the test split is the platform's."""
    schema = read_json(folder / "schema.json")
    if schema.get("itemType") != "table_row":
        raise SystemExit(f"The preparation is of {schema.get('itemType')} items, not table rows")
    recipe = read_json(folder / "recipe.json") if (folder / "recipe.json").is_file() else None
    fitted = read_json(folder / "fitted.json") if (folder / "fitted.json").is_file() else None
    train_cells = read_cells(folder / SPLIT_FILES["train"])
    layout = learn_layout(train_cells, schema, recipe)
    train = split(train_cells, layout)
    val = split(read_cells(folder / SPLIT_FILES["val"]), layout)
    if not len(train.y) or not len(val.y):
        raise SystemExit(f"Train or val has no row answering {layout.target['key']}")
    return Dataset(schema, recipe, fitted, layout, train, val)


# --- Items to predict --------------------------------------------------------------------------

# What the platform writes beside items.jsonl for a `dataFormat: csv` model: the same items
# prepared by the training's recipe and fitted state, in the columns train.csv had (the item id
# first, the answer columns present but empty).
ITEMS_CSV = "prepared.csv"


def read_items(folder: Path) -> tuple[dict, list[dict]]:
    schema = read_json(folder / "schema.json")
    lines = (folder / "items.jsonl").read_text(encoding="utf-8").splitlines()
    return schema, [json.loads(line) for line in lines if line.strip()]


def prepared_items(
    items_dir: Path, model_dir: Path, schema: dict, items: list[dict]
) -> pandas.DataFrame:
    """The items' prepared cells, one row per item in `items`' order. From `prepared.csv` when
    the platform wrote one (the items prepared by the training's recipe, laid out as train.csv);
    else by the platform's recipe library, replaying the recipe and fitted state the training
    saved beside the model."""
    if not items:
        return pandas.DataFrame()
    if (items_dir / ITEMS_CSV).is_file():
        cells = read_cells(items_dir / ITEMS_CSV)
        if cells.columns.empty:
            raise SystemExit(f"{ITEMS_CSV} has no columns")
        # The item id leads, as `item_id` in train.csv; read the first column whatever its name.
        by_id = {str(item_id): n for n, item_id in enumerate(cells.iloc[:, 0])}
        order = []
        for item in items:
            item_id = str(item["ref"]["id"])
            if item_id not in by_id:
                raise SystemExit(f"{ITEMS_CSV} has no row for item {item_id}")
            order.append(by_id[item_id])
        return cells.iloc[order].reset_index(drop=True)
    return _replayed(model_dir, schema, items)


def _replayed(model_dir: Path, schema: dict, items: list[dict]) -> pandas.DataFrame:
    try:
        import recipes  # the platform's own library, when the job carries it
    except ImportError:
        raise SystemExit(
            f"Can't prepare the items: there is no {ITEMS_CSV} among them, and the platform's "
            "recipe library (`recipes`) is not importable to replay the training's recipe"
        ) from None
    recipe = read_json(model_dir / "recipe.json")
    fitted = read_json(model_dir / "fitted.json")
    read_value = getattr(recipes, "read_value", None)
    given = [found for found in item_fields(schema) if found.get("role") == "given"]
    rows = []
    for item in items:
        values = item.get("values", {})
        rows.append(
            {
                found["key"]: (
                    read_value(found, values.get(found["key"]))
                    if read_value
                    else values.get(found["key"])
                )
                for found in given
            }
        )
    table = recipes.transform(recipe, schema, fitted, rows)
    texts = [[cell(value) for value in row] for row in table.rows]
    return pandas.DataFrame(texts, columns=list(table.columns), dtype=object)
