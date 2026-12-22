"""Cuts a small test fixture from a TrainingObjects table preparation, keeping its layout exactly.

Download a completed preparation's folder (or a training's `data/` folder, which is what the job
was given) and run:

    python tests/fixtures/make_fixture.py <preparation folder> <fixture folder> [--rows 160 60 60]

The fixture holds the first rows of each split (for a choice answer, up to half of each split per
option, so val has every class), the matching label documents, `schema.json`, `recipe.json` and
`fitted.json` unchanged, and `items/`: the test split as a prediction is given it (`schema.json`,
`items.jsonl`) plus `prepared.csv`, those items prepared by the recipe in train.csv's columns, answers
empty, as the platform hands a prediction (TRA-169).
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

SPLITS = ("train", "val", "test")


def target(schema: dict) -> dict:
    for field in schema["fields"]:
        if field["key"] not in schema["itemFields"] or field.get("role", "answer") != "answer":
            continue
        if field["type"] in ("number", "integer", "single_select"):
            return field
    raise SystemExit("no target")


def pick(rows: list[dict], key: str, count: int, choice: bool) -> list[dict]:
    if not choice:
        return rows[:count]
    by_answer: dict[str, list[dict]] = {}
    for row in rows:
        by_answer.setdefault(row[key], []).append(row)
    share = max(1, count // max(1, len(by_answer)))
    chosen = [row for group in by_answer.values() for row in group[:share]]
    ids = {row["item_id"] for row in chosen}
    chosen += [row for row in rows if row["item_id"] not in ids][: count - len(chosen)]
    order = {row["item_id"]: n for n, row in enumerate(rows)}
    return sorted(chosen, key=lambda row: order[row["item_id"]])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--rows", type=int, nargs=3, default=(160, 60, 60))
    args = parser.parse_args()
    schema = json.loads((args.source / "schema.json").read_text(encoding="utf-8"))
    answer = target(schema)
    answers = {
        f["key"] for f in schema["fields"]
        if f["key"] in schema["itemFields"] and f.get("role", "answer") == "answer"
    }
    args.dest.mkdir(parents=True, exist_ok=True)
    for name in ("schema.json", "recipe.json", "fitted.json"):
        shutil.copyfile(args.source / name, args.dest / name)
    for split, count in zip(SPLITS, args.rows):
        with (args.source / f"{split}.csv").open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            header = reader.fieldnames
            rows = pick(list(reader), answer["key"], count, answer["type"] == "single_select")
        with (args.dest / f"{split}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, header, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        ids = {row["item_id"] for row in rows}
        documents = {}
        for line in (args.source / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            document = json.loads(line)
            if document["item"]["ref"]["id"] in ids:
                documents[document["item"]["ref"]["id"]] = line
        (args.dest / f"{split}.jsonl").write_text(
            "".join(documents[row["item_id"]] + "\n" for row in rows), encoding="utf-8"
        )
        if split != "test":
            continue
        items = args.dest / "items"
        items.mkdir(exist_ok=True)
        shutil.copyfile(args.source / "schema.json", items / "schema.json")
        (items / "items.jsonl").write_text(
            "".join(
                json.dumps(json.loads(documents[row["item_id"]])["item"], ensure_ascii=False) + "\n"
                for row in rows
            ),
            encoding="utf-8",
        )
        emptied = [c for c in header if c.split("=")[0].split("__")[0] in answers]
        with (items / "prepared.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, header, lineterminator="\n")
            writer.writeheader()
            writer.writerows({**row, **{c: "" for c in emptied}} for row in rows)


if __name__ == "__main__":
    main()
