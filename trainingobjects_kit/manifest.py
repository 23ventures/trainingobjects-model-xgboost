"""The model's manifest, `trainingobjects.yaml`, and the hyperparameters a training is given.

SageMaker's toolkit passes every hyperparameter as `--<name> <value>`: a number as written, a
choice as the bare string, a boolean as `True` or `False` (model spec §4.1). The manifest says each
one's type, so the kit casts them and fills in the default of any that was not passed, which is
what a run on a laptop needs.
"""

import argparse
import math
from pathlib import Path

import yaml

MANIFEST = "trainingobjects.yaml"


class _NoAliases(yaml.SafeLoader):
    """A safe loader that refuses anchors and aliases, as the platform's does (spec §2)."""

    def compose_node(self, parent, index):  # noqa: D102 - the loader's own hook
        if self.check_event(yaml.AliasEvent):
            raise yaml.YAMLError("trainingobjects.yaml may not use aliases")
        return super().compose_node(parent, index)


def read_manifest(folder: Path) -> dict:
    path = folder / MANIFEST
    if not path.is_file():
        raise SystemExit(f"No {MANIFEST} in {folder}: the kit runs from the model folder's root")
    manifest = yaml.load(path.read_text(encoding="utf-8"), Loader=_NoAliases)
    if not isinstance(manifest, dict):
        raise SystemExit(f"{MANIFEST} is not a mapping")
    return manifest


def _boolean(text: str) -> bool:
    lowered = text.strip().lower()
    if lowered in ("true", "1", "yes"):
        return True
    if lowered in ("false", "0", "no"):
        return False
    raise ValueError(f"{text!r} is not a boolean")


def _cast(name: str, setting: dict, text: str) -> object:
    kind = setting["type"]
    try:
        if kind == "boolean":
            return _boolean(text)
        if kind == "choice":
            value = text
        elif kind == "integer":
            number = float(text)
            if not number.is_integer():
                raise ValueError(f"{text!r} is not a whole number")
            value = int(number)
        else:
            value = float(text)
            if not math.isfinite(value):
                raise ValueError(f"{text!r} is not a finite number")
    except ValueError as error:
        raise SystemExit(f"Hyperparameter {name}: {error}") from None
    _check(name, setting, value)
    return value


def _check(name: str, setting: dict, value: object) -> None:
    if setting["type"] == "choice":
        if value not in setting["choices"]:
            raise SystemExit(f"Hyperparameter {name}: {value!r} is not one of {setting['choices']}")
        return
    if setting["type"] == "boolean":
        return
    if "minimum" in setting and value < setting["minimum"]:
        raise SystemExit(f"Hyperparameter {name}: {value} is below {setting['minimum']}")
    if "maximum" in setting and value > setting["maximum"]:
        raise SystemExit(f"Hyperparameter {name}: {value} is above {setting['maximum']}")


def hyperparameters(manifest: dict, argv: list[str] | None = None) -> dict:
    """Each hyperparameter the manifest defines, from `--<name> <value>` or its default. Arguments
    the manifest doesn't define are ignored, so the toolkit can pass its own."""
    settings = manifest.get("hyperparameters") or {}
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for name in settings:
        parser.add_argument(f"--{name}", dest=name, type=str, default=None)
    known, _ = parser.parse_known_args(argv)
    found = {}
    for name, setting in settings.items():
        text = getattr(known, name)
        found[name] = setting["default"] if text is None else _cast(name, setting, text)
    return found
