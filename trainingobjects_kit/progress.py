"""`progress.json` in the checkpoint folder (model spec §4.2): `{epoch, secondsPerEpoch}`, written
to another name and renamed over the old one so a copy never catches it half written."""

import json
import os
import time
from pathlib import Path

# Writing on every boosting round of a fast model would mostly be file system churn.
MIN_SECONDS_BETWEEN_WRITES = 1.0

_started = time.monotonic()
_last_write = 0.0


def checkpoint_dir() -> Path | None:
    """The checkpoint folder, when the platform asked for one; None otherwise."""
    folder = Path(os.environ.get("SM_CHECKPOINT_DIR", "/opt/ml/checkpoints"))
    return folder if folder.is_dir() else None


def start() -> None:
    """Starts the clock `secondsPerEpoch` is averaged over; the kit calls it before `fit`."""
    global _started, _last_write
    _started = time.monotonic()
    _last_write = 0.0


def report_progress(epoch: int, *, force: bool = False) -> None:
    """Records that `epoch` epochs (or boosting rounds) are done, counting from 1. Safe to call
    every epoch: it writes at most once a second unless `force`, and not at all without a
    checkpoint folder."""
    global _last_write
    folder = checkpoint_dir()
    if folder is None or epoch < 1:
        return
    now = time.monotonic()
    if not force and now - _last_write < MIN_SECONDS_BETWEEN_WRITES:
        return
    _last_write = now
    body = {"epoch": int(epoch), "secondsPerEpoch": round((now - _started) / epoch, 6)}
    partial = folder / "progress.json.partial"
    partial.write_text(json.dumps(body), encoding="utf-8")
    partial.replace(folder / "progress.json")
