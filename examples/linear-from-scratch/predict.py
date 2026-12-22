"""The predict entrypoint: the kit does the contract, model.py the model."""

import sys
from pathlib import Path

try:
    import trainingobjects_kit
except ImportError:
    # Inside the trainingobjects-model-xgboost repo the kit is two folders up. Registered on its
    # own, this folder needs its own copy of trainingobjects_kit/ (see the repo's README).
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    import trainingobjects_kit

import model

if __name__ == "__main__":
    trainingobjects_kit.predict(model)
