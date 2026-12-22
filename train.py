"""The training entrypoint (model spec §4): the kit does the contract, model.py the model."""

import model
from trainingobjects_kit import train

if __name__ == "__main__":
    train(model)
