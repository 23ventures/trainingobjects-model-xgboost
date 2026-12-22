"""The prediction entrypoint (model spec §5):
python predict.py --model-dir <folder> --items <folder> --output <folder>"""

import model
from trainingobjects_kit import predict

if __name__ == "__main__":
    predict(model)
