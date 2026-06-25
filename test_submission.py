from pathlib import Path

import numpy as np
from PIL import Image

try:
    import cv2
except ModuleNotFoundError:
    cv2 = None

import main


CLASS_NAMES = ["cloudy", "rainy", "snowy", "sunny"]
ROOT = Path(__file__).resolve().parent
TRAIN_DIR = ROOT / "data" / "train"


def first_image(class_name):
    class_dir = TRAIN_DIR / class_name
    for path in sorted(class_dir.rglob("*")):
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            return path
    raise FileNotFoundError("No image found for class %s" % class_name)


def read_bgr(path):
    if cv2 is not None:
        return cv2.imread(str(path))

    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return np.ascontiguousarray(rgb[:, :, ::-1])


def main_test():
    if cv2 is None:
        print("cv2 is not available; using PIL fallback for local test.")

    assert main._MODEL_LOAD_COUNT == 1
    predictions = []

    for class_name in CLASS_NAMES:
        path = first_image(class_name)
        image = read_bgr(path)
        assert image is not None, "image read failed: %s" % path

        for _ in range(3):
            prediction = main.predict(image)
            assert isinstance(prediction, str)
            assert prediction in CLASS_NAMES
            predictions.append((str(path), prediction))

    assert main._MODEL_LOAD_COUNT == 1

    print("Submission test passed.")
    print("Model load count:", main._MODEL_LOAD_COUNT)
    for path, prediction in predictions[:4]:
        print("%s -> %s" % (path, prediction))


if __name__ == "__main__":
    main_test()
