import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode


CLASS_NAMES = ["cloudy", "rainy", "snowy", "sunny"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "results" / "model.pt"
_MODEL_LOAD_COUNT = 0


def _set_cpu_threads():
    configured = os.environ.get("RAICOM_CPU_THREADS")
    if configured:
        threads = max(1, int(configured))
    else:
        threads = min(4, os.cpu_count() or 1)
    if threads > 0:
        torch.set_num_threads(threads)


def _load_torch_file(path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def _build_model(model_name, num_classes):
    if model_name != "efficientnet_b0":
        raise ValueError("Unsupported model: %s" % model_name)
    try:
        model = models.efficientnet_b0(weights=None)
    except TypeError:
        model = models.efficientnet_b0(pretrained=False)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = torch.nn.Linear(in_features, num_classes)
    return model


def _make_transform(image_size):
    resize_size = int(round(image_size * 256 / 224))
    return transforms.Compose(
        [
            transforms.Resize(
                resize_size,
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def _load_model():
    global _MODEL_LOAD_COUNT
    _set_cpu_threads()
    checkpoint = _load_torch_file(MODEL_PATH)
    class_names = list(checkpoint["class_names"])
    if class_names != CLASS_NAMES:
        raise ValueError("Unexpected class order: %r" % class_names)
    model = _build_model(checkpoint["model_name"], int(checkpoint["num_classes"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    _MODEL_LOAD_COUNT += 1
    return model, _make_transform(int(checkpoint["image_size"])), class_names


_MODEL, _TRANSFORM, _CLASS_NAMES = _load_model()


def _bgr_array_to_pil_rgb(image):
    if image is None:
        raise ValueError("Input image is None.")
    if not isinstance(image, np.ndarray):
        image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError("Input image must be a HxWx3 BGR array.")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    rgb = image[:, :, :3][:, :, ::-1]
    return Image.fromarray(np.ascontiguousarray(rgb), mode="RGB")


def predict(X):
    image = _bgr_array_to_pil_rgb(X)
    tensor = _TRANSFORM(image).unsqueeze(0)
    with torch.inference_mode():
        logits = _MODEL(tensor)
        index = int(logits.argmax(dim=1).item())
    return str(_CLASS_NAMES[index])
