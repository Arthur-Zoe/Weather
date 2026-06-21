"""
Competition adapter template.

The official Mo baseline may require a specific class/function name. When the baseline is released,
keep the model loading and preprocessing below, and only modify the outer function signature and
output format to match the official evaluator.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch
from PIL import Image

from predict import load_checkpoint
from raicom_weather.data import make_eval_transform


class WeatherClassifier:
    def __init__(self, checkpoint_path: str | Path, cpu_threads: int | None = 4):
        if cpu_threads is not None and cpu_threads > 0:
            torch.set_num_threads(cpu_threads)
        self.device = torch.device("cpu")
        self.model, self.meta = load_checkpoint(str(checkpoint_path), self.device)
        self.transform = make_eval_transform(int(self.meta["image_size"]))
        self.class_names = list(self.meta["class_names"])

    @torch.inference_mode()
    def predict_pil(self, image: Image.Image) -> tuple[str, list[float]]:
        tensor = self.transform(image.convert("RGB")).unsqueeze(0)
        probabilities = torch.softmax(self.model(tensor), dim=1)[0]
        index = int(probabilities.argmax().item())
        return self.class_names[index], probabilities.tolist()

    @torch.inference_mode()
    def predict_paths(self, image_paths: Iterable[str | Path], batch_size: int = 64) -> list[str]:
        paths = [Path(path) for path in image_paths]
        predictions: list[str] = []
        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start:start + batch_size]
            tensors = []
            for path in batch_paths:
                with Image.open(path) as image:
                    tensors.append(self.transform(image.convert("RGB")))
            logits = self.model(torch.stack(tensors, dim=0))
            indices = logits.argmax(dim=1).tolist()
            predictions.extend(self.class_names[index] for index in indices)
        return predictions
