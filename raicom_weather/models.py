from __future__ import annotations

import copy
from typing import Literal

import torch
from torch import nn
from torchvision import models

ModelName = Literal["efficientnet_b0", "mobilenet_v3_large", "resnet18"]


def _load_with_compat(builder, weights_enum_name: str, pretrained: bool):
    """Support both new torchvision(weights=...) and older torchvision(pretrained=...)."""
    if not pretrained:
        try:
            return builder(weights=None)
        except TypeError:
            return builder(pretrained=False)

    weights_enum = getattr(models, weights_enum_name, None)
    if weights_enum is not None:
        return builder(weights=weights_enum.DEFAULT)
    return builder(pretrained=True)


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    name = name.lower()
    if name == "efficientnet_b0":
        model = _load_with_compat(models.efficientnet_b0, "EfficientNet_B0_Weights", pretrained)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif name == "mobilenet_v3_large":
        model = _load_with_compat(models.mobilenet_v3_large, "MobileNet_V3_Large_Weights", pretrained)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif name == "resnet18":
        model = _load_with_compat(models.resnet18, "ResNet18_Weights", pretrained)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"Unsupported model: {name}")
    return model


class ModelEMA:
    """Exponential moving average of model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.updates = 0
        self.module = copy.deepcopy(model).eval()
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        # Ramp the decay up at the start so EMA also works on small datasets.
        decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        ema_state = self.module.state_dict()
        model_state = model.state_dict()
        for key, ema_value in ema_state.items():
            model_value = model_state[key].detach()
            if not torch.is_floating_point(ema_value):
                ema_value.copy_(model_value)
            else:
                ema_value.mul_(decay).add_(model_value, alpha=1.0 - decay)
