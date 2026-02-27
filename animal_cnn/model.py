from __future__ import annotations

import torch.nn as nn
from torchvision import models


def create_model(
    num_classes: int,
    model_name: str = "resnet18",
    pretrained: bool = True,
) -> nn.Module:
    model_name = model_name.lower().strip()

    if model_name == "resnet18":
        try:
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            model = models.resnet18(weights=weights)
        except AttributeError:  # older torchvision
            model = models.resnet18(pretrained=pretrained)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model

    if model_name == "mobilenet_v3_small":
        try:
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            model = models.mobilenet_v3_small(weights=weights)
        except AttributeError:
            model = models.mobilenet_v3_small(pretrained=pretrained)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(f"Unsupported model_name={model_name!r}. Try resnet18.")


def freeze_backbone(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = False

    # Re-enable classifier params for common torchvision models.
    if hasattr(model, "fc"):
        for p in model.fc.parameters():  # type: ignore[attr-defined]
            p.requires_grad = True
    if hasattr(model, "classifier"):
        for p in model.classifier.parameters():  # type: ignore[attr-defined]
            p.requires_grad = True

