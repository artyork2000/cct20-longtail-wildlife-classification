import torch.nn as nn
from torchvision import models


def build_model(
    backbone: str,
    num_classes: int,
    pretrained: bool = True,
    dropout: float = 0.0,
) -> nn.Module:
    """Build a pretrained ResNet-18 or EfficientNet-B0 classifier."""
    backbone = backbone.lower()

    if backbone == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        if dropout > 0:
            model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
        else:
            model.fc = nn.Linear(in_features, num_classes)
        return model

    if backbone == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        p_drop = dropout if dropout > 0 else 0.2
        model.classifier = nn.Sequential(
            nn.Dropout(p=p_drop, inplace=True),
            nn.Linear(in_features, num_classes),
        )
        return model

    raise ValueError(f"Unsupported backbone '{backbone}'. Choose 'resnet18' or 'efficientnet_b0'.")
