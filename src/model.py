"""
Model definitions (PyTorch).

  mobilenet_v2 : light and fast, good accuracy (default, best for real-time use)
  resnet18     : slightly heavier, very stable to train
  simple_cnn   : small CNN trained from scratch (no internet / no pretrained weights needed)

The pretrained models use transfer learning: we start from ImageNet weights and
replace only the last layer so it predicts our 10 classes.
"""
import warnings

import torch
import torch.nn as nn
from torchvision import models

from . import config


class SimpleCNN(nn.Module):
    def __init__(self, num_classes=config.NUM_CLASSES):
        super().__init__()

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, x):
        x = self.pool(self.features(x)).flatten(1)
        return self.classifier(x)


def build_model(name="mobilenet_v2", num_classes=config.NUM_CLASSES, pretrained=True):
    if name == "simple_cnn":
        return SimpleCNN(num_classes)

    try:
        if name == "mobilenet_v2":
            m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if pretrained else None)
        elif name == "resnet18":
            m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        else:
            raise ValueError(f"Unknown model: {name}")
    except Exception as e:  # e.g. no internet to download weights
        if isinstance(e, ValueError):
            raise
        warnings.warn(f"Could not load pretrained weights ({e}). Using random weights instead.")
        m = getattr(models, name)(weights=None)

    if name == "mobilenet_v2":
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.last_channel, num_classes))
    else:
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, num_classes))
    return m


def backbone_params(model, name):
    """Parameters of everything except the final classifier (used for freezing)."""
    head = "classifier" if name in ("mobilenet_v2", "simple_cnn") else "fc"
    return [p for n, p in model.named_parameters() if not n.startswith(head)]


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_checkpoint(path, device=None):
    device = device or get_device()
    ckpt = torch.load(path, map_location=device)
    model = build_model(ckpt["model_name"], pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, ckpt
