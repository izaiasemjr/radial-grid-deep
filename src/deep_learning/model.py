"""Compact CNN preserving coarse radial position before a 58-class softmax head."""
import torch
from torch import nn


class ThreeChannelCNN(nn.Module):
    def __init__(self, classes: int, settings: dict):
        super().__init__()
        first, second = settings["channels"]
        if first % 4 or second % 4:
            raise ValueError("Convolution channel counts must be divisible by four")
        height, width = settings["pooled_shape"]
        self.features = nn.Sequential(
            nn.Conv2d(3, first, kernel_size=3, padding=1),
            nn.GroupNorm(4, first), nn.LeakyReLU(0.1), nn.MaxPool2d((2, 1)),
            nn.Conv2d(first, second, kernel_size=3, padding=1),
            nn.GroupNorm(4, second), nn.LeakyReLU(0.1), nn.MaxPool2d((2, 1)),
            nn.AdaptiveAvgPool2d((height, width)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(second * height * width, settings["hidden"]),
            nn.LeakyReLU(0.1), nn.Dropout(settings["dropout"]), nn.Linear(settings["hidden"], classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(features))
