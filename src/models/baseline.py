from __future__ import annotations

import torch.nn as nn


class ConvStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, use_bn: bool):
        super().__init__()
        norm = nn.BatchNorm2d(out_channels) if use_bn else nn.Identity()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=not use_bn),
            norm,
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x):
        return self.block(x)


class BaselineCNN(nn.Module):
    def __init__(self, num_classes: int = 100, use_bn: bool = True, width: float = 1.0):
        super().__init__()
        c1 = int(64 * width)
        c2 = int(128 * width)
        c3 = int(256 * width)
        hidden = int(512 * width)

        self.features = nn.Sequential(
            ConvStage(3, c1, use_bn=use_bn),
            ConvStage(c1, c2, use_bn=use_bn),
            ConvStage(c2, c3, use_bn=use_bn),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c3 * 4 * 4, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)
