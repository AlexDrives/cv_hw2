"""DenseNet-BC adapted for 32x32 CIFAR images.

Supports DenseNet-121 (layers=[6,12,24,16]) and DenseNet-169 (layers=[6,12,32,32]).
Uses bottleneck + compression (theta=0.5) for parameter efficiency.
Initial conv: 3x3 stride=1 (no 7x7, no maxpool) to preserve spatial size.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DenseLayer(nn.Module):
    """BN-ReLU-1x1Conv-BN-ReLU-3x3Conv with bottleneck."""

    def __init__(self, in_channels: int, growth_rate: int, bn_size: int = 4):
        super().__init__()
        inter_channels = bn_size * growth_rate

        self.norm1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, inter_channels, kernel_size=1, bias=False)
        self.norm2 = nn.BatchNorm2d(inter_channels)
        self.conv2 = nn.Conv2d(inter_channels, growth_rate, kernel_size=3, padding=1, bias=False)

    def forward(self, x):
        out = self.conv1(torch.relu(self.norm1(x)))
        out = self.conv2(torch.relu(self.norm2(out)))
        return torch.cat([x, out], dim=1)


class DenseBlock(nn.Module):
    def __init__(self, num_layers: int, in_channels: int, growth_rate: int, bn_size: int = 4):
        super().__init__()
        layers = []
        for i in range(num_layers):
            layers.append(DenseLayer(in_channels + i * growth_rate, growth_rate, bn_size))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class Transition(nn.Module):
    """1x1 conv + avgpool with compression."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.norm = nn.BatchNorm2d(in_channels)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        return self.pool(self.conv(torch.relu(self.norm(x))))


class DenseNet(nn.Module):
    def __init__(
        self,
        num_classes: int = 100,
        growth_rate: int = 32,
        block_layers: tuple[int, ...] = (6, 12, 24, 16),
        bn_size: int = 4,
        compression: float = 0.5,
    ):
        super().__init__()
        num_init_features = 2 * growth_rate

        # Initial convolution (CIFAR-adapted: 3x3 stride 1)
        self.conv1 = nn.Conv2d(3, num_init_features, kernel_size=3, stride=1, padding=1, bias=False)

        num_channels = num_init_features
        blocks = []
        for i, num_layers in enumerate(block_layers):
            block = DenseBlock(num_layers, num_channels, growth_rate, bn_size)
            blocks.append(block)
            num_channels += num_layers * growth_rate
            if i != len(block_layers) - 1:
                out_channels = int(num_channels * compression)
                blocks.append(Transition(num_channels, out_channels))
                num_channels = out_channels

        self.features = nn.Sequential(*blocks)
        self.final_norm = nn.BatchNorm2d(num_channels)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(num_channels, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.features(x)
        x = self.final_norm(x)
        x = torch.relu(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


def DenseNet121(num_classes: int = 100):
    return DenseNet(num_classes=num_classes, block_layers=(6, 12, 24, 16))


def DenseNet169(num_classes: int = 100):
    return DenseNet(num_classes=num_classes, block_layers=(6, 12, 32, 32))
