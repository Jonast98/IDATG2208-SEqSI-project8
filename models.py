"""Small CNN with switches for the SEqSI constraints, depth and batch normalization.

Every model variant in the study is a SmallCNN with some of these switches set (see VARIANTS).
"""

# AI use: Claude (Anthropic) has been used as sparring partner for code inspiration. See the AI appendix of the report.
import torch
from torch import nn


# AI-assisted (Claude): zero-sum kernels for shift invariance.
class ZeroSumConv2d(nn.Conv2d):
    """Convolution whose kernels sum to zero, so a constant added to the input has no effect."""

    def forward(self, x):
        # Centre each filter on every forward pass, so the weights in use sum to zero during training too.
        weight = self.weight - self.weight.mean(dim=(1, 2, 3), keepdim=True)
        return self._conv_forward(x, weight, self.bias)


class PerImageStandardize(nn.Module):
    """Subtract each image's mean and divide by its standard deviation (over all pixels and channels)."""

    def forward(self, x):
        flat = x.flatten(1)
        mean = flat.mean(1).view(-1, 1, 1, 1)
        std = flat.std(1, unbiased=False).clamp_min(1e-6).view(-1, 1, 1, 1)
        return (x - mean) / std


class SmallCNN(nn.Module):
    """Three stages of 3x3 convolutions with ReLU and average pooling, then a linear classifier.

    With bias=False every layer is positively homogeneous, so f(a*x) = a*f(x) for a > 0.
    With zero_sum=True the first layer ignores a constant shift of the input. Reflection
    padding is needed for that: zero padding would let the shift leak in at the borders.
    """

    def __init__(self, in_channels, num_classes=10, widths=(32, 64, 128), depth=2,
                 bias=True, zero_sum=False, padding_mode="zeros", batch_norm=False, standardize=False):
        super().__init__()
        layers = [PerImageStandardize()] if standardize else []
        channels = in_channels
        for stage, width in enumerate(widths):
            for block in range(depth):
                # Only the first convolution needs zero-sum kernels: once it has removed the shift,
                # no later layer sees it.
                conv = ZeroSumConv2d if (zero_sum and stage == 0 and block == 0) else nn.Conv2d
                layers.append(conv(channels, width, 3, padding=1, padding_mode=padding_mode, bias=bias))
                if batch_norm:
                    layers.append(nn.BatchNorm2d(width))
                layers.append(nn.ReLU())
                channels = width
            layers.append(nn.AvgPool2d(2) if stage < len(widths) - 1 else nn.AdaptiveAvgPool2d(1))
        # The classifier follows the bias setting too: one added constant anywhere breaks f(a*x) = a*f(x).
        layers += [nn.Flatten(), nn.Linear(channels, num_classes, bias=bias)]
        self.net = nn.Sequential(*layers)
        # He initialization keeps the signal from shrinking layer by layer in a plain ReLU network
        # without batch normalization; PyTorch's default initialization is scaled for a different case.
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.net(x)


# The two SEqSI changes, plus the reflection padding the zero-sum layer needs.
SEQSI = {"bias": False, "zero_sum": True, "padding_mode": "reflect"}

# name: (model settings, intensity augmentation during training: None, "narrow" or "wide")
VARIANTS = {
    "standard": ({}, None),
    "seqsi": (SEQSI, None),
    # book-based alternatives (B) and their combination with SEqSI (A)
    "standard_aug": ({}, "narrow"),
    "standard_aug_wide": ({}, "wide"),
    "standard_std": ({"standardize": True}, None),
    "seqsi_aug": (SEQSI, "narrow"),
    # one constraint at a time, and reflection padding alone as an extra baseline
    "scale_only": ({"bias": False, "padding_mode": "reflect"}, None),
    "shift_only": ({"zero_sum": True, "padding_mode": "reflect"}, None),
    "standard_reflect": ({"padding_mode": "reflect"}, None),
    # depth and batch normalization (D)
    "standard_shallow": ({"depth": 1}, None),
    "seqsi_shallow": ({**SEQSI, "depth": 1}, None),
    "standard_deep": ({"depth": 3}, None),
    "seqsi_deep": ({**SEQSI, "depth": 3}, None),
    "standard_bn": ({"batch_norm": True}, None),
    "seqsi_bn": ({**SEQSI, "batch_norm": True}, None),
}


def build(variant, in_channels):
    """Create the model for one variant; the augmentation setting is used by train.py."""
    settings, _ = VARIANTS[variant]
    return SmallCNN(in_channels, **settings)
