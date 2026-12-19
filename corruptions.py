"""Test-time image transformations. Each condition maps clean images in [0, 1] to corrupted images.

Random conditions draw their parameters from a generator seeded by the dataset and condition name,
so every model is evaluated on exactly the same corrupted images.
"""

# AI use: Claude (Anthropic) has been used as sparring partner for code inspiration. See the AI appendix of the report.
import io
import math
import zlib

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

SHIFTS = (-0.6, -0.4, -0.2, 0.2, 0.4, 0.6)
SCALES = (0.25, 0.5, 0.75, 1.5, 2.0, 4.0)
CIFAR10C = ("gaussian_noise", "defocus_blur", "jpeg_compression")


def generator(dataset, name):
    """Random generator for one condition, the same in every run and for every model."""
    # crc32 gives a fixed seed for a string; Python's hash() changes from run to run.
    return torch.Generator().manual_seed(zlib.crc32(f"{dataset}/{name}".encode()))


def per_image(n, low, high, g):
    """One uniform value in [low, high) per image, shaped to apply to the whole image."""
    return torch.empty(n, 1, 1, 1).uniform_(low, high, generator=g)


def linear_ramp(x, scale_range, shift_range, g):
    """Spatially varying affine change: scale and shift vary linearly along a random direction.

    Follows RandomScaleShiftLinear in the authors' code: two scale and two shift end points
    are drawn per image and interpolated across the image.
    """
    n, _, h, w = x.shape
    s0, s1 = per_image(n, *scale_range, g), per_image(n, *scale_range, g)
    m0, m1 = per_image(n, *shift_range, g), per_image(n, *shift_range, g)
    angle = torch.empty(n, 1, 1, 1).uniform_(0, 2 * math.pi, generator=g)
    xs = torch.linspace(-1, 1, w).view(1, 1, 1, w)
    ys = torch.linspace(-1, 1, h).view(1, 1, h, 1)
    # Position of each pixel along the random direction, rescaled to [0, 1] within each image.
    projection = torch.cos(angle) * xs + torch.sin(angle) * ys
    low = projection.amin(dim=(2, 3), keepdim=True)
    high = projection.amax(dim=(2, 3), keepdim=True)
    t = (projection - low) / (high - low)
    return x * (s0 + (s1 - s0) * t) + (m0 + (m1 - m0) * t)


def jpeg(x, quality):
    """Compress and decode each image as JPEG at the given quality."""
    out = []
    for image in (x * 255).round().clamp(0, 255).to(torch.uint8):
        array = image.permute(1, 2, 0).squeeze(-1).numpy()
        buffer = io.BytesIO()
        Image.fromarray(array).save(buffer, format="JPEG", quality=quality)
        decoded = np.asarray(Image.open(buffer))
        out.append(torch.from_numpy(decoded.copy()))
    out = torch.stack(out).float() / 255
    return out.unsqueeze(1) if out.ndim == 3 else out.permute(0, 3, 1, 2)


def blur(x, sigma):
    """Gaussian blur with a kernel that covers three standard deviations on each side."""
    size = 2 * math.ceil(3 * sigma) + 1
    return TF.gaussian_blur(x, [size, size], [sigma, sigma])


def conditions(dataset):
    """List of (name, group, family, level, function). `function(x, g)` returns corrupted images."""
    out = [("original", "original", "original", 0.0, lambda x, g: x)]

    # Fixed sweeps of global brightness (shift) and contrast (scale), without and with clipping.
    # The default arguments (mu=mu, a=a, ...) fix each value when the lambda is created; without
    # them every lambda would use the last value of the loop.
    for clipped in (False, True):
        group = "clipped" if clipped else "affine"
        finish = (lambda y: y.clamp(0, 1)) if clipped else (lambda y: y)
        for mu in SHIFTS:
            out.append((f"{group}_shift_{mu:+.1f}", group, "shift", mu,
                        lambda x, g, mu=mu, f=finish: f(x + mu)))
        for a in SCALES:
            out.append((f"{group}_scale_{a:g}", group, "scale", a,
                        lambda x, g, a=a, f=finish: f(a * x)))

    # The paper's random per-image conditions (Table 3), with its parameter ranges.
    n = lambda x: len(x)
    paper = [
        ("paper_shift", "affine", lambda x, g: x + per_image(n(x), -2, 2, g)),
        ("paper_scale_below_1", "affine", lambda x, g: per_image(n(x), 0, 1, g) * x),
        ("paper_scale_above_1", "affine", lambda x, g: per_image(n(x), 1, 4, g) * x),
        ("paper_affine", "affine",
         lambda x, g: per_image(n(x), 0, 4, g) * x + per_image(n(x), -2, 2, g)),
        ("paper_spatial_affine", "local", lambda x, g: linear_ramp(x, (0.1, 0.5), (-1, 1), g)),
        ("paper_contrast_inversion", "local", lambda x, g: linear_ramp(x, (-1, -0.2), (0, 0), g)),
        ("paper_noise_low", "nonaffine",
         lambda x, g: (x + per_image(n(x), 0, 0.03, g) * torch.randn(x.shape, generator=g)).clamp(0, 1)),
        ("paper_noise_high", "nonaffine",
         lambda x, g: (x + per_image(n(x), 0.15, 0.25, g) * torch.randn(x.shape, generator=g)).clamp(0, 1)),
        ("paper_gamma_lighten", "nonaffine", lambda x, g: x.pow(per_image(n(x), 0.2, 1.0, g))),
        ("paper_gamma_darken", "nonaffine", lambda x, g: x.pow(per_image(n(x), 1.0, 5.0, g))),
    ]
    out += [(name, f"paper_{group}", name.removeprefix("paper_"), 0.0, f) for name, group, f in paper]

    # Fixed non-affine corruptions at increasing strength.
    for gamma in (0.5, 0.75, 1.5, 2.0):
        out.append((f"gamma_{gamma:g}", "nonaffine", "gamma", gamma, lambda x, g, v=gamma: x.pow(v)))
    for sigma in (0.04, 0.08, 0.12):
        out.append((f"noise_{sigma:g}", "nonaffine", "noise", sigma,
                    lambda x, g, s=sigma: (x + s * torch.randn(x.shape, generator=g)).clamp(0, 1)))
    for sigma in (0.75, 1.25, 1.75):
        out.append((f"blur_{sigma:g}", "nonaffine", "blur", sigma, lambda x, g, s=sigma: blur(x, s)))
    for quality in (75, 40, 15):
        out.append((f"jpeg_{quality}", "nonaffine", "jpeg", quality, lambda x, g, q=quality: jpeg(x, q)))
    return out
