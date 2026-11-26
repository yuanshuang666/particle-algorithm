"""Core SRAF-Net building blocks.

The module topology follows the paper's descriptions. Channel widths and some
operators are explicit engineering choices because the manuscript does not
publish a complete layer-by-layer specification.
"""
import torch
from torch import nn
import torch.nn.functional as F


def conv_bn_act(cin, cout, k=3, s=1, groups=1, act=True):
    p = k // 2
    layers = [nn.Conv2d(cin, cout, k, s, p, groups=groups, bias=False),
              nn.BatchNorm2d(cout)]
    if act:
        layers.append(nn.SiLU(inplace=True))
    return nn.Sequential(*layers)


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, cin, cout, k=3, stride=1):
        super().__init__()
        self.dw = conv_bn_act(cin, cin, k, stride, groups=cin)
        self.pw = conv_bn_act(cin, cout, 1)

    def forward(self, x):
        return self.pw(self.dw(x))


class SqueezeExcitation(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.SiLU(True),
                                nn.Conv2d(hidden, channels, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(self.pool(x))


class SpatialAttention(nn.Module):
    """CBAM-style spatial attention augmented with a local gradient cue."""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.project = nn.Conv2d(3, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
        sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
        sobel_y = sobel_x.t()
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3), persistent=False)
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3), persistent=False)

    def forward(self, x):
        avg = x.mean(1, keepdim=True)
        mx = x.max(1, keepdim=True).values
        gray = avg
        gx = F.conv2d(gray, self.sobel_x, padding=1)
        gy = F.conv2d(gray, self.sobel_y, padding=1)
        grad = torch.sqrt(gx.square() + gy.square() + 1e-6)
        attn = self.sigmoid(self.project(torch.cat([avg, mx, grad], dim=1)))
        return x * attn


class SOFE(nn.Module):
    """Small-Object Feature Enhancement: detail branch + semantic recalibration."""
    def __init__(self, channels):
        super().__init__()
        self.detail = nn.Sequential(
            conv_bn_act(channels, channels, 1),
            DepthwiseSeparableConv(channels, channels, 3),
        )
        self.semantic = nn.Sequential(
            DepthwiseSeparableConv(channels, channels, 3),
            SqueezeExcitation(channels),
            SpatialAttention(),
        )
        self.fuse = conv_bn_act(channels * 2, channels, 1)

    def forward(self, x):
        high_res = x + self.detail(x)  # explicit residual high-resolution path
        semantic = self.semantic(x)
        return self.fuse(torch.cat([high_res, semantic], dim=1))


class AMSF(nn.Module):
    """Adaptive multi-scale fusion with shared cross-scale context modulation."""
    def __init__(self, channels, levels=3, reduction=4, eps=1e-4):
        super().__init__()
        self.levels = levels
        self.eps = eps
        hidden = max(channels // reduction, 8)
        self.projections = nn.ModuleList([conv_bn_act(channels, channels, 1) for _ in range(levels)])
        self.score = nn.ModuleList([nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                nn.Conv2d(channels, 1, 1)) for _ in range(levels)])
        self.context = nn.Sequential(nn.Linear(channels, hidden), nn.SiLU(True),
                                     nn.Linear(hidden, levels), nn.Sigmoid())
        self.out = conv_bn_act(channels, channels, 3)

    def forward(self, features, target_size=None):
        assert len(features) == self.levels
        target_size = target_size or features[0].shape[-2:]
        projected = []
        descriptors = []
        scores = []
        for x, proj, scorer in zip(features, self.projections, self.score):
            z = proj(x)
            if z.shape[-2:] != target_size:
                z = F.interpolate(z, size=target_size, mode="nearest")
            projected.append(z)
            descriptors.append(z.mean((2, 3)))
            scores.append(scorer(z).flatten(1))
        base = torch.softmax(torch.cat(scores, dim=1), dim=1)
        shared = torch.stack(descriptors, dim=1).mean(dim=1)
        modulation = self.context(shared)
        weights = base * modulation
        weights = weights / (weights.sum(dim=1, keepdim=True) + self.eps)
        fused = sum(z * weights[:, i].view(-1, 1, 1, 1) for i, z in enumerate(projected))
        return self.out(fused), weights


class CSPRefine(nn.Module):
    def __init__(self, channels):
        super().__init__()
        half = max(channels // 2, 8)
        self.left = conv_bn_act(channels, half, 1)
        self.right = nn.Sequential(DepthwiseSeparableConv(channels, half, 3),
                                    DepthwiseSeparableConv(half, half, 3))
        self.fuse = conv_bn_act(half * 2, channels, 1)

    def forward(self, x):
        return self.fuse(torch.cat([self.left(x), self.right(x)], dim=1))


class LightweightDetectionHead(nn.Module):
    """DW/PW prediction head with separate box, objectness and class branches."""
    def __init__(self, channels, num_classes):
        super().__init__()
        self.refine = CSPRefine(channels)
        self.shared = DepthwiseSeparableConv(channels, channels, 3)
        self.box = nn.Conv2d(channels, 4, 1)
        self.obj = nn.Conv2d(channels, 1, 1)
        self.cls = nn.Conv2d(channels, num_classes, 1)

    def forward(self, x):
        z = self.shared(self.refine(x))
        return torch.cat([self.box(z), self.obj(z), self.cls(z)], dim=1)
