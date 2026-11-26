"""Compact one-stage SRAF-Net implementation."""
import torch
from torch import nn
from .modules import conv_bn_act, DepthwiseSeparableConv, SOFE, AMSF, LightweightDetectionHead


class SRAFNet(nn.Module):
    """Three-scale detector. Output maps are [B, 5+C, H, W] at strides 8/16/32."""
    def __init__(self, num_classes=5, width=32):
        super().__init__()
        self.num_classes = num_classes
        self.stem = conv_bn_act(3, width, 3, 2)
        self.stage2 = nn.Sequential(DepthwiseSeparableConv(width, width * 2, 3, 2),
                                    DepthwiseSeparableConv(width * 2, width * 2, 3))
        self.stage3 = nn.Sequential(DepthwiseSeparableConv(width * 2, width * 4, 3, 2),
                                    DepthwiseSeparableConv(width * 4, width * 4, 3))
        self.stage4 = nn.Sequential(DepthwiseSeparableConv(width * 4, width * 8, 3, 2),
                                    DepthwiseSeparableConv(width * 8, width * 8, 3))
        self.stage5 = nn.Sequential(DepthwiseSeparableConv(width * 8, width * 12, 3, 2),
                                    DepthwiseSeparableConv(width * 12, width * 12, 3))
        self.proj3 = conv_bn_act(width * 4, 128, 1)
        self.proj4 = conv_bn_act(width * 8, 128, 1)
        self.proj5 = conv_bn_act(width * 12, 128, 1)
        self.sofe = SOFE(128)
        self.amsf = AMSF(128, levels=3)
        self.head = LightweightDetectionHead(128, num_classes)
        # Per-scale prediction heads share the same lightweight design.
        self.scale_heads = nn.ModuleList([self.head, LightweightDetectionHead(128, num_classes),
                                          LightweightDetectionHead(128, num_classes)])

    def forward(self, x):
        x = self.stem(x)
        x = self.stage2(x)
        x3 = self.stage3(x)
        x4 = self.stage4(x3)
        x5 = self.stage5(x4)
        f3 = self.sofe(self.proj3(x3))
        f4, f5 = self.proj4(x4), self.proj5(x5)
        features = [f3, f4, f5]
        outputs, all_weights = [], []
        for head, target in zip(self.scale_heads, [f3, f4, f5]):
            fused, weights = self.amsf(features, target_size=target.shape[-2:])
            outputs.append(head(fused))
            all_weights.append(weights)
        return outputs, all_weights

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
