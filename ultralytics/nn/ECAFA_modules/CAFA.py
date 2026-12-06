import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

__all__ = ['CAFA','RepVGG']

# -----------------------------
# 基础工具函数
# -----------------------------
def make_divisible(x, divisor):
    return math.ceil(x / divisor) * divisor


# -----------------------------
# RepVGG 依赖
# -----------------------------
def conv_bn(in_channels, out_channels, kernel_size, stride, padding, groups=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False),
        nn.BatchNorm2d(out_channels)
    )


class SEBlock(nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        internal = input_channels // 8
        self.down = nn.Conv2d(input_channels, internal, 1)
        self.up = nn.Conv2d(internal, input_channels, 1)

    def forward(self, x):
        w = F.adaptive_avg_pool2d(x, 1)
        w = F.relu(self.down(w))
        w = torch.sigmoid(self.up(w))
        return x * w


class RepVGG(nn.Module):
    def __init__(self, c1, c2, k=3, s=1, p=1):
        super().__init__()
        self.rbr_dense = conv_bn(c1, c2, k, s, p)
        self.rbr_1x1 = conv_bn(c1, c2, 1, s, p - k // 2)
        self.act = nn.SiLU()

    def forward(self, x):
        if hasattr(self, "reparam"):
            return self.act(self.reparam(x))
        return self.act(self.rbr_dense(x) + self.rbr_1x1(x))

    @torch.no_grad()
    def fuse(self):
        """Fold the two eval-mode branches into a single convolution before SiLU."""
        if hasattr(self, "reparam"):
            return
        spatial = nn.utils.fuse_conv_bn_eval(self.rbr_dense[0].eval(), self.rbr_dense[1].eval())
        pointwise = nn.utils.fuse_conv_bn_eval(self.rbr_1x1[0].eval(), self.rbr_1x1[1].eval())
        center = spatial.kernel_size[0] // 2
        spatial.weight[:, :, center, center].add_(pointwise.weight[:, :, 0, 0])
        spatial.bias.add_(pointwise.bias)
        self.reparam = spatial.requires_grad_(False)
        del self.rbr_dense, self.rbr_1x1


# -----------------------------
# 交错合并
# -----------------------------
def interleave_merge(x1, x2):
    b, c, h, w = x1.shape
    out = torch.stack((x1, x2), dim=2)
    return out.view(b, c * 2, h, w)


# -----------------------------
# OESRInterleave
# -----------------------------
class OESRInterleave(nn.Module):
    def __init__(self, c1, c2, mode='odd_keep'):
        super().__init__()
        assert c1 % 2 == 0 and c2 % 2 == 0
        self.mode = mode
        self.repconv = RepVGG(c1 // 2, c2 // 2)

    def forward(self, x):
        x_odd = x[:, 0::2, :, :]
        x_even = x[:, 1::2, :, :]

        if self.mode == 'odd_keep':
            y_keep = x_odd
            y_trans = self.repconv(x_even)
        else:
            y_keep = x_even
            y_trans = self.repconv(x_odd)

        return interleave_merge(y_keep, y_trans)


# -----------------------------
# ⭐ 目标类：CAFA
# -----------------------------
class CAFA(nn.Module):
    def __init__(self, c1, c2, n=1, se=False, e=0.5, input_ratio=1.0):
        super().__init__()
        n_ = max(n // 2, 1)
        c_ = make_divisible(int(c1 * e), 8)

        assert c_ % 2 == 0

        if not 0 < input_ratio <= 1:
            raise ValueError("CAFA input_ratio must be in (0, 1].")
        input_channels = c1
        if input_ratio < 1:
            input_channels = min(c1, make_divisible(int(c1 * input_ratio), 8))
            input_channels = max(1, input_channels)
            self.input_projection = nn.Conv2d(c1, input_channels, 1, bias=False)
        self.conv1 = RepVGG(input_channels, c_)

        self.oesr1 = nn.Sequential(*[
            OESRInterleave(c_, c_, 'odd_keep') for _ in range(n_)
        ])

        self.oesr2 = nn.Sequential(*[
            OESRInterleave(c_, c_, 'even_keep') for _ in range(n_)
        ])

        self.conv3 = RepVGG(c_ * 3, c2)
        self.se = SEBlock(c2) if se else nn.Identity()

    def forward(self, x):
        if hasattr(self, "input_projection"):
            x = self.input_projection(x)
        x1 = self.conv1(x)
        if hasattr(self, "even_transform"):
            even = self.even_transform(x1[:, 1::2])
            odd = self.odd_transform(x1[:, 0::2])
            return self.se(self.conv3(torch.cat((x1, even, odd), dim=1)))
        x2 = self.oesr1(x1)
        x3 = self.oesr2(x2)

        out = torch.cat((x1, x2, x3), dim=1)
        out = self.conv3(out)
        return self.se(out)

    @torch.no_grad()
    def fuse(self):
        """Merge convolution branches and remove repeated inputs to the final convolution for inference."""
        for module in self.modules():
            if isinstance(module, RepVGG):
                module.fuse()

        if not hasattr(self, "oesr1") or len(self.oesr1) != 1 or len(self.oesr2) != 1:
            return

        # x1 interleaves (odd, even); x2 interleaves (odd, T_even); x3 interleaves (T_even, T_odd).
        # Add the filters on identical inputs before dropping the two redundant half-channel groups.
        projection = self.conv3.reparam
        base, first, second = projection.weight.chunk(3, dim=1)
        base = base.clone()
        base[:, 0::2].add_(first[:, 0::2])
        compact = torch.cat((base, first[:, 1::2] + second[:, 0::2], second[:, 1::2]), dim=1)
        projection.weight = nn.Parameter(compact, requires_grad=False)
        projection.in_channels = compact.shape[1]

        self.even_transform = self.oesr1[0].repconv
        self.odd_transform = self.oesr2[0].repconv
        del self.oesr1, self.oesr2


# -----------------------------
# 测试
# -----------------------------
if __name__ == "__main__":
    x = torch.randn(1, 64, 80, 80)
    model = CAFA(64, 64)
    y = model(x)
    print(y.shape)
