import torch
import torch.nn as nn
import torch.nn.functional as F
from lib.layers.attention import MLP


class EntropyParameters(nn.Module):
    def __init__(self, in_dim, out_dim, act=nn.GELU) -> None:
        super().__init__()
        # 自适应中间维度：保证信息瓶颈不会过窄
        # 基线: max(in_dim, out_dim) 的分数递减
        base = max(in_dim, out_dim)
        mid_dim1 = max(64, base * 5 // 8)   # ≈62.5% of base
        mid_dim2 = max(32, base * 3 // 8)   # ≈37.5% of base
        mid_dim3 = max(16, base * 2 // 8)   # ≈25%   of base
        self.fusion = nn.Sequential(
            nn.Conv2d(in_dim, mid_dim1, kernel_size=1, stride=1, padding=0),
            act(),
            nn.Conv2d(mid_dim1,  mid_dim2, kernel_size=1, stride=1, padding=0),
            act(),
            nn.Conv2d(mid_dim2, mid_dim3, kernel_size=1, stride=1, padding=0),
            act(),
            nn.Conv2d(mid_dim3, out_dim, kernel_size=1, stride=1, padding=0),
        )

    def forward(self, params):
        """
        Args:
            params(Tensor): [B, C * K, H, W]
        return:
            gaussian_params(Tensor): [B, C * 2, H, W]
        """
        gaussian_params = self.fusion(params)

        return gaussian_params


class EntropyParametersEX(nn.Module):
    def __init__(self, in_dim, out_dim, act=nn.GELU) -> None:
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Conv2d(in_dim, out_dim * 5 // 3, 1),
            act(),
            nn.Conv2d(out_dim * 5 // 3, out_dim * 4 // 3, 1),
            act(),
            nn.Conv2d(out_dim * 4 // 3, out_dim, 1),
        )

    def forward(self, params):
        """
        Args:
            params(Tensor): [B, C * K, H, W]
        return:
            gaussian_params(Tensor): [B, C * 2, H, W]
        """
        gaussian_params = self.fusion(params)

        return gaussian_params


class ChannelWiseEntropyParameters(nn.Module):
    def __init__(self, in_channels=192, out_channels=192):
        super().__init__()
        diff = (in_channels - out_channels) // 3
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, in_channels - diff, 1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(in_channels - diff, in_channels - 2 * diff, 1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(in_channels - 2 * diff, out_channels, 1),
        )

    def forward(self, x):
        x = self.layers(x)
        return x
