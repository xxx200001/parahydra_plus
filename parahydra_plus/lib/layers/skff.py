import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init


class SKConv(nn.Module):
    """
    Selective Kernel Convolution (SKNet)

    使用多个不同kernel size的卷积分支，通过注意力机制动态选择和融合

    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        M: 分支数量，默认2（3×3和5×5）
        r: reduction ratio for SE-like attention，默认16
        L: 最小通道数，默认32
        stride: 卷积步长
        groups: 分组卷积的组数
    """
    def __init__(self, in_channels, out_channels, stride=1, M=2, r=16, L=32, groups=1):
        super(SKConv, self).__init__()
        self.M = M
        self.out_channels = out_channels

        # 计算SE模块的中间通道数
        d = max(int(out_channels / r), L)

        # 多个分支，每个分支使用不同的kernel size
        self.convs = nn.ModuleList([])
        for i in range(M):
            # 第一个分支用3×3，第二个分支用5×5（通过dilation实现）
            if i == 0:
                self.convs.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, out_channels, kernel_size=3,
                                stride=stride, padding=1, groups=groups, bias=False),
                        nn.BatchNorm2d(out_channels),
                        nn.ReLU(inplace=True)
                    )
                )
            else:
                self.convs.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, out_channels, kernel_size=3,
                                stride=stride, padding=2, dilation=2, groups=groups, bias=False),
                        nn.BatchNorm2d(out_channels),
                        nn.ReLU(inplace=True)
                    )
                )

        # Fuse: 全局平均池化 + FC层生成注意力权重
        self.fc = nn.Sequential(
            nn.Conv2d(out_channels, d, kernel_size=1, bias=False),
            nn.BatchNorm2d(d),
            nn.ReLU(inplace=True)
        )

        # Select: 为每个分支生成注意力权重
        self.fcs = nn.ModuleList([])
        for i in range(M):
            self.fcs.append(
                nn.Conv2d(d, out_channels, kernel_size=1, bias=False)
            )
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        batch_size = x.size(0)

        # Split: 多个分支的输出
        feats = [conv(x) for conv in self.convs]

        # Fuse: 将所有分支的特征相加
        U = sum(feats)  # [B, C, H, W]

        # 全局平均池化
        S = U.mean(dim=(2, 3), keepdim=True)  # [B, C, 1, 1]

        # FC层
        Z = self.fc(S)  # [B, d, 1, 1]

        # Select: 为每个分支生成注意力权重
        weights = []
        for fc in self.fcs:
            weight = fc(Z)  # [B, C, 1, 1]
            weights.append(weight)

        # 将所有权重堆叠并进行softmax
        weights = torch.stack(weights, dim=1)  # [B, M, C, 1, 1]
        attention_weights = self.softmax(weights)  # [B, M, C, 1, 1]

        # 加权融合
        V = torch.zeros_like(feats[0])
        for i, feat in enumerate(feats):
            V += attention_weights[:, i] * feat

        return V


class LKA(nn.Module):
    """
    Large Kernel Attention (LKA)

    使用深度可分离卷积分解大卷积核，实现高效的大感受野注意力

    Args:
        dim: 输入和输出的通道数
    """
    def __init__(self, dim):
        super(LKA, self).__init__()

        # 深度可分离卷积 5×5
        self.conv0 = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim)

        # 深度可分离空洞卷积 7×7, dilation=3
        # 等效感受野更大
        self.conv_spatial = nn.Conv2d(
            dim, dim, kernel_size=7, stride=1,
            padding=9, groups=dim, dilation=3
        )

        # 1×1 卷积
        self.conv1 = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, x):
        # 保存输入用于残差连接
        u = x.clone()

        # 大卷积核注意力
        attn = self.conv0(x)
        attn = self.conv_spatial(attn)
        attn = self.conv1(attn)

        # 应用注意力（element-wise multiplication）
        return u * attn


class SimpleLKA(nn.Module):
    """
    简化版的Large Kernel Attention

    使用更小的卷积核，计算量更低

    Args:
        dim: 输入和输出的通道数
    """
    def __init__(self, dim):
        super(SimpleLKA, self).__init__()

        # 深度可分离卷积 5×5
        self.conv0 = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim)

        # 深度可分离卷积 7×7（不使用dilation）
        self.conv_spatial = nn.Conv2d(
            dim, dim, kernel_size=7, stride=1,
            padding=3, groups=dim
        )

        # 1×1 卷积
        self.conv1 = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, x):
        u = x.clone()
        attn = self.conv0(x)
        attn = self.conv_spatial(attn)
        attn = self.conv1(attn)
        return u * attn

class ChannelAttention(nn.Module):
    """CBAM的通道注意力模块"""
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.se = nn.Sequential(
            nn.Conv2d(channel, channel//reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channel//reduction, channel, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_result = self.maxpool(x)
        avg_result = self.avgpool(x)
        max_out = self.se(max_result)
        avg_out = self.se(avg_result)
        output = self.sigmoid(max_out + avg_out)
        return output


class SpatialAttention(nn.Module):
    """CBAM的空间注意力模块"""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size//2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_result, _ = torch.max(x, dim=1, keepdim=True)
        avg_result = torch.mean(x, dim=1, keepdim=True)
        result = torch.cat([max_result, avg_result], 1)
        output = self.conv(result)
        output = self.sigmoid(output)
        return output


class CBAMBlock(nn.Module):
    def __init__(self, channel=512, reduction=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(channel=channel, reduction=reduction)
        self.sa = SpatialAttention(kernel_size=kernel_size)

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, x):
        residual = x
        out = x * self.ca(x)
        out = out * self.sa(out)
        return out + residual

class h_sigmoid(nn.Module):
    """Hard Sigmoid激活函数"""
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class h_swish(nn.Module):
    """Hard Swish激活函数"""
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)


class CoordAtt(nn.Module):
    def __init__(self, inp, oup, reduction=32):
        super(CoordAtt, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // reduction)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()

        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x

        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        out = identity * a_w * a_h

        return out


class ECAAttention(nn.Module):
    def __init__(self, kernel_size=3):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=(kernel_size-1)//2)
        self.sigmoid = nn.Sigmoid()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, x):
        y = self.gap(x)  # bs,c,1,1
        y = y.squeeze(-1).permute(0, 2, 1)  # bs,1,c
        y = self.conv(y)  # bs,1,c
        y = self.sigmoid(y)  # bs,1,c
        y = y.permute(0, 2, 1).unsqueeze(-1)  # bs,c,1,1
        return x * y.expand_as(x)


def build_skff(skff_type, channels, **kwargs):

    if skff_type == 'identity':
        return nn.Identity()

    elif skff_type == 'sknet':
        M = kwargs.get('M', 2)
        r = kwargs.get('r', 16)
        L = kwargs.get('L', 32)
        return SKConv(
            in_channels=channels,
            out_channels=channels,
            M=M,
            r=r,
            L=L,
            stride=1
        )

    elif skff_type == 'lka':
        return LKA(dim=channels)

    elif skff_type == 'simple_lka':
        return SimpleLKA(dim=channels)

    elif skff_type == 'cbam':
        reduction = kwargs.get('reduction', 16)
        kernel_size = kwargs.get('kernel_size', 7)
        return CBAMBlock(
            channel=channels,
            reduction=reduction,
            kernel_size=kernel_size
        )

    elif skff_type == 'coord_attention':
        reduction = kwargs.get('reduction', 32)
        return CoordAtt(
            inp=channels,
            oup=channels,
            reduction=reduction
        )

    elif skff_type == 'eca':
        kernel_size = kwargs.get('kernel_size', 3)
        return ECAAttention(kernel_size=kernel_size)

    else:
        raise ValueError(
            f"Unknown skff_type: {skff_type}. "
            f"Choose from ['identity', 'sknet', 'lka', 'simple_lka', "
            f"'cbam', 'coord_attention', 'eca']"
        )
