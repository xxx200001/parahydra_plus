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
        num_branches: 分支数量，默认2（3×3和5×5）
        reduction_ratio: reduction ratio for SE-like attention，默认16
        min_channels: 最小通道数，默认32
        stride: 卷积步长
        groups: 分组卷积的组数
    """
    def __init__(self, in_channels, out_channels, stride=1, num_branches=2, reduction_ratio=16, min_channels=32, groups=1):
        super(SKConv, self).__init__()

        # 计算SE模块的中间通道数
        reduced_channels = max(int(out_channels / reduction_ratio), min_channels)

        # 多个分支，每个分支使用不同的kernel size
        self.branch_convs = nn.ModuleList([])
        for i in range(num_branches):
            # 第一个分支用3×3，第二个分支用5×5（通过dilation实现）
            if i == 0:
                self.branch_convs.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, out_channels, kernel_size=3,
                                stride=stride, padding=1, groups=groups, bias=False),
                        nn.BatchNorm2d(out_channels),
                        nn.ReLU(inplace=True)
                    )
                )
            else:
                self.branch_convs.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, out_channels, kernel_size=3,
                                stride=stride, padding=2, dilation=2, groups=groups, bias=False),
                        nn.BatchNorm2d(out_channels),
                        nn.ReLU(inplace=True)
                    )
                )

        # Fuse: 全局平均池化 + FC层生成注意力权重
        self.fc_compress = nn.Sequential(
            nn.Conv2d(out_channels, reduced_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(reduced_channels),
            nn.ReLU(inplace=True)
        )

        # Select: 为每个分支生成注意力权重
        self.fc_branches = nn.ModuleList([])
        for i in range(num_branches):
            self.fc_branches.append(
                nn.Conv2d(reduced_channels, out_channels, kernel_size=1, bias=False)
            )
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        # Split: 多个分支的输出
        branch_features = [conv(x) for conv in self.branch_convs]

        # Fuse: 将所有分支的特征相加
        fused_features = sum(branch_features)  # [B, C, H, W]

        # 全局平均池化
        pooled_features = fused_features.mean(dim=(2, 3), keepdim=True)  # [B, C, 1, 1]

        # FC层压缩
        compressed_features = self.fc_compress(pooled_features)  # [B, reduced_channels, 1, 1]

        # Select: 为每个分支生成注意力权重
        attention_scores_list = []
        for fc_branch in self.fc_branches:
            attention_score = fc_branch(compressed_features)  # [B, C, 1, 1]
            attention_scores_list.append(attention_score)

        # 将所有权重堆叠并进行softmax
        attention_scores = torch.stack(attention_scores_list, dim=1)  # [B, num_branches, C, 1, 1]
        attention_weights = self.softmax(attention_scores)  # [B, num_branches, C, 1, 1]

        # 加权融合
        output = torch.zeros_like(branch_features[0])
        for i, branch_feat in enumerate(branch_features):
            output += attention_weights[:, i] * branch_feat

        return output

class SKConv_dilation(nn.Module):
    """
    Selective Kernel Convolution with Progressive Dilation

    使用渐进式空洞卷积（dilation）实现多尺度特征融合
    相比 SKConv，使用 3 个分支，dilation 分别为 1, 2, 3

    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        stride: 卷积步长
        num_branches: 分支数量，默认3
        reduction_ratio: 降维比例，默认16
        min_channels: 最小通道数，默认32
        groups: 分组卷积的组数，默认32
    """
    def __init__(self, in_channels, out_channels, stride=1, num_branches=3, reduction_ratio=16, min_channels=32, groups=32):
        super(SKConv_dilation, self).__init__()

        # 计算降维后的通道数
        reduced_channels = max(in_channels // reduction_ratio, min_channels)

        self.num_branches = num_branches
        self.out_channels = out_channels

        # 创建多个分支，使用渐进式 dilation
        self.branch_convs = nn.ModuleList()
        for i in range(num_branches):
            self.branch_convs.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels,
                         kernel_size=3,
                         stride=stride,
                         padding=1+i,      # padding: 1, 2, 3, ...
                         dilation=1+i,     # dilation: 1, 2, 3, ... (感受野: 3×3, 5×5, 7×7, ...)
                         groups=groups,
                         bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ))

        # 全局平均池化
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # 降维层
        self.fc_compress = nn.Sequential(
            nn.Conv2d(out_channels, reduced_channels, 1, bias=False),
            nn.BatchNorm2d(reduced_channels),
            nn.ReLU(inplace=True)
        )

        # 生成每个分支的注意力权重
        self.fc_attention = nn.Conv2d(reduced_channels, out_channels * num_branches, 1, 1, bias=False)

        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        batch_size = x.size(0)

        # ===== 步骤1: Split - 通过所有分支 =====
        branch_features = []
        for conv_branch in self.branch_convs:
            branch_features.append(conv_branch(x))

        # ===== 步骤2: Fuse - 融合所有分支 =====
        fused_features = sum(branch_features)  # [B, C, H, W]

        # ===== 步骤3: 全局平均池化 =====
        pooled_features = self.global_pool(fused_features)  # [B, C, 1, 1]

        # ===== 步骤4: 降维 =====
        compressed_features = self.fc_compress(pooled_features)  # [B, reduced_channels, 1, 1]

        # ===== 步骤5: 生成注意力权重 =====
        attention_scores = self.fc_attention(compressed_features)  # [B, C*num_branches, 1, 1]
        attention_scores = attention_scores.reshape(batch_size, self.num_branches, self.out_channels, 1, 1)

        # ===== 步骤6: Softmax 归一化（在分支维度上） =====
        attention_weights = self.softmax(attention_scores)  # [B, num_branches, C, 1, 1]

        # ===== 步骤7: Selection - 加权融合 =====
        output = torch.zeros_like(branch_features[0])
        for i, branch_feat in enumerate(branch_features):
            output += attention_weights[:, i] * branch_feat

        return output

class SKConv_old(nn.Module):
    def __init__(self, features, WH, num_branches, num_groups, reduction_ratio, stride=1, min_channels=32):
        """
        Selective Kernel Convolution

        Args:
            features: 输入/输出通道数
            WH: 特征图宽高（未使用）
            num_branches: 分支数量（不同卷积核大小的数量）
            num_groups: 分组卷积的组数
            reduction_ratio: 降维比例
            stride: 卷积步长
            min_channels: 降维后的最小通道数
        """
        super(SKConv_old, self).__init__()

        # 计算降维后的通道数
        reduced_channels = max(int(features / reduction_ratio), min_channels)

        self.num_branches = num_branches
        self.features = features

        # 创建多个不同卷积核大小的分支
        self.branch_convs = nn.ModuleList([])
        for i in range(num_branches):
            self.branch_convs.append(nn.Sequential(
                nn.Conv2d(features, features,
                         kernel_size=3 + i*2,
                         stride=stride,
                         padding=1 + i,
                         groups=num_groups),
                nn.BatchNorm2d(features),
                nn.ReLU(inplace=False)
            ))

        # 注意力机制的全连接层
        self.fc_compress = nn.Linear(features, reduced_channels)

        self.fc_branches = nn.ModuleList([])
        for i in range(num_branches):
            self.fc_branches.append(nn.Linear(reduced_channels, features))

        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        """
        Args:
            x: 输入特征 (batch_size, features, height, width)
        Returns:
            output: 加权融合后的输出 (batch_size, features, height, width)
        """
        # ===== 步骤1: 通过所有卷积分支 =====
        branch_features_list = []
        for i, conv_branch in enumerate(self.branch_convs):
            branch_out = conv_branch(x)  # (B, C, H, W)
            branch_out = branch_out.unsqueeze(dim=1)  # (B, 1, C, H, W)
            branch_features_list.append(branch_out)

        # 拼接所有分支
        all_branches = torch.cat(branch_features_list, dim=1)  # (B, num_branches, C, H, W)

        # ===== 步骤2: 融合所有分支（初步求和） =====
        fused_features = torch.sum(all_branches, dim=1)  # (B, C, H, W)

        # ===== 步骤3: 全局平均池化 =====
        global_feature = fused_features.mean(-1).mean(-1)  # (B, C)

        # ===== 步骤4: 降维 =====
        compressed_feature = self.fc_compress(global_feature)  # (B, reduced_channels)

        # ===== 步骤5: 为每个分支计算注意力向量 =====
        attention_vectors_list = []
        for i, fc_branch in enumerate(self.fc_branches):
            attention_vector = fc_branch(compressed_feature)  # (B, C)
            attention_vector = attention_vector.unsqueeze(dim=1)  # (B, 1, C)
            attention_vectors_list.append(attention_vector)

        # 拼接所有注意力向量
        attention_scores = torch.cat(attention_vectors_list, dim=1)  # (B, num_branches, C)

        # ===== 步骤6: Softmax 归一化 =====
        attention_weights = self.softmax(attention_scores)  # (B, num_branches, C)

        # ===== 步骤7: 扩展维度 =====
        attention_weights = attention_weights.unsqueeze(-1).unsqueeze(-1)  # (B, num_branches, C, 1, 1)

        # ===== 步骤8: 加权融合 =====
        weighted_features = all_branches * attention_weights  # (B, num_branches, C, H, W)
        output = weighted_features.sum(dim=1)  # (B, C, H, W)

        return output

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


class SpatialAdaptiveFusion(nn.Module):
    """
    Spatial Adaptive Fusion (SAF)

    空间自适应多尺度特征融合模块。与SKConv的通道级选择不同，SAF为每个空间位置
    生成独立的融合权重，使得不同区域可以自适应地选择局部特征或上下文特征。

    设计思想：
    - 边缘/细节区域：更依赖局部特征（小感受野）
    - 平滑/纹理区域：更依赖上下文特征（大感受野）
    - 通过空间注意力图实现像素级的自适应选择

    Args:
        channels: 输入和输出通道数（保持一致以支持残差连接）
        expand_ratio: 中间层通道缩减比例，默认0.5，用于控制计算量
        num_branches: 分支数量，默认2（局部+上下文）

    特点：
    - 使用Depthwise卷积保证计算效率
    - 空间级注意力权重（vs SKConv的通道级权重）
    - 支持残差连接
    """
    def __init__(self, channels, expand_ratio=0.5, num_branches=2):
        super(SpatialAdaptiveFusion, self).__init__()

        if num_branches != 2:
            raise NotImplementedError("Currently only supports 2 branches")

        self.channels = channels
        self.num_branches = num_branches

        # 计算中间层通道数
        hidden_dim = max(int(channels * expand_ratio), 8)  # 至少8个通道

        # 1. 特征投影：降维以减少计算量
        self.proj = nn.Sequential(
            nn.Conv2d(channels, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True)
        )

        # 2. 多尺度分支（使用Depthwise卷积）
        # 分支A: 局部细节特征 (3x3, dilation=1)
        self.local_branch = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1,
                     groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True)
        )

        # 分支B: 上下文特征 (3x3, dilation=3, 等效感受野约7x7)
        self.context_branch = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=3,
                     dilation=3, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True)
        )

        # 3. 空间选择器：生成每个像素位置的融合权重
        # 输入：两个分支的拼接特征
        # 输出：[B, num_branches, H, W] 的权重图
        selector_hidden = max(hidden_dim // 4, 8)
        self.selector = nn.Sequential(
            nn.Conv2d(hidden_dim * num_branches, selector_hidden,
                     kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(selector_hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(selector_hidden, num_branches, kernel_size=1, bias=True),
            nn.Softmax(dim=1)  # 在分支维度上归一化
        )

        # 4. 输出投影：恢复通道数
        self.out_proj = nn.Sequential(
            nn.Conv2d(hidden_dim, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
        )

        # 初始化
        self._init_weights()

    def _init_weights(self):
        """权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)

    def forward(self, x):
        """
        Args:
            x: [B, C, H, W]
        Returns:
            out: [B, C, H, W]
        """
        identity = x

        # 1. 特征投影降维
        feat = self.proj(x)  # [B, hidden_dim, H, W]

        # 2. 提取多尺度特征
        feat_local = self.local_branch(feat)      # [B, hidden_dim, H, W]
        feat_context = self.context_branch(feat)  # [B, hidden_dim, H, W]

        # 3. 生成空间自适应权重
        # 拼接所有分支的特征，让网络学习每个位置应该选择哪个分支
        cat_feat = torch.cat([feat_local, feat_context], dim=1)  # [B, hidden_dim*2, H, W]
        weights = self.selector(cat_feat)  # [B, 2, H, W]

        # 分离每个分支的权重
        w_local = weights[:, 0:1, :, :]    # [B, 1, H, W]
        w_context = weights[:, 1:2, :, :]  # [B, 1, H, W]

        # 4. 空间自适应加权融合
        # 每个像素位置根据其权重图独立融合特征
        fused = feat_local * w_local + feat_context * w_context  # [B, hidden_dim, H, W]

        # 5. 恢复通道数并添加残差连接
        out = self.out_proj(fused)  # [B, C, H, W]

        return out + identity


def build_skff(skff_type, channels, **kwargs):

    if skff_type == 'identity':
        return nn.Identity()

    elif skff_type == 'sknet':
        num_branches = kwargs.get('num_branches', 2)
        reduction_ratio = kwargs.get('reduction_ratio', 16)
        min_channels = kwargs.get('min_channels', 32)
        groups = kwargs.get('groups', 1)
        stride = kwargs.get('stride', 1)
        return SKConv(
            in_channels=channels,
            out_channels=channels,
            stride=stride,
            num_branches=num_branches,
            reduction_ratio=reduction_ratio,
            min_channels=min_channels,
            groups=groups
        )

    elif skff_type == 'sknet_old':
        WH = kwargs.get('WH', 32)
        num_branches = kwargs.get('num_branches', 2)
        num_groups = kwargs.get('num_groups', 1)
        reduction_ratio = kwargs.get('reduction_ratio', 16)
        stride = kwargs.get('stride', 1)
        min_channels = kwargs.get('min_channels', 32)
        return SKConv_old(
            features=channels,
            WH=WH,
            num_branches=num_branches,
            num_groups=num_groups,
            reduction_ratio=reduction_ratio,
            stride=stride,
            min_channels=min_channels
        )

    elif skff_type == 'sknet_dilation':
        num_branches = kwargs.get('num_branches', 3)
        reduction_ratio = kwargs.get('reduction_ratio', 16)
        min_channels = kwargs.get('min_channels', 32)
        groups = kwargs.get('groups', 32)
        stride = kwargs.get('stride', 1)
        return SKConv_dilation(
            in_channels=channels,
            out_channels=channels,
            stride=stride,
            num_branches=num_branches,
            reduction_ratio=reduction_ratio,
            min_channels=min_channels,
            groups=groups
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

    elif skff_type == 'saf':
        expand_ratio = kwargs.get('expand_ratio', 0.5)
        num_branches = kwargs.get('num_branches', 2)
        return SpatialAdaptiveFusion(
            channels=channels,
            expand_ratio=expand_ratio,
            num_branches=num_branches
        )

    else:
        raise ValueError(
            f"Unknown skff_type: {skff_type}. "
            f"Choose from ['identity', 'sknet', 'sknet_old', 'sknet_dilation', 'lka', 'simple_lka', "
            f"'cbam', 'coord_attention', 'eca', 'saf']"
        )
