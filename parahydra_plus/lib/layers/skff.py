import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init


class SKConv_old(nn.Module):
    """
    Selective Kernel Convolution (旧版实现)

    使用不同大小的卷积核，通过Linear层实现注意力
    使用GELU激活函数替代ReLU

    Args:
        features: 输入/输出通道数
        WH: 特征图宽高（未使用）
        num_branches: 分支数量（不同卷积核大小的数量）
        num_groups: 分组卷积的组数
        reduction_ratio: 降维比例
        stride: 卷积步长
        min_channels: 降维后的最小通道数
    """
    def __init__(self, features, WH, num_branches, num_groups, reduction_ratio, stride=1, min_channels=32):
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
                nn.GELU()  # 使用GELU替代ReLU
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


def build_skff(skff_type, channels, **kwargs):
    """
    构建SKFF模块的工厂函数

    Args:
        skff_type: SKFF类型，支持 'identity', 'sknet_old'
        channels: 通道数
        **kwargs: 其他参数

    Returns:
        SKFF模块实例
    """
    if skff_type == 'identity':
        return nn.Identity()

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

    else:
        raise ValueError(
            f"Unknown skff_type: {skff_type}. "
            f"Choose from ['identity', 'sknet_old']"
        )
