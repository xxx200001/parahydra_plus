import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_
#from einops import rearrange






class ChannelContext(nn.Module):
    """_summary_
    ChannelContext类实现了通道空间上下文模块g_ch,用来提取y_<i的上下文信息
    """
    def __init__(self, in_dim, out_dim) -> None:
        """_summary_
        1. __init__ 方法的整体功能
        __init__ 方法是ChannelContext类的初始化构造函数，用于初始化ChannelContext类的层结构。
        self.fusion：一个顺序层容器，包含三个卷积层，用于将输入特征映射为输出特征，每两个卷积层之间有GELU激活函数
       2. __init__ 方法的参数
        in_dim：输入特征图的通道数
        out_dim：输出特征图的通道数的1/4 
        """
        super().__init__()
        self.fushion = nn.Sequential(
            nn.Conv2d(in_dim, 192, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(192, 128, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(128, out_dim, kernel_size=3, stride=1, padding=1)
        )

    def forward(self, channel_params):
        """_summary_
        整体功能：forward方法实现了通道空间上下文模块的前向传播过程
        传入参数：channel_params，通道参数，维度为(B, C * K, H, W)，表示y_<i的所有特征
        返回值：channel_params，通道参数，维度为(B, C, H, W)，表示y_<i的上下文信息
        Args:
            channel_params(Tensor): [B, C * K, H, W]
        return:
            channel_params(Tensor): [B, C , H, W]
        """
        channel_params = self.fushion(channel_params)
        #第一层卷积将输入特征通道数映射维192，第二层卷积将输入特征通道数映射为128，第三层卷积将输入特征通道数映射为out_dim 
        #最后输出的channel_params的维度为(B, out_dim , H, W)

        return channel_params

