import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_
from parahydra_plus.models.BiWKV import RUN_BiWKV4
from einops import rearrange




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

class ChannelContext_BiWKV(nn.Module):
    """_summary_
    ChannelContext类实现了通道空间上下文模块g_ch,用来提取y_<i的上下文信息
    """
    def __init__(self, in_channel, out_channel) -> None:
        """_summary_
        1. __init__ 方法的整体功能
        __init__ 方法是ChannelContext类的初始化构造函数，用于初始化ChannelContext类的层结构。
        self.fusion：一个顺序层容器，包含三个卷积层，用于将输入特征映射为输出特征，每两个卷积层之间有GELU激活函数
       2. __init__ 方法的参数
        in_dim：输入特征图的通道数
        out_dim：输出特征图的通道数的1/4 
        """
        super().__init__()
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.resolution = None
        self.key = nn.Conv2d(self.in_channel, self.in_channel, kernel_size=3, stride=1, padding=1)  # self.key表示: 键分支线性映射层；维度为: 线性层(C→C)；#* 将输入特征映射为上下文聚合所需的key表示
        self.value = nn.Conv2d(self.in_channel, self.in_channel, kernel_size=3, stride=1, padding=1)  # self.value表示: 值分支线性映射层；维度为: 线性层(C→C)；#* 将输入特征映射为上下文聚合所需的value表示
        self.receptance = nn.Conv2d(self.in_channel, self.in_channel, kernel_size=3, stride=1, padding=1)  # self.receptance表示: 门控分支线性映射层；维度为: 线性层(C→C)；#* 生成每个token每个通道的接收强度
        #self.output = nn.Linear(attn_dim, dim, bias=False)  # self.output表示: 输出投影层；维度为: 线性层(C→C)；#* 将聚合后的上下文特征映射回原始通道空间

        self.decay = nn.Parameter(torch.randn((self.in_channel,)))  # self.decay表示: 双向WKV的逐通道衰减参数；维度为: (C,)；self.decay[c]表示: 第c个通道的衰减系数，元素类型float32/float16取决于模型精度
        self.boost = nn.Parameter(torch.randn((self.in_channel,)))  # self.boost表示: 双向WKV的逐通道增益参数；维度为: (C,)；self.boost[c]表示: 第c个通道的响应增强系数，元素类型float32/float16取决于模型精度
        self.fushion = nn.Sequential(
            nn.Conv2d(self.in_channel, self.out_channel, kernel_size=3, stride=1, padding=1),
        )
    def jit_func(self, x):
        """
        *summary*
        
        参数分析 (Args)
        - x: torch.Tensor，输入特征序列，形状为 (B, C, H,W)；其中 T 应满足 T = H*W。
        - resolution: tuple[int, int]，空间分辨率 (H, W)；无默认值。

        返回值 (Returns)
        - sr: torch.Tensor，门控系数，形状为 (B, T, C)；元素范围为 0 到 1。
        - k: torch.Tensor，键特征，形状为 (B, T, C)。
        - v: torch.Tensor，值特征，形状为 (B, T, C)。

        变量维度分析
        - 输入 x: (B, T, C)。
        - H, W: 标量 int，满足 T = H*W。
        - 重排后 x: (B, C, H, W)。
        - OmniShift 后 x: (B, C, H, W)。
        - 拉平后 x: (B, T, C)。
        - k, v, r, sr: (B, T, C)。

        举例
        - 假设 x 的形状为 (4, 1024, 96)，resolution=(32, 32)。
        - 则第一次 rearrange 后 x 变为 (4, 96, 32, 32)。
        - OmniShift 处理后形状不变。
        - 第二次 rearrange 后恢复为 (4, 1024, 96)。
        - 最终得到 sr、k、v 均为 (4, 1024, 96)。
        """
        # x = self.omni_shift(x)  # x表示: 经过空间位移后的二维特征图；维度为: (B, C, H, W)；x[b, c, h, w]表示: 融合了邻域信息后的局部增强特征
        #* 作用: 在二维平面上引入局部邻域交互，增强空间上下文感知能力
        #! OmniShift首次使用背景: 外部模块，通常对(B,C,H,W)特征图执行空间位移/卷积式混合；输出形状保持不变
        # x = rearrange(x, "b c h w -> b c (h w)")  # x表示: 恢复为序列布局的特征；维度为: (B, T, C)，其中T=H*W；x[b, t, c]表示: 第b个样本第t个空间token的第c个通道特征
        # #* 维度重排: 输入(B,C,H,W) → 输出(B,C,H*W)；
        B, C, H, W = x.shape

        # 自动同步当前分辨率
        if self.resolution is None or tuple(self.resolution) != (H, W):
            self.resolution = (H, W)
        k = self.key(x)  # k表示: 键特征序列；维度为: (B, T, C)；k[b, t, c]表示: 第b个样本第t个token在第c通道上的key值，元素类型float
        v = self.value(x)  # v表示: 值特征序列；维度为: (B, T, C)；v[b, t, c]表示: 第b个样本第t个token在第c通道上的value值，元素类型float
        r = self.receptance(x)  # r表示: 门控分支的未归一化响应；维度为: (B, T, C)；r[b, t, c]表示: 第b个样本第t个token第c通道的接收强度logit，元素类型float
        sr = torch.sigmoid(r)  # sr表示: 经过sigmoid后的门控系数；维度为: (B, T, C)；sr[b, t, c]表示: 第b个样本第t个token第c通道的门控权重，取值范围(0,1)
        #* 作用: 将无限实数映射到0到1之间，形成软门控，控制上下文信息注入强弱
        #! 数值提醒: 若r绝对值过大，sigmoid会趋于饱和并导致梯度变小；可通过权重初始化、归一化或学习率控制缓解
        k = rearrange(k, "b c h w -> b c (h w)")
        v = rearrange(v, "b c h w -> b c (h w)")
        sr = rearrange(sr, "b c h w -> b c (h w)")
        return sr, k, v  # 返回值表示: 门控系数、键特征和值特征；维度分别为: (B,C,T)、(B,C,T)、(B,C,T)；供forward中的双向WKV聚合使用
        #* 代码块结束后核心量说明: sr为门控权重，k为上下文索引特征，v为被聚合内容；三者形状一致，均保持token级表示

    def forward(self, x):
        """_summary_

        """
        sr, k, v = self.jit_func(x) #* x: (B,C,T)
        x = RUN_BiWKV4(self.decay / self.in_channel, self.boost / self.in_channel, k, v)
        x = sr * x  # x表示: 经过门控调制后的上下文特征；维度为: (B, C, T)；
        x = rearrange(
            x,
            "b c (h w) -> b c h w",
            h=self.resolution[0],
            w=self.resolution[1]
        )
        x = self.fushion(x)
        return x  # 返回值表示: 完成空间混合与双向上下文建模后的输出序列；维度为: (B, T, C)；可直接送入后续网络层