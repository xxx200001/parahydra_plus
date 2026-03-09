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
    """
    通道维上下文模块：在通道维（C）上做 BiWKV 序列建模。

    与 LALIC 的 SpatialMix_BiV4 不同，此模块将 k,v 以 (B, C, T) 传入 BiWKV4 kernel，
    使 kernel 把 C 当作"序列维"（num_tokens），把 T=H*W 当作"通道维"（num_channels）。
    这样 BiWKV 在通道方向做双向递推聚合，每个像素位置独立地获得通道间上下文。

    CUDA kernel 维度映射：
        kernel param  |  标准 LALIC 用法     |  本模块（channel-wise）
        ------------- | ------------------- | ----------------------
        batch_size    |  B                  |  B
        num_tokens    |  T (H*W, 序列维)    |  C (通道数, 序列维)
        num_channels  |  C (通道数, 特征维)  |  T (H*W, 特征维)
        w, u 长度     |  C                  |  T

    RWKV-6
    """
    def __init__(self, in_channel, out_channel) -> None:
        super().__init__()
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.resolution = None
        self.key = nn.Conv2d(self.in_channel, self.in_channel, kernel_size=3, stride=1, padding=1)
        self.value = nn.Conv2d(self.in_channel, self.in_channel, kernel_size=3, stride=1, padding=1)
        self.receptance = nn.Conv2d(self.in_channel, self.in_channel, kernel_size=3, stride=1, padding=1)

        #（RWKV-6）
        hidden_dim = max(in_channel // 4, 16)
        self.decay_proj = nn.Sequential(
            nn.Conv2d(in_channel, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 1, kernel_size=1),  # -> (B, 1, H, W)
        )
        self.boost_proj = nn.Sequential(
            nn.Conv2d(in_channel, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 1, kernel_size=1),  # -> (B, 1, H, W)
        )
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
        sr, k, v = self.jit_func(x)  # k, v, sr: (B, C, T)  其中 T=H*W

        B, C, T = k.shape
        H, W = self.resolution
        # Channel-wise BiWKV：kernel 视角下 num_tokens=C, num_channels=T
        # kernel 要求 num_channels (=T) 能被 CHANNEL_LEN(=16) 整除
        assert T % 16 == 0, f"H*W={T} must be divisible by 16 for BiWKV4 CUDA kernel"

        # 从输入特征动态生成
        # x_2d: (B, C, H, W) -> decay/boost: (B, 1, H, W)
        x_2d = rearrange(k, "b c (h w) -> b c h w", h=H, w=W)
        decay_map = self.decay_proj(x_2d)          # (B, 1, H, W)
        boost_map = self.boost_proj(x_2d)          # (B, 1, H, W)

        # BiWKV4 kernel 要求 w/u 为 (T,) 向量，在 batch 维取均值
        decay_w = decay_map.mean(dim=0).reshape(T)  # (T,)
        boost_u = boost_map.mean(dim=0).reshape(T)  # (T,)

        # 传入 (B, C, T)：kernel 把 C 当序列做双向递推，T 当特征维
        x = RUN_BiWKV4(-torch.exp(decay_w) / T, boost_u / T, k, v)  # 输出 (B, C, T)

        x = sr * x  # 门控调制
        x = rearrange(x, "b c (h w) -> b c h w", h=H, w=W)
        x = self.fushion(x)
        return x