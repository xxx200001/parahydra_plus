import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_
#from einops import rearrange
from parahydra_plus.lib.layers import MLP, build_position_index


def _get_valid_num_heads(dim, preferred=2):
    """返回 <= preferred 且能整除 dim 的最大 num_heads。
    
    解决非均匀 slice 导致 dim 不能被 num_heads 整除的崩溃问题。
    例如 slice_sizes=[27,27,...,26,26,...] 时 dim=27 不能被 num_heads=2 整除。
    """
    for n in range(preferred, 0, -1):
        if dim % n == 0:
            return n
    return 1


# =============================================================================
# InterChannelLocalContext: 通道间局部上下文模块
# =============================================================================
class InterChannelLocalContext(nn.Module):
    """
    通道间局部上下文模块（Inter-Channel Enhanced Local Context）。

    背景：原版 LocalContext 在处理 non-anchor 部分的熵参数时，只利用了"当前通道内部"的空间邻域信息。
    但在解码当前 slice 时，同一 slice 内的其他通道的 anchor 部分已经解码完毕，其空间模式是可用的。

    本模块的核心思想：
        对每个空间位置 p，将所有 C 个通道在该位置的局部窗口空间响应，看成 C 个 channel token，
        在通道维度上做 self-attention，让每个通道可以"借用"其他通道在相同位置的空间模式。

    流程概述：
        1. Unfold：对 y_an (B, C, H, W) 按窗口大小提取局部 patch，
           得到 (B, C, w², L)，其中 w² 是窗口面积，L = H*W 是空间位置数。
        2. Token 投影：将每个通道在每个位置的 w² 维窗口向量，映射为一个 dc 维的 channel token。
           得到 (B*L, C, dc)。
        3. 通道间 Self-Attention：对每个空间位置独立地做通道维度的 self-attention：
           - Q/K/V 投影：(B*L, C, dc) → 各自 (B*L, C, dc)
           - Reshape 为多头：(B*L, num_heads, C, head_dim)
           - 计算注意力 A = softmax(Q @ K^T / sqrt(d_head))，形状 (B*L, num_heads, C, C)
           - 加权聚合：out = A @ V，形状 (B*L, num_heads, C, head_dim)
        4. 输出投影：将多头结果合并回 (B*L, C, dim)，再 reshape 为 (B, C, H, W)。

    输入：
        y_an: (B, C, H, W)  当前 slice 的 anchor 部分，所有通道在该位置的空间模式均已知
    输出：
        g_ch: (B, C, H, W)  通道间局部上下文特征，通道数保持为 C
    """
    def __init__(self, dim=32, window_size=5, num_heads=4, qk_scale=None):
        """
        参数：
            dim: 输入特征的通道数，对应 anchor 的通道数 C
            window_size: 局部窗口大小（与 LocalContext 中的 window_size 保持一致）
            num_heads: 通道间 self-attention 的头数
            qk_scale: Q-K 点积的缩放因子，默认为 head_dim ** -0.5
        """
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        num_heads = _get_valid_num_heads(dim, preferred=num_heads)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = qk_scale or self.head_dim ** -0.5
        self.unfold = nn.Unfold(
            kernel_size=window_size, stride=1, padding=(window_size - 1) // 2
        )

        # ── Step 1: Channel Token 投影层 ───────────────────────────────────────
        # 将每个通道在每个位置的局部窗口空间响应（w² 维向量）映射为一个 dc 维 token
        # 这里 dc = dim（即 head_dim * num_heads = dim），投影不改变总维度
        # 输入: (B*L, C, w²)  →  输出: (B*L, C, dim)
        self.token_proj = nn.Linear(window_size * window_size, dim)

        # ── Step 2: 通道间 Self-Attention 的 QKV 投影 ─────────────────────────
        # 每个空间位置独立地做通道维度的注意力，Q/K/V 各自独立投影
        # 输入/输出形状: (B*L, C, dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)

        # ── Step 3: 输出投影 ────────────────────────────────────────────────────
        # 将注意力加权聚合后的结果映射回 dim*2 维，以便输出 (B, 2C, H, W)
        self.out_proj = nn.Linear(dim*dim, dim * 2)

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, y_an):
        """
        输入:
            y_an: (B, C, H, W)  当前 slice 的 anchor 部分
        输出:
            g_ch: (B, C, H, W)  通道间局部上下文特征，维度与输入相同
        """
        B, C, H, W = y_an.shape
        L = H * W  # 空间位置总数
        w = self.window_size
        w2 = w * w

        # print(f"[InterChannelLocalContext] 输入 y_an: shape={y_an.shape}, "
        #       f"B={B}, C={C}, H={H}, W={W}, L={L}, window_size={w}, w²={w2}")

        # ── Step 1: Unfold 提取每个位置每个通道的局部窗口 ──────────────────────
        # unfold 核大小为 w×w，padding=(w-1)//2，stride=1，输出 L=H*W 个窗口
        # 输入 y_an: (B, C, H, W)
        # unfold 后: (B, C * w², L)
        windows = self.unfold(y_an)  # (B, C * w², L)
        # print(f"[InterChannelLocalContext] unfold后: shape={windows.shape}, 期望=(B, C*w², L)={(B, C*w2, L)}")

        # windows[:, c * w² + k, l] = 通道 c 在空间位置 l 处窗口内第 k 个像素的值
        # 重排列: (B, C * w², L) → (B, C, w², L)
        windows = windows.reshape(B, C, w2, L)
        # print(f"[InterChannelLocalContext] reshape后: shape={windows.shape}, 期望=(B, C, w², L)={(B, C, w2, L)}")

        # ── Step 2: 转换为 Channel Token ───────────────────────────────────────
        # 每个通道在每个位置提取的 w² 维窗口向量，看成该通道在该位置的"空间响应 token"
        # 转置: (B, C, w², L) → (B, L, C, w²)
        # reshape: (B, L, C, w²) → (B*L, C, w²)
        tokens = windows.permute(0, 3, 1, 2).contiguous()  # (B, L, C, w²)
        tokens = tokens.reshape(B * L, C, w2)              # (B*L, C, w²)
        # print(f"[InterChannelLocalContext] token投影前: shape={tokens.shape}, 期望=(B*L, C, w²)={(B*L, C, w2)}")

        # 线性投影: (B*L, C, w²) → (B*L, C, dim)
        # 将每个通道的窗口向量映射为一个 dim 维 token
        tokens = self.token_proj(tokens)  # (B*L, C, dim)
        # print(f"[InterChannelLocalContext] token投影后: shape={tokens.shape}, 期望=(B*L, C, dim)={(B*L, C, self.dim)}")

        # ── Step 3: 通道间 Self-Attention ─────────────────────────────────────
        # 对每个空间位置（独立地），在通道维度上做 self-attention
        # Q, K, V: 各自 (B*L, C, dim)
        Q = self.q_proj(tokens)
        K = self.k_proj(tokens)
        V = self.v_proj(tokens)
        # print(f"[InterChannelLocalContext] Q/K/V: shape={Q.shape}, 期望=(B*L, C, dim)={(B*L, C, self.dim)}")

        # Reshape 为多头形式: (B*L, C, dim) → (B*L, num_heads, C, head_dim)
        # 其中 C (通道数) 变成了序列维度，num_heads 是注意力头维度
        Q = Q.reshape(B * L, C, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # (B*L, num_heads, C, head_dim)
        K = K.reshape(B * L, C, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        V = V.reshape(B * L, C, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        # print(f"[InterChannelLocalContext] Q(K/V)多头reshape后: shape={Q.shape}, "
            #   f"期望=(B*L, num_heads, C, head_dim)={(B*L, self.num_heads, C, self.head_dim)}")

        # 计算注意力矩阵: (B*L, num_heads, C, C)
        # 含义：在位置 p，通道 c 应该从其他哪些通道借多少信息
        attn = (Q @ K.transpose(-2, -1)) * self.scale  # (B*L, num_heads, C, C)
        # print(f"[InterChannelLocalContext] 注意力矩阵: shape={attn.shape}, "
        #       f"期望=(B*L, num_heads, C, C)={(B*L, self.num_heads, C, C)}, "
        #       f"含义: 位置p的通道c从其他通道借多少信息")
        attn = self.softmax(attn)

        # 加权聚合: (B*L, num_heads, C, head_dim)
        out = attn @ V
        # print(f"[InterChannelLocalContext] 注意力加权聚合后: shape={out.shape}, 期望=(B*L, num_heads, C, head_dim)={(B*L, self.num_heads, C, self.head_dim)}")

        # 合并多头: (B*L, num_heads, C, head_dim) → (B*L, C, dim)
        out = out.permute(0, 2, 1, 3).reshape(B * L, C * self.dim)
        out = self.out_proj(out)  # (B*L, 2*C)
        # print(f"[InterChannelLocalContext] out_proj后: shape={out.shape}, 期望=(B*L, 2*C)={(B*L, 2*C)}")

        # ── Step 4: Reshape 回 (B, 2C, H, W) ────────────────────────────────────
        # 将 (B*L, C, dim*2) 重排为 (B, 2C, H, W)
        # 先 reshape 成 (B, L, C, dim*2)，再按 dim 维度拆分成 (B, L, 2, C)
        # 最后 reshape 成 (B, 2C, H, W)
        g_ch = out.reshape(B, L, 2*C)  # (B, L, 2*C)
        g_ch = g_ch.permute(0, 2, 1)             # (B, 2C, L)
        g_ch = g_ch.reshape(B, 2 * C, H, W)        # (B, 2C, H, W)
        # print(f"[InterChannelLocalContext] 最终输出 g_ch: shape={g_ch.shape}, 期望=(B, 2C, H, W)={(B, 2*C, H, W)}")

        return g_ch



class LocalContext(nn.Module):
    """_summary_
    LocalContext类基于窗口的棋盘注意力机制（Window-based Checkerboard Attention），g_lc,attn,实现了局部空间上下文的捕捉
    """
    def __init__(self,
                 dim=32,
                 window_size=5,
                 mlp_ratio=2.,
                 num_heads=2,
                 qkv_bias=True,
                 qk_scale=None
                ) -> None:
        """_summary_
        1. __init__ 方法的整体功能
        __init__ 方法是LocalContext类的初始化构造函数，用于初始化LocalContext类的各参数与层结构。
        self.H：输入特征图的高度
        self.W：输入特征图的宽度
        self.dim：输入特征图的通道数
        self.window_size：局部窗口的大小
        self.num_heads： 使用的注意力头的数量
        self.head_dim：每一个注意力头的维度
        self.scale：用作Q，K进行点乘的缩放因子
        self.qkv_proj： 一个线性变换层，用于将输入张量映射为Q，K，V，输入通道数为dim，输出通道数为dim * 3

        self.unfold：一个Unfold层，用于将输入特征按照窗口大小进行划分
        # e.g.x的维度为(B,C,H,W)
        #     y = unfold(x)的维度为(B, C * window_size * window_size, L)
        #     其中， L 是特征图中可以截取下的窗口数量，与输入特征图的大小，所截取窗口大小，padding，stride均有关
        #     在这里，padding=(window_size - 1) // 2，stride=1，于是L=H * W

        self.relative_position_table：一个相对位置编码表，用于计算相对位置的偏置
        # e.g.对于一个大小为（window_size, window_size）的窗口，任意两元素间相对位置的偏移量总是在[-window_size+1, window_size-1]之间
        #     因此，相对位置编码表的大小为(2 * window_size - 1) * (2 * window_size - 1)
        #     relative_position_table的维度为((2 * window_size - 1) * (2 * window_size - 1), num_heads)

        self.softmax：一个softmax层，用于计算注意力权重
        self.proj：一个线性变换层，用于将注意力输出映射为输出特征，输入通道数为dim * 2，输出通道数为dim * 2
        self.mlp：一个MLP（多层感知机）层，用于对输出特征进行非线性变换，输入通道数为dim * 2，输出通道数为dim * 2，隐藏层维度为dim * 2 * mlp_ratio
        self.norm1：对于输入特征进行LayerNorm归一化，通道数为dim
        self.norm2 ：对于输入特征进行LayerNorm归一化，通道数为dim * 2
        self.register_buffer：一个缓冲区，用于存储相对位置索引，相对位置索引由build_position_index函数生成
        #self.relative_position_index的维度为(window_size * window_size, window_size * window_size)

        self.attn_mask：一个注意力掩码，用于屏蔽无效的注意力权重
        self.fusion：一个卷积层，用于将局部窗口的特征融合为一个特征，输入通道数为dim，输出通道数为dim * 2

       2. __init__ 方法的参数
       dim：输入特征图的通道数
       window_size：将局部感知野视为一个窗口，其大小为window_size x window_size
       mlp_ratio：用于计算MLP隐藏层维度的系数
       num_heads：注意力头的数量
       qkv_bias：是否在将输入特征映射为Q，K，V时使用偏置
       qk_scale：用作Q，K进行矩阵乘法时的缩放因子
        """
        """_summary_
        1.__init__方法的整体功能
        __init__方法是局部上下文模块的构造函数，它的主要功能是初始化模块的层结构，包括：
        self.H,self.W：特征图的高度，宽度，初始化时尚未被赋值。
        self.dim:输入特征的通道数，默认为32
        self.window_size：窗口大小
        self.num_heads：注意力头数
        self.head_dim：每个注意力头的通道数，由将特征空间根据注意力头数计算得到（分割为子空间）
        self.scale= qk_scale or self.head_dim ** -0.5，计算缩放因子，其中的qk_scale可以自己设置
        self.qkv_proj = nn.Linear(dim, dim * 3, bias=qkv_bias)定义一个线性层Linear作为QKV投影层，
            对于输入x(Torch)[B,L,dim]，输出(Torch)[B,L,dim*3]--输出分成三个部分，每个部分通道数量为dim，分别对应Q,K,V
        self.unfold = nn.Unfold(kernel_size=window_size, stride=1, padding=(window_size - 1) // 2)
            定义模块unfold将输入特征图划分为多个(window_size*window_size)大小的局部窗口
        self.relative_position_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )定义参数张量维度为[(2 * window_size - 1) * (2 * window_size - 1),num_heads]，(2 * window_size - 1) 是相对位置范围，把张量定义为Parameter可用于训练时参数更新
        trunc_normal_(self.relative_position_table, std=0.02)对张量进行截断正态分布初始化
        self.softmax = nn.Softmax(dim=-1) ：对最后一个维度进行softmax操作
        self.proj = nn.Linear(dim * 2, dim * 2)：将输入特征从dim*2的空间映射到另一个dim*2的空间，是对输入特征的线性变换
        self.mlp = MLP(in_dim=dim * 2, hidden_dim=int(dim * 2 * mlp_ratio), out_dim=dim * 2)：定义MLP层
            对形状为[B,L,dim*2]的输入特征进行非线性变换，输出形状仍为[B,L,dim*2]。其中隐藏层维度(dim*2*mlp_ratio)，mlp_ratio可自己设置
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim * 2)#定义两个层归一化，输入通道数分别为dim,dim*2
        self.register_buffer("relative_position_index", build_position_index((window_size, window_size)))
        self.attn_mask = None：规定注意力掩码，初始化时没有
        self.fusion = nn.Conv2d(dim, dim * 2, kernel_size=window_size)：特征融合层，输入通道数为dim,输出通道数为dim*2,卷积核大小为window_size
        
        2.__init__方法的参数
        dim(int)：输入特征的通道数
        window_size(int)：窗口大小
        mlp_ratio(float)：MLP层的扩展比例
        num_heads(int)：多头注意力机制的头数
        qkv_bias（bool）：是否在QKV投影中使用偏置
        qk_scale(float)：缩放因子，用于调整QK的缩放比例
        
        """
        super().__init__()
        self.H = -1
        self.W = -1
        self.dim = dim
        self.window_size = window_size
        num_heads = _get_valid_num_heads(dim, preferred=num_heads)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = qk_scale or self.head_dim ** -0.5
        self.qkv_proj = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.unfold = nn.Unfold(kernel_size=window_size, stride=1, padding=(window_size - 1) // 2)
        self.relative_position_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )   #* self.relative_position_table[i * (2 * window_size - 1) + j]  表示 行坐标差值为i, 列坐标差值为j 的两个位置 所对应的“偏移量”
        #* self.relative_position_table 维度: ((2 * window_size - 1) ** 2, num_heads)
        trunc_normal_(self.relative_position_table, std=0.02)
        self.softmax = nn.Softmax(dim=-1)
        self.proj = nn.Linear(dim * 2, dim * 2)
        self.mlp = MLP(in_dim=dim * 2, hidden_dim=int(dim * 2 * mlp_ratio), out_dim=dim * 2)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim * 2)
        self.register_buffer("relative_position_index", build_position_index((window_size, window_size)))
        #* relative_position_index 维度为: (window_size*window_size , window_size*window_size)
        #* relative_position_index[i*Ww + j][m*Ww + n] = (i-m + Wh-1) * 2*Ww-1 + (j-n + Ww-1)
        self.attn_mask = None
        self.fusion = nn.Conv2d(dim, dim * 2, kernel_size=window_size)

    def update_resolution(self, H, W, device, mask=None):
        """_summary_
        update_resolution方法用于根据输入特征更新特征的维度信息，以及生成注意力掩码

        1. update_resolution的参数：
        H：输入特征图的高度
        W：输入特征图的宽度
        device：输入特征的设备
        mask：注意力掩码

        2. update_resolution的返回值：
        updated：一个布尔值，表示特征的维度信息是否发生了更新

        3. update_resolution的实现逻辑：
        1. 如果输入特征的高度或宽度与当前特征的高度或宽度不同，则更新特征的高度和宽度，如果mask不为空，则将mask转移到device上，返回True
        2. 否则，设置一个大小为(1, 2, H, W)的ckbd张量，其偶数行的奇数列和奇数行的偶数列的值为1，其余值为0，用来代表锚点与非锚点
        3. 通过unfold函数将ckbd张量按照窗口大小进行划分，得到qk_windows张量，并将qk_windows的维度进行调整
        4.将qk_windows拆分为q_windows和k_windows，并进行维度调整
        5.计算q和k的矩阵乘积，并对其进行softmax操作，得到attn_mask
        """
        updated=False
        if self.H != H or self.W != W:#如果输入特征的高度或宽度与当前特征的高度或宽度不同，则更新特征的高度和宽度
            self.H = H
            self.W = W
            if mask is not None:#如果mask不为空，则将mask转移到device上，返回True
                self.attn_mask = mask.to(device)
                updated=True
                return updated
            ckbd = torch.zeros((1, 2, H, W), requires_grad=False) #设置一个大小为(1, 2, H, W)的ckbd零张量，不参与梯度计算
            # 设置锚点
            ckbd[:, :, 0::2, 1::2] = 1 #偶数行的奇数列设置为1
            ckbd[:, :, 1::2, 0::2] = 1 #奇数行的偶数列设置为1
            qk_windows = self.unfold(ckbd).permute(0, 2, 1).contiguous()#unfold函数将ckbd张量按照窗口大小进行划分
            #self.unfold(ckbd)的维度为(1, 2 * window_size * window_size, H*W)，后将其维度调整为(1, H*W, 2*window_size*window_size)得到qk_windows

            qk_windows = qk_windows.view(1, H * W, 2, 1, self.window_size, self.window_size).permute(2, 0, 1, 3, 4, 5).contiguous()
            #先将qk_windows的维度重塑为(1, H*W, 2, 1, window_size, window_size)，再将其维度调整为(2, 1, H*W, 1, window_size, window_size)

            q_windows, k_windows = qk_windows[0], qk_windows[1]
            #拆分qk_windows为q_windows和k_windows，q_windows与k_windows的维度均为(1, H*W, 1, window_size, window_size)
            q = q_windows.reshape(1, H * W, 1, self.window_size * self.window_size).permute(0, 1, 3, 2).contiguous()#将q_windows的维度调整为(1, H*W, window_size*window_size, 1)
            k = k_windows.reshape(1, H * W, 1, self.window_size * self.window_size).permute(0, 1, 3, 2).contiguous()#将k_windows的维度调整为(1, H*W, window_size*window_size, 1)
            attn_mask = (q @ k.transpose(-2, -1).contiguous())#计算q和k_T的矩阵乘积，attn_mask的维度为(1, H*W, window_size*window_size, window_size*window_size)
            attn_mask = attn_mask.masked_fill(attn_mask == 0., float(-100.0)).masked_fill(attn_mask == 1, float(0.0))
            #将attn_mask中的0替换为-100.0，将1替换为0.0，得到attn_mask，有利于在softmax后使为0的对应位置的注意力权重为0
            self.attn_mask = attn_mask[0].to(device).detach()#将attn_mask转移到device上，attn_mask[0]去除了第一维
            #self.attn_mask的维度为(H*W, window_size*window_size，window_size*window_size)
            updated=True
        return updated#返回True

    def forward(self, x):
        """_summary_
        整体逻辑概述：
        传入参数：x维度为(B, C, H, W)，表示当前的切片特征的锚点部分
        返回值：x维度为(B, C, H, W)，表示当前的输入特征的局部特征
        """
        B, C, H, W = x.shape #* 输入特征的维度为(B, C, H, W)
        L = H * W #L为输入特征中可以截取下的窗口数量
        self.update_resolution(H, W, x.device) #根据输入特征更新特征的维度信息，以及生成注意力掩码
        # [B, L, C]
        x = x.reshape(B, C, L).permute(0, 2, 1).contiguous()
        #将x的维度调整为(B, C, L)，再将其维度调整为(B, L, C)
        x = self.norm1(x)
        #对x进行LayerNorm归一化，通道数为C, 维度仍为(B, L, C)

        # [3, B, C, H, W]
        qkv = self.qkv_proj(x).reshape(B, H, W, 3, C).permute(3, 0, 4, 1, 2).contiguous()
        #将x映射为Q，K，V，输出通道数为C * 3，维度为(B, H, W, 3, C)，再将其维度调整为(3, B, C, H, W)
        #qkv的维度为(3, B, C, H, W)

        # window partition
        q, k, v = qkv[0], qkv[1], qkv[2]#将qkv拆分为q，k，v
        #q，k，v的维度均为(B, C, H, W)

        qkv = torch.cat([q, k, v], dim=1)#将q，k，v在第一维拼接
        #qkv维度为(B, 3 * C, H, W)
        qkv_windows = self.unfold(qkv).permute(0, 2, 1).contiguous()
        #* nn.unfold 是用于对输入张量 qkv 进行 滑动窗口展开（unfold）； self.unfold(qkv) 的作用是将输入张量的每个局部窗口展开为一个列向量
        # 假设 window_size = k，则：每个窗口展开后的特征向量长度为 k * k * (3 * C) ； 一共有 L 个 窗口
        #将qkv按照窗口大小进行划分，维度为(B, 3 * C * window_size * window_size, L)，再将其维度调整为(B, L, 3 * C * window_size * window_size)
        #qkv_windows的维度为(B, L, 3 * C * window_size * window_size)
        qkv_windows = qkv_windows.view(B, L, 3, C, self.window_size, self.window_size).permute(2, 0, 1, 3, 4, 5).contiguous()
        #qkv_windows的维度重塑为(3, B, L, C, window_size, window_size)
        # [B, L, C, window_size, window_size]
        q_windows, k_windows, v_windows = qkv_windows[0], qkv_windows[1], qkv_windows[2]#将qkv_windows拆分为q_windows（查询窗口），k_windows（键窗口），v_windows（值窗口）
        #q_windows，k_windows，v_windows的维度均为(B, L, C, window_size, window_size)

        # [B, L, num_heads, window_size * window_size, head_dim]
        q = q_windows.reshape(B, L, self.head_dim, self.num_heads, self.window_size * self.window_size).permute(0, 1, 3, 4, 2).contiguous()
        k = k_windows.reshape(B, L, self.head_dim, self.num_heads, self.window_size * self.window_size).permute(0, 1, 3, 4, 2).contiguous()
        v = v_windows.reshape(B, L, self.head_dim, self.num_heads, self.window_size * self.window_size).permute(0, 1, 3, 4, 2).contiguous()
        #将q_windows，k_windows，v_windows的维度调整为(B, L, num_heads, window_size * window_size, head_dim), 其中head_dim = C（dim）//num_heads
        #* 本质上就是沿着通道维度，将其划分为num_heads组，每一组有head_dim个通道

        q = q * self.scale #对q进行缩放
        # [B, L, num_heads, window_size * window_size, window_size * window_size]
        attn = (q @ k.transpose(-2, -1).contiguous())#q和k_T进行矩阵乘积，生成attn
        #attn的维度为(B, L, num_heads, window_size * window_size, window_size * window_size)

        relative_position_bias = self.relative_position_table[self.relative_position_index.view(-1)].view(
            self.window_size * self.window_size, self.window_size * self.window_size, -1
        ).contiguous()
        #* relative_position_index 维度为: (window_size*window_size , window_size*window_size); 首先将self.relative_position_index的维度展开为(window_size * window_size * window_size * window_size)、
        #* relative_position_index[i*Ww + j][m*Ww + n] = (i-m + Wh-1) * 2*Ww-1 + (j-n + Ww-1); 因此, relative_position_index[i*Ww + j][m*Ww + n] 小于等于(2*Ww-1 ) * (2*Ww-1 ), 并且是唯一映射
        #* self.relative_position_table 维度: ((2 * window_size - 1) ** 2, num_heads); self.relative_position_table[i * (2 * window_size - 1) + j]  表示 行坐标差值为i, 列坐标差值为j 的两个位置 所对应的“偏移量”
        #* 通过索引操作 self.relative_position_table[...]，从 self.relative_position_table 中提取对应的偏置值。
        #* 假设relative_position_index[i*Ww + j][m*Ww + n] = (i-m + Wh-1) * 2*Ww-1 + (j-n + Ww-1)； 那么self.relative_position_table[relative_position_index[i*Ww + j][m*Ww + n]] = self.relative_position_table[(i-m + Wh-1) * 2*Ww-1 + (j-n + Ww-1)]
        #* 因此，self.relative_position_table[self.relative_position_index.view(-1)] 维度为: (window_size*window_size * window_size*window_size , num_head)
        #*最后将relative_position_bias的维度调整为(window_size * window_size,  window_size * window_size,  num_heads)
        #* relative_position_bias[i*Ww + j][m*Ww + n]  表示 : (i,j) 位置的元素  和 (m,n)位置的元素 之间所对应的“偏移量”
        # [num_heads, window_size * window_size, window_size * window_size]
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        #* 将relative_position_bias的维度调整为(num_heads, window_size * window_size, window_size * window_size)

        attn = attn + relative_position_bias.unsqueeze(0).unsqueeze(1).contiguous()#将注意力矩阵attn与相对位置偏置相加
        #至此为止，完成了W-MSA的计算过程
        #先将relative_position_bias的维度调整为(1, 1, num_heads, window_size * window_size, window_size * window_size)，再与attn相加
        #由于广播机制，attn的维度为(B, L, num_heads, window_size * window_size, window_size * window_size)
        attn = attn + self.attn_mask.unsqueeze(0).unsqueeze(2).contiguous()
        #先将self.attn_mask的维度调整为(1, L, 1，window_size*window_size，window_size*window_size)，再与attn相加
        #由于广播机制，attn的维度为(B, L, num_heads, window_size * window_size, window_size * window_size)
        attn = self.softmax(attn)
        #*对attn的最后一维进行softmax操作，得到attn，其维度为(B, L, num_heads, window_size * window_size, window_size * window_size)
        #* v的维度: (B, L, num_heads, window_size * window_size, head_dim),
        x = (attn @ v).reshape(B, L, self.num_heads, self.window_size, self.window_size, self.head_dim).permute(0, 1, 3, 4, 2, 5).contiguous()
        #将attn与v进行矩阵乘法，得到维度为(B, L, num_heads, window_size*window_size, head_dim)的张量，再将其维度调整为(B, L, window_size, window_size, num_heads, head_dim)
        
        x = x.reshape(B * L, self.window_size, self.window_size, C).permute(0, 3, 1, 2).contiguous()
        #将x的维度调整为(B * L, C, window_size, window_size)
        x = self.fusion(x).reshape(B, L, C * 2)
        #将x通过卷积层进行特征融合，由于卷积核的大小为window_size，输出通道数为C * 2，self.fusion(x)的维度为(B * L, C * 2, 1, 1)
        #再将其维度调整为(B, L, C * 2)
        x = self.proj(x)
        #将x通过线性变换层映射为输出特征，输入通道数为C * 2，输出通道数为C * 2
        #x的维度为(B, L, C * 2)
        x = x + self.mlp(self.norm2(x))
        #对x进行LayerNorm归一化，通道数为C * 2，再通过MLP进行非线性变换，最后与x相加
        #x的维度为(B, L, C * 2)
        x = x.permute(0, 2, 1).reshape(B, C * 2, H, W).contiguous()
        #将x的维度调整为(B, C * 2, H, W)
        return x



class Multi_Resolution_LocalContext(nn.Module):
    """_summary_
    LocalContext类基于多窗口的棋盘注意力机制（Multi-Window-based Checkerboard Attention），
    实现了多尺度局部空间上下文的捕捉与自适应融合。
    """
    def __init__(self,
                 dim=32,
                 window_size=[3, 5, 7], # 修改为支持列表
                 mlp_ratio=2.,
                 num_heads=2,
                 qkv_bias=True,
                 qk_scale=None
                ) -> None:
        """_summary_
        1. __init__ 方法的整体功能
        __init__ 方法是多尺度局部上下文模块的构造函数。相比于单尺度，这里使用ModuleList支持多个窗口大小。
        self.window_sizes：局部窗口大小的列表（e.g., [3, 5, 7]）
        self.num_scales：尺度的数量
        
        【共享层】：
        self.qkv_proj： 共享的线性变换层，将输入映射为Q，K，V
        self.proj： 特征融合后的线性变换层
        self.mlp： 特征融合后的MLP层
        self.norm1, self.norm2： LayerNorm层
        
        【多尺度独立层】（针对每个window_size分别实例化）：
        self.unfold_layers： 多个Unfold层，按不同窗口大小划分特征
        self.relative_position_tables： 多个相对位置编码表
        self.fusion_layers： 多个卷积层，将局部窗口的特征融合为各自的上下文特征 lc_i
        self.weight_nns： 用于预测各自尺度权重 \alpha_i 的神经网络，这里采用简单的线性层映射为1维标量
        """
        super().__init__()
        self.H = -1
        self.W = -1
        self.dim = dim
        self.window_sizes = window_size if isinstance(window_size, (list, tuple)) else [window_size]
        self.num_scales = len(self.window_sizes)
        num_heads = _get_valid_num_heads(dim, preferred=num_heads)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = qk_scale or self.head_dim ** -0.5
        
        # 共享的 QKV 投影和基础归一化
        self.norm1 = nn.LayerNorm(dim)
        self.qkv_proj = nn.Linear(dim, dim * 3, bias=qkv_bias)
        
        # 多尺度独立层初始化
        self.unfold_layers = nn.ModuleList()
        self.relative_position_tables = nn.ParameterList()
        self.fusion_layers = nn.ModuleList()
        self.weight_nns = nn.ModuleList()  # 用于计算 \alpha_i 的网络 NN(lc_i)
        
        for i, ws in enumerate(self.window_sizes):
            # Unfold层
            self.unfold_layers.append(
                nn.Unfold(kernel_size=ws, stride=1, padding=(ws - 1) // 2)
            )
            # 相对位置偏置表
            table = nn.Parameter(torch.zeros((2 * ws - 1) * (2 * ws - 1), num_heads))
            # 假设 trunc_normal_ 在外部定义
            trunc_normal_(table, std=0.02) 
            self.relative_position_tables.append(table)
            
            # 注册相对位置索引 buffer，名称加后缀区分
            # 假设 build_position_index 在外部定义
            self.register_buffer(f"relative_position_index_{i}", build_position_index((ws, ws)))
            
            # 特征融合卷积层
            self.fusion_layers.append(
                nn.Conv2d(dim, dim * 2, kernel_size=ws)
            )
            
            # 权重预测网络 \alpha_i = NN(lc_i) 
            # 将每个尺度的输出 (C*2) 映射到一个标量 (1) 用于后续Softmax
            self.weight_nns.append(
                nn.Sequential(
                    nn.Linear(dim * 2, dim),
                    nn.GELU(),
                    nn.Linear(dim, 1)
                )
            )
            
        self.attn_mask = [None] * self.num_scales # 存储多个尺度的mask
        
        self.softmax = nn.Softmax(dim=-1)
        
        # 融合后的统一处理层（复用你的代码部分）
        self.norm2 = nn.LayerNorm(dim * 2)
        self.proj = nn.Linear(dim * 2, dim * 2)
        # 假设 MLP 在外部定义
        self.mlp = MLP(in_dim=dim * 2, hidden_dim=int(dim * 2 * mlp_ratio), out_dim=dim * 2)

    def update_resolution(self, H, W, device, mask=None):
        """_summary_
        update_resolution方法用于根据输入特征更新多尺度的掩码 (attn_mask)
        """
        updated = False
        if self.H != H or self.W != W:
            self.H = H
            self.W = W
            if mask is not None:
                
                self.attn_mask = [mask[i].to(device) for i in range(self.num_scales)]
                return True
                
            ckbd = torch.zeros((1, 2, H, W), requires_grad=False) 
            ckbd[:, :, 0::2, 1::2] = 1 
            ckbd[:, :, 1::2, 0::2] = 1 
            
            # 为每个 window_size 分别计算 mask
            for i, ws in enumerate(self.window_sizes):
                qk_windows = self.unfold_layers[i](ckbd).permute(0, 2, 1).contiguous()
                qk_windows = qk_windows.view(1, H * W, 2, 1, ws, ws).permute(2, 0, 1, 3, 4, 5).contiguous()
                
                q_windows, k_windows = qk_windows[0], qk_windows[1]
                q = q_windows.reshape(1, H * W, 1, ws * ws).permute(0, 1, 3, 2).contiguous()
                k = k_windows.reshape(1, H * W, 1, ws * ws).permute(0, 1, 3, 2).contiguous()
                
                attn_mask = (q @ k.transpose(-2, -1).contiguous())
                attn_mask = attn_mask.masked_fill(attn_mask == 0., float(-100.0)).masked_fill(attn_mask == 1, float(0.0))
                self.attn_mask[i] = attn_mask[0].to(device).detach()
            
            updated = True
        return updated

    def forward(self, x):
        """
        多尺度局部上下文前向传播。

        整体流程：
          1. 共享 QKV 映射：对输入 x 做一次 QKV 投影，所有尺度共用同一组 Q/K/V
          2. 多尺度窗口注意力：对每个窗口尺度 ws_i，分别做带棋盘掩码 + 相对位置偏置的窗口注意力，
             再经过独立卷积融合层，得到该尺度的局部上下文特征 lc_i，形状 (B, L, C*2)
          3. 自适应权重融合：用各自的 weight_nn 预测标量权重 alpha_i，
             经 softmax 归一化后加权求和：lc_fused = sum(alpha_i * lc_i)
          4. 尾部处理：proj -> norm2 + MLP 残差 -> reshape 回 (B, C*2, H, W)

        输入:
            x: (B, C, H, W)  当前切片的锚点特征
        输出:
            x: (B, C*2, H, W)  多尺度局部上下文特征（通道数翻倍，供后续熵参数估计使用）
        """
        B, C, H, W = x.shape
        L = H * W  # 空间位置总数，等于特征图像素数
        self.update_resolution(H, W, x.device)  # 若分辨率变化则重新生成各尺度棋盘掩码

        # ── Step 1: 共享 QKV 映射 ──────────────────────────────────────────────
        # (B, C, H, W) -> (B, L, C)，转为序列形式后做 LayerNorm
        x_reshaped = x.reshape(B, C, L).permute(0, 2, 1).contiguous()  # (B, L, C)
        x_normed = self.norm1(x_reshaped)                               # (B, L, C)

        # 线性投影得到 Q/K/V，输出通道 3*C，再 reshape 拆分
        # (B, L, C) -> (B, L, 3*C) -> (B, H, W, 3, C) -> (3, B, C, H, W)
        qkv = self.qkv_proj(x_normed).reshape(B, H, W, 3, C).permute(3, 0, 4, 1, 2).contiguous()
        q, k, v = qkv[0], qkv[1], qkv[2]  # 各自 (B, C, H, W)

        # 将 Q/K/V 在通道维拼接为 (B, 3*C, H, W)，方便后续统一 unfold
        qkv_cat = torch.cat([q, k, v], dim=1)  # (B, 3*C, H, W)

        # ── Step 2: 多尺度窗口注意力 ──────────────────────────────────────────
        lc_list = []  # 存储每个尺度的局部上下文特征 lc_i

        for i, ws in enumerate(self.window_sizes):
            # 2a. Unfold：将 (B, 3*C, H, W) 按窗口 ws×ws 展开
            #     unfold 输出: (B, 3*C*ws*ws, L) -> permute -> (B, L, 3*C*ws*ws)
            qkv_windows = self.unfold_layers[i](qkv_cat).permute(0, 2, 1).contiguous()
            #     reshape 拆分 Q/K/V: (B, L, 3, C, ws, ws) -> (3, B, L, C, ws, ws)
            qkv_windows = qkv_windows.view(B, L, 3, C, ws, ws).permute(2, 0, 1, 3, 4, 5).contiguous()
            q_windows, k_windows, v_windows = qkv_windows[0], qkv_windows[1], qkv_windows[2]
            # 各自形状: (B, L, C, ws, ws)

            # 2b. 拆分多头：将通道维 C 按 num_heads 分组
            #     (B, L, C, ws, ws) -> reshape(B, L, head_dim, num_heads, ws*ws)
            #                       -> permute -> (B, L, num_heads, ws*ws, head_dim)
            q_w = q_windows.reshape(B, L, self.head_dim, self.num_heads, ws * ws).permute(0, 1, 3, 4, 2).contiguous()
            k_w = k_windows.reshape(B, L, self.head_dim, self.num_heads, ws * ws).permute(0, 1, 3, 4, 2).contiguous()
            v_w = v_windows.reshape(B, L, self.head_dim, self.num_heads, ws * ws).permute(0, 1, 3, 4, 2).contiguous()
            # 各自形状: (B, L, num_heads, ws*ws, head_dim)

            # 2c. 计算注意力分数 attn = (Q * scale) @ K^T
            #     形状: (B, L, num_heads, ws*ws, ws*ws)
            q_w = q_w * self.scale
            attn = (q_w @ k_w.transpose(-2, -1).contiguous())

            # 2d. 加入相对位置偏置（每个尺度独立的 relative_position_table）
            #     rel_idx: (ws*ws, ws*ws)，存储窗口内任意两点的相对位置索引
            #     rel_bias: (num_heads, ws*ws, ws*ws)
            rel_idx = getattr(self, f"relative_position_index_{i}")
            rel_bias = self.relative_position_tables[i][rel_idx.view(-1)].view(
                ws * ws, ws * ws, -1
            ).contiguous()
            rel_bias = rel_bias.permute(2, 0, 1).contiguous()  # (num_heads, ws*ws, ws*ws)
            # unsqueeze(0).unsqueeze(1) -> (1, 1, num_heads, ws*ws, ws*ws)，广播到 attn
            attn = attn + rel_bias.unsqueeze(0).unsqueeze(1).contiguous()

            # 2e. 加入棋盘掩码（屏蔽锚点与非锚点之间的注意力）
            #     attn_mask[i]: (L, ws*ws, ws*ws)，0 表示允许，-100 表示屏蔽
            #     unsqueeze(0).unsqueeze(2) -> (1, L, 1, ws*ws, ws*ws)，广播到 attn
            attn = attn + self.attn_mask[i].unsqueeze(0).unsqueeze(2).contiguous()
            attn = self.softmax(attn)  # 对最后一维 softmax，得到注意力权重

            # 2f. 注意力加权聚合 V
            #     attn: (B, L, num_heads, ws*ws, ws*ws)
            #     v_w:  (B, L, num_heads, ws*ws, head_dim)
            #     out_w = attn @ v_w: (B, L, num_heads, ws*ws, head_dim)
            #     -> reshape -> (B, L, num_heads, ws, ws, head_dim)
            #     -> permute -> (B, L, ws, ws, num_heads, head_dim)
            #     -> reshape -> (B*L, ws, ws, C) -> permute -> (B*L, C, ws, ws)
            out_w = (attn @ v_w).reshape(B, L, self.num_heads, ws, ws, self.head_dim).permute(0, 1, 3, 4, 2, 5).contiguous()
            out_w = out_w.reshape(B * L, ws, ws, C).permute(0, 3, 1, 2).contiguous()  # (B*L, C, ws, ws)

            # 2g. 独立卷积融合层：kernel_size=ws，将 ws×ws 的局部窗口压缩为单点特征
            #     (B*L, C, ws, ws) -> conv -> (B*L, C*2, 1, 1) -> reshape -> (B, L, C*2)
            lc_i = self.fusion_layers[i](out_w).reshape(B, L, C * 2)
            lc_list.append(lc_i)  # 保存第 i 个尺度的局部上下文特征

        # ── Step 3: 自适应权重融合 ────────────────────────────────────────────
        # 对每个尺度的 lc_i，用 weight_nn 预测一个标量权重 alpha_i
        weights = []
        for i in range(self.num_scales):
            # weight_nn: Linear(C*2, C) -> GELU -> Linear(C, 1)
            # 输入 lc_i: (B, L, C*2)，输出 w: (B, L, 1)
            w = self.weight_nns[i](lc_list[i])
            weights.append(w)

        # 拼接所有尺度的权重: (B, L, num_scales)
        weights_cat = torch.cat(weights, dim=-1)
        # softmax 归一化，保证 alpha_1 + alpha_2 + ... + alpha_n = 1
        alpha = torch.softmax(weights_cat, dim=-1)  # (B, L, num_scales)

        # 加权求和: lc_fused = sum_i(alpha_i * lc_i)
        # alpha[..., i:i+1]: (B, L, 1)，广播乘以 lc_i: (B, L, C*2)
        lc_fused = 0
        for i in range(self.num_scales):
            lc_fused = lc_fused + alpha[..., i:i+1] * lc_list[i]
        # lc_fused 形状: (B, L, C*2)

        x = lc_fused

        # ── Step 4: 尾部处理 ──────────────────────────────────────────────────
        # 线性投影: (B, L, C*2) -> (B, L, C*2)
        x = self.proj(x)
        # 残差 MLP: x = x + MLP(LayerNorm(x))，形状保持 (B, L, C*2)
        x = x + self.mlp(self.norm2(x))
        # 转回空间格式: (B, L, C*2) -> (B, C*2, H, W)
        x = x.permute(0, 2, 1).reshape(B, C * 2, H, W).contiguous()

        return x


# =============================================================================
# SpatialChannelLocalContext: 串行 Spatial+Channel 局部上下文模块
# =============================================================================
class SpatialChannelLocalContext(nn.Module):
    """
    串行 Spatial-Channel 局部上下文模块（Inter-Channel Enhanced Local Context）。

    核心思想：
        在单个 slice 的局部窗口内，先提取 spatial local context（checkerboard attention），
        再基于 spatial 输出继续提取 channel local context（channel attention），
        最后通过卷积融合与 MLP 输出。整个 channel 建模限制在局部窗口内部。

    与现有模块的区别：
        1. vs LocalContext:
           LocalContext 只做 spatial attention，不建模通道依赖。
           本模块在 spatial 之后串行追加 channel attention。

        2. vs InterChannelLocalContext (旧版):
           旧版把 spatial 和 channel 作为两个独立分支、通过 gate 融合。
           本模块将 channel 嵌入 spatial 流程内部，是 context extraction 的一部分。

        3. vs MLICv2 channel reweighting:
           MLICv2 在完成 local context 提取、fold 回全局 feature map 后，
           对整个 context 特征图做全局 channel reweighting。
           本模块的 channel attention 作用范围仅限于单个局部窗口 (w×w)。

    流程：
        Input X ∈ (B, C, H, W)
        → QKV 映射
        → Unfold 成重叠窗口 (L=H*W 个 w×w 窗口)
        → Spatial checkerboard attention (窗口内 w²×w² 注意力 + mask)
        → Channel attention (窗口内 C×C 注意力，在 spatial 输出上)
        → Conv 融合 (w×w → 1×1, C → 2C)
        → Proj + MLP
        Output Z ∈ (B, 2C, H, W)
    """

    def __init__(self,
                 dim=32,
                 window_size=5,
                 mlp_ratio=2.,
                 num_heads=2,
                 qkv_bias=True,
                 qk_scale=None,
                 sc_concat_mode=False,
                 ch_embed_ratio=0,
                 ch_embed_type='linear'
                 ) -> None:
        """
        参数:
            dim: 输入特征图的通道数 C
            window_size: 局部窗口大小 w
            mlp_ratio: MLP 隐藏层维度的扩展系数
            num_heads: spatial attention 的注意力头数
            qkv_bias: QKV 投影是否使用偏置
            qk_scale: QK 点积的缩放因子
            sc_concat_mode: 是否启用双路输出拼接模式
            ch_embed_ratio: channel embedding 升维倍数，0=不启用，4=升4倍
            ch_embed_type: embedding 方式，'linear'=Linear升维，'conv'=Conv2d多特征图展平
        """
        super().__init__()
        self.H = -1
        self.W = -1
        self.dim = dim
        self.window_size = window_size
        num_heads = _get_valid_num_heads(dim, preferred=num_heads)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = qk_scale or self.head_dim ** -0.5

        # ── Spatial Attention 组件（与 LocalContext 一致）──────────────────────
        self.qkv_proj = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.unfold = nn.Unfold(
            kernel_size=window_size, stride=1,
            padding=(window_size - 1) // 2
        )
        self.relative_position_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )
        trunc_normal_(self.relative_position_table, std=0.02)
        self.softmax = nn.Softmax(dim=-1)
        self.norm1 = nn.LayerNorm(dim)
        self.register_buffer(
            "relative_position_index",
            build_position_index((window_size, window_size))
        )
        self.attn_mask = None

        # ── Channel Attention 组件 ─────────────────────────────────────────────
        w2 = window_size * window_size   # w²=25
        self.ch_embed_ratio = ch_embed_ratio
        self.ch_embed_type = ch_embed_type
        self.softmax_ch = nn.Softmax(dim=-1)

        if ch_embed_ratio > 0 and ch_embed_type == 'linear':
            # ── Linear Embedding: Linear(w² → d_embed) ────────────────────
            # 每个通道 token 的 w² 维特征直接线性映射到 d_embed 维
            d_embed = w2 * ch_embed_ratio   # 25 * 4 = 100
            self.d_embed = d_embed
            self.ch_token_embed = nn.Sequential(
                nn.Linear(w2, d_embed, bias=False),
                nn.LayerNorm(d_embed),
            )
            self.ch_q_proj = nn.Linear(d_embed, d_embed, bias=False)
            self.ch_k_proj = nn.Linear(d_embed, d_embed, bias=False)
            self.ch_v_proj = nn.Linear(d_embed, d_embed, bias=False)
            self.ch_out_proj = nn.Linear(d_embed, w2, bias=False)
            self.ch_scale = d_embed ** -0.5

        elif ch_embed_ratio > 0 and ch_embed_type == 'conv':
            # ── Conv Embedding: Dilated Conv2d(1, ratio, 3×3, dilation=2) ────
            # 把每个通道的 w×w 空间响应图当作单通道小图，
            # 用扩张卷积(dilation=2)提取 ratio 张特征图，感受野 5×5 覆盖全图
            # 展平得 ratio*w² 维特征
            d_embed = w2 * ch_embed_ratio   # 25 * 4 = 100
            self.d_embed = d_embed
            self.ch_token_embed = nn.Sequential(
                nn.Conv2d(1, ch_embed_ratio, kernel_size=3, padding=2, dilation=2, bias=False),
                nn.BatchNorm2d(ch_embed_ratio),
            )
            self.ch_q_proj = nn.Linear(d_embed, d_embed, bias=False)
            self.ch_k_proj = nn.Linear(d_embed, d_embed, bias=False)
            self.ch_v_proj = nn.Linear(d_embed, d_embed, bias=False)
            self.ch_out_proj = nn.Linear(d_embed, w2, bias=False)
            self.ch_scale = d_embed ** -0.5

        else:
            # ── 不启用 Embedding，QKV 直接在 w² 维操作 ─────────────────────
            self.d_embed = w2
            self.ch_q_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
            self.ch_k_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
            self.ch_v_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
            self.ch_scale = w2 ** -0.5

        # ── 融合与输出（与 LocalContext 一致）─────────────────────────────────
        self.fusion = nn.Conv2d(dim, dim * 2, kernel_size=window_size)
        self.proj = nn.Linear(dim * 2, dim * 2)
        self.mlp = MLP(
            in_dim=dim * 2,
            hidden_dim=int(dim * 2 * mlp_ratio),
            out_dim=dim * 2
        )
        self.norm2 = nn.LayerNorm(dim * 2)

        # ── sc_concat_mode: 双路输出模式 ──────────────────────────────────────
        # 当 sc_concat_mode=True 时:
        #   - spatial path: spatial_out → self.fusion → proj → MLP → (B, 2C, H, W)
        #   - SC path:      ch_out → fusion_sc → proj_sc → MLP_sc → (B, 2C, H, W)
        #   - 内部拼接后返回 (B, 4C, H, W)，调用处无需额外分支
        self.sc_concat_mode = sc_concat_mode
        if sc_concat_mode:
            self.fusion_sc = nn.Conv2d(dim, dim * 2, kernel_size=window_size)
            self.proj_sc = nn.Linear(dim * 2, dim * 2)
            self.mlp_sc = MLP(
                in_dim=dim * 2,
                hidden_dim=int(dim * 2 * mlp_ratio),
                out_dim=dim * 2
            )
            self.norm2_sc = nn.LayerNorm(dim * 2)

    def update_resolution(self, H, W, device, mask=None):
        """
        根据输入分辨率更新 checkerboard attention mask。
        接口与 LocalContext.update_resolution 完全一致，
        以确保 MLIC_our.update_resolutions 中跨 slice 共享 mask 的逻辑兼容。
        """
        updated = False
        if self.H != H or self.W != W:
            self.H = H
            self.W = W
            if mask is not None:
                self.attn_mask = mask.to(device)
                updated = True
                return updated
            ckbd = torch.zeros((1, 2, H, W), requires_grad=False)
            ckbd[:, :, 0::2, 1::2] = 1
            ckbd[:, :, 1::2, 0::2] = 1
            qk_windows = self.unfold(ckbd).permute(0, 2, 1).contiguous()
            qk_windows = qk_windows.view(
                1, H * W, 2, 1, self.window_size, self.window_size
            ).permute(2, 0, 1, 3, 4, 5).contiguous()
            q_windows, k_windows = qk_windows[0], qk_windows[1]
            q = q_windows.reshape(
                1, H * W, 1, self.window_size * self.window_size
            ).permute(0, 1, 3, 2).contiguous()
            k = k_windows.reshape(
                1, H * W, 1, self.window_size * self.window_size
            ).permute(0, 1, 3, 2).contiguous()
            attn_mask = (q @ k.transpose(-2, -1).contiguous())
            attn_mask = attn_mask.masked_fill(
                attn_mask == 0., float(-100.0)
            ).masked_fill(attn_mask == 1, float(0.0))
            self.attn_mask = attn_mask[0].to(device).detach()
            updated = True
        return updated

    def forward(self, x):
        """
        前向传播：串行 spatial + channel 局部上下文提取。

        输入:
            x: (B, C, H, W) 当前 slice 的 anchor 部分
        输出:
            sc_concat_mode=False:
                out: (B, 2C, H, W) 局部上下文特征（内部融合，原始行为）
            sc_concat_mode=True:
                out: (B, 4C, H, W) spatial_ctx(2C) 与 sc_ctx(2C) 内部拼接

        流程:
            1. Norm + QKV 映射
            2. Unfold 成重叠窗口
            3. Spatial checkerboard attention (窗口内)
            4. Channel attention (窗口内, 在 spatial 输出上)
            5. Conv 融合 + Proj + MLP
        """
        B, C, H, W = x.shape
        L = H * W  # 窗口个数 = 空间位置数
        w = self.window_size
        w2 = w * w

        self.update_resolution(H, W, x.device)

        # ══════════════════════════════════════════════════════════════════════
        # Step 1: Norm + QKV 映射
        # ══════════════════════════════════════════════════════════════════════
        # (B, C, H, W) → (B, L, C)
        x_seq = x.reshape(B, C, L).permute(0, 2, 1).contiguous()
        x_seq = self.norm1(x_seq)

        # (B, L, C) → (B, L, 3C) → (B, H, W, 3, C) → (3, B, C, H, W)
        qkv = self.qkv_proj(x_seq).reshape(B, H, W, 3, C).permute(
            3, 0, 4, 1, 2
        ).contiguous()
        q, k, v = qkv[0], qkv[1], qkv[2]  # 各 (B, C, H, W)

        # ══════════════════════════════════════════════════════════════════════
        # Step 2: Unfold 成重叠窗口
        # ══════════════════════════════════════════════════════════════════════
        # 将 Q/K/V 拼接后统一 unfold
        qkv_cat = torch.cat([q, k, v], dim=1)  # (B, 3C, H, W)
        qkv_windows = self.unfold(qkv_cat).permute(0, 2, 1).contiguous()
        # (B, L, 3C*w*w) → (3, B, L, C, w, w)
        qkv_windows = qkv_windows.view(
            B, L, 3, C, w, w
        ).permute(2, 0, 1, 3, 4, 5).contiguous()
        q_windows, k_windows, v_windows = (
            qkv_windows[0], qkv_windows[1], qkv_windows[2]
        )  # 各 (B, L, C, w, w)

        # ══════════════════════════════════════════════════════════════════════
        # Step 3: Spatial Checkerboard Attention (窗口内)
        # ══════════════════════════════════════════════════════════════════════
        # 拆分多头: (B, L, C, w, w) → (B, L, heads, w², head_dim)
        q_w = q_windows.reshape(
            B, L, self.head_dim, self.num_heads, w2
        ).permute(0, 1, 3, 4, 2).contiguous()
        k_w = k_windows.reshape(
            B, L, self.head_dim, self.num_heads, w2
        ).permute(0, 1, 3, 4, 2).contiguous()
        v_w = v_windows.reshape(
            B, L, self.head_dim, self.num_heads, w2
        ).permute(0, 1, 3, 4, 2).contiguous()

        # 计算 spatial attention: (B, L, heads, w², w²)
        q_w = q_w * self.scale
        attn = (q_w @ k_w.transpose(-2, -1).contiguous())

        # 添加相对位置偏置
        relative_position_bias = self.relative_position_table[
            self.relative_position_index.view(-1)
        ].view(w2, w2, -1).contiguous()
        relative_position_bias = relative_position_bias.permute(
            2, 0, 1
        ).contiguous()  # (heads, w², w²)
        attn = attn + relative_position_bias.unsqueeze(0).unsqueeze(1).contiguous()

        # 添加 checkerboard mask
        attn = attn + self.attn_mask.unsqueeze(0).unsqueeze(2).contiguous()
        attn = self.softmax(attn)

        # 聚合: (B, L, heads, w², head_dim)
        spatial_out = (attn @ v_w)

        # 恢复形状: → (B, L, w, w, heads, head_dim) → (B*L, C, w, w)
        spatial_out = spatial_out.reshape(
            B, L, self.num_heads, w, w, self.head_dim
        ).permute(0, 1, 3, 4, 2, 5).contiguous()
        spatial_out = spatial_out.reshape(B * L, w, w, C).permute(
            0, 3, 1, 2
        ).contiguous()
        # spatial_out: (B*L, C, w, w) — 窗口级 spatial 输出

        # ══════════════════════════════════════════════════════════════════════
        # Step 4: Channel Attention (窗口内, 在 spatial 输出上)
        # Token = 每个通道 (C 个 token)，特征 = w² 维空间响应
        # Attention 矩阵始终是 (C, C)，比较通道间的空间响应相似性
        # ══════════════════════════════════════════════════════════════════════
        if self.ch_embed_ratio > 0 and self.ch_embed_type == 'linear':
            # ── Linear Embedding: 展平 → Linear升维 → QKV → Attention(C×C) → 降维
            ch_tokens = spatial_out.reshape(B * L, C, w2)  # (B*L, C, w²)
            ch_embedded = self.ch_token_embed(ch_tokens)    # (B*L, C, d_embed)
            ch_q = self.ch_q_proj(ch_embedded)
            ch_k = self.ch_k_proj(ch_embedded)
            ch_v = self.ch_v_proj(ch_embedded)
            ch_attn = torch.bmm(ch_q, ch_k.transpose(1, 2)) * self.ch_scale
            ch_attn = self.softmax_ch(ch_attn)  # (B*L, C, C)
            ch_agg = torch.bmm(ch_attn, ch_v)   # (B*L, C, d_embed)
            ch_out = self.ch_out_proj(ch_agg)    # (B*L, C, w²)
            ch_out = ch_out.reshape(B * L, C, w, w)

        elif self.ch_embed_ratio > 0 and self.ch_embed_type == 'conv':
            # ── Conv Embedding: 每个通道当单通道小图 → Conv提特征图 → 展平
            # (B*L, C, w, w) → (B*L*C, 1, w, w)
            BLC = B * L * C
            ch_imgs = spatial_out.reshape(BLC, 1, w, w)
            # Conv2d(1, ratio, 3×3) → (B*L*C, ratio, w, w)
            ch_feat = self.ch_token_embed(ch_imgs)
            # 展平: (B*L*C, ratio, w, w) → (B*L, C, ratio*w²=d_embed)
            ch_embedded = ch_feat.reshape(B * L, C, self.d_embed)
            ch_q = self.ch_q_proj(ch_embedded)
            ch_k = self.ch_k_proj(ch_embedded)
            ch_v = self.ch_v_proj(ch_embedded)
            ch_attn = torch.bmm(ch_q, ch_k.transpose(1, 2)) * self.ch_scale
            ch_attn = self.softmax_ch(ch_attn)  # (B*L, C, C)
            ch_agg = torch.bmm(ch_attn, ch_v)   # (B*L, C, d_embed)
            ch_out = self.ch_out_proj(ch_agg)    # (B*L, C, w²)
            ch_out = ch_out.reshape(B * L, C, w, w)

        else:
            # ── 无 Embedding: Conv2d QKV → Attention(C×C) ──────────────────
            ch_q = self.ch_q_proj(spatial_out)
            ch_k = self.ch_k_proj(spatial_out)
            ch_v = self.ch_v_proj(spatial_out)
            ch_q = ch_q.reshape(B * L, C, w2)
            ch_k = ch_k.reshape(B * L, C, w2)
            ch_v = ch_v.reshape(B * L, C, w2)
            ch_attn = torch.bmm(ch_q, ch_k.transpose(1, 2)) * self.ch_scale
            ch_attn = self.softmax_ch(ch_attn)
            ch_out = torch.bmm(ch_attn, ch_v)  # (B*L, C, w²)
            ch_out = ch_out.reshape(B * L, C, w, w)

        # ══════════════════════════════════════════════════════════════════════
        # Step 5: Conv 融合 + Proj + MLP
        # ══════════════════════════════════════════════════════════════════════
        if self.sc_concat_mode:
            # ── 双路输出模式（内部拼接）────────────────────────────────────────
            # Spatial path: 直接从 spatial attention 输出，不经过 channel attention
            # (B*L, C, w, w) → fusion → (B*L, 2C, 1, 1) → (B, L, 2C)
            spatial_ctx = self.fusion(spatial_out).reshape(B, L, C * 2)
            spatial_ctx = self.proj(spatial_ctx)
            spatial_ctx = spatial_ctx + self.mlp(self.norm2(spatial_ctx))
            spatial_ctx = spatial_ctx.permute(0, 2, 1).reshape(B, C * 2, H, W).contiguous()
            # spatial_ctx: (B, 2C, H, W) — 纯空间局部上下文

            # SC path: 经过 channel attention 后，同样输出 2C
            # (B*L, C, w, w) → fusion_sc → (B*L, 2C, 1, 1) → (B, L, 2C)
            sc_ctx = self.fusion_sc(ch_out).reshape(B, L, C * 2)
            sc_ctx = self.proj_sc(sc_ctx)
            sc_ctx = sc_ctx + self.mlp_sc(self.norm2_sc(sc_ctx))
            sc_ctx = sc_ctx.permute(0, 2, 1).reshape(B, C * 2, H, W).contiguous()
            # sc_ctx: (B, 2C, H, W) — 空间-通道上下文

            # 内部拼接: (B, 4C, H, W)
            return torch.cat([spatial_ctx, sc_ctx], dim=1)
        else:
            # ── 原始行为：内部融合 ────────────────────────────────────────────
            # Conv: (B*L, C, w, w) → (B*L, 2C, 1, 1) → (B, L, 2C)
            x = self.fusion(ch_out).reshape(B, L, C * 2)

            # Linear proj
            x = self.proj(x)

            # 残差 MLP
            x = x + self.mlp(self.norm2(x))

            # 恢复空间形状: (B, L, 2C) → (B, 2C, H, W)
            x = x.permute(0, 2, 1).reshape(B, C * 2, H, W).contiguous()

            return x