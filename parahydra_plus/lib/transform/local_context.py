import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_
#from einops import rearrange
from lib.layers import MLP, build_position_index
from lib.layers import conv, deconv
from lib.ckbd import *
from lib.parallax import * 
from lib.utils import *
from compressai.layers import ResidualBlock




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
        self.proj = nn.Linear(dim, dim)
        self.mlp = MLP(in_dim=dim, hidden_dim=int(dim * mlp_ratio), out_dim=dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.register_buffer("relative_position_index", build_position_index((window_size, window_size)))
        #* relative_position_index 维度为: (window_size*window_size , window_size*window_size)
        #* relative_position_index[i*Ww + j][m*Ww + n] = (i-m + Wh-1) * 2*Ww-1 + (j-n + Ww-1)
        self.attn_mask = None
        self.fusion = nn.Conv2d(dim, dim, kernel_size=window_size)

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
        x = self.fusion(x).reshape(B, L, C)
        #将x通过卷积层进行特征融合，由于卷积核的大小为window_size，输出通道数为C ，self.fusion(x)的维度为(B * L, C ,1,1)
        #再将其维度调整为(B, L, C )
        x = self.proj(x)
        #将x通过线性变换层映射为输出特征，输入通道数为C ，输出通道数为C 
        #x的维度为(B, L, C )
        x = x + self.mlp(self.norm2(x))
        #对x进行LayerNorm归一化，通道数为C ，再通过MLP进行非线性变换，最后与x相加
        #x的维度为(B, L, C )
        x = x.permute(0, 2, 1).reshape(B, C, H, W).contiguous()
        #将x的维度调整为(B, C , H, W)
        return x



class Parallax_LocalContext(nn.Module):
    """_summary_
    Parallax_LocalContext类借助LocalContext类，通过将不同窗口大小的局部特征进行融合，实现了基于视差注意力的局部空间上下文模块
    """
    def __init__(self,
                 dim=32,
                 mlp_ratio=2.,
                 num_heads=2,
                 qkv_bias=True,
                 qk_scale=None,
                 scale_factor = 24, para_factor = 10, num_RDB = 4 , growth_rate = 4, num_conv_RDB = 4,
                 num_conv_SK = 4 , ratio = 16, d_min = 32, CA_ratio = 16
                ) -> None:
        """_summary_
        1. __init__ 方法的整体功能
        __init__ 方法是Parallax_LocalContext类的初始化构造函数，用于初始化Parallax_LocalContext类的各参数与层结构。
        self.local_context1：一个LocalContext类，用于生成窗口大小为3的局部特征
        self.local_context2：一个LocalContext类，用于生成窗口大小为5的局部特征
        self.local_context3：一个LocalContext类，用于生成窗口大小为7的局部特征
        self.scale_factor：用于缩放V的权重
        self.deep_feature：一个RDG类，用于提取深层特征
        self.refine：一个RDG类，用于对融合特征进行细化
        self.parallax_module：一个MultiParallax类，用于生成视差特征
        self.fusion：用于将局部窗口的特征融合为一个特征

        2. __init__ 方法的参数
        dim，window_size，mlp_ratio，num_heads，qkv_bias，qk_scale均为LocalContext类的参数
        scale_factor：用于缩放V的权重
        num_RDB：RDB的数量
        growth_rate：RDB的增长率
        num_conv_RDB：RDB中的卷积层数
        num_conv_SK：SK中的卷积层数
        ratio：SK中用于计算中间层通道数的比例
        d_min：SK中中间层通道数的最小值
        """
        super().__init__()
        self.local_context1 = LocalContext(dim=dim,window_size=3,mlp_ratio=mlp_ratio, num_heads=num_heads,qkv_bias = qkv_bias, qk_scale = qk_scale)
        self.local_context2 = LocalContext(dim=dim,window_size=5,mlp_ratio=mlp_ratio, num_heads=num_heads,qkv_bias = qkv_bias, qk_scale = qk_scale)
        self.local_context3 = LocalContext(dim=dim,window_size=7,mlp_ratio=mlp_ratio, num_heads=num_heads,qkv_bias = qkv_bias, qk_scale = qk_scale)
        self.scale_factor = scale_factor
        self.deep_feature = RDG(in_dim = dim, out_dim = dim, num_conv = num_conv_RDB, growth_rate =  growth_rate, num_RDB = num_RDB)
        # self.refine = RDG(in_dim = 2 * dim, out_dim = dim, num_conv = num_conv_RDB, growth_rate =  growth_rate, num_RDB = num_RDB)

        self.parallax_module  = MultiParallax(channels= dim,  num_conv = num_conv_SK, ratio = ratio , d_min = d_min , para_factor = para_factor)

        
        self.fusion = nn.Sequential(
            CALayer(dim * 2, CA_ratio = CA_ratio),
            nn.Conv2d(dim * 2, dim, kernel_size=1, stride=1, padding=0, bias=True)
        )
    def update_resolution(self, H, W, device, mask=None):
        """_summary_
        update_resolution方法用于根据输入特征更新特征的维度信息，以及生成注意力掩码
        详细实现逻辑请参考LocalContext类的update_resolution方法
        """
        self.local_context1.update_resolution(H=H,W=W,device=device, mask = mask)
        self.local_context2.update_resolution(H=H,W=W,device=device, mask = mask)
        self.local_context3.update_resolution(H=H,W=W,device=device, mask = mask)
    
    def forward(self,x):


        B, C, H, W = x.shape #* 输入特征的维度为(B, C, H, W)
        self.update_resolution(H, W, x.device)#更新特征的维度信息，以及生成注意力掩码
        x1 = self.local_context1(x)
        x2 = self.local_context2(x)
        x3 = self.local_context3(x)
        #生成不同窗口大小的局部特征
        #x1，x2，x3的维度均为(B, C, H, W)
        x_tot = torch.cat([x1,x2,x3], dim = 0)#将x1，x2，x3在第一维拼接
        #x_tot的维度为(3 * B, C, H, W)
        rb_x = self.deep_feature(x_tot)
        #rb_x: (3*B, C, H, W)  
        rb_x_list = rb_x.chunk(3, dim=0)
        #rb_x_list中每个元素的维度为(B, C, H, W)
        x_median = rb_x_list[1]
        #x_median的维度为(B, C, H, W)
        other_rb = [rb_x_list[0], rb_x_list[2]]  #window_size = 3, 7
        V_list=[]
        ParaMap_list = []
        for idx in range(2):

            oth_rb = other_rb[idx]
            v_left_hor, hor_leftT  = self.parallax_module(x_left= x_median , x_right=oth_rb)
            #v_left_hor的维度为(B, 1, H, W)
            #hor_leftT的维度为(B, C, H, W)
            V_list.append(v_left_hor)
            ParaMap_list.append(hor_leftT)


        #V_list中每个元素的维度为(B, 1, H, W),共有两个元素
        V_list = torch.cat(V_list,dim=1) 
        V_list = V_list * self.scale_factor
        V_list = nn.functional.softmax(V_list,dim=1).permute(1,0,2,3).contiguous()        
        aggeregate_rb = torch.zeros_like(ParaMap_list[0])
        #aggeregate_rb是维度为(B, C, H, W)的全零张量
        for idxx, ParaMap in enumerate(ParaMap_list):
            tmp_V =  V_list [idxx].unsqueeze(1).repeat(1, C, 1, 1)
            aggeregate_rb = aggeregate_rb + tmp_V * ParaMap
            #tmp_V的维度为(B, C, H, W)
            #aggeregate_rb的维度为(B, C, H, W)
            del tmp_V
        #A_other_slice_to_current = self.fusion(torch.cat([x_median, aggeregate_rb], dim=1))   
        #A_other_slice_to_current的维度为(B, C, H, W)  
        compact = x_median + self.fusion(torch.cat([ x_median,aggeregate_rb], dim=1))
        #compact的维度为(B, C, H, W)
        return compact 






class Multiple_LocalContext(nn.Module):
    """_summary_
    Multiple_LocalContext类借助LocalContext类，通过将不同窗口大小的局部特征进行融合，实现了基于视差注意力的局部空间上下文模块
    """
    def __init__(self,
                 dim=32,
                 mlp_ratio=2.,
                 num_heads=2,
                 qkv_bias=True,
                 qk_scale=None,
                 scale_factor = 24, para_factor = 10, num_RDB = 4 , growth_rate = 4, num_conv_RDB = 4,
                 num_conv_SK = 4 , ratio = 16, d_min = 32, CA_ratio = 16
                ) -> None:
        """_summary_
        1. __init__ 方法的整体功能
        __init__ 方法是Parallax_LocalContext类的初始化构造函数，用于初始化Parallax_LocalContext类的各参数与层结构。
        self.local_context1：一个LocalContext类，用于生成窗口大小为3的局部特征
        self.local_context2：一个LocalContext类，用于生成窗口大小为5的局部特征
        self.local_context3：一个LocalContext类，用于生成窗口大小为7的局部特征
        self.scale_factor：用于缩放V的权重
        self.deep_feature：一个RDG类，用于提取深层特征
        self.refine：一个RDG类，用于对融合特征进行细化
        self.parallax_module：一个MultiParallax类，用于生成视差特征
        self.fusion：用于将局部窗口的特征融合为一个特征

        2. __init__ 方法的参数
        dim，window_size，mlp_ratio，num_heads，qkv_bias，qk_scale均为LocalContext类的参数
        scale_factor：用于缩放V的权重
        num_RDB：RDB的数量
        growth_rate：RDB的增长率
        num_conv_RDB：RDB中的卷积层数
        num_conv_SK：SK中的卷积层数
        ratio：SK中用于计算中间层通道数的比例
        d_min：SK中中间层通道数的最小值
        """
        super().__init__()
        self.local_context1 = LocalContext(dim=dim,window_size=3,mlp_ratio=mlp_ratio, num_heads=num_heads,qkv_bias = qkv_bias, qk_scale = qk_scale)
        self.local_context2 = LocalContext(dim=dim,window_size=5,mlp_ratio=mlp_ratio, num_heads=num_heads,qkv_bias = qkv_bias, qk_scale = qk_scale)
        self.local_context3 = LocalContext(dim=dim,window_size=7,mlp_ratio=mlp_ratio, num_heads=num_heads,qkv_bias = qkv_bias, qk_scale = qk_scale)


        
        self.fusion = nn.Sequential(
            CALayer(dim * 3, CA_ratio = CA_ratio),
            nn.Conv2d(dim * 3, dim, kernel_size=1, stride=1, padding=0, bias=True)
        )
        
    def update_resolution(self, H, W, device, mask=None):
        """_summary_
        update_resolution方法用于根据输入特征更新特征的维度信息，以及生成注意力掩码
        详细实现逻辑请参考LocalContext类的update_resolution方法
        """
        self.local_context1.update_resolution(H=H,W=W,device=device, mask = mask)
        self.local_context2.update_resolution(H=H,W=W,device=device, mask = mask)
        self.local_context3.update_resolution(H=H,W=W,device=device, mask = mask)
    
    def forward(self,x):


        B, C, H, W = x.shape #* 输入特征的维度为(B, C, H, W)
        self.update_resolution(H, W, x.device)#更新特征的维度信息，以及生成注意力掩码
        x1 = self.local_context1(x)
        x2 = self.local_context2(x)
        x3 = self.local_context3(x)

        compact = self.fusion(torch.cat([x1, x2, x3], dim=1))
        #compact的维度为(B, C, H, W)
        return compact 
