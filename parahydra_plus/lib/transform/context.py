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




class LinearGlobalIntraContext(nn.Module):
    """_summary_
    LinearGlobalIntraContext类实现了切片内部的全局上下文模块g_gc_intra，用来提取y_<i>中非锚点部分与锚点部分的全局相关性
    """
    def __init__(
            self,
            dim=32,
            num_heads=2) -> None:
        """_summary_
        1. __init__ 方法的整体功能
        __init__ 方法是LinearGlobalIntraContext类的初始化构造函数，用于初始化LinearGlobalIntraContext类的各参数与层结构。
        self.dim：输入特征图的通道数
        self.num_heads：使用的注意力头的数量
        self.keys：一个顺序层容器，包含两个卷积层（其中第二层进行分组卷积），用于将输入特征映射为K，输入通道数为dim，输出通道数为dim
        self.queries：一个顺序层容器，包含两个卷积层（其中第二层进行分组卷积），用于将输入特征映射为Q，输入通道数为dim，输出通道数为dim
        self.values：一个顺序层容器，包含两个卷积层（其中第二层进行分组卷积），用于将输入特征映射为V，输入通道数为dim，输出通道数为dim
        self.reprojection：一个卷积层，用于将多头注意力的输出映射为融合输出特征，输入通道数为dim，输出通道数为dim * 2
        self.mlp：一个顺序层容器，包含三个卷积层，用于对融合输出特征进行非线性变换，输入通道数为dim * 2，输出通道数为dim * 2
       2. __init__ 方法的参数
        dim : 输入特征图的通道数,默认为32
        num_heads : 使用的注意力头的数量，默认为2
        """
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.keys = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim)
        )
        self.queries = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim)
        )
        self.values = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim)
        )
        self.reprojection = nn.Conv2d(dim, dim * 2, kernel_size=5, stride=1, padding=2)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim * 2, dim * 4, kernel_size=1, stride=1),
            nn.GELU(),
            nn.Conv2d(dim * 4, dim * 4, kernel_size=3, stride=1, padding=1, groups=dim * 4),
            nn.GELU(),
            nn.Conv2d(dim * 4, dim * 2, kernel_size=1, stride=1)
        )

    def forward(self, x1, x2):
        """_summary_
        整体逻辑概述：
        传入参数：x1，x2维度均为(B, C, H, W)，分别表示y_<i-1>的所有特征和y_<i>的锚点部分的特征
        返回值：attention + self.mlp(attention)维度为(B, C * 2, H, W)，表示y_<i>的切片内部的全局上下文信息
        """
        B, C, H, W = x1.shape#获取y_<i-1>的维度信息
        x1_ac = ckbd_anchor(x1)#提取y_<i-1>的锚点部分的特征
        #x1_ac的维度为(B, C, H, W)
        x1_na = ckbd_nonanchor(x1)#提取y_<i-1>的非锚点部分的特征
        #x1_na的维度为(B, C, H, W)
        queries = ckbd_nonanchor_sequeeze(self.queries(x1_na)).reshape(B, self.dim, H * W//2)
        #先将x1_na映射为Q，再将Q中的非锚点部分提取出来
        #由self.queries(x1_na)卷积层的定义可知，x1_na的维度为(B, C, H, W)，self.queries(x1_na)的维度为(B, C, H, W)
        #提取出的非锚点部分的维度为(B, C, H, W//2)，再将其维度调整为(B, C, H*W//2)
        keys = ckbd_anchor_sequeeze(self.keys(x1_ac)).reshape(B, self.dim, H * W//2)
        #先将x1_ac映射为K，再将K中的锚点部分提取出来
        #由self.keys(x1_ac)卷积层的定义可知，x1_ac的维度为(B, C, H, W)，self.keys(x1_ac)的维度为(B, C, H, W)
        #提取出的锚点部分的维度为(B, C, H, W//2)，再将其维度调整为(B, C, H*W//2)
        values = ckbd_anchor_sequeeze(self.values(x2)).reshape(B, self.dim, H * W//2)
        #先将x2映射为V，再将V中的锚点部分提取出来
        #由self.values(x2)卷积层的定义可知，x2的维度为(B, C, H, W)，self.values(x2)的维度为(B, C, H, W)
        #提取出的锚点部分的维度为(B, C, H, W//2)，再将其维度调整为(B, C, H*W//2)
        head_dim = self.dim // self.num_heads #计算每一个注意力头的维度

        attended_values = [] #用于存储每一个注意力头的注意力值
        for i in range(self.num_heads):
            key = F.softmax(keys[:, i * head_dim: (i + 1) * head_dim, :], dim=2)#提取出第i个注意力头的K，在第二维进行softmax操作
            #key的维度为(B, head_dim, H*W//2)
            query = F.softmax(queries[:, i * head_dim: (i + 1) * head_dim, :], dim=1) #提取出第i个注意力头的Q，在第一维进行softmax操作
            #query的维度为(B, head_dim, H*W//2)
            value = values[:, i * head_dim: (i + 1) * head_dim, :] #提取出第i个注意力头的V
            #value的维度为(B, head_dim, H*W//2)
            key = ckbd_anchor_unsequeeze(key.reshape(B, head_dim, H, W //2)).reshape(B, head_dim, H * W)#对于key中的非锚点部分进行解压缩零填充
            value = ckbd_anchor_unsequeeze(value.reshape(B, head_dim, H, W //2)).reshape(B, head_dim, H * W)#对于value中的非锚点部分进行解压缩零填充
            query = ckbd_nonanchor_unsequeeze(query.reshape(B, head_dim, H, W //2)).reshape(B, head_dim, H * W)#对于query中的锚点部分进行解压缩零填充
            #key，value，query的维度均变为(B, head_dim, H*W)
            context = key @ value.transpose(1, 2).contiguous()#计算key和value的矩阵乘积
            #context的维度为（B，head_dim，head_dim）
            attended_value = (context.transpose(1, 2).contiguous() @ query).reshape(B, head_dim, H, W)#计算context和query的矩阵乘积
            #attended_value的维度为(B, head_dim, H, W)
            """
            e.g. 为什么key在第二维进行softmax操作，query在第一维进行softmax操作
            这里为了将片内全局上下文的复杂度将为线性，引入了高效注意力计算，其详细公式证明见MLIC++论文，以下仅进行简述：
            我们将通道数head_dim记为行，将特征的尺寸H*W记为列，那么对于key和value(先无视B)，我们可以将其看作是一个head_dim * H*W的矩阵。
            对于key，softmax之后，每一行的和为1。
            对于query，softmax之后，每一列的和为1
            因此，query @ key_T的结果是一个head_dim * head_dim的矩阵，每一行的和为1
            二者的这个性质，即使不直接进行显示的计算，也可以通过矩阵乘法的性质得到。
            因此，为了线性的复杂度，我们进行context = key @ value.transpose(1, 2)，再进行attended_value = context @ query
            """
            attended_values.append(attended_value) #将此注意力头的注意力值添加到attended_values中

        aggregated_values = torch.cat(attended_values, dim=1) #将所有注意力头的注意力值拼接
        #aggregated_values的维度为(B, C, H, W)
        attention = self.reprojection(aggregated_values) #将拼接后的注意力值映射为输出特征
        #attention的维度为(B, C * 2, H, W)

        return attention + self.mlp(attention) #将attention与经过MLP的attention相加，得到最终的输出特征
        #返回的attention的维度为(B, C * 2, H, W)

class LinearGlobalInterContext(nn.Module):
    """_summary_
    LinearGlobalInterContext类实现了切片间的全局上下文模块g_gc_inter，y_<i中同一位置的符号被用作当前切片符号的近似值
    """
    def __init__(
            self,
            dim=32,
            out_dim=64,
            num_heads=2) -> None:
        """_summary_
        1. __init__ 方法的整体功能
        __init__ 方法是LinearGlobalInterContext类的初始化构造函数，用于初始化LinearGlobalInterContext类的各参数与层结构。
        self.dim：输入特征图的通道数
        self.num_heads：使用的注意力头的数量
        self.keys：一个顺序层容器，包含两个卷积层（其中第二层进行分组卷积），用于将输入特征映射为K，输入通道数为dim，输出通道数为dim
        self.queries：一个顺序层容器，包含两个卷积层（其中第二层进行分组卷积），用于将输入特征映射为Q，输入通道数为dim，输出通道数为dim
        self.values：一个顺序层容器，包含两个卷积层（其中第二层进行分组卷积），用于将输入特征映射为V，输入通道数为dim，输出通道数为dim
        self.reprojection：一个卷积层，用于将多头注意力的输出映射为融合输出特征，输入通道数为dim，输出通道数为out_dim * 3 // 2
        self.mlp：一个顺序层容器，包含三个卷积层，用于对融合输出特征进行非线性变换，输入通道数为out_dim * 3 // 2，输出通道数为out_dim
        self.skip：一个卷积层，用于将输入特征映射为输出特征，输入通道数为out_dim * 3 // 2，输出通道数为out_dim
       2. __init__ 方法的参数
        dim : 输入特征图的通道数,默认为32
        out_dim : 输出特征图的通道数,默认为64
        num_heads : 使用的注意力头的数量，默认为2
        """
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.keys = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim)
        )
        self.queries = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim)
        )
        self.values = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim)
        )
        self.reprojection = nn.Conv2d(dim, out_dim * 3 // 2, kernel_size=5, stride=1, padding=2)
        self.mlp = nn.Sequential(
            nn.Conv2d(out_dim * 3 // 2, out_dim * 2, kernel_size=1, stride=1),
            nn.GELU(),
            nn.Conv2d(out_dim * 2, out_dim * 2, kernel_size=3, stride=1, padding=1, groups=out_dim * 2),
            nn.GELU(),
            nn.Conv2d(out_dim * 2, out_dim, kernel_size=1, stride=1)
        )
        self.skip = nn.Conv2d(out_dim * 3 // 2, out_dim, kernel_size=1, stride=1, padding=0)

    def forward(self, x1):
        """_summary_
        整体逻辑概述：
        传入参数：x1维度均为(B, C, H, W)，分别表示y_<i的所有特征
        返回值：self.skip(attention) + self.mlp(attention)维度为(B, out_dim, H, W)，表示y_<i>的切片间的全局上下文信息
        """
        B, C, H, W = x1.shape #获取y_<i的维度信息
        queries = self.queries(x1).reshape(B, self.dim, H * W) #将x1映射为Q，再将Q的维度调整为(B, C, H*W)
        #queries的维度为(B, C, H*W)
        keys = self.keys(x1).reshape(B, self.dim, H * W)#将x1映射为K，再将K的维度调整为(B, C, H*W)
        #keys的维度为(B, C, H*W)
        values = self.values(x1).reshape(B, self.dim, H * W)#将x1映射为V，再将V的维度调整为(B, C, H*W)
        #values的维度为(B, C, H*W)
        head_dim = self.dim // self.num_heads#计算每一个注意力头的维度

        attended_values = []#用于存储每一个注意力头的注意力值
        for i in range(self.num_heads):
            key = F.softmax(keys[:, i * head_dim: (i + 1) * head_dim, :], dim=2)#提取出第i个注意力头的K，在第二维进行softmax操作
            query = F.softmax(queries[:, i * head_dim: (i + 1) * head_dim, :], dim=1)#提取出第i个注意力头的Q，在第一维进行softmax操作
            value = values[:, i * head_dim: (i + 1) * head_dim, :]#提取出第i个注意力头的V
            #key，value，query的维度均为(B, head_dim, H*W)
            context = key @ value.transpose(1, 2).contiguous()#计算key和value的矩阵乘积
            #context的维度为（B，head_dim，head_dim）
            attended_value = (context.transpose(1, 2).contiguous() @ query).reshape(B, head_dim, H, W)#计算context和query的矩阵乘积
            #attended_value的维度为(B, head_dim, H, W)
            attended_values.append(attended_value)#将此注意力头的注意力值添加到attended_values中

        aggregated_values = torch.cat(attended_values, dim=1)#将所有注意力头的注意力值拼接
        attention = self.reprojection(aggregated_values)#将拼接后的注意力值映射为输出特征

        return self.skip(attention) + self.mlp(attention)#将attention与经过MLP的attention相加，得到最终的输出特征
        #返回的attention的维度为(B, out_dim, H, W)



class Parallax_LinearGlobalContext(nn.Module):
    """_summary_
    Parallax_LinearGlobalContext类借助视差通道上下文（Parallax_ChannelContext），实现了切片内部的全局上下文模块g_gc_intra，用来提取y_<i>中非锚点部分与锚点部分的全局相关性
    """
    def __init__(
            self,
            dim=32,
            num_heads=2,
            scale_factor = 24,  num_RDB = 4 , growth_rate = 4, num_conv_RDB = 4,
            num_conv_SK = 4 , ratio: int = 16, d_min: int = 32) -> None:
        """_summary_
        1. __init__ 方法的整体功能
        __init__ 方法是Parallax_ChannelContext类的初始化构造函数，用于初始化Parallax_ChannelContext类的各参数与层结构。
        self.dim：输入特征图的通道数
        self.num_heads：使用的注意力头的数量
        self.keys：一个顺序层容器，包含两个卷积层（其中第二层进行分组卷积），用于将输入特征映射为K，输入通道数为dim，输出通道数为dim
        self.parallax_channel：一个视差通道上下文模块，用于提取利用将y_<i-1的特征融合到y_<i-1>中
        self.queries：一个顺序层容器，包含两个卷积层（其中第二层进行分组卷积），用于将输入特征映射为Q，输入通道数为dim，输出通道数为dim
        self.values：一个顺序层容器，包含两个卷积层（其中第二层进行分组卷积），用于将输入特征映射为V，输入通道数为dim，输出通道数为dim
        self.reprojection：一个卷积层，用于将多头注意力的输出映射为融合输出特征，输入通道数为dim，输出通道数为dim * 2
        self.mlp：一个顺序层容器，包含三个卷积层，用于对融合输出特征进行非线性变换，输入通道数为dim * 2，输出通道数为dim * 2
       2. __init__ 方法的参数
        dim : 输入特征图的通道数,默认为32
        num_heads : 使用的注意力头的数量，默认为2
        scale_factor,  num_RDB , growth_rate, num_conv_RDB, num_conv_SK,ratio，d_min为Parallax_ChannelContext所需的参数
        """
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.scale_factor = scale_factor

        self.keys = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim)
        )
        self.queries = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim)
        )
        self.values = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim)
        )
        self.reprojection = nn.Conv2d(dim, dim * 2, kernel_size=5, stride=1, padding=2)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim * 2, dim * 4, kernel_size=1, stride=1),
            nn.GELU(),
            nn.Conv2d(dim * 4, dim * 4, kernel_size=3, stride=1, padding=1, groups=dim * 4),    #* DWConv3x3, 深度可分离卷积
            nn.GELU(),
            nn.Conv2d(dim * 4, dim * 2, kernel_size=1, stride=1)
        )   #* 这个self.mlp 就是MLIC论文中提到的DepthRB

    def forward(self, x1, x2):
        """_summary_
        整体逻辑概述：
        传入参数：
        x1维度为(B, C, H, W)，表示y_<i的所有信息提取得到的通道上下文信息
        x2维度为(B, C, H, W), 表示: y_<i>的锚点部分的特征
        返回值：attention + self.mlp(attention)维度为(B, C * 2, H, W)，表示y_<i>的切片内部的全局上下文信息
        """
        # x1 = self.parallax_channel(x1)
        #* 经过视差通道上下文之后，得到x1: (B, C, H, W)
        #* 这里的x1是将y_<i-1的特征融合到y_<i-1>中得到的新的y_<i-1>的特征
        B, C, H, W = x1.shape#获取y_<i-1>的维度信息
        x1_ac = ckbd_anchor(x1)#提取y_<i-1>的锚点部分的特征
        #x1_ac的维度为(B, C, H, W)
        x1_na = ckbd_nonanchor(x1)#提取y_<i-1>的非锚点部分的特征
        #x1_na的维度为(B, C, H, W)
        queries = ckbd_nonanchor_sequeeze(self.queries(x1_na)).reshape(B, self.dim, H * W//2)
        #先将x1_na映射为Q，再将Q中的非锚点部分提取出来
        #由self.queries(x1_na)卷积层的定义可知，x1_na的维度为(B, C, H, W)，self.queries(x1_na)的维度为(B, C, H, W)
        #提取出的非锚点部分的维度为(B, C, H, W//2)，再将其维度调整为(B, C, H*W//2)
        keys = ckbd_anchor_sequeeze(self.keys(x1_ac)).reshape(B, self.dim, H * W//2)
        #先将x1_ac映射为K，再将K中的锚点部分提取出来
        #由self.keys(x1_ac)卷积层的定义可知，x1_ac的维度为(B, C, H, W)，self.keys(x1_ac)的维度为(B, C, H, W)
        #提取出的锚点部分的维度为(B, C, H, W//2)，再将其维度调整为(B, C, H*W//2)
        values = ckbd_anchor_sequeeze(self.values(x2)).reshape(B, self.dim, H * W//2)
        #先将x2映射为V，再将V中的锚点部分提取出来
        #由self.values(x2)卷积层的定义可知，x2的维度为(B, C, H, W)，self.values(x2)的维度为(B, C, H, W)
        #提取出的锚点部分的维度为(B, C, H, W//2)，再将其维度调整为(B, C, H*W//2)
        head_dim = self.dim // self.num_heads #计算每一个注意力头的维度

        attended_values = [] #用于存储每一个注意力头的注意力值
        for i in range(self.num_heads):
            key = F.softmax(keys[:, i * head_dim: (i + 1) * head_dim, :], dim=2)#提取出第i个注意力头的K，在第二维进行softmax操作
            #key的维度为(B, head_dim, H*W//2)
            query = F.softmax(queries[:, i * head_dim: (i + 1) * head_dim, :], dim=1) #提取出第i个注意力头的Q，在第一维进行softmax操作
            #query的维度为(B, head_dim, H*W//2)
            value = values[:, i * head_dim: (i + 1) * head_dim, :] #提取出第i个注意力头的V
            #value的维度为(B, head_dim, H*W//2)
            key = ckbd_anchor_unsequeeze(key.reshape(B, head_dim, H, W //2)).reshape(B, head_dim, H * W)#对于key中的非锚点部分进行解压缩零填充
            value = ckbd_anchor_unsequeeze(value.reshape(B, head_dim, H, W //2)).reshape(B, head_dim, H * W)#对于value中的非锚点部分进行解压缩零填充
            query = ckbd_nonanchor_unsequeeze(query.reshape(B, head_dim, H, W //2)).reshape(B, head_dim, H * W)#对于query中的锚点部分进行解压缩零填充
            #key，value，query的维度均变为(B, head_dim, H*W)
            context = key @ value.transpose(1, 2).contiguous()#计算key和value的矩阵乘积
            #context的维度为（B，head_dim，head_dim）
            attended_value = (context.transpose(1, 2).contiguous() @ query).reshape(B, head_dim, H, W)#计算context和query的矩阵乘积
            #attended_value的维度为(B, head_dim, H, W)
            """
            e.g. 为什么key在第二维进行softmax操作，query在第一维进行softmax操作
            这里为了将片内全局上下文的复杂度将为线性，引入了高效注意力计算，其详细公式证明见MLIC++论文，以下仅进行简述：
            我们将通道数head_dim记为行，将特征的尺寸H*W记为列，那么对于key和value(先无视B)，我们可以将其看作是一个head_dim * H*W的矩阵。
            对于key，softmax之后，每一行的和为1。
            对于query，softmax之后，每一列的和为1
            因此，query @ key_T的结果是一个head_dim * head_dim的矩阵，每一行的和为1
            二者的这个性质，即使不直接进行显示的计算，也可以通过矩阵乘法的性质得到。
            因此，为了线性的复杂度，我们进行context = key @ value.transpose(1, 2)，再进行attended_value = context @ query
            """
            attended_values.append(attended_value) #将此注意力头的注意力值添加到attended_values中

        aggregated_values = torch.cat(attended_values, dim=1) #将所有注意力头的注意力值拼接
        #aggregated_values的维度为(B, C, H, W)
        attention = self.reprojection(aggregated_values) #将拼接后的注意力值映射为输出特征
        #attention的维度为(B, C * 2, H, W)

        return attention + self.mlp(attention) #将attention与经过MLP的attention相加，得到最终的输出特征
        #返回的attention的维度为(B, C * 2, H, W)


