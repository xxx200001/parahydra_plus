import os
import torch
import torch.nn as nn
from torch.nn import functional as F
from einops import rearrange
from torch.utils.cpp_extension import load
from compressai.registry import register_model
from compressai.models import Elic2022Official
from compressai.entropy_models import EntropyBottleneck
from compressai.latent_codecs import (
    ChannelGroupsLatentCodec,
    CheckerboardLatentCodec,
    GaussianConditionalLatentCodec,
    HyperLatentCodec,
    HyperpriorLatentCodec,
)
from compressai.layers import (
    CheckerboardMaskedConv2d,
    conv1x1,
    conv3x3,
    sequential_channel_ramp,
)


def load_biwkv4():
    """
    *summary*
    动态编译并加载 BiWKV4 CUDA 扩展算子，用于实现双向 WKV 线性注意力计算。

    整体功能介绍
    该函数负责在运行时编译并加载 Vision-RWKV 项目中的 BiWKV4 CUDA 扩展算子。
    该算子实现了一种高效的双向 WKV（Weighted Key-Value）线性注意力机制，
    通常用于替代标准自注意力，以降低时间复杂度并减少显存占用。

    在传统 Transformer 中，自注意力计算复杂度通常为 O(T^2)，
    而 RWKV 系列方法通过递推形式将复杂度降低为 O(T)，
    同时仍然能够捕获长程依赖。BiWKV4 是该思想的一个双向版本，
    可以同时建模正向和反向上下文，因此特别适合视觉序列（例如 H×W token 序列）。

    该函数通过 torch.utils.cpp_extension.load 动态编译 CUDA/C++ 源码，
    将其注册为 PyTorch 自定义算子 torch.ops.biwkv4。
    编译完成后，Python 代码即可直接调用该算子的 forward 与 backward 接口。

    需要注意：
    - 该函数通常只在程序初始化时调用一次。
    - 编译过程依赖当前 GPU 架构以及本地 CUDA 工具链。
    - 编译完成后会生成缓存文件，下次运行可直接复用。

    执行逻辑
    - 获取当前 Python 文件所在目录路径。
    - 构造 CUDA/C++ 源码文件的完整路径。
    - 调用 torch.utils.cpp_extension.load 进行 JIT 编译与加载。
    - 设置 CUDA 编译优化参数（寄存器数量、fast_math、优化等级等）。
    - 返回编译后的 CUDA 扩展模块对象。

    参数分析 (Args)
    - 无输入参数。

    返回值 (Returns)
    - biwkv4_cuda: Python 模块对象，表示加载后的 CUDA 扩展；
      其中注册了 torch.ops.biwkv4.forward 与 torch.ops.biwkv4.backward 两个算子接口。

    变量维度分析
    - current_file_dir: str，当前 Python 文件所在目录路径。
    - sources: list[str]，包含两个源码路径：
      - biwkv4_op_new.cpp：PyTorch C++ 接口封装。
      - biwkv4_cuda_new.cu：CUDA 核函数实现。
    - extra_cuda_cflags: list[str]，CUDA 编译器优化参数列表。

    举例
    - 若当前文件路径为：
        /home/user/project/models/rwkv/biwkv.py
      则 current_file_dir 为：
        /home/user/project/models/rwkv

    - 编译过程中会加载：
        cuda/biwkv4_op_new.cpp
        cuda/biwkv4_cuda_new.cu

    - 编译完成后即可在 Python 中调用：
        torch.ops.biwkv4.forward(...)
        torch.ops.biwkv4.backward(...)
    """
    # Bi-directional WKV version 4, a form of linear attention  #* 注释说明: BiWKV4 是 RWKV 系列中的双向 WKV 线性注意力实现
    # from Vision-RWKV, https://github.com/OpenGVLab/Vision-RWKV  #* 注释说明: 算子实现来源于 Vision-RWKV 项目
    # commit dee3bbe: [add] update new version of cuda code, avoid hard code of T_MAX  #* 注释说明: 该版本 CUDA 代码更新避免了对最大序列长度 T_MAX 的硬编码限制

    current_file_dir = os.path.dirname(os.path.abspath(__file__))  
    # current_file_dir表示: 当前 Python 文件所在目录路径；维度为: 字符串路径(str)
    # os.path.abspath(__file__) → 获取当前文件绝对路径
    # os.path.dirname(...) → 提取目录部分
    #* 示例: "/home/user/project/models/rwkv"

    biwkv4_cuda = load(
        name="biwkv4",  
        # name表示: 编译后注册到 PyTorch 的扩展模块名称；维度为: 字符串
        #! 该名称会对应 torch.ops.biwkv4 命名空间

        sources=[
            os.path.join(current_file_dir, "cuda/biwkv4_op_new.cpp"),
            os.path.join(current_file_dir, "cuda/biwkv4_cuda_new.cu"),
        ],
        # sources表示: CUDA 扩展源码列表；维度为: list[str]
        #* 第一个文件: biwkv4_op_new.cpp
        #   - 作用: PyTorch C++ 扩展接口封装
        #   - 定义 forward/backward API 并注册到 torch.ops
        #
        #* 第二个文件: biwkv4_cuda_new.cu
        #   - 作用: CUDA kernel 实现
        #   - 实现 BiWKV4 的核心递推/并行计算逻辑

        verbose=True,
        # verbose表示: 是否输出编译日志；维度为: bool
        #* True 时会打印 nvcc 编译信息，便于调试 CUDA 编译问题

        extra_cuda_cflags=[
            "-res-usage",
            #* 打印寄存器使用信息，便于 CUDA kernel 调优

            "--maxrregcount 60",
            #* 限制 CUDA kernel 使用的最大寄存器数量
            #! 过多寄存器会降低 GPU occupancy，因此这里限制为 60

            "--use_fast_math",
            #* 启用 CUDA fast math
            #! 使用更快但略低精度的数学实现，例如 __expf

            "-O3",
            #* 编译优化等级 O3（最高优化）

            "-Xptxas -O3",
            #* 对 PTX 汇编阶段再启用 O3 优化

            "-gencode arch=compute_86,code=sm_86",
            #* 指定 GPU 架构
            #! compute_86 / sm_86 对应 NVIDIA Ampere 架构（如 RTX30 系列）
        ],
    )   
    # biwkv4_cuda表示: 编译并加载后的 CUDA 扩展模块；类型为: Python module
    #! torch.utils.cpp_extension.load:
    #   - 自动调用 nvcc 编译 CUDA 源码
    #   - 将结果缓存到 ~/.cache/torch_extensions
    #   - 自动加载为 Python 模块

    #* 加载RWKV的cuda源码

    return biwkv4_cuda  
    # 返回值表示: 已加载的 CUDA 扩展模块对象
    #* 后续代码可通过 torch.ops.biwkv4.forward / backward 调用其算子


class BiWKV4(torch.autograd.Function):
    """
    *summary*
    自定义 BiWKV4 自动求导算子，封装前向与反向的底层双向 WKV CUDA/算子调用。


    参数分析 (Args)
    - forward:
      - ctx: torch.autograd.function.FunctionCtx，PyTorch 自动求导上下文对象；用于保存中间量。
      - w: torch.Tensor，逐通道衰减或权重参数；通常形状为 (C,)；类型可为 float16、bfloat16 或 float32。
      - u: torch.Tensor，逐通道偏置/增益参数；通常形状为 (C,)；类型通常与 w 一致。
      - k: torch.Tensor，键特征张量；常见形状为 (B, T, C)；表示上下文索引特征。
      - v: torch.Tensor，值特征张量；常见形状为 (B, T, C)；表示被聚合内容。
    - backward:
      - ctx: torch.autograd.function.FunctionCtx，保存了前向阶段的输入张量。
      - gy: torch.Tensor，上游传回的输出梯度；形状通常与前向输出 y 相同，一般为 (B, T, C)。

    返回值 (Returns)
    - forward:
      - y: torch.Tensor，BiWKV4 前向输出；形状通常与 k、v 一致，为 (B, T, C)；语义为双向上下文聚合结果。
    - backward:
      - gw: torch.Tensor，损失对 w 的梯度；形状通常为 (C,)。
      - gu: torch.Tensor，损失对 u 的梯度；形状通常为 (C,)。
      - gk: torch.Tensor，损失对 k 的梯度；形状通常为 (B, T, C)。
      - gv: torch.Tensor，损失对 v 的梯度；形状通常为 (B, T, C)。

    变量维度分析
    - w: (C,)，其中 C 表示通道数；w[c] 表示第 c 个通道的衰减/递推控制参数。
    - u: (C,)，u[c] 表示第 c 个通道的增益/偏置参数。
    - k: (B, T, C)，其中 B 表示批大小，T 表示序列长度，C 表示通道数；
      k[b, t, c] 表示第 b 个样本第 t 个时间步/空间位置在第 c 通道上的 key 值。
    - v: (B, T, C)，v[b, t, c] 表示对应位置的 value 值。
    - y: (B, T, C)，输出与 k、v 对齐。
    - gy: (B, T, C)，上游梯度。
    - gw, gu: (C,)。
    - gk, gv: (B, T, C)。

    举例
    - 若 B=2，T=256，C=128，则：
      - w, u 的形状通常为 (128,)。
      - k, v 的形状为 (2, 256, 128)。
      - 前向输出 y 的形状也为 (2, 256, 128)。
      - 反向传播时，gy 形状为 (2, 256, 128)，返回的 gk、gv 也为 (2, 256, 128)，
        而 gw、gu 为 (128,)。
    """
    @staticmethod
    def forward(ctx, w, u, k, v):
        """
        *summary*
        执行 BiWKV4 的前向计算，并处理混合精度兼容与反向所需上下文保存。


        参数分析 (Args)
        - ctx: torch.autograd.function.FunctionCtx，自动求导上下文。
        - w: torch.Tensor，逐通道参数；常见形状为 (C,)。
        - u: torch.Tensor，逐通道参数；常见形状为 (C,)。
        - k: torch.Tensor，键特征；常见形状为 (B, T, C)。
        - v: torch.Tensor，值特征；常见形状为 (B, T, C)。

        返回值 (Returns)
        - y: torch.Tensor，前向输出；常见形状为 (B, T, C)。

        变量维度分析
        - w, u: (C,)。
        - k, v: (B, T, C)。
        - y: (B, T, C)。
        - half_mode, bf_mode: 标量 bool，用于记录输入精度模式。

        举例
        - 输入 w、u 为 (64,)，k、v 为 (1, 1024, 64) 且类型为 float16。
        - 内部先全部转成 float32 调用底层算子，得到 float32 的 y。
        - 最终再将 y 转回 float16 并返回。
        """
        half_mode = w.dtype == torch.half  # half_mode表示: 当前输入是否处于float16模式；维度为: 标量bool；True表示原始参数w的数据类型为torch.half
        bf_mode = w.dtype == torch.bfloat16  # bf_mode表示: 当前输入是否处于bfloat16模式；维度为: 标量bool；True表示原始参数w的数据类型为torch.bfloat16
        ctx.save_for_backward(w, u, k, v)  #* 将前向输入保存到自动求导上下文；供backward阶段直接读取原始张量与原始dtype信息
        #! save_for_backward: PyTorch自定义Function的标准接口；会在反向时通过ctx.saved_tensors取回这些张量
        w = w.float().contiguous()  # w表示: 转为float32且内存连续后的逐通道参数；维度为: (C,)；w[c]表示: 第c个通道的递推/衰减控制参数，元素类型float32
        #* 操作1: .float() 将输入转换到float32，降低递推类算子的数值不稳定风险
        #* 操作2: .contiguous() 保证张量内存连续，便于底层C++/CUDA扩展高效读取
        u = u.float().contiguous()  # u表示: 转为float32且内存连续后的逐通道参数；维度为: (C,)；u[c]表示: 第c个通道的偏置/增益控制参数，元素类型float32
        #* 操作1: 统一到float32计算路径
        #* 操作2: 保证底层算子输入布局稳定
        k = k.float().contiguous()  # k表示: 转为float32且内存连续后的key张量；维度为: (B, T, C)；k[b, t, c]表示: 第b个样本第t个位置第c通道的key特征，元素类型float32
        #* 作用: 为底层双向递推算子提供统一精度的上下文索引特征
        v = v.float().contiguous()  # v表示: 转为float32且内存连续后的value张量；维度为: (B, T, C)；v[b, t, c]表示: 第b个样本第t个位置第c通道的value特征，元素类型float32
        #* 作用: 为底层双向递推算子提供被聚合内容
        y = torch.ops.biwkv4.forward(w, u, k, v)  # y表示: 底层biwkv4算子输出的上下文聚合结果；维度为: 通常为 (B, T, C)；y[b, t, c]表示: 第b个样本第t个位置第c通道的双向聚合输出
        #! torch.ops.biwkv4.forward: 由外部C++/CUDA扩展注册的自定义算子；输入(w(C,), u(C,), k(B,T,C), v(B,T,C)) → 输出y(B,T,C)
        #! 性能提醒: 这是核心高性能路径；contiguous可减少底层额外拷贝；若输入频繁跨dtype转换，可能带来一定开销
        #! 数值提醒: 双向递推/累积通常对精度敏感；使用float32内部计算有助于缓解half/bfloat16下的舍入误差
        if half_mode:  #* 接下来这个条件代码块的主要功能: 若原始输入是float16，则将输出恢复为float16，保持接口精度一致
            y = y.half()  # y表示: 转回float16后的前向输出；维度为: 通常为 (B, T, C)；元素类型为float16，便于与上层混合精度训练对齐
        elif bf_mode:  #* 接下来这个条件代码块的主要功能: 若原始输入是bfloat16，则将输出恢复为bfloat16
            y = y.bfloat16()  # y表示: 转回bfloat16后的前向输出；维度为: 通常为 (B, T, C)；元素类型为bfloat16，兼顾动态范围与显存效率
        return y  # 返回值表示: 与原始精度模式对齐的BiWKV4前向输出；维度为: 通常为 (B, T, C)
        #* 代码块结束后核心量说明: y为前向阶段最终输出，语义是双向WKV聚合结果，形状通常与k/v一致，dtype尽量恢复到输入模式

    @staticmethod
    def backward(ctx, gy):
        """
        *summary*
        执行 BiWKV4 的反向传播，调用底层 backward 算子计算各输入梯度。


        参数分析 (Args)
        - ctx: torch.autograd.function.FunctionCtx，包含前向保存的张量。
        - gy: torch.Tensor，上游输出梯度；形状通常为 (B, T, C)。

        返回值 (Returns)
        - tuple:
          - gw: torch.Tensor，w 的梯度；形状通常为 (C,)。
          - gu: torch.Tensor，u 的梯度；形状通常为 (C,)。
          - gk: torch.Tensor，k 的梯度；形状通常为 (B, T, C)。
          - gv: torch.Tensor，v 的梯度；形状通常为 (B, T, C)。

        变量维度分析
        - w, u: (C,)。
        - k, v: (B, T, C)。
        - gy: (B, T, C)。
        - gw, gu: (C,)。
        - gk, gv: (B, T, C)。
        - half_mode, bf_mode: 标量 bool。

        举例
        - 若 forward 输出 y 为 (2, 512, 96)，则 gy 也通常为 (2, 512, 96)。
        - backward 调用后返回：
          - gw, gu 为 (96,)
          - gk, gv 为 (2, 512, 96)
        - 若原始 w 为 bfloat16，则四个梯度张量都会转为 bfloat16 后返回。
        """
        w, u, k, v = ctx.saved_tensors  # w表示: 前向保存的逐通道参数w；维度为: (C,)；u表示: 前向保存的逐通道参数u；维度为: (C,)；k表示: 前向保存的key张量；维度为: (B,T,C)；v表示: 前向保存的value张量；维度为: (B,T,C)
        half_mode = w.dtype == torch.half  # half_mode表示: 原始前向输入w是否为float16；维度为: 标量bool；用于决定反向返回梯度的精度类型
        bf_mode = w.dtype == torch.bfloat16  # bf_mode表示: 原始前向输入w是否为bfloat16；维度为: 标量bool；用于决定反向返回梯度的精度类型
        gw, gu, gk, gv = torch.ops.biwkv4.backward(  # gw表示: w的梯度；维度为: 通常为 (C,)；gu表示: u的梯度；维度为: 通常为 (C,)；gk表示: k的梯度；维度为: 通常为 (B,T,C)；gv表示: v的梯度；维度为: 通常为 (B,T,C)
            w.float().contiguous(),  # w.float().contiguous()表示: 转为float32连续内存的w；维度为: (C,)；供底层backward稳定计算
            u.float().contiguous(),  # u.float().contiguous()表示: 转为float32连续内存的u；维度为: (C,)；供底层backward稳定计算
            k.float().contiguous(),  # k.float().contiguous()表示: 转为float32连续内存的k；维度为: (B,T,C)；保持与前向一致的内部计算格式
            v.float().contiguous(),  # v.float().contiguous()表示: 转为float32连续内存的v；维度为: (B,T,C)；保持与前向一致的内部计算格式
            gy.float().contiguous(),  # gy表示: 转为float32连续内存的上游梯度；维度为: (B,T,C)；gy[b, t, c]表示: 损失对输出y[b,t,c]的偏导，元素类型float32
            #* 作用: 将上游梯度统一为float32并保证连续，减少底层backward中的dtype/布局分支
        )
        #! torch.ops.biwkv4.backward: 外部注册的底层反向算子；输入(w,u,k,v,gy) → 输出(gw,gu,gk,gv)
        #! 性能提醒: backward通常比forward更敏感于内存带宽与中间缓存；频繁.contiguous()可能触发拷贝，需保证上游张量布局尽量规整
        #! 数值提醒: 梯度递推容易出现过大或过小现象；内部float32有助于缓解梯度爆炸/消失，但上层训练仍可结合梯度裁剪等策略
        if half_mode:  #* 接下来这个条件代码块的主要功能: 若原始前向为float16，则将所有梯度恢复为float16返回
            return (gw.half(), gu.half(), gk.half(), gv.half())  # 返回值表示: 与原始half模式一致的四个梯度；维度分别为 (C,), (C,), (B,T,C), (B,T,C)
        elif bf_mode:  #* 接下来这个条件代码块的主要功能: 若原始前向为bfloat16，则将所有梯度恢复为bfloat16返回
            return (gw.bfloat16(), gu.bfloat16(), gk.bfloat16(), gv.bfloat16())  # 返回值表示: 与原始bfloat16模式一致的四个梯度；维度分别为 (C,), (C,), (B,T,C), (B,T,C)
        else:  #* 接下来这个条件代码块的主要功能: 若原始前向为float32，则直接返回float32梯度，无需额外转换
            return (gw, gu, gk, gv)  # 返回值表示: float32精度下的四个梯度；维度分别为 (C,), (C,), (B,T,C), (B,T,C)
        #* 代码块结束后核心量说明: gw/gu/gk/gv分别对应损失对四个输入的梯度，形状与各自输入严格对齐，dtype尽量与原始输入模式保持一致


def RUN_BiWKV4(w, u, k, v):
    return BiWKV4.apply(w.cuda(), u.cuda(), k.cuda(), v.cuda())


class OmniShift(nn.Module):
    """
    *summary*
    可重参数化的多尺度深度卷积空间混合模块，在训练时融合恒等映射与 1x1、3x3、5x5 深度卷积，在推理时折叠为单个 5x5 深度卷积。


    参数分析 (Args)
    - dim: int，输入与输出通道数；由于使用 depth-wise convolution，groups=dim，因此每个通道独立卷积；无默认值。

    返回值 (Returns)
    - __init__: 无显式返回值；完成模块参数与卷积层初始化。
    - forward_train:
      - out: torch.Tensor，训练态多分支融合输出；形状为 (B, C, H, W)。
    - reparam_5x5:
      - 无显式返回值；将等效 5x5 卷积权重写入 self.conv5x5_reparam.weight。
    - forward:
      - out: torch.Tensor，模块输出；训练态或测试态下形状均为 (B, C, H, W)。

    变量维度分析
    - 输入 x: (B, C, H, W)，其中 B 为批大小，C 为通道数，H/W 为空间高宽。
    - self.conv1x1.weight: (C, 1, 1, 1)，depth-wise 1x1 卷积核；每个输出通道只对应一个输入通道。
    - self.conv3x3.weight: (C, 1, 3, 3)，depth-wise 3x3 卷积核。
    - self.conv5x5.weight: (C, 1, 5, 5)，depth-wise 5x5 卷积核。
    - self.alpha: (4,)，对应四个分支的标量系数。
    - padded_weight_1x1: (C, 1, 5, 5)。
    - padded_weight_3x3: (C, 1, 5, 5)。
    - identity_weight: (C, 1, 5, 5)。
    - combined_weight: (C, 1, 5, 5)。
    - 输出 out: (B, C, H, W)。

    举例
    - 若 dim=128，输入 x 形状为 (2, 128, 32, 32)，则：
      - conv1x1、conv3x3、conv5x5 输出均为 (2, 128, 32, 32)。
      - alpha 的形状为 (4,)。
      - 重参数化后 combined_weight 的形状为 (128, 1, 5, 5)。
      - 无论训练态还是测试态，forward 输出均为 (2, 128, 32, 32)。
    """
    # Reparameterized 5x5 depth-wise convolution,  #* 注释说明: 当前模块是一个可重参数化的 5x5 深度卷积结构
    # from RestoreRWKV, https://github.com/Yaziwel/Restore-RWKV  #* 注释说明: 该设计参考自 RestoreRWKV 项目中的 OmniShift 实现

    def __init__(self, dim):
        """
        *summary*
        初始化 OmniShift 模块的训练态多分支卷积、测试态重参数化卷积及分支融合系数。


        参数分析 (Args)
        - dim: int，输入与输出通道数；所有卷积均采用 groups=dim，因此每个通道独立卷积；无默认值。

        返回值 (Returns)
        - 无显式返回值；完成模块成员变量、卷积层与参数初始化。

        变量维度分析
        - dim: 标量 int，表示通道数 C。
        - conv1x1.weight: (C, 1, 1, 1)。
        - conv3x3.weight: (C, 1, 3, 3)。
        - conv5x5.weight: (C, 1, 5, 5)。
        - alpha: (4,)。
        - conv5x5_reparam.weight: (C, 1, 5, 5)。
        - repram_flag: 标量 bool。

        举例
        - 当 dim=64 时，训练态会创建三个 depth-wise 卷积核：
          - 1x1: (64, 1, 1, 1)
          - 3x3: (64, 1, 3, 3)
          - 5x5: (64, 1, 5, 5)
        - 测试态 conv5x5_reparam.weight 也为 (64, 1, 5, 5)，用于接收折叠后的等效权重。
        """
        super(OmniShift, self).__init__()  #* 调用父类 nn.Module 的初始化函数；#! 必须先注册模块基类能力，后续子模块和参数才能被正确追踪
        # Define the layers for training  #* 接下来这段代码块的主要功能: 定义训练阶段显式使用的多分支 depth-wise 卷积层
        self.conv1x1 = nn.Conv2d(  # self.conv1x1表示: 训练阶段的 1x1 深度卷积分支；维度为: nn.Conv2d 模块；权重形状为 (C,1,1,1)
            in_channels=dim, out_channels=dim, kernel_size=1, groups=dim, bias=False  #* 输入输出通道均为dim；kernel_size=1 表示逐点空间混合；groups=dim 表示 depth-wise 卷积，每个通道独立处理；bias=False 减少参数并便于重参数化
        )
        self.conv3x3 = nn.Conv2d(  # self.conv3x3表示: 训练阶段的 3x3 深度卷积分支；维度为: nn.Conv2d 模块；权重形状为 (C,1,3,3)
            in_channels=dim,  #* 输入通道数为dim，对应特征图通道维C
            out_channels=dim,  #* 输出通道数为dim，保持输入输出通道一致
            kernel_size=3,  #* 3x3 卷积核，用于建模较小局部邻域
            padding=1,  #* 边界补零 1 像素，以保持输出空间尺寸与输入一致
            groups=dim,  #* depth-wise 卷积；每个通道单独卷积，不做跨通道混合
            bias=False,  #* 不使用偏置，便于与其他分支进行纯卷积核级别的线性合并
        )
        self.conv5x5 = nn.Conv2d(  # self.conv5x5表示: 训练阶段的 5x5 深度卷积分支；维度为: nn.Conv2d 模块；权重形状为 (C,1,5,5)
            in_channels=dim,  #* 输入通道数为dim
            out_channels=dim,  #* 输出通道数为dim
            kernel_size=5,  #* 5x5 卷积核，用于建模更大范围的局部感受野
            padding=2,  #* 边界补零 2 像素，以保持输出空间尺寸不变
            groups=dim,  #* depth-wise 卷积；每个通道独立卷积
            bias=False,  #* 不使用偏置，便于重参数化时线性合并
        )
        self.alpha = nn.Parameter(torch.randn(4), requires_grad=True)  #* self.alpha表示: 四个分支的可学习融合系数；维度为: (4,)；self.alpha[i]表示: 第i个分支的标量权重，依次对应恒等、1x1、3x3、5x5 分支，元素类型float

        # Define the layers for testing  #* 接下来这段代码块的主要功能: 定义测试阶段使用的单分支重参数化 5x5 depth-wise 卷积
        self.conv5x5_reparam = nn.Conv2d(  # self.conv5x5_reparam表示: 测试阶段的等效 5x5 深度卷积；维度为: nn.Conv2d 模块；权重形状为 (C,1,5,5)
            in_channels=dim,  #* 输入通道数为dim
            out_channels=dim,  #* 输出通道数为dim
            kernel_size=5,  #* 单个 5x5 卷积核承载训练阶段多分支折叠后的等效空间操作
            padding=2,  #* 维持空间尺寸不变
            groups=dim,  #* 保持 depth-wise 结构，与训练阶段各分支一致
            bias=False,  #* 无偏置，确保可由多个纯卷积分支直接线性折叠得到
        )
        self.repram_flag = True  # self.repram_flag表示: 当前测试态是否需要重新执行参数折叠；维度为: 标量bool；True表示尚未完成或需要重新重参数化
        #* 代码块结束后核心量说明: 训练态拥有 conv1x1/conv3x3/conv5x5 与 alpha 四路组合能力；测试态使用 conv5x5_reparam 承载折叠结果；repram_flag 管理折叠是否已完成

    def forward_train(self, x):
        """
        *summary*
        执行训练阶段的多分支前向传播，将恒等映射与三路深度卷积按 alpha 加权融合。

        整体功能介绍
        该函数仅在训练态使用，用于显式保留 OmniShift 的多分支结构。
        输入特征图会分别经过 1x1、3x3、5x5 三个 depth-wise 卷积分支，同时保留原始输入作为恒等分支，
        最终由 alpha 中的四个可学习标量对这四路结果进行线性加权求和。

        这种训练方式的优势在于，它为模型提供了灵活的多尺度空间建模能力。
        不同分支对应不同感受野：恒等分支保留原始信息，1x1 分支做最轻量的局部变换，
        3x3 与 5x5 分支则逐步扩大空间上下文范围。alpha 学到的是不同尺度分支在当前任务中的最优融合比例。

        该函数不做重参数化，仅负责训练阶段的表达能力。

        执行逻辑
        - 分别计算输入经过 1x1、3x3、5x5 depth-wise convolution 的结果。
        - 将原输入 x 与三路卷积结果按 alpha[0:4] 加权相加。
        - 返回融合后的输出 out。

        参数分析 (Args)
        - x: torch.Tensor，输入二维特征图；形状为 (B, C, H, W)。

        返回值 (Returns)
        - out: torch.Tensor，训练态融合输出；形状为 (B, C, H, W)。

        变量维度分析
        - x: (B, C, H, W)。
        - out1x1: (B, C, H, W)。
        - out3x3: (B, C, H, W)。
        - out5x5: (B, C, H, W)。
        - alpha[i]: 标量。
        - out: (B, C, H, W)。

        举例
        - 若输入 x 为 (4, 96, 64, 64)，则三路卷积分支输出均为 (4, 96, 64, 64)。
        - 最终 out 仍为 (4, 96, 64, 64)，但每个位置每个通道已融合不同尺度的局部上下文。
        """
        out1x1 = self.conv1x1(x)  # out1x1表示: 输入经过 1x1 深度卷积后的输出；维度为: (B, C, H, W)；out1x1[b, c, h, w]表示: 第b个样本第c通道位置(h,w)的逐点空间变换结果
        out3x3 = self.conv3x3(x)  # out3x3表示: 输入经过 3x3 深度卷积后的输出；维度为: (B, C, H, W)；out3x3[b, c, h, w]表示: 融合了近邻 3x3 感受野信息的局部特征
        out5x5 = self.conv5x5(x)  # out5x5表示: 输入经过 5x5 深度卷积后的输出；维度为: (B, C, H, W)；out5x5[b, c, h, w]表示: 融合了更大 5x5 感受野信息的局部特征

        out = (  # out表示: 多分支加权融合后的训练态输出；维度为: (B, C, H, W)；out[b, c, h, w]表示: 位置(h,w)处综合多尺度分支后的最终空间混合特征
            self.alpha[0] * x  #* 恒等分支；将原始输入按 alpha[0] 缩放后参与融合，保留未变换信息
            + self.alpha[1] * out1x1  #* 1x1 分支；强调逐点线性局部重标定能力
            + self.alpha[2] * out3x3  #* 3x3 分支；引入中等尺度邻域上下文
            + self.alpha[3] * out5x5  #* 5x5 分支；引入更大局部感受野信息
        )
        #* 按元素线性组合: 四个输入张量形状均为 (B,C,H,W)，相加后输出仍为 (B,C,H,W)
        #* 语义变化: 将“原始特征 + 三种不同卷积感受野特征”融合为一个统一的空间增强特征图
        return out  # 返回值表示: 训练阶段的多分支融合输出；维度为: (B, C, H, W)
        #* 代码块结束后核心量说明: out 是训练态下的主输出，融合了恒等、1x1、3x3、5x5 四个分支的空间信息，形状与输入一致

    def reparam_5x5(self):
        """
        *summary*
        将训练阶段的恒等分支、1x1、3x3、5x5 分支折叠为单个等效 5x5 深度卷积核。

        整体功能介绍
        该函数是 OmniShift 支持高效推理的关键步骤。由于训练阶段的输出可写为多个分支的线性组合，
        且这些分支本质上都是线性空间算子，因此可以在测试前将其卷积核级别合并为一个单独的 5x5 depth-wise convolution。
        这样在推理时只需要执行一次卷积即可得到与训练分支组合完全等价的结果。

        折叠过程分为三步：
        第一，将 1x1 卷积核通过补零嵌入到 5x5 中心位置；
        第二，将 3x3 卷积核通过补零扩展到 5x5；
        第三，构造一个对应恒等映射的 5x5 depth-wise 卷积核，并与上述卷积核及原始 5x5 卷积核按 alpha 线性组合。

        最终得到的 combined_weight 会写入 conv5x5_reparam.weight。
        这样 forward 在 eval 下便可以直接调用单个卷积层完成推理。

        执行逻辑
        - 将 1x1 depth-wise 卷积核补零到 5x5 大小。
        - 将 3x3 depth-wise 卷积核补零到 5x5 大小。
        - 构造恒等映射对应的 5x5 核。
        - 与原始 5x5 卷积核一起按 alpha 加权求和。
        - 将结果移动到 conv5x5_reparam 所在设备。
        - 用该权重替换 conv5x5_reparam.weight。

        参数分析 (Args)
        - 无显式输入参数；使用模块内部参数 self.conv1x1.weight、self.conv3x3.weight、self.conv5x5.weight、self.alpha。

        返回值 (Returns)
        - 无显式返回值；更新 self.conv5x5_reparam.weight。

        变量维度分析
        - self.conv1x1.weight: (C, 1, 1, 1)。
        - padded_weight_1x1: (C, 1, 5, 5)。
        - self.conv3x3.weight: (C, 1, 3, 3)。
        - padded_weight_3x3: (C, 1, 5, 5)。
        - identity_weight: (C, 1, 5, 5)。
        - self.conv5x5.weight: (C, 1, 5, 5)。
        - combined_weight: (C, 1, 5, 5)。
        - device: torch.device。

        举例
        - 若通道数 C=32，则：
          - conv1x1.weight 为 (32,1,1,1)，补零后 padded_weight_1x1 为 (32,1,5,5)。
          - conv3x3.weight 为 (32,1,3,3)，补零后 padded_weight_3x3 为 (32,1,5,5)。
          - combined_weight 最终为 (32,1,5,5)，可直接赋给 conv5x5_reparam.weight。
        """
        # Combine the parameters of conv1x1, conv3x3, and conv5x5 to form a single 5x5 depth-wise convolution  #* 注释说明: 当前函数的目标是把训练态多分支卷积折叠成一个等效 5x5 depth-wise 卷积核

        padded_weight_1x1 = F.pad(self.conv1x1.weight, (2, 2, 2, 2))  # padded_weight_1x1表示: 将 1x1 卷积核补零扩展后的 5x5 卷积核；维度为: (C, 1, 5, 5)；padded_weight_1x1[c,0]表示: 第c个通道对应的 5x5 depth-wise 核
        #* F.pad 输入输出形状变化: (C,1,1,1) 经左右上下各补 2 → (C,1,5,5)
        #* 语义变化: 将原本仅作用于中心位置的 1x1 核嵌入到 5x5 核中心，其余位置为 0
        #! F.pad: PyTorch 函数式补零接口；这里 pad 参数顺序为 (left, right, top, bottom)
        padded_weight_3x3 = F.pad(self.conv3x3.weight, (1, 1, 1, 1))  # padded_weight_3x3表示: 将 3x3 卷积核补零扩展后的 5x5 卷积核；维度为: (C, 1, 5, 5)；padded_weight_3x3[c,0]表示: 第c个通道扩展后的局部感受野核
        #* F.pad 输入输出形状变化: (C,1,3,3) 经左右上下各补 1 → (C,1,5,5)
        #* 语义变化: 将 3x3 核放置在 5x5 中央区域，外围补零
        identity_weight = F.pad(torch.ones_like(self.conv1x1.weight), (2, 2, 2, 2))  # identity_weight表示: 恒等映射对应的 5x5 depth-wise 卷积核模板；维度为: (C, 1, 5, 5)；identity_weight[c,0] 表示: 第c通道的恒等卷积核
        #* 操作1: torch.ones_like(self.conv1x1.weight) 生成形状为 (C,1,1,1) 的全1核，每个通道中心位置权重为1
        #* 操作2: 再补零到 (C,1,5,5)，得到中心为1、其余为0 的恒等映射卷积核
        #! 恒等映射说明: 对于 depth-wise 卷积，中心单点为1、其他为0 的卷积核等价于输入原样通过

        combined_weight = (  # combined_weight表示: 折叠后的等效 5x5 depth-wise 卷积核；维度为: (C, 1, 5, 5)；combined_weight[c,0,i,j]表示: 第c通道在(i,j)位置的最终卷积权重
            self.alpha[0] * identity_weight  #* 恒等分支权重项；将 identity 卷积核按 alpha[0] 缩放
            + self.alpha[1] * padded_weight_1x1  #* 1x1 分支折叠项；将补零后的 1x1 核按 alpha[1] 缩放
            + self.alpha[2] * padded_weight_3x3  #* 3x3 分支折叠项；将补零后的 3x3 核按 alpha[2] 缩放
            + self.alpha[3] * self.conv5x5.weight  #* 原始 5x5 分支折叠项；直接按 alpha[3] 缩放后参与求和
        )
        #* 按元素加权求和: 四个张量形状均为 (C,1,5,5)，相加后 combined_weight 仍为 (C,1,5,5)
        #* 语义变化: 将四路线性空间算子合并为一个单一卷积核，实现训练-推理等价转换
        device = self.conv5x5_reparam.weight.device  # device表示: 重参数化卷积权重所在设备；维度为: torch.device；可能是cpu或cuda:x
        combined_weight = combined_weight.to(device)  # combined_weight表示: 被移动到目标设备后的等效卷积核；维度为: (C, 1, 5, 5)；保持数值不变，仅改变存储设备
        self.conv5x5_reparam.weight = nn.Parameter(combined_weight)  #* 用折叠后的等效权重替换测试态卷积层权重；#! 这样 eval 时可直接单分支卷积推理
        #* 代码块结束后核心量说明: self.conv5x5_reparam.weight 已被更新为等效 5x5 depth-wise 卷积核，后续测试态可直接单次卷积得到与训练多分支相同的结果

    def forward(self, x):
        """
        *summary*
        根据当前训练/测试状态选择多分支训练路径或单分支重参数化推理路径。

        整体功能介绍
        该函数是 OmniShift 的统一前向入口，会根据 self.training 和 repram_flag 的状态自动切换执行路径。
        在训练阶段，始终采用 forward_train 显式计算多分支组合，以保留足够表达能力并允许 alpha 与各卷积分支共同优化。
        在测试阶段，则优先检查是否已经完成过参数折叠；若没有，则先进行一次重参数化，再走单个 5x5 卷积；
        若已经折叠完成，则直接调用单个 5x5 卷积，避免重复折叠带来的额外开销。

        该设计确保了两个目标：
        第一，训练阶段保留丰富分支结构以提升学习能力；
        第二，推理阶段压缩为一个标准卷积层以提升部署效率。
        repram_flag 的存在使得从 train 切换到 eval 后，仅首次调用 forward 时会执行 reparam_5x5，
        后续推理可以复用同一个折叠结果。

        执行逻辑
        - 若 self.training 为 True：
          - 将 repram_flag 重置为 True，表示未来切换到 eval 时需要重新折叠。
          - 调用 forward_train 计算输出。
        - 若 self.training 为 False 且 repram_flag 为 True：
          - 先执行 reparam_5x5。
          - 将 repram_flag 置为 False。
          - 调用 conv5x5_reparam 计算输出。
        - 若 self.training 为 False 且 repram_flag 为 False：
          - 直接调用 conv5x5_reparam 计算输出。
        - 返回 out。

        参数分析 (Args)
        - x: torch.Tensor，输入二维特征图；形状为 (B, C, H, W)。

        返回值 (Returns)
        - out: torch.Tensor，模块输出；形状为 (B, C, H, W)。

        变量维度分析
        - x: (B, C, H, W)。
        - out: (B, C, H, W)。
        - self.training: 标量 bool。
        - self.repram_flag: 标量 bool。

        举例
        - 训练态下输入 x 为 (1, 192, 16, 16)，则输出 out 也为 (1, 192, 16, 16)，由四分支加权得到。
        - 若模型切换为 eval 且首次调用 forward，则会先折叠卷积核，再用 conv5x5_reparam 输出同形状特征。
        - 后续 eval 调用不再重复折叠，只执行单个 5x5 depth-wise convolution。
        """
        if self.training:  #* 接下来这个条件代码块的主要功能: 训练阶段走显式多分支前向，并重置重参数化标志
            self.repram_flag = True  # self.repram_flag表示: 重新标记为需要重参数化；维度为: 标量bool；因为训练中参数可能更新，下一次 eval 前需重新折叠
            out = self.forward_train(x)  # out表示: 训练态多分支融合输出；维度为: (B, C, H, W)；由恒等+1x1+3x3+5x5 四个分支加权组成
        elif self.training is False and self.repram_flag is True:  #* 接下来这个条件代码块的主要功能: 测试阶段首次调用时先重参数化，再单分支卷积推理
            self.reparam_5x5()  #* 将训练态多分支卷积折叠为单个等效 5x5 depth-wise 卷积核
            self.repram_flag = False  # self.repram_flag表示: 已完成本轮参数折叠；维度为: 标量bool；False 表示后续 eval 可直接复用重参数化卷积
            out = self.conv5x5_reparam(x)  # out表示: 测试态首次推理输出；维度为: (B, C, H, W)；由折叠后的单个 5x5 depth-wise 卷积得到
        elif self.training is False and self.repram_flag is False:  #* 接下来这个条件代码块的主要功能: 测试阶段后续调用直接复用已折叠卷积，避免重复计算
            out = self.conv5x5_reparam(x)  # out表示: 测试态复用重参数化卷积的输出；维度为: (B, C, H, W)；与首次 eval 输出语义一致
        #* 代码块结束后核心量说明: out 为 OmniShift 的最终输出，形状始终为 (B,C,H,W)；训练态来自多分支融合，测试态来自等效单分支 5x5 卷积

        return out  # 返回值表示: 模块最终输出特征图；维度为: (B, C, H, W)；供后续空间混合或序列建模模块继续使用


class SpatialMix_BiV4(nn.Module):
    """
    *summary*
    双向空间混合模块，通过空间位移与基于Bi-WKV的序列聚合实现二维特征的上下文建模。

    整体功能介绍
    该类是一个面向视觉特征建模的空间混合模块，输入通常为已经展平为序列形式的二维特征，
    即长度为 H*W 的 token 序列，每个 token 对应一个空间位置的通道特征。模块先将序列恢复为二维特征图，
    通过 OmniShift 执行局部空间位移或邻域混合，再重新拉平成序列，随后分别生成 key、value 和 receptance 三组特征。

    在上下文建模阶段，本模块调用外部的 RUN_BiWKV4 例程，对 key/value 序列执行带有衰减与增益参数的双向加权聚合，
    以在不显式构造大规模注意力矩阵的前提下建模长程依赖。receptance 分支经过 sigmoid 后形成门控系数，
    用于调节每个位置、每个通道的上下文注入强度。

    该模块的职责聚焦于“空间维度上的特征混合”，而不是完整网络的端到端训练流程。它不负责损失计算、
    熵模型估计或压缩码流生成，但可以作为学习型图像压缩、视觉Transformer替代模块、
    以及二维潜变量上下文建模中的基础构件。

    执行逻辑
    - 在初始化阶段，构建 OmniShift、key/value/receptance/output 线性层，以及可学习的 decay 与 boost 参数。
    - 在 jit_func 中，将输入序列从 (B, H*W, C) 还原为 (B, C, H, W)，执行空间位移，再恢复为序列。
    - 对位移后的序列分别线性映射得到 k、v、r，并对 r 做 sigmoid 得到门控 sr。
    - 在 forward 中，根据输入长度 T 对 decay 和 boost 做归一化，调用 RUN_BiWKV4 聚合上下文。
    - 将聚合结果与门控 sr 按元素相乘，再通过输出线性层映射回原通道维度。
    - 返回与输入形状一致的输出特征，供后续网络继续处理。

    参数分析 (Args)
    - dim: int，输入与输出特征通道数；同时也是内部衰减参数和增益参数的通道数；无默认值。

    返回值 (Returns)
    - __init__: 无显式返回值；完成模块参数与子模块初始化。
    - jit_func:
      - sr: torch.Tensor，门控张量，形状为 (B, T, C)；每个元素位于 0 到 1 之间，表示对应位置与通道的上下文接收强度。
      - k: torch.Tensor，键特征张量，形状为 (B, T, C)；供 RUN_BiWKV4 用于上下文加权。
      - v: torch.Tensor，值特征张量，形状为 (B, T, C)；供 RUN_BiWKV4 聚合输出。
    - forward:
      - x: torch.Tensor，输出特征张量，形状为 (B, T, C)；语义为经过空间位移、双向上下文聚合及门控调制后的特征。

    变量维度分析
    - 输入 x: (B, T, C)，其中 B 表示批大小，T 表示序列长度，通常 T = H*W，C 表示通道数。
    - resolution: 二元组 (H, W)，表示原始二维特征图高与宽，满足 H*W = T。
    - 重排后二维特征: (B, C, H, W)，适合卷积式或空间位移式操作。
    - k, v, r, sr: (B, T, C)，对应每个 token 的键、值、接收门控原始值与门控系数。
    - decay, boost: (C,)，每个通道各有一个可学习的标量参数；在 forward 中广播到序列聚合逻辑中。
    - RUN_BiWKV4 输出: (B, T, C)，与 k、v 的时间维和通道维一致。
    - output 映射后输出: (B, T, C)，通道数恢复为 dim。

    举例
    - 若输入 x 的形状为 (2, 256, 128)，且 resolution = (16, 16)，则表示批大小为 2，
      每张特征图被展平成 256 个 token，每个 token 有 128 维特征。
    - jit_func 中先将其恢复为 (2, 128, 16, 16)，经过 OmniShift 后再拉平成 (2, 256, 128)。
    - key、value、receptance 的输出仍为 (2, 256, 128)，经过 RUN_BiWKV4 与门控调制后，
      最终 forward 返回 (2, 256, 128) 的上下文增强特征。
    """
    def __init__(self, dim):
        """
        *summary*
        初始化空间混合模块所需的子模块、线性映射层与可学习通道参数。

        整体功能介绍
        该初始化函数负责构造 SpatialMix_BiV4 所有参与计算的组件，包括空间位移模块、
        三个输入投影分支、一个输出映射分支，以及双向WKV聚合所需的衰减和增益参数。
        这些组件共同定义了模块的参数空间与前向信息流。

        从结构设计角度看，本函数可分为四个部分。第一部分记录基础维度信息；
        第二部分构建空间操作模块 OmniShift，用于在二维平面上进行邻域混合；
        第三部分构建 key/value/receptance/output 四个线性层，用于将输入特征映射到不同功能空间；
        第四部分定义逐通道可学习参数 decay 与 boost，用于调节双向聚合中的记忆衰减与响应幅度。

        该函数本身不执行训练或推理，只完成参数注册。所有参数会被 PyTorch 自动纳入优化器管理。

        执行逻辑
        - 调用父类 nn.Module 的初始化逻辑，注册模块能力。
        - 记录输入通道数 dim，并令内部注意力维度 attn_dim 与 dim 保持一致。
        - 初始化 OmniShift 空间位移模块。
        - 初始化 key、value、receptance、output 四个无偏置线性映射层。
        - 初始化逐通道 decay 参数与 boost 参数，初值来自标准正态分布。

        参数分析 (Args)
        - dim: int，输入与输出特征的通道维度；也是内部注意力特征维度；无默认值。

        返回值 (Returns)
        - 无显式返回值；完成模块成员变量与参数的创建。

        变量维度分析
        - self.dim: 标量 int，表示通道数 C。
        - attn_dim: 标量 int，此处等于 C。
        - self.key/self.value/self.receptance: 线性层，输入维度 C，输出维度 C。
        - self.output: 线性层，输入维度 C，输出维度 C。
        - self.decay: torch.nn.Parameter，形状为 (C,)；每个元素对应一个通道的衰减系数。
        - self.boost: torch.nn.Parameter，形状为 (C,)；每个元素对应一个通道的增益系数。

        举例
        - 当 dim=192 时，self.decay 和 self.boost 的形状均为 (192,)。
        - key/value/receptance/output 四个线性层的权重矩阵形状均与 192 维输入输出相匹配，
          其中前三者通常为 (192, 192)，output 也为 (192, 192)。
        """
        super().__init__()  #* 调用父类 nn.Module 的初始化函数；#! 必须先执行以正确注册子模块与参数
        self.dim = dim  # self.dim表示: 当前模块的通道维度C；维度为: 标量int；取值通常为正整数，决定所有线性层与参数规模
        attn_dim = dim  # attn_dim表示: 内部注意力/混合特征维度；维度为: 标量int；此实现中与输入通道数相同

        self.omni_shift = OmniShift(dim=dim)  # self.omni_shift表示: 空间位移/邻域混合模块；维度为: nn.Module对象；#! OmniShift: 外部定义的二维空间混合模块；输入(B,C,H,W)→输出(B,C,H,W)
        self.key = nn.Linear(dim, attn_dim, bias=False)  # self.key表示: 键分支线性映射层；维度为: 线性层(C→C)；#* 将输入特征映射为上下文聚合所需的key表示
        self.value = nn.Linear(dim, attn_dim, bias=False)  # self.value表示: 值分支线性映射层；维度为: 线性层(C→C)；#* 将输入特征映射为上下文聚合所需的value表示
        self.receptance = nn.Linear(dim, attn_dim, bias=False)  # self.receptance表示: 门控分支线性映射层；维度为: 线性层(C→C)；#* 生成每个token每个通道的接收强度
        self.output = nn.Linear(attn_dim, dim, bias=False)  # self.output表示: 输出投影层；维度为: 线性层(C→C)；#* 将聚合后的上下文特征映射回原始通道空间

        self.decay = nn.Parameter(torch.randn((self.dim,)))  # self.decay表示: 双向WKV的逐通道衰减参数；维度为: (C,)；self.decay[c]表示: 第c个通道的衰减系数，元素类型float32/float16取决于模型精度
        self.boost = nn.Parameter(torch.randn((self.dim,)))  # self.boost表示: 双向WKV的逐通道增益参数；维度为: (C,)；self.boost[c]表示: 第c个通道的响应增强系数，元素类型float32/float16取决于模型精度

    def jit_func(self, x, resolution):
        """
        *summary*
        对输入序列执行二维空间位移，并生成门控、键和值三路中间特征。

        整体功能介绍
        该函数是模块中的中间特征准备阶段，其核心目标是将序列化的视觉特征恢复为二维布局，
        执行空间域混合，再重新变回序列形式，以便后续使用序列聚合算子进行上下文建模。
        这种“先二维局部混合，再一维序列聚合”的设计兼顾了局部感受野与长程依赖。

        函数内部首先根据 resolution 将输入从 (B, H*W, C) 重排为 (B, C, H, W)，
        这是许多视觉算子所要求的标准特征图布局。随后调用 OmniShift 对空间位置进行混合，
        该过程通常能够引入邻域信息。处理完成后，再将特征恢复到 token 序列布局。

        接下来，利用三个独立线性层从位移后的特征中分别生成 key、value 与 receptance。
        其中 receptance 经过 sigmoid 映射到 0 到 1 区间，作为后续上下文输出的门控权重。
        该函数不直接完成最终输出，而是返回后续 RUN_BiWKV4 所需的中间量。

        执行逻辑
        - 从 resolution 中取出 H 和 W。
        - 使用 rearrange 将输入序列变换为二维特征图。
        - 调用 OmniShift 进行二维空间位移与局部混合。
        - 再次使用 rearrange 将二维特征图展平回序列。
        - 分别经 key、value、receptance 线性层得到三路特征。
        - 对 receptance 输出施加 sigmoid，得到门控系数 sr。
        - 返回 sr、k、v 三个张量。

        参数分析 (Args)
        - x: torch.Tensor，输入特征序列，形状为 (B, T, C)；其中 T 应满足 T = H*W。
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
        H, W = resolution  # H表示: 输入特征图高度；维度为: 标量int；H对应二维空间的行数；W表示: 输入特征图宽度；维度为: 标量int；W对应二维空间的列数
        x = rearrange(x, "b (h w) c -> b c h w", h=H, w=W)  # x表示: 从序列恢复的二维特征图；维度为: (B, C, H, W)；x[b, c, h, w]表示: 第b个样本在位置(h,w)的第c个通道特征，元素类型float
        #* 维度重排: 输入(B,T,C)且T=H*W → 输出(B,C,H,W)；通道维从最后一维移到第二维，便于执行二维空间操作
        #! rearrange: 依赖einops提供的张量维度重排工具；输入输出数据不变，仅改变视图/布局语义；若T与H*W不一致会报错
        x = self.omni_shift(x)  # x表示: 经过空间位移后的二维特征图；维度为: (B, C, H, W)；x[b, c, h, w]表示: 融合了邻域信息后的局部增强特征
        #* 作用: 在二维平面上引入局部邻域交互，增强空间上下文感知能力
        #! OmniShift首次使用背景: 外部模块，通常对(B,C,H,W)特征图执行空间位移/卷积式混合；输出形状保持不变
        x = rearrange(x, "b c h w -> b (h w) c")  # x表示: 恢复为序列布局的特征；维度为: (B, T, C)，其中T=H*W；x[b, t, c]表示: 第b个样本第t个空间token的第c个通道特征
        #* 维度重排: 输入(B,C,H,W) → 输出(B,H*W,C)；将二维空间位置按扫描顺序展平成长度T的token序列
        #* 语义变化: 从“图像网格上的特征图”变为“适合序列上下文聚合的token表示”

        k = self.key(x)  # k表示: 键特征序列；维度为: (B, T, C)；k[b, t, c]表示: 第b个样本第t个token在第c通道上的key值，元素类型float
        v = self.value(x)  # v表示: 值特征序列；维度为: (B, T, C)；v[b, t, c]表示: 第b个样本第t个token在第c通道上的value值，元素类型float
        r = self.receptance(x)  # r表示: 门控分支的未归一化响应；维度为: (B, T, C)；r[b, t, c]表示: 第b个样本第t个token第c通道的接收强度logit，元素类型float
        sr = torch.sigmoid(r)  # sr表示: 经过sigmoid后的门控系数；维度为: (B, T, C)；sr[b, t, c]表示: 第b个样本第t个token第c通道的门控权重，取值范围(0,1)
        #* 作用: 将无限实数映射到0到1之间，形成软门控，控制上下文信息注入强弱
        #! 数值提醒: 若r绝对值过大，sigmoid会趋于饱和并导致梯度变小；可通过权重初始化、归一化或学习率控制缓解

        return sr, k, v  # 返回值表示: 门控系数、键特征和值特征；维度分别为: (B,T,C)、(B,T,C)、(B,T,C)；供forward中的双向WKV聚合使用
        #* 代码块结束后核心量说明: sr为门控权重，k为上下文索引特征，v为被聚合内容；三者形状一致，均保持token级表示

    def forward(self, x, resolution):
        """
        *summary*
        执行完整的前向传播，包括中间特征生成、双向上下文聚合、门控调制与输出映射。


        参数分析 (Args)
        - x: torch.Tensor，输入特征序列，形状为 (B, T, C)；通常来自前一层网络。
        - resolution: tuple[int, int]，原始空间分辨率 (H, W)，满足 T = H*W。

        返回值 (Returns)
        - x: torch.Tensor，输出特征序列，形状为 (B, T, C)；语义为完成空间与上下文混合后的特征。

        变量维度分析
        - x.size() 返回:
          - B: 批大小，标量 int。
          - T: token 数量，标量 int，通常等于 H*W。
          - C: 通道数，标量 int，通常等于 self.dim。
        - sr, k, v: (B, T, C)。
        - self.decay / T: (C,)，通过广播参与 RUN_BiWKV4。
        - self.boost / T: (C,)，通过广播参与 RUN_BiWKV4。
        - RUN_BiWKV4 输出: (B, T, C)。
        - 门控后 x: (B, T, C)。
        - 输出投影后 x: (B, T, C)。

        举例
        - 若 x 的形状为 (1, 4096, 64)，resolution=(64, 64)，则 T=4096。
        - jit_func 返回 sr、k、v 均为 (1, 4096, 64)。
        - self.decay/T 与 self.boost/T 的形状均为 (64,)。
        - RUN_BiWKV4 返回 (1, 4096, 64)，门控与 output 后形状保持不变。
        """
        B, T, C = x.size()  # B表示: 批大小；维度为: 标量int；B对应一次前向中样本数；T表示: token序列长度；维度为: 标量int；通常满足T=H*W；C表示: 特征通道数；维度为: 标量int；通常等于self.dim
        sr, k, v = self.jit_func(x, resolution)  # sr表示: 门控系数；维度为: (B, T, C)；k表示: 键特征；维度为: (B, T, C)；v表示: 值特征；维度为: (B, T, C)
        #* 作用: 先做局部空间混合omni_shift，再得到供双向上下文建模使用的三路中间表示

        #! 下面执行BiWKV操作; 其中self.decay 就相当于论文中的 w(衰减率), self.boost 就相当于论文中的u(用于增强当前位置的信息)
        #
        x = RUN_BiWKV4(self.decay / T, self.boost / T, k, v)  # x表示: 经双向WKV聚合后的上下文特征；维度为: (B, T, C)；x[b, t, c]表示: 第b个样本第t个token在第c通道上的上下文聚合结果
        #* 操作1: self.decay / T 对逐通道衰减参数按序列长度做缩放，得到形状(C,)的归一化衰减系数
        #* 操作2: self.boost / T 对逐通道增益参数按序列长度做缩放，得到形状(C,)的归一化增益系数
        #* 操作3: 将归一化后的衰减/增益参数与k、v一起送入RUN_BiWKV4，执行双向递推式上下文聚合
        #! RUN_BiWKV4: 外部定义的双向WKV聚合函数；输入(通道参数(C,), 通道参数(C,), k(B,T,C), v(B,T,C)) → 输出(B,T,C)
        #! 性能提醒: 该算子通常是核心计算热点；若T较大，需关注CUDA实现效率、显存访问模式与数值稳定性
        #! 数值提醒: 当T很大时，self.decay/T与self.boost/T缩小有助于控制递推量级；若内部含exp/log递推，需额外留意溢出风险

        x = sr * x  # x表示: 经过门控调制后的上下文特征；维度为: (B, T, C)；x[b, t, c]表示: 第b个样本第t个token第c通道在门控筛选后的上下文输出
        #* 按元素乘法: (B,T,C) * (B,T,C) → (B,T,C)；sr控制每个位置每个通道应接收多少上下文信息
        #* 语义变化: 从“原始上下文聚合结果”变为“受receptance门控筛选后的有效上下文”

        x = self.output(x)  # x表示: 最终输出特征序列；维度为: (B, T, C)；x[b, t, c]表示: 第b个样本第t个token第c通道的输出特征，元素类型float
        #* 作用: 对门控后的上下文特征做线性变换，增强表达能力并对齐输出通道空间
        return x  # 返回值表示: 完成空间混合与双向上下文建模后的输出序列；维度为: (B, T, C)；可直接送入后续网络层
        #* 代码块结束后核心量说明: x为该模块的最终输出，保持与输入一致的批次维、序列维和通道维，但语义已更新为上下文增强特征


class ChannelMix_V4(nn.Module):
    def __init__(self, dim, hidden_rate=4):
        super().__init__()
        self.n_embd = dim
        hidden_dim = int(hidden_rate * dim)

        self.omni_shift = OmniShift(dim=dim)
        self.key = nn.Linear(dim, hidden_dim, bias=False)
        self.receptance = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x, resolution):
        H, W = resolution
        x = rearrange(x, "b (h w) c -> b c h w", h=H, w=W)
        x = self.omni_shift(x)
        x = rearrange(x, "b c h w -> b (h w) c")

        k = self.key(x)
        k = torch.square(torch.relu(k))
        kv = self.value(k)
        x = torch.sigmoid(self.receptance(x)) * kv
        return x


class RwkvBlock_BiV4(nn.Module):
    """
    *summary*
    双分支 RWKV 风格视觉块，结合空间混合分支与通道混合分支对二维特征图进行残差增强。


    参数分析 (Args)
    - dim: int，输入输出通道数 C；同时决定 LayerNorm 归一化维度以及两个 gamma 参数长度；无默认值。
    - hidden_rate: int 或 float，传递给 ChannelMix_V4 的隐藏层扩展倍率；默认值为 4。
    - with_ckpt: bool，是否启用激活检查点；True 时训练中可能节省显存但增加计算开销；默认值为 False。

    返回值 (Returns)
    - __init__: 无显式返回值；完成模块内部所有子结构与参数初始化。
    - _forward:
      - x: torch.Tensor，输出特征图；形状为 (B, C, H, W)；语义为经过空间混合和通道混合后的残差增强特征。
    - forward:
      - torch.Tensor，输出特征图；形状为 (B, C, H, W)。

    变量维度分析
    - 输入 x: (B, C, H, W)，其中 B 为批大小，C 为通道数，H/W 为空间高宽。
    - resolution: 二元组 (H, W)。
    - 展平后 x: (B, T, C)，其中 T = H*W。
    - ln1(x)、ln2(x): (B, T, C)，对最后一维通道进行归一化。
    - att(...) 输出: (B, T, C)。
    - ffn(...) 输出: (B, T, C)。
    - gamma1, gamma2: (C,)，按广播机制作用到 (B, T, C) 上。
    - 恢复后 x: (B, C, H, W)。

    举例
    - 若输入 x 的形状为 (2, 128, 16, 16)，则 T = 256。
    - 展平后 x 变为 (2, 256, 128)。
    - SpatialMix_BiV4 与 ChannelMix_V4 的输出均为 (2, 256, 128)。
    - 经过两次残差更新后，再恢复为 (2, 128, 16, 16)。
    - 若 with_ckpt=True 且 x.requires_grad=True，则 forward 会以 checkpoint 方式执行 _forward。
    """
    def __init__(self, dim, hidden_rate=4, with_ckpt=False):
        """
        *summary*
        初始化 RWKV 风格视觉块的归一化层、空间混合分支、通道混合分支与残差缩放参数。

        参数分析 (Args)
        - dim: int，输入输出特征通道数 C；无默认值。
        - hidden_rate: int 或 float，ChannelMix_V4 内部隐藏维扩展倍率；默认值为 4。
        - with_ckpt: bool，是否启用激活检查点；默认值为 False。

        返回值 (Returns)
        - 无显式返回值；完成模块初始化。

        变量维度分析
        - self.with_ckpt: 标量 bool。
        - self.ln1/self.ln2: LayerNorm(dim)，对最后一维 C 做归一化。
        - self.att: SpatialMix_BiV4(dim) 子模块。
        - self.ffn: ChannelMix_V4(dim, hidden_rate) 子模块。
        - self.gamma1/self.gamma2: (C,)。

        举例
        - 当 dim=192、hidden_rate=4 时：
          - ln1 与 ln2 的归一化维度均为 192。
          - gamma1 与 gamma2 的形状均为 (192,)。
          - att 与 ffn 的输入输出通道都与 192 对齐。
        """
        super().__init__()  #* 调用父类 nn.Module 的初始化函数；#! 只有先初始化基类，后续子模块与参数才能被正确注册
        self.with_ckpt = with_ckpt  # self.with_ckpt表示: 是否启用激活检查点机制；维度为: 标量bool；True表示训练时可用重计算换显存节省

        self.ln1 = nn.LayerNorm(dim)  # self.ln1表示: 空间混合分支前的层归一化；维度为: LayerNorm(C) 模块；对输入序列最后一维通道做归一化
        self.ln2 = nn.LayerNorm(dim)  # self.ln2表示: 通道混合分支前的层归一化；维度为: LayerNorm(C) 模块；对输入序列最后一维通道做归一化
        self.att = SpatialMix_BiV4(dim)  # self.att表示: 空间混合子模块；维度为: nn.Module对象；#! SpatialMix_BiV4: 输入(B,T,C)+resolution → 输出(B,T,C)，用于建模空间上下文
        self.ffn = ChannelMix_V4(dim, hidden_rate)  # self.ffn表示: 通道混合子模块；维度为: nn.Module对象；#! ChannelMix_V4: 外部定义的通道混合/前馈模块；输入(B,T,C)+resolution → 输出(B,T,C)
        self.gamma1 = nn.Parameter(torch.ones((dim)), requires_grad=True)  # self.gamma1表示: 空间混合分支的逐通道残差缩放参数；维度为: (C,)；self.gamma1[c]表示: 第c通道的残差增益，初始值为1
        self.gamma2 = nn.Parameter(torch.ones((dim)), requires_grad=True)  # self.gamma2表示: 通道混合分支的逐通道残差缩放参数；维度为: (C,)；self.gamma2[c]表示: 第c通道的残差增益，初始值为1

    def _forward(self, x):
        """
        *summary*
        执行不带 checkpoint 包装的主前向流程，包括展平、空间混合、通道混合与恢复二维布局。


        参数分析 (Args)
        - x: torch.Tensor，输入特征图；形状为 (B, C, H, W)。

        返回值 (Returns)
        - x: torch.Tensor，输出特征图；形状为 (B, C, H, W)。

        变量维度分析
        - 输入 x: (B, C, H, W)。
        - B, C, H, W: 标量 int。
        - resolution: (H, W)。
        - 展平后 x: (B, T, C)，T=H*W。
        - self.ln1(x): (B, T, C)。
        - self.att(...): (B, T, C)。
        - self.ln2(x): (B, T, C)。
        - self.ffn(...): (B, T, C)。
        - 恢复后 x: (B, C, H, W)。

        举例
        - 若输入 x 为 (1, 64, 32, 32)，则 B=1，C=64，H=W=32，T=1024。
        - 展平后 x 变为 (1, 1024, 64)。
        - 两个分支输出均为 (1, 1024, 64)，残差更新后再恢复为 (1, 64, 32, 32)。
        """
        B, C, H, W = x.shape  # B表示: 批大小；维度为: 标量int；C表示: 通道数；维度为: 标量int；H表示: 特征图高度；维度为: 标量int；W表示: 特征图宽度；维度为: 标量int
        resolution = (H, W)  # resolution表示: 当前二维特征图的空间分辨率；维度为: 长度为2的tuple[int, int]；resolution[0]/resolution[1]分别表示高和宽

        x = rearrange(x, "b c h w -> b (h w) c")  # x表示: 展平为空间token序列后的特征；维度为: (B, T, C)，其中T=H*W；x[b, t, c]表示: 第b个样本第t个空间位置第c通道的特征值
        #* 维度重排: 输入(B,C,H,W) → 输出(B,H*W,C)；将二维空间网格拉平成token序列，便于后续序列式模块处理
        #* 语义变化: 从“特征图布局”切换到“token序列布局”
        x = x + self.gamma1 * self.att(self.ln1(x), resolution)  # x表示: 经过第一残差子层更新后的序列特征；维度为: (B, T, C)；x[b, t, c]表示: 融合空间上下文后的token特征
        #* 操作1: self.ln1(x) 对输入序列最后一维通道做归一化，输出形状仍为 (B,T,C)
        #* 操作2: self.att(self.ln1(x), resolution) 执行空间混合，输出形状为 (B,T,C)
        #* 操作3: self.gamma1 * (...) 进行逐通道缩放；(C,) 通过广播作用到 (B,T,C)
        #* 操作4: 与原 x 做残差相加，增强信息流动并稳定训练
        #! 广播说明: self.gamma1 形状为 (C,)，会自动扩展为 (1,1,C) 与 att 输出逐元素相乘
        x = x + self.gamma2 * self.ffn(self.ln2(x), resolution)  # x表示: 经过第二残差子层更新后的序列特征；维度为: (B, T, C)；x[b, t, c]表示: 同时融合空间与通道变换后的token特征
        #* 操作1: self.ln2(x) 对第一子层更新后的特征再次做通道归一化
        #* 操作2: self.ffn(self.ln2(x), resolution) 执行通道混合/前馈映射，输出形状为 (B,T,C)
        #* 操作3: self.gamma2 * (...) 进行逐通道缩放；(C,) 广播到 (B,T,C)
        #* 操作4: 与当前主干 x 做第二次残差相加
        #! ChannelMix_V4 若内部含激活函数或门控，会在这里注入更强的逐token通道非线性表达
        x = rearrange(x, "b (h w) c -> b c h w", h=H, w=W)  # x表示: 恢复为二维特征图布局后的输出；维度为: (B, C, H, W)；x[b, c, h, w]表示: 第b个样本位置(h,w)处第c通道的输出特征
        #* 维度重排: 输入(B,H*W,C) → 输出(B,C,H,W)；将token序列恢复为原始二维网格
        #* 语义变化: 从“序列表示”还原回“图像/特征图表示”，便于后续视觉模块继续处理
        return x  #* 返回值表示: 不带checkpoint包装的主前向输出；维度为: (B, C, H, W)
        #* 代码块结束后核心量说明: x 是该 RWKV block 的最终输出，已经过空间混合与通道混合两级残差增强，形状与输入一致

    def forward(self, x):
        """
        *summary*
        根据 checkpoint 配置与梯度需求选择直接前向或激活检查点前向。

        整体功能介绍
        该函数是模块对外暴露的标准前向接口。它并不改变 _forward 的数学逻辑，
        主要负责在工程层面决定是否启用 checkpoint 机制。checkpoint 的核心思想是：
        在前向传播时不保存全部中间激活，而是在反向传播时重新计算部分前向过程，
        从而显著降低显存占用，代价是增加一定的计算时间。

        当前实现中，仅当两个条件同时满足时才启用 checkpoint：
        第一，self.with_ckpt 为 True，说明用户显式希望使用该特性；
        第二，x.requires_grad 为 True，说明当前处于需要反向传播的场景。
        若任一条件不满足，则直接调用 _forward，避免不必要的额外包装与重计算开销。

        执行逻辑
        - 判断 self.with_ckpt 是否为 True 且 x.requires_grad 是否为 True。
        - 若条件满足，则通过 torch.utils.checkpoint.checkpoint 调用 self._forward。
        - 否则直接调用 self._forward。
        - 返回输出结果。

        参数分析 (Args)
        - x: torch.Tensor，输入特征图；形状为 (B, C, H, W)。

        返回值 (Returns)
        - torch.Tensor，输出特征图；形状为 (B, C, H, W)。

        变量维度分析
        - x: (B, C, H, W)。
        - self.with_ckpt: 标量 bool。
        - x.requires_grad: 标量 bool。
        - 返回张量: (B, C, H, W)。

        举例
        - 若 with_ckpt=True 且 x.requires_grad=True，则使用 checkpoint 执行 _forward。
        - 若模型处于推理阶段，通常 x.requires_grad=False，此时即使 with_ckpt=True，也会直接执行 _forward。
        """
        if self.with_ckpt and x.requires_grad:  #* 接下来这个条件代码块的主要功能: 当启用checkpoint且当前输入需要梯度时，使用激活检查点以节省显存
            return torch.utils.checkpoint.checkpoint(  # 返回值表示: 通过checkpoint包装后的 _forward 输出；维度为: (B, C, H, W)
                self._forward, x, use_reentrant=False  #* self._forward 是被包装的真实前向函数；x 是输入特征图 (B,C,H,W)；use_reentrant=False 使用非重入式checkpoint实现，兼容性更好
            )
            #! torch.utils.checkpoint.checkpoint: PyTorch 激活检查点工具；通过反向时重算前向来减少激活保存
            #! 性能提醒: 可显著降低显存，但会增加反向传播计算时间；适合大模型或高分辨率特征训练
        else:  #* 接下来这个条件代码块的主要功能: 不满足checkpoint条件时，直接执行普通前向
            return self._forward(x)  # 返回值表示: 直接前向的输出特征图；维度为: (B, C, H, W)
        #* 代码块结束后核心量说明: 无论是否使用checkpoint，最终返回的都是该模块的输出特征图，形状始终为 (B,C,H,W)，差异只在显存与计算开销


def conv(in_channels, out_channels, kernel_size=5, stride=2):
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=kernel_size // 2,
    )


def deconv(in_channels, out_channels, kernel_size=5, stride=2):
    return nn.ConvTranspose2d(
        in_channels,
        out_channels,
        kernel_size=kernel_size,
        stride=stride,
        output_padding=stride - 1,
        padding=kernel_size // 2,
    )


def form_modules(*modules):
    flattened = []
    for m in modules:
        if isinstance(m, list):
            flattened.extend(m)
        else:
            flattened.append(m)
    return nn.Sequential(*flattened)


class EntropyParametersBlock(nn.Module):
    def __init__(self, dim, out_dim, expansion_factor=2, **kwargs):
        super().__init__()

        hidden_dim = int(expansion_factor * out_dim)
        self.mix = nn.Conv2d(dim, out_dim, 1)
        self.norm = nn.LayerNorm(out_dim)
        self.key = nn.Linear(out_dim, hidden_dim, bias=False)
        self.value = nn.Linear(hidden_dim, out_dim, bias=False)
        self.receptance = nn.Linear(out_dim, out_dim, bias=False)

    def forward(self, x):
        h, w = x.shape[-2:]
        x = self.mix(x)
        identity = x
        x = rearrange(x, "b c h w -> b (h w) c")
        x = self.norm(x)
        k = self.key(x)
        k = torch.square(torch.relu(k))
        kv = self.value(k)
        x = torch.sigmoid(self.receptance(x)) * kv
        x = rearrange(x, "b (h w) c -> b c h w", h=h, w=w)
        return x + identity


@register_model("LALIC")
class LALIC(Elic2022Official):
    def __init__(
        self,
        N=128,
        M=320,
        dims=[96, 144, 256, 320, 256, 192],
        depths=[2, 4, 6, 6],
        groups=None,
        use_ckpt=False,
        **kwargs,
    ):
        super().__init__(N=N, M=M, groups=groups, **kwargs)
        # self.N = N
        # self.M = M
        N1, N2, N3, N4, N5, N6 = dims   #* 表示第i个层次中RWKV模块的隐变量维度
        L1, L2, L3, L4 = depths #* Li表示第i个层次中插入多少个RWKV模块
        M = N4

        load_biwkv4()
        # flatten the list
        self.g_a = form_modules(
            conv(3, N1, kernel_size=5),
            [RwkvBlock_BiV4(N1) for _ in range(L1)],
            conv(N1, N2, kernel_size=3),
            [RwkvBlock_BiV4(N2) for i in range(L2)],
            conv(N2, N3, kernel_size=3),
            [RwkvBlock_BiV4(N3) for _ in range(L3)],
            conv(N3, N4, kernel_size=3),
        )   #* 编码器/分析变换

        self.g_s = form_modules(
            deconv(N4, N3, kernel_size=3),
            [RwkvBlock_BiV4(N3) for _ in range(L3)],
            deconv(N3, N2, kernel_size=3),
            [RwkvBlock_BiV4(N2) for _ in range(L2)],
            deconv(N2, N1, kernel_size=3),
            [RwkvBlock_BiV4(N1) for _ in range(L1)],
            deconv(N1, 3, kernel_size=5),
        )   #* 解码器/合成变换

        self.h_a = form_modules(
            conv(N4, N5, kernel_size=5),
            [RwkvBlock_BiV4(N5) for _ in range(L4)],
            conv(N5, N6, kernel_size=5),
        )   #* 超先验

        self.h_s = form_modules(
            deconv(N6, N5, kernel_size=5),
            [RwkvBlock_BiV4(N5) for _ in range(L4)],
            deconv(N5, N4, kernel_size=5),
        )

        # In [He2022], this is labeled "g_ch^(k)".
        channel_context = {
            f"y{k}": nn.Sequential(
                conv3x3(sum(self.groups[:k]), M),
                RwkvBlock_BiV4(M, hidden_rate=8),
                RwkvBlock_BiV4(M, hidden_rate=8),
                conv1x1(M, self.groups[k] * 2),
            )
            for k in range(1, len(self.groups))
        }

        # In [He2022], this is labeled "g_sp^(k)".
        spatial_context = [
            CheckerboardMaskedConv2d(
                self.groups[k],
                self.groups[k] * 2,
                kernel_size=5,
                stride=1,
                padding=2,
            )
            for k in range(len(self.groups))
        ]

        # In [He2022], this is labeled "Param Aggregation".
        param_aggregation = [
            sequential_channel_ramp(
                # Input: spatial context, channel context, and hyper params.
                self.groups[k] * 2 + (k > 0) * self.groups[k] * 2 + M,
                self.groups[k] * 2,
                min_ch=N * 2,
                num_layers=3,
                make_layer=EntropyParametersBlock,
                make_act=nn.Identity,
                kernel_size=1,
                stride=1,
                padding=0,
            )
            for k in range(len(self.groups))
        ]

        # In [He2022], this is labeled the space-channel context model (SCCTX).
        # The side params and channel context params are computed externally.
        scctx_latent_codec = {
            f"y{k}": CheckerboardLatentCodec(
                latent_codec={
                    "y": GaussianConditionalLatentCodec(quantizer="ste"),
                },
                context_prediction=spatial_context[k],
                entropy_parameters=param_aggregation[k],
            )
            for k in range(len(self.groups))
        }

        # [He2022] uses a "hyperprior" architecture, which reconstructs y using z.
        self.latent_codec = HyperpriorLatentCodec(
            latent_codec={
                # Channel groups with space-channel context model (SCCTX):
                "y": ChannelGroupsLatentCodec(
                    groups=self.groups,
                    channel_context=channel_context,
                    latent_codec=scctx_latent_codec,
                ),
                # Side information branch containing z:
                "hyper": HyperLatentCodec(
                    entropy_bottleneck=EntropyBottleneck(N6),
                    h_a=self.h_a,
                    h_s=self.h_s,
                    quantizer="ste",
                ),
            },
        )

    @classmethod
    def from_state_dict(cls, state_dict, strict=True):
        """Return a new model instance from `state_dict`."""
        net = cls()
        net.load_state_dict(state_dict, strict=strict)
        return net
