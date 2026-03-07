import os
from torch.utils.cpp_extension import load
import torch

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
