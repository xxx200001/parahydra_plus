/******************************************************************************
* Copyright (c) 2025 Shanghai AI Lab.
******************************************************************************/
// BiWKV from VisionRWKV  https://github.com/OpenGVLab/Vision-RWKV
// new version: https://github.com/OpenGVLab/Vision-RWKV/tree/master/classification/mmcls_custom/models/backbones/cuda_new
// change CHANNEL_SPLIT from 32 to 16, because the LALIC depth (96, 144, 192, 256)

#include <torch/extension.h> // #* 引入 PyTorch C++ 扩展头文件；#! 提供 ATen/Tensor 接口与算子注册所需基础设施
#include <cuda.h> // #* 引入 CUDA 核心头文件；#! 提供 CUDA 编程模型中的基础类型与内置变量声明
// #include <cuda_fp16.h> // #* 已注释: 若需要显式使用 half 类型底层操作可启用；当前文件未直接使用
// #include <cuda_bf16.h> // #* 已注释: 若需要显式使用 bfloat16 类型底层操作可启用；当前文件未直接使用
#include <THC/THCAtomics.cuh> // #* 引入 THC 原子操作头文件；#! 可能为后续 backward/并行归约中的原子加操作提供支持
#include <cuda_runtime.h> // #* 引入 CUDA runtime 运行时头文件；提供 kernel launch、设备函数与运行时 API
#include <vector> // #* 引入 C++ 标准库 vector 容器；常用于承载返回的 Tensor 列表或配置参数
// #include "utils.h" // #* 已注释: 可能是项目内部工具头；当前代码片段未直接依赖

#define MIN_VALUE (-1e38) // MIN_VALUE表示: 近似负无穷的稳定化常量；维度为: 标量宏常量float；用于 log-sum-exp 风格递推的初始值避免初值影响最大值比较
#define CHANNEL_LEN 16 // CHANNEL_LEN表示: 预设的通道分组长度常量；维度为: 标量宏常量int；当前 forward kernel 片段中未直接使用可能供其他 kernel 或优化路径使用
#define EPS (1e-6) // EPS表示: 分母稳定项常量；维度为: 标量宏常量float；用于避免除零与极小分母导致的数值不稳定
#define TOKEN_SPLIT 32 // the number of split tokens // TOKEN_SPLIT表示: 每个序列在 kernel 内部被划分的 token 分块数；维度为: 标量宏常量int；用于 warp 级并行分块处理序列
// #define CHANNEL_LEN 16  //* zht 改
// #define TOKEN_SPLIT 8  //* zht 改

template <typename scalar_t> // #* 模板声明: 支持不同数值类型的 CUDA kernel如 float/half/bfloat16 等；具体实例化由上层 dispatch 决定
__global__ void biwkv4_cuda_forward_kernel( // #* CUDA 前向 kernel: 计算 BiWKV4 双向 WKV 线性注意力的前向输出
    size_t B, // B表示: 批大小；维度为: 标量size_t；表示输入中样本数
    size_t T, // T表示: 序列长度；维度为: 标量size_t；通常对应视觉 token 数或时间步数
    size_t C, // C表示: 通道数；维度为: 标量size_t；每个 token 的特征维数
    const scalar_t* __restrict__ _w, // _w表示: 逐通道衰减参数数组；维度为: (C,)；_w[c]表示: 第c个通道的递推衰减强度；__restrict__ 表示无别名优化
    const scalar_t* __restrict__ _u, // _u表示: 逐通道偏置/增益参数数组；维度为: (C,)；_u[c]表示: 第c个通道的输出融合偏置项
    const scalar_t* __restrict__ _k, // _k表示: key 特征张量的线性内存指针；维度为: (B,T,C) 按连续内存展平；_k[(b*T+t)*C+c]表示: 第b样本第t位置第c通道的 key
    const scalar_t* __restrict__ _v, // _v表示: value 特征张量的线性内存指针；维度为: (B,T,C) 按连续内存展平；_v[(b*T+t)*C+c]表示: 第b样本第t位置第c通道的 value
    scalar_t* __restrict__ const _y // _y表示: 输出张量的线性内存指针；维度为: (B,T,C) 按连续内存展平；_y[(b*T+t)*C+c]表示: 对应位置的 BiWKV 前向输出
    ) {

    /*
    *summary*
    在 CUDA 上以分块双向递推方式计算 BiWKV4 前向输出

    整体功能介绍
    该 kernel 实现了双向 WKV version 4 的前向计算，其核心思想是对每个样本、每个通道独立地处理长度为 T 的序列，
    并利用 TOKEN_SPLIT 将整条序列按 token 维划分为多个连续分段，再通过 warp 内 shuffle 指令在各分段之间交换统计量，
    从而实现高效的双向上下文聚合。

    算法上该 kernel 同时维护前向与反向两个方向的递推累积量。
    前向方向对应从左到右的上下文统计，反向方向对应从右到左的上下文统计。
    为了保证数值稳定，整个过程使用类似 log-sum-exp 的“最大值基准 + 指数缩放”方式维护归一化量，
    避免直接累积 exp(...) 时产生上溢或下溢。

    在最终输出阶段，对于每个位置 i，kernel 将当前位置左侧上下文、右侧上下文以及当前位置本身的贡献共同融合，
    再通过归一化分母得到 y[i]，这使得输出同时感知双向上下文，因此特别适合视觉 token 或序列特征建模。

    执行逻辑
    - 根据 block 与 thread 索引确定当前线程负责的样本 b、通道 c 与 token 分块编号 token_id
    - 计算该线程对应的分块起点 _t、分块长度 _tokenLength 以及样本通道偏移 _offset
    - 从全局内存读取当前通道对应的 u、w 以及 k、v、y 的基地址
    - 在本地分块内同时执行：
      - 正向递推得到 c、d、o1
      - 反向递推得到 a、b、o2
    - 通过 __shfl_sync 在 warp 内收集其他 token 分块的边界统计量，构建跨分块的右侧与左侧上下文
    - 修正当前分块的初始前向统计量，避免重复计入当前起点
    - 对当前分块内每个位置计算最终输出 y[ii]
    - 在生成每个位置输出后，增量更新双向递推状态，供下一个位置使用

    参数分析 (Args)
    - B: size_t，批大小
    - T: size_t，序列长度
    - C: size_t，通道数
    - _w: const scalar_t*，形状为 (C,) 的逐通道衰减参数
    - _u: const scalar_t*，形状为 (C,) 的逐通道偏置/增益参数
    - _k: const scalar_t*，形状为 (B,T,C) 的 key 张量线性指针
    - _v: const scalar_t*，形状为 (B,T,C) 的 value 张量线性指针
    - _y: scalar_t*，形状为 (B,T,C) 的输出张量线性指针

    返回值 (Returns)
    - 无显式返回值；结果直接写入全局内存 _y

    变量维度分析
    - idx: 标量 int，对应样本-通道平面的线性索引，范围通常为 [0, B*C)
    - token_id: 标量 int，对应当前线程处理的 token 分块编号，范围通常为 [0, TOKEN_SPLIT)
    - _b: 标量 int，当前样本索引
    - _c: 标量 int，当前通道索引
    - _T: 标量 int，每个 token 分块的理论长度，约为 ceil(T / TOKEN_SPLIT)
    - _t: 标量 int，当前分块起始 token 下标
    - _offset: 标量 int，当前样本与通道在线性内存中的基偏移
    - _tokenLength: 标量 int，当前分块实际包含的 token 数，末块可能小于 _T
    - k/v/y: 指针，语义上对应固定样本 b、固定通道 c 下长度为 T 的一维序列
    - a,b,c,d,o1,o2,o3,o4,a2,b2,c2,d2: 标量递推状态，用于双向归一化加权累积
    - ii/nini/ii2: 标量 int，表示固定通道下某个时间位置在线性内存中的步长偏移，通常等于 t*C

    举例
    - 若 B=2, T=100, C=64, TOKEN_SPLIT=32，则每个样本-通道对会被最多 32 个线程分段处理
    - 每段长度 _T = ceil(100/32) = 4
    - 对于某一固定 b,c，token_id=0 处理大致区间 [0,4)，token_id=1 处理 [4,8)，以此类推
    - 每个线程先在本分段内部进行局部双向统计，再通过 warp shuffle 融合其他分段信息，
      最终得到该分段内所有位置的输出
    */

    const int idx = blockIdx.x * blockDim.y + threadIdx.y; // idx表示: 当前线程负责的“样本-通道”线性索引；维度为: 标量int；idx = b*C + c；其中同一 threadIdx.y 对应同一个通道槽位
    // const int channel_id = threadIdx.y; // #* 已注释: channel_id 原本可直接表示 block 内的通道线程索引；当前实现改用 idx 推导全局样本-通道索引
    const int token_id = threadIdx.x; // token_id表示: 当前线程在 token 分块维度上的编号；维度为: 标量int；范围通常为 [0, TOKEN_SPLIT)；用于处理序列的某一段
    const int _b = idx / C; // _b表示: 当前线程负责的样本索引；维度为: 标量int；由线性索引 idx 映射回 batch 维
    const int _c = idx % C; // _c表示: 当前线程负责的通道索引；维度为: 标量int；由线性索引 idx 映射回 channel 维
    const int _T = (T + TOKEN_SPLIT - 1) / TOKEN_SPLIT; // _T表示: 每个 token 分块的理论长度；维度为: 标量int；计算方式为 ceil(T / TOKEN_SPLIT)保证所有 token 被覆盖
    const int _t = _T * token_id; // _t表示: 当前 token 分块的起始 token 下标；维度为: 标量int；当前线程将从位置 _t 开始处理
    const int _offset = _b * T * C + _c; // _offset表示: 当前样本 _b 与当前通道 _c 在线性内存中的基偏移；维度为: 标量int；固定该偏移后沿 token 步进 C 即可访问同一通道序列
    const int _t_lim = T - _t; // _t_lim表示: 从当前分块起点到序列末尾剩余的 token 数；维度为: 标量int；可能小于 _T尤其在最后几个分块
    const int _tokenLength = min(_t_lim, _T); // _tokenLength表示: 当前分块实际需要处理的 token 数；维度为: 标量int；正常分块为 _T末尾分块可能更短
    scalar_t u = _u[_c]; // u表示: 当前通道的偏置/增益参数；维度为: 标量scalar_t；u 对本线程负责的整条通道序列共享
    scalar_t w = _w[_c]; // w表示: 当前通道的衰减参数；维度为: 标量scalar_t；w 控制远距离 token 贡献的指数衰减速度
    const scalar_t *__restrict__ const k = _k + _offset; // k表示: 固定样本 _b、固定通道 _c 后的 key 序列基地址；维度为: 长度T的一维逻辑序列指针；k[i*C] 表示第 i 个 token 的 key
    const scalar_t *__restrict__ const v = _v + _offset; // v表示: 固定样本 _b、固定通道 _c 后的 value 序列基地址；维度为: 长度T的一维逻辑序列指针；v[i*C] 表示第 i 个 token 的 value
    scalar_t *__restrict__ const y = _y + _offset; // y表示: 固定样本 _b、固定通道 _c 后的输出序列基地址；维度为: 长度T的一维逻辑序列指针；y[i*C] 表示第 i 个 token 的输出

    scalar_t a = 0, b = 0, c = 0, d = 0; // a表示: 反向 value 加权累积量；维度为: 标量scalar_t；b表示: 反向归一化分母累积量；c表示: 正向 value 加权累积量；d表示: 正向归一化分母累积量
    scalar_t o1 = MIN_VALUE, o2 = MIN_VALUE; // o1表示: 正向递推的对数域最大值基准；维度为: 标量scalar_t；o2表示: 反向递推的对数域最大值基准；初值为极小值以表示“尚无有效项”
    // #* 接下来这段代码块的主要功能: 在当前 token 分块内部同时计算正向与反向的局部递推统计量
    for (int i = _t; i < (_t + _tokenLength); i++){ // i表示: 当前分块内部遍历的全局 token 下标；维度为: 标量int；范围为 [_t, _t+_tokenLength)
        const int ii = i * C; // ii表示: 当前 token i 在固定样本/固定通道视角下的线性步进偏移；维度为: 标量int；k[ii]/v[ii]/y[ii] 分别访问位置 i
        scalar_t no = max(o1, k[ii] - w * (i - _t)); // no表示: 正向递推更新后的新最大值基准；维度为: 标量scalar_t；比较旧基准 o1 与当前项的对数权重以保持稳定
        scalar_t e1 = exp(o1 - no); // e1表示: 旧正向累积量在新基准 no 下的缩放系数；维度为: 标量scalar_t；用于将旧状态重标定到新基准
        scalar_t e3 = exp(k[ii] - w * (i - _t) - no); // e3表示: 当前 token 在新基准 no 下的指数权重；维度为: 标量scalar_t；对应当前位置对正向累积的贡献
        c = e1 * c + e3 * v[ii]; // c表示: 更新后的正向 value 加权累积量；维度为: 标量scalar_t；旧累积缩放后加上当前位置的加权 value
        d = e1 * d + e3; // d表示: 更新后的正向归一化分母累积量；维度为: 标量scalar_t；与 c 配套形成加权平均的分母
        o1 = no; // o1表示: 正向递推新的对数域最大值基准；维度为: 标量scalar_t；供下一步递推使用
        const int ni = 2 * _t + _tokenLength - 1 - i; // ni表示: 与当前正向位置 i 对称的反向遍历 token 下标；维度为: 标量int；使同一循环中可同时处理分块内的逆序位置
        const int nini = ni * C; // nini表示: 反向位置 ni 在线性内存中的步进偏移；维度为: 标量int；访问 k[nini]/v[nini]
        const int exp_w = _t + _tokenLength - ni; // exp_w表示: 反向递推中对应的相对距离权重步数；维度为: 标量int；决定 w 的衰减尺度
        no = max(o2, k[nini] - w * exp_w); // no表示: 反向递推更新后的新最大值基准；维度为: 标量scalar_t；用于稳定地融合右侧上下文
        scalar_t e2 = exp(o2 - no); // e2表示: 旧反向累积量在新基准 no 下的缩放系数；维度为: 标量scalar_t
        e3 = exp(k[nini] - w * exp_w - no); // e3表示: 当前反向位置 ni 在新基准 no 下的指数权重；维度为: 标量scalar_t
        a = e2 * a + e3 * v[nini]; // a表示: 更新后的反向 value 加权累积量；维度为: 标量scalar_t；聚合来自右侧方向的上下文
        b = e2 * b + e3; // b表示: 更新后的反向归一化分母累积量；维度为: 标量scalar_t
        o2 = no; // o2表示: 反向递推新的对数域最大值基准；维度为: 标量scalar_t
    }
    // #* 代码块结束后核心量说明: c,d,o1 表示当前分块内从左到右的局部统计；a,b,o2 表示当前分块内从右到左的局部统计；它们尚未融合跨分块信息

    scalar_t a2 = 0, b2 = 0, c2 = 0, d2 = 0; // a2表示: 融合更早分块后的反向 value 累积；b2表示: 融合更早分块后的反向分母；c2表示: 融合更晚分块后的正向 value 累积；d2表示: 融合更晚分块后的正向分母
    scalar_t o3 = MIN_VALUE, o4 = MIN_VALUE; // o3表示: 正向跨分块融合时的对数域最大值基准；o4表示: 反向跨分块融合时的对数域最大值基准；初始为极小值
    // #* 接下来这段代码块的主要功能: 融合当前分块左侧所有分块的反向统计量构造来自“过去分块”的右向上下文
    for (int i = 0; i < token_id; i++) { // i表示: 比当前 token_id 更靠前的分块编号；维度为: 标量int；这些分块在反向视角上会影响当前分块
        const int exp_w = (token_id - i - 1) * _T; // exp_w表示: 当前分块与第 i 个分块之间的整块距离对应的衰减步数；维度为: 标量int；以分块长度 _T 为单位
        scalar_t no = max(__shfl_sync(0Xffffffff, o2, i) - w * exp_w, o4); // no表示: 反向跨分块融合的新基准；维度为: 标量scalar_t；__shfl_sync 从 warp 中取出第 i 个线程的 o2
        a2 = a2 * exp(o4 - no) + __shfl_sync(0Xffffffff, a, i) * exp(__shfl_sync(0Xffffffff, o2, i) - w * exp_w - no); // a2表示: 累积所有左侧分块传来的反向 value 统计；维度为: 标量scalar_t；旧状态与新块贡献都重标定到 no
        b2 = b2 * exp(o4 - no) + __shfl_sync(0Xffffffff, b, i) * exp(__shfl_sync(0Xffffffff, o2, i) - w * exp_w - no); // b2表示: 累积所有左侧分块传来的反向分母统计；维度为: 标量scalar_t
        o4 = no; // o4表示: 更新后的反向跨分块基准；维度为: 标量scalar_t；供下一个分块继续融合
    }
    // #! __shfl_sync: warp 内线程间寄存器级通信原语；这里假设一个 warp 中 token_id 对应不同分块避免额外共享内存与同步开销
    a = a2; // a表示: 融合完所有左侧分块后的反向 value 统计；维度为: 标量scalar_t；替换原本仅分块内的局部 a
    b = b2; // b表示: 融合完所有左侧分块后的反向分母统计；维度为: 标量scalar_t；替换原本仅分块内的局部 b
    o2 = o4; // o2表示: 融合完所有左侧分块后的反向对数基准；维度为: 标量scalar_t；后续输出计算直接使用
    // #* 代码块结束后核心量说明: a,b,o2 现在表示“当前分块左侧所有分块”汇总而来的反向上下文统计

    // #* 接下来这段代码块的主要功能: 融合当前分块及其右侧所有分块的正向统计量构造来自“未来分块”的左向上下文
    for (int i = token_id; i < TOKEN_SPLIT; i++){ // i表示: 当前及更靠后的分块编号；维度为: 标量int；这些分块在正向视角上会影响当前分块内部的输出
        const int exp_w = (i - token_id) * _T; // exp_w表示: 第 i 个分块相对当前分块的整块距离对应的衰减步数；维度为: 标量int
        scalar_t no = max(__shfl_sync(0Xffffffff, o1, i) - w * exp_w, o3); // no表示: 正向跨分块融合的新基准；维度为: 标量scalar_t；从 warp 中读取第 i 个线程的局部 o1
        c2 = c2 * exp(o3 - no) + __shfl_sync(0Xffffffff, c, i) * exp(__shfl_sync(0Xffffffff, o1, i) - w * exp_w - no); // c2表示: 累积当前及右侧分块传来的正向 value 统计；维度为: 标量scalar_t
        d2 = d2 * exp(o3 - no) + __shfl_sync(0Xffffffff, d, i) * exp(__shfl_sync(0Xffffffff, o1, i) - w * exp_w - no); // d2表示: 累积当前及右侧分块传来的正向分母统计；维度为: 标量scalar_t
        o3 = no; // o3表示: 更新后的正向跨分块基准；维度为: 标量scalar_t
    }
    // #* 代码块结束后核心量说明: c2,d2,o3 表示“当前分块及其右侧所有分块”聚合后的正向统计

    c = c2 - exp(k[_t * C] - o3) * v[_t * C]; // c表示: 修正后的正向 value 统计；维度为: 标量scalar_t；从聚合结果中去掉当前分块起始位置的重复贡献避免后续当前位置输出重复计数
    d = d2 - exp(k[_t * C] - o3); // d表示: 修正后的正向分母统计；维度为: 标量scalar_t；与 c 配套去掉起始位置的重复权重
    o1 = o3; // o1表示: 当前输出阶段使用的正向基准；维度为: 标量scalar_t；继承自跨分块聚合后的最大值基准
    // #! 数值提醒: 这里通过减去 exp(k[_t*C]-o3) 项实现边界修正若分母极小则后续依赖 EPS 保持稳定
    // #* 接下来这段代码块的主要功能: 在当前分块内逐位置计算最终输出并在线更新双向递推状态
    for (int i = _t; i < (_t + _tokenLength); i++) { // i表示: 当前分块内待输出的全局 token 下标；维度为: 标量int
        const int ii = i * C; // ii表示: 当前 token i 对应的线性内存步进偏移；维度为: 标量int；用于访问 k[ii]、v[ii]、y[ii]
        scalar_t no = max(o1, u + k[ii]); // no表示: 当前输出融合时先在“正向上下文基准”和“当前位置自项基准”之间取最大值；维度为: 标量scalar_t
        no = max(no, o2); // no表示: 当前输出融合的最终对数域最大值基准；维度为: 标量scalar_t；综合正向、反向与当前位置三部分
        scalar_t e1 = exp(o1 - no); // e1表示: 正向上下文部分在最终基准 no 下的缩放系数；维度为: 标量scalar_t
        scalar_t e2 = exp(o2 - no); // e2表示: 反向上下文部分在最终基准 no 下的缩放系数；维度为: 标量scalar_t
        scalar_t e3 = exp(u + k[ii] - no); // e3表示: 当前位置自项在最终基准 no 下的缩放系数；维度为: 标量scalar_t；对应当前位置自身 value 的权重
        y[ii] = (c * e1 + a * e2 + e3 * v[ii])/(d * e1 + b * e2 + e3 + EPS); // y[ii]表示: 当前位置 i 的最终 BiWKV 输出；维度为: 标量scalar_t；分子为双向上下文与自项的 value 加权和分母为对应归一化权重和
        // #* 分母加入 EPS避免在极端情况下 d*e1 + b*e2 + e3 过小导致数值发散或除零
        // update a, b, c, d // #* 注释说明: 下面开始增量更新左右方向的递推状态为下一个 token 的输出做准备
        const int ii2 = ((i + 1) % T) * C; // ii2表示: 下一个 token 位置在线性内存中的步进偏移；维度为: 标量int；当 i==T-1 时通过 %T 回绕到 0
        no = max(o2 - w, k[ii]); // no表示: 更新反向统计时的新基准；维度为: 标量scalar_t；旧反向上下文整体衰减一层后与当前位置 key 竞争基准
        e2 = exp(o2 - w - no); // e2表示: 旧反向统计在新基准下的缩放系数；维度为: 标量scalar_t
        e3 = exp(k[ii] - no); // e3表示: 当前当前位置并入反向统计时的权重；维度为: 标量scalar_t
        a = e2 * a + e3 * v[ii]; // a表示: 向前推进一个位置后新的反向 value 统计；维度为: 标量scalar_t；将当前位置并入“左侧历史”
        b = e2 * b + e3; // b表示: 向前推进一个位置后新的反向分母统计；维度为: 标量scalar_t
        o2 = no; // o2表示: 更新后的反向对数基准；维度为: 标量scalar_t
        no = max(o1 + w, k[ii2] + w); // no表示: 更新正向统计时的新基准；维度为: 标量scalar_t；旧正向上下文整体平移同时考虑移除/引入边界位置
        e1 = exp(o1 + w - no); // e1表示: 旧正向统计在新基准下的缩放系数；维度为: 标量scalar_t
        e3 = exp(k[ii2] + w - no); // e3表示: 与下一个位置相关的边界修正权重；维度为: 标量scalar_t；用于从 c,d 中移除将要跨越的元素贡献
        c = e1 * c - e3 * v[ii2]; // c表示: 向前推进一个位置后新的正向 value 统计；维度为: 标量scalar_t；通过减法移除边界项实现滑动更新
        d = e1 * d - e3; // d表示: 向前推进一个位置后新的正向分母统计；维度为: 标量scalar_t
        o1 = no; // o1表示: 更新后的正向对数基准；维度为: 标量scalar_t；供下一个位置输出使用
    }
    // #* 代码块结束后核心量说明: 当前线程负责分块内所有位置的 y 已写回全局内存；a,b,o2 与 c,d,o1 已在遍历过程中完成逐位置滑动更新
}


template <typename scalar_t>
__global__ void biwkv4_cuda_backward_kernel(
    size_t B, 
    size_t T, 
    size_t C,
    const scalar_t *__restrict__ const _w, 
    const scalar_t *__restrict__ const _u, 
    const scalar_t *__restrict__ const _k, 
    const scalar_t *__restrict__ const _v, 
    const scalar_t *__restrict__ const _gy,
    scalar_t *__restrict__ const _gw, 
    scalar_t *__restrict__ const _gu, 
    scalar_t *__restrict__ const _gk, 
    scalar_t *__restrict__ const _gv,
    scalar_t *__restrict__ const _y,
    scalar_t *__restrict__ const _z,
    scalar_t *__restrict__ const _zexp
    ) {

    const int idx = blockIdx.x * blockDim.y + threadIdx.y;
    const int channel_id = threadIdx.y;
    const int token_id = threadIdx.x;
    const int _b = idx / C;
    const int _c = idx % C;
    const int _T = (T + TOKEN_SPLIT - 1) / TOKEN_SPLIT;
    const int _t = _T * token_id;
    const int _offset = _b * T * C + _c;
    const int _t_lim = T - _t;
    const int _tokenLength = min(_t_lim, _T);
    scalar_t u = _u[_c];
    scalar_t w = _w[_c];
    const scalar_t *__restrict__ const k = _k + _offset;
    const scalar_t *__restrict__ const v = _v + _offset;
    const scalar_t *__restrict__ const gy = _gy + _offset;
    scalar_t *__restrict__ const y = _y + _offset;
    scalar_t *__restrict__ const z = _z + _offset;
    scalar_t *__restrict__ const zexp = _zexp + _offset;
    scalar_t *__restrict__ const gk = _gk + _offset;
    scalar_t *__restrict__ const gv = _gv + _offset;

    // MaxOp<float> max;
    // for saving smem, del Sc, Sd, Sdcdw, Sdddw, So1
    __shared__ scalar_t Sa[TOKEN_SPLIT][CHANNEL_LEN], Sb[TOKEN_SPLIT][CHANNEL_LEN];
    __shared__ scalar_t Sdadw[TOKEN_SPLIT][CHANNEL_LEN], Sdbdw[TOKEN_SPLIT][CHANNEL_LEN];
    __shared__ scalar_t So2[TOKEN_SPLIT][CHANNEL_LEN];
    scalar_t a = 0, b = 0, c = 0, d = 0;
    scalar_t dadw = 0, dbdw = 0, dcdw = 0, dddw = 0;
    scalar_t o1 = MIN_VALUE, o2 = MIN_VALUE;
    for (int i = _t; i < (_t + _tokenLength); i++){
        const int ii = i * C;
        scalar_t no = max(o1, k[ii] - w * (i - _t));
        scalar_t e1 = exp(o1 - no);
        scalar_t e3 = exp(k[ii] - w * (i - _t) - no);
        dcdw = dcdw * e1 - (i - _t) * e3 * v[ii];
        dddw = dddw * e1 - (i - _t) * e3;
        c = e1 * c + e3 * v[ii];
        d = e1 * d + e3;
        o1 = no;
        const int ni = 2 * _t + _tokenLength - 1 - i;
        const int nini = ni * C;
        const int exp_w = _t + _tokenLength - ni;
        no = max(o2, k[nini] - w * exp_w);
        scalar_t e2 = exp(o2 - no);
        e3 = exp(k[nini] - w * exp_w - no);
        dadw = dadw * e2 - exp_w * e3 * v[nini];
        dbdw = dbdw * e2 - exp_w * e3;
        a = e2 * a + e3 * v[nini];
        b = e2 * b + e3;
        o2 = no;
    }
    __syncthreads();
    So2[token_id][channel_id] = o2;
    Sa[token_id][channel_id] = a;
    Sb[token_id][channel_id] = b;
    Sdadw[token_id][channel_id] = dadw;
    Sdbdw[token_id][channel_id] = dbdw;
    __syncthreads();
    a = 0;
    b = 0;
    dadw = 0;
    dbdw = 0;
    o2 = MIN_VALUE;

    scalar_t a2 = 0, b2 = 0, c2 = 0, d2 = 0, dadw2 = 0, dbdw2 = 0, dcdw2 = 0, dddw2 = 0;
    scalar_t o3 = MIN_VALUE, o4 = MIN_VALUE;

    for (int i = 0; i < token_id; i++){
        const int exp_w = (token_id - i - 1) * _T;
        scalar_t no = max(So2[i][channel_id] - w * exp_w, o2);
        a = a * exp(o2 - no) + Sa[i][channel_id] * exp(So2[i][channel_id] - w * exp_w - no);
        b = b * exp(o2 - no) + Sb[i][channel_id] * exp(So2[i][channel_id] - w * exp_w - no);
        dadw = dadw * exp(o2 - no) + (Sdadw[i][channel_id] - exp_w * Sa[i][channel_id])
            * exp(So2[i][channel_id] - w * exp_w - no);
        dbdw = dbdw * exp(o2 - no) + (Sdbdw[i][channel_id] - exp_w * Sb[i][channel_id])
            * exp(So2[i][channel_id] - w * exp_w - no);
        o2 = no;
    }
    __syncthreads();
    So2[token_id][channel_id] = o1;
    Sa[token_id][channel_id] = c;
    Sb[token_id][channel_id] = d;
    Sdadw[token_id][channel_id] = dcdw;
    Sdbdw[token_id][channel_id] = dddw;
    __syncthreads();
    c = 0;
    d = 0;
    dcdw = 0;
    dddw = 0;
    o1 = MIN_VALUE;
    for (int i = token_id; i < TOKEN_SPLIT; i++){
        const int exp_w = (i - token_id) * _T;
        scalar_t no = max(So2[i][channel_id] - w * exp_w, o1);
        c = c * exp(o1 - no) + Sa[i][channel_id] * exp(So2[i][channel_id] - w * exp_w - no);
        d = d * exp(o1 - no) + Sb[i][channel_id] * exp(So2[i][channel_id] - w * exp_w - no);
        dcdw = dcdw * exp(o1 - no) + (Sdadw[i][channel_id] - exp_w * Sa[i][channel_id])
            * exp(So2[i][channel_id] - w * exp_w - no);
        dddw = dddw * exp(o1 - no) + (Sdbdw[i][channel_id] - exp_w * Sb[i][channel_id])
            * exp(So2[i][channel_id] - w * exp_w - no);
        o1 = no;
        // const int exp_w = (i - token_id) * _T;
        // scalar_t no = max(__shfl_sync(0Xffffffff, o1, i) - w * exp_w, o3);
        // c2 = c2 * exp(o3 - no) + __shfl_sync(0Xffffffff, c, i) * exp(__shfl_sync(0Xffffffff, o1, i) - w * exp_w - no);
        // d2 = d2 * exp(o3 - no) + __shfl_sync(0Xffffffff, d, i) * exp(__shfl_sync(0Xffffffff, o1, i) - w * exp_w - no);
        // dcdw2 = dcdw2 * exp(o3 - no) + (__shfl_sync(0Xffffffff, dcdw, i) - exp_w * __shfl_sync(0Xffffffff, c, i))
        //      * exp(__shfl_sync(0Xffffffff, o1, i) - w * exp_w - no);
        // dddw2 = dddw2 * exp(o3 - no) + (__shfl_sync(0Xffffffff, dddw, i) - exp_w * __shfl_sync(0Xffffffff, d, i))
        //      * exp(__shfl_sync(0Xffffffff, o1, i) - w * exp_w - no);
        // o3 = no;
    }
    c -= exp(k[_t * C] - o1) * v[_t * C];
    d -= exp(k[_t * C] - o1);
    // c = c2 - exp(k[_t * C] - o3) * v[_t * C];
    // d = d2 - exp(k[_t * C] - o3);
    // dcdw = dcdw2;
    // dddw = dddw2;
    // o1 = o3;

    scalar_t gw = 0, gu = 0;
    scalar_t gc = 0, gd = 0, ga = 0, gb = 0;
    scalar_t go1 = MIN_VALUE, go2 = MIN_VALUE;
    for (int i = _t; i < (_t + _tokenLength); i++) {
        const int ii = i * C;
        scalar_t no = max(o1, u + k[ii]);
        no = max(no, o2);
        scalar_t e1 = exp(o1 - no);
        scalar_t e2 = exp(o2 - no);
        scalar_t e3 = exp(u + k[ii] - no);
        scalar_t num = (c * e1 + a * e2 + e3 * v[ii]);
        scalar_t iden = 1 / (d * e1 + b * e2 + e3 + EPS);
        y[ii] = num * iden;
        z[ii] = iden;
        zexp[ii] = -no;
        gw += gy[ii] * (dadw - dbdw * (num * iden /*y[ii]*/)) * iden * e2;
        gw += gy[ii] * (dcdw - dddw * (num * iden /*y[ii]*/)) * iden * e1;
        gu += gy[ii] * (v[ii] - (num * iden /*y[ii]*/)) * e3 * iden;
        gk[ii] = gy[ii] * iden * (v[ii] - (num * iden /*y[ii]*/)) * e3;
        gv[ii] = gy[ii] * iden * e3;
        // cal gc & gd for gk & gv
        scalar_t gno = max(- w + go1, -no);
        e1 = exp(- w + go1 - gno);
        e3 = gy[ii] * iden  * exp(- no - gno);
        gc = e1 * gc + e3 * (num * iden /*y[ii]*/);
        gd = e1 * gd + e3;
        go1 = gno;

        // update a, b, c, d
        const int ii2 = ((i + 1) % T) * C;
        no = max(o2 - w, k[ii]);
        e2 = exp(o2 - w - no);
        e3 = exp(k[ii] - no);
        dadw = e2 * (dadw - a);
        dbdw = e2 * (dbdw - b);
        a = e2 * a + e3 * v[ii];
        b = e2 * b + e3;
        o2 = no;
        no = max(o1 + w, k[ii2] + w);
        e1 = exp(o1 + w - no);
        e3 = exp(k[ii2] + w - no);
        dcdw = e1 * (c + dcdw) - e3 * v[ii2];
        dddw = e1 * (d + dddw) - e3;
        c = e1 * c - e3 * v[ii2];
        d = e1 * d - e3;
        o1 = no;
    }
    atomicAdd(&_gw[_c], gw);
    atomicAdd(&_gu[_c], gu);
    for (int i = _t + _tokenLength - 1; i >=_t ; i--) {
        const int ii = i * C;
        scalar_t gno = max(-w + go2, zexp[ii]);
        scalar_t e2 = exp(-w + go2 - gno);
        scalar_t e3 = gy[ii] * z[ii] * exp(zexp[ii] - gno);
        ga = e2 * ga + e3 * y[ii];
        gb = e2 * gb + e3;
        go2 = gno;
    }
    __syncthreads();
    Sa[token_id][channel_id] = gc;
    Sb[token_id][channel_id] = gd;
    So2[token_id][channel_id] = go1;
    __syncthreads();
    gc = 0;
    gd = 0;
    go1 = MIN_VALUE;
    for (int i = 0; i < token_id; i++){
        const int exp_w = (token_id - i - 1) * _T;
        scalar_t gno = max(So2[i][channel_id] - w * exp_w, go1);
        gc = gc * exp(go1 - gno) + Sa[i][channel_id] * exp(So2[i][channel_id] - w * exp_w - gno);
        gd = gd * exp(go1 - gno) + Sb[i][channel_id] * exp(So2[i][channel_id] - w * exp_w - gno);
        go1 = gno;
    }

    __syncthreads();
    Sa[token_id][channel_id] = ga;
    Sb[token_id][channel_id] = gb;
    So2[token_id][channel_id] = go2;
    __syncthreads();
    ga = 0;
    gb = 0;
    go2 = MIN_VALUE;
    for (int i = token_id + 1; i < TOKEN_SPLIT; i++){
        const int exp_w = (i - token_id - 1) * _T;
        scalar_t gno = max(So2[i][channel_id] - w * exp_w, go2);
        ga = ga * exp(go2 - gno) + Sa[i][channel_id] * exp(So2[i][channel_id] - w * exp_w - gno);
        gb = gb * exp(go2 - gno) + Sb[i][channel_id] * exp(So2[i][channel_id] - w * exp_w - gno);
        go2 = gno;
    }

    for (int i = _t; i < (_t + _tokenLength); i++) {
        const int ii = i * C;
        const int ni = 2 * _t + _tokenLength - 1 - i;
        const int nini = ni * C;
        gk[ii] += exp(k[ii] + go1) * (gd * v[ii] - gc);
        gk[nini] += exp(k[nini] + go2) * (gb * v[nini] - ga);
        gv[ii] += exp(k[ii] + go1) * gd;
        gv[nini] += exp(k[nini] + go2) * gb;
        scalar_t gno = max(-w + go1, zexp[ii]);
        scalar_t e1 = exp(-w + go1 - gno);
        scalar_t e3 = gy[ii] * z[ii]  * exp(zexp[ii] - gno);
        gc = e1 * gc + e3 * y[ii];
        gd = e1 * gd + e3;
        go1 = gno;
        gno = max(-w + go2, zexp[nini]);
        scalar_t e2 = exp(-w + go2 - gno);
        e3 = gy[nini] * z[nini] * exp(zexp[nini] - gno);
        ga = e2 * ga + e3 * y[nini];
        gb = e2 * gb + e3;
        go2 = gno;
    }
}


torch::Tensor biwkv4_cuda_forward(
    torch::Tensor w, 
    torch::Tensor u, 
    torch::Tensor k, 
    torch::Tensor v) {

    const auto batch_size = k.size(0);
    const auto num_tokens = k.size(1);
    const auto num_channels = k.size(2);

    auto y = torch::zeros_like(k);
    
    assert(num_channels >= CHANNEL_LEN);
    const dim3 threads(TOKEN_SPLIT, CHANNEL_LEN);
    assert(batch_size * num_channels % threads.y == 0);
    const dim3 blocks(batch_size * num_channels / threads.y);

    AT_DISPATCH_FLOATING_TYPES(k.type(), "bi_wkv_forward_cuda", ([&] {
        biwkv4_cuda_forward_kernel<scalar_t><<<blocks, threads>>>(
            batch_size,
            num_tokens,
            num_channels,
            w.data_ptr<scalar_t>(),
            u.data_ptr<scalar_t>(),
            k.data_ptr<scalar_t>(),
            v.data_ptr<scalar_t>(),
            y.data_ptr<scalar_t>());
    }));
    return y;
}

std::vector<torch::Tensor> biwkv4_cuda_backward(
    torch::Tensor w, 
    torch::Tensor u, 
    torch::Tensor k, 
    torch::Tensor v, 
    torch::Tensor gy) {

    const auto batch_size = k.size(0);
    const auto num_tokens = k.size(1);
    const auto num_channels = k.size(2);
    auto gw = torch::zeros_like(w);
    auto gu = torch::zeros_like(u);
    auto gk = torch::zeros_like(k);
    auto gv = torch::zeros_like(v);
    auto y = torch::zeros_like(k);
    auto z = torch::zeros_like(k);
    auto zexp = torch::zeros_like(k);

    assert(num_channels >= CHANNEL_LEN);
    const dim3 threads(TOKEN_SPLIT, CHANNEL_LEN);
    assert(batch_size * num_channels % threads.y == 0);
    const dim3 blocks(batch_size * num_channels / threads.y);

    AT_DISPATCH_FLOATING_TYPES(k.type(), "bi_wkv_backward_cuda", ([&] {
        biwkv4_cuda_backward_kernel<scalar_t><<<blocks, threads>>>(
            batch_size,
            num_tokens,
            num_channels,
            w.data_ptr<scalar_t>(),
            u.data_ptr<scalar_t>(),
            k.data_ptr<scalar_t>(),
            v.data_ptr<scalar_t>(),
            gy.data_ptr<scalar_t>(),
            gw.data_ptr<scalar_t>(),
            gu.data_ptr<scalar_t>(),
            gk.data_ptr<scalar_t>(),
            gv.data_ptr<scalar_t>(),
            y.data_ptr<scalar_t>(),
            z.data_ptr<scalar_t>(),
            zexp.data_ptr<scalar_t>());
    }));
    return {gw, gu, gk, gv};
}