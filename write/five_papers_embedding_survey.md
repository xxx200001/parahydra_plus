# 5 篇 Embedding / Channel Attention 论文源码整理归纳

按照导师要求，搜索 5 篇做了 embedding 或 channel attention 的文章，阅读源码，整理归纳它们的设计思想和实现细节。

---

## 论文 1: SENet — Squeeze-and-Excitation Networks

- **论文**: Squeeze-and-Excitation Networks (CVPR 2018)
- **作者**: Jie Hu, Li Shen, Gang Sun
- **GitHub**: [hujie-frank/SENet](https://github.com/hujie-frank/SENet)
- **核心任务**: 图像分类（通用 CNN 增强模块）

### 核心思想

> 不同通道的重要性不同。用一个轻量级模块自动学习"每个通道应该被放大还是抑制"。

### 完整源码

```python
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        # Squeeze: 全局平均池化，把 (B, C, H, W) 压成 (B, C)
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        
        # Excitation: 瓶颈结构 MLP
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),  # C → C/16  降维！
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),  # C/16 → C  升回来
            nn.Sigmoid()  # 输出 0~1 的通道权重
        )

    def forward(self, x):
        batch, channels, _, _ = x.size()
        # Squeeze: (B, C, H, W) → (B, C)
        y = self.squeeze(x).view(batch, channels)
        # Excitation: (B, C) → (B, C/16) → (B, C)
        y = self.excitation(y).view(batch, channels, 1, 1)
        # Scale: 逐通道缩放
        return x * y.expand_as(x)
```

### 维度设计分析

| 步骤 | 输入维度 | 输出维度 | 目的 |
|------|---------|---------|------|
| Squeeze (GAP) | $(B, C, H, W)$ | $(B, C)$ | 消除空间维度，提取全局统计量 |
| FC1 (降维) | $(B, C)$ | $(B, C/r)$ | **瓶颈降维**，$r=16$，逼迫学习关键模式 |
| ReLU | $(B, C/r)$ | $(B, C/r)$ | 引入**非线性** |
| FC2 (升维) | $(B, C/r)$ | $(B, C)$ | 恢复到原通道数 |
| Sigmoid | $(B, C)$ | $(B, C)$ | 归一化到 $[0, 1]$ |
| Scale | $(B, C, H, W)$ | $(B, C, H, W)$ | 逐通道乘权重 |

### 关键设计决策

1. **用 GAP 而不是保留空间维度**：通道重要性是全局属性，不需要保留空间位置信息
2. **瓶颈降维 $C \to C/r$**：不是直接 $C \to C$ 的映射！降维强制网络压缩信息、学习最本质的通道间关系
3. **ReLU 非线性**：纯线性映射 $C \to C/r \to C$ 等价于一个 $C \to C$ 的低秩矩阵。加了 ReLU 才有真正的非线性表达力
4. **Sigmoid 输出**：不是用 attention（softmax），而是独立的逐通道 gate，每个通道的权重互不影响

---

## 论文 2: CBAM — Convolutional Block Attention Module

- **论文**: CBAM: Convolutional Block Attention Module (ECCV 2018)
- **作者**: Sanghyun Woo, Jongchan Park, Joon-Young Lee, In So Kweon
- **GitHub**: [Jongchan/attention-module](https://github.com/Jongchan/attention-module)
- **核心任务**: 图像分类/检测（通用 CNN 增强模块）

### 核心思想

> Attention 分两步：先决定"**关注哪些通道**"(what)，再决定"**关注哪些位置**"(where)。两者串行执行。

### 完整源码

```python
class ChannelAttention(nn.Module):
    """通道注意力：决定 WHAT 重要"""
    def __init__(self, in_planes, reduction_ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # 共享的 MLP（两路 pooling 共用同一个网络）
        self.mlp = nn.Sequential(
            nn.Linear(in_planes, in_planes // reduction_ratio, bias=False),  # 降维
            nn.ReLU(inplace=True),
            nn.Linear(in_planes // reduction_ratio, in_planes, bias=False)   # 升维
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 两路 pooling：捕获不同的统计量
        avg_out = self.mlp(self.avg_pool(x).view(x.size(0), -1))  # 平均值路径
        max_out = self.mlp(self.max_pool(x).view(x.size(0), -1))  # 最大值路径
        # 两路合并
        out = self.sigmoid(avg_out + max_out)
        return out.view(x.size(0), x.size(1), 1, 1) * x


class SpatialAttention(nn.Module):
    """空间注意力：决定 WHERE 重要"""
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = 3 if kernel_size == 7 else 1
        # 2 通道输入（avg + max），1 通道输出
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 沿通道维度做 pooling：(B, C, H, W) → (B, 1, H, W)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        # 拼接 + 7×7 卷积 → 空间注意力图
        x_out = self.conv(torch.cat([avg_out, max_out], dim=1))
        return self.sigmoid(x_out) * x


class CBAM(nn.Module):
    """串行: Channel → Spatial"""
    def __init__(self, in_planes, reduction_ratio=16, kernel_size=7):
        super().__init__()
        self.channel_attn = ChannelAttention(in_planes, reduction_ratio)
        self.spatial_attn = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_attn(x)   # 先做通道注意力
        x = self.spatial_attn(x)   # 再做空间注意力
        return x
```

### 维度设计分析

| 模块 | 输入 | 输出 | 关键操作 |
|------|------|------|---------|
| Channel Attention | $(B, C, H, W)$ | $(B, C, H, W)$ | GAP/GMP → MLP($C \to C/r \to C$) → Sigmoid → Scale |
| Spatial Attention | $(B, C, H, W)$ | $(B, C, H, W)$ | 通道 AvgPool/MaxPool → Conv $7 \times 7$ → Sigmoid → Scale |

### 关键设计决策

1. **双路 Pooling（Avg + Max）**：Avg 捕获全局均值信息，Max 捕获最显著特征。比单用 Avg（SENet）更丰富
2. **通道注意力先于空间注意力**：论文实验表明 Channel → Spatial 比 Spatial → Channel 效果更好
3. **空间注意力用 $7 \times 7$ 大核卷积**：大感受野捕获更广的空间上下文
4. **都是 reweighting（乘法）**：不改变特征图的形状和维度，只调整权重

### 与你的代码对比

| 对比项 | CBAM | 你的代码 |
|--------|------|---------|
| 通道操作 | Reweighting（乘法） | Full Attention（$QK^TV$） |
| 是否升维 | $C \to C/r$（瓶颈） | $C \to C$（不变） |
| 非线性 | ReLU + Sigmoid | 无（纯线性） |
| 空间+通道的关系 | 串行、各做各的 | 嵌套在 spatial 内部 |
| 参数量 | 极少（$2C^2/r$） | 较多（$3C^2$） |

---

## 论文 3: ECA-Net — Efficient Channel Attention

- **论文**: ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks (CVPR 2020)
- **作者**: Qilong Wang, Banggu Wu, Pengfei Zhu, Peihua Li, Wangmeng Zuo, Qinghua Hu
- **GitHub**: [BangguWu/ECANet](https://github.com/BangguWu/ECANet)
- **核心任务**: 图像分类（超轻量级 Channel Attention）

### 核心思想

> SENet 的降维瓶颈 ($C \to C/r$) 虽然有效但**破坏了通道与权重之间的直接对应**。ECA-Net 提出：**不降维，改用 1D 卷积捕获局部跨通道交互**。

### 完整源码（官方实现）

```python
class eca_layer(nn.Module):
    def __init__(self, channel, k_size=3):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # 关键！Conv1d(1, 1, k_size) — 只有 k_size 个参数
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, 
                              padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # (B, C, H, W) → GAP → (B, C, 1, 1) → squeeze → (B, C, 1) → transpose → (B, 1, C)
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2))  # Conv1d on (B, 1, C)
        y = y.transpose(-1, -2).unsqueeze(-1)            # back to (B, C, 1, 1)
        y = self.sigmoid(y)
        return x * y.expand_as(x)
```

### 维度设计分析（这个很精妙！）

```
输入: (B, C, H, W) = (B, 256, 32, 32)
  ↓ GAP
(B, 256, 1, 1)
  ↓ squeeze + transpose
(B, 1, 256)          ← 注意！256 个通道排成一个序列，通道数当序列长度
  ↓ Conv1d(1, 1, k=3)
(B, 1, 256)          ← 每个通道只和左右 k/2 个邻居通道交互
  ↓ transpose + unsqueeze
(B, 256, 1, 1)
  ↓ Sigmoid
通道权重             ← 每个通道一个 0~1 的权重
```

### 关键设计决策

1. **Conv1d(1, 1, k) 而不是 Linear**：这里用 Conv1d 是有**特殊目的**的！
   - `in_channels=1, out_channels=1`：把 C 个通道值当成**一个长度为 C 的 1D 序列**
   - `kernel_size=k`：每个通道只看左右各 $\lfloor k/2 \rfloor$ 个邻近通道
   - 这实现了**局部跨通道交互**，而不是全局交互
   - 参数量只有 $k$ 个（例如 $k=3$ 就只有 3 个参数！）

2. **自适应核大小**：$k$ 根据通道数自适应选择
   $$k = \left| \frac{\log_2 C}{\gamma} + \frac{b}{\gamma} \right|_{\text{odd}}$$
   其中 $\gamma=2, b=1$。通道数越多，核越大。

3. **不降维**：作者认为 SENet 的 $C \to C/r$ 降维破坏了通道与权重的直接映射关系

> [!IMPORTANT]
> **这是一个"正确使用 Conv1d"的典型案例**。ECA-Net 的 Conv1d(1, 1, k) 和你的 Conv1d(C, C, 1) 含义完全不同：
> - **ECA-Net**: `in_ch=1, out_ch=1, kernel=k` → 沿通道方向滑动，捕获**邻近通道**的局部关系
> - **你的代码**: `in_ch=C, out_ch=C, kernel=1` → 在每个空间位置做 $C \to C$ 的全连接映射

---

## 论文 4: ViT — Vision Transformer (Patch Embedding)

- **论文**: An Image is Worth 16x16 Words (ICLR 2021)
- **作者**: Alexey Dosovitskiy et al. (Google Brain)
- **GitHub**: [google-research/vision_transformer](https://github.com/google-research/vision_transformer)
- **核心任务**: 图像分类（纯 Transformer 架构）

### 核心思想

> 把图像切成 patch，每个 patch 做一次 **Embedding（升维映射）**，然后当作 NLP 中的 token 来处理。

### 完整源码（Patch Embedding）

```python
class PatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        self.n_patches = (img_size // patch_size) ** 2  # 196 个 patch
        
        # 核心：一个 Conv2d 同时完成 "切 patch" 和 "线性投影"
        self.proj = nn.Conv2d(
            in_channels,     # 3 (RGB)
            embed_dim,       # 768
            kernel_size=patch_size,  # 16
            stride=patch_size        # 16, 不重叠
        )
        # 768 = 16 × 16 × 3, 恰好和 patch 展平后的维度相等

    def forward(self, x):
        # x: (B, 3, 224, 224)
        x = self.proj(x)       # (B, 768, 14, 14) — 每个 14×14 位置是一个 patch 的 embedding
        x = x.flatten(2)       # (B, 768, 196)
        x = x.transpose(1, 2)  # (B, 196, 768) — 196 个 token，每个 768 维
        return x
```

### 维度设计分析

| 步骤 | 输入维度 | 输出维度 | 升维情况 |
|------|---------|---------|---------|
| 原始图像 | $(B, 3, 224, 224)$ | - | - |
| 切 patch + 投影 | 每个 patch: $16 \times 16 \times 3 = 768$ | $768$ | **1× (持平)** |
| + Position Embedding | $768$ | $768$ | 加法，不改维度 |
| + CLS Token | 新增 1 个 $768$ 维 token | $768$ | - |

> [!TIP]
> **ViT 的 Embedding 维度等于 patch 展平后的维度 ($768=16 \times 16 \times 3$)，是因为原始 patch 本身已经是高维的**。如果 patch 只有 $4 \times 4 \times 3 = 48$ 维（Swin Transformer 的情况），就需要**升维到 96**（2 倍）。

### 关键设计决策

1. **Conv2d 代替 Linear**：用 `Conv2d(3, 768, kernel_size=16, stride=16)` 等价于"切 patch + 线性投影"，但实现更高效
2. **Embedding 维度 = patch 维度**：$768 = 16^2 \times 3$，因为原始 patch 已经足够高维
3. **加 Position Embedding**：embedding 之后加可学习的位置编码，因为 Transformer 本身没有位置感知
4. **QKV 投影在后续 Transformer Block 中做**：embedding 只负责"进入语义空间"，QKV 在 attention 层才做

### 与 Swin Transformer 的对比

| | ViT | Swin Transformer |
|---|---|---|
| Patch 大小 | $16 \times 16$ | $4 \times 4$ |
| 原始维度 | $768$ | $48$ |
| Embedding 维度 | $768$ (1×) | $96$ (**2×升维**) |
| 升维原因 | 已经够高维 | 48 维太低，需要升维 |

---

## 论文 5: ELIC — 图像压缩中的跨 Slice 通道上下文

- **论文**: ELIC: Efficient Learned Image Compression with Unevenly Grouped Space-Channel Contextual Adaptive Coding (CVPR 2022)
- **作者**: Dailan He, Ziming Yang, Weikun Peng et al.
- **GitHub**: [JiangWeibeta/ELIC](https://github.com/JiangWeibeta/ELIC)
- **核心任务**: 图像压缩（**这和你的项目最直接相关！**）

### 核心思想

> 将 latent 通道分成不均匀的多个 slice，每个 slice 的编码**依赖于前面所有已编码的 slice**。用**跨 slice 的卷积堆叠**来提取通道上下文。

### 核心源码（通道上下文部分）

```python
class ELIC(CompressionModel):
    def __init__(self, config):
        # slice 配置：不均匀分组
        # slice_ch = [8, 8, 8, 8, 16, 16, 32, 32, 96, 96]  共 10 个 slice
        self.slice_ch = config.slice_ch
        
        # ── 空间上下文：每个 slice 独立的 5×5 卷积 ──────────────────
        # 输入: 当前 slice 的 anchor (B, slice_ch[i], H, W)
        # 输出: 空间上下文 (B, slice_ch[i]*2, H, W)
        self.local_context = nn.ModuleList(
            nn.Conv2d(slice_ch[i], slice_ch[i] * 2, kernel_size=5, padding=2)
            for i in range(len(slice_ch))
        )
        
        # ── 跨 slice 通道上下文 ──────────────────────────────────
        # 输入: 前面所有已解码 slice 的拼接 (B, sum(slice_ch[:i]), H, W)
        # 输出: 当前 slice 的通道上下文 (B, slice_ch[i]*2, H, W)
        # 注意: 第 0 个 slice 没有 channel context（前面没有 slice）
        self.channel_context = nn.ModuleList(
            ChannelContextEX(
                in_dim=sum(slice_ch[:i]),   # ← 输入维度随 slice 递增！
                out_dim=slice_ch[i] * 2
            ) if i else None
            for i in range(slice_num)
        )
```

### Forward 流程（关键部分）

```python
def forward(self, x):
    # ... 省略编码和 hyperprior 部分 ...
    
    y_hat_slices = []  # 已解码的 slice 列表
    
    for idx, y_slice in enumerate(y_slices):
        slice_anchor, slice_nonanchor = ckbd_split(y_slice)
        
        if idx == 0:
            # 第一个 slice：只用 hyperprior，没有 channel context
            params = self.entropy_parameters_anchor[0](hyper_params)
        else:
            # 后续 slice：把前面所有已解码 slice 拼起来，提取通道上下文
            channel_ctx = self.channel_context[idx](
                torch.cat(y_hat_slices, dim=1)  # ← 关键！拼接所有已解码 slice
            )
            params = self.entropy_parameters_anchor[idx](
                torch.cat([channel_ctx, hyper_params], dim=1)  # 通道上下文 + hyperprior
            )
        
        # ... 编码 anchor → 解码 anchor → 提取 local context → 编码 nonanchor ...
        
        y_hat_slices.append(y_hat_slice)  # 解码后加入已解码列表
```

### 维度设计分析

```
Slice 0 (8 ch):  无 channel_context  →  只用 hyper_params
Slice 1 (8 ch):  channel_context 输入 = 8 ch   → 输出 8*2=16 ch
Slice 2 (8 ch):  channel_context 输入 = 16 ch  → 输出 8*2=16 ch
Slice 3 (8 ch):  channel_context 输入 = 24 ch  → 输出 8*2=16 ch
Slice 4 (16 ch): channel_context 输入 = 32 ch  → 输出 16*2=32 ch
...
Slice 9 (96 ch): channel_context 输入 = 224 ch → 输出 96*2=192 ch
```

### 关键设计决策

1. **不用 Attention，用 Conv 堆叠**：channel_context 是一个由多层 Conv2d 组成的小网络（`ChannelContextEX`），不是 attention
2. **输入维度逐步增加**：第 $i$ 个 slice 的 channel context 输入是前 $i$ 个 slice 的拼接，维度随 slice 递增
3. **不均匀分组**：前面的 slice 更小（8 ch），后面的更大（96 ch），因为前面的通道信息量更大、需要更精细的建模
4. **Local Context 用简单的 5×5 Conv**：空间上下文不用 attention，直接用卷积提取
5. **通道上下文是跨 slice 的**：真正有意义的通道交互是"已解码通道 → 待解码通道"的条件建模

> [!IMPORTANT]
> **这是你最应该仔细学习的论文！** ELIC 的 channel context 设计回答了导师的核心问题：
> - **什么时候做通道交互？** — 跨 slice 时！不是 slice 内部！
> - **用什么方式做？** — 简单的 Conv 堆叠，不需要 attention！
> - **输入维度怎么选？** — 随着已解码 slice 数量增加而增加！
> - **输出维度怎么选？** — 当前 slice 通道数 $\times 2$（预测均值和方差）

---

## 横向对比总结

### 对比表

| 维度 | SENet | CBAM | ECA-Net | ViT | ELIC | **你的代码** |
|------|-------|------|---------|-----|------|------------|
| **操作类型** | Reweight | Reweight | Reweight | Embedding + Attn | Conv 堆叠 | **Full Attention** |
| **通道交互方式** | FC 瓶颈 | FC 瓶颈 | 1D 局部卷积 | QKV Attention | 跨 slice Conv | **QKV (同 slice 内)** |
| **是否升维** | ✅ $C \to C/r \to C$ | ✅ $C \to C/r \to C$ | ❌ 但用局部卷积 | ✅ patch→$d_{model}$ | ✅ 输入维度递增 | **❌ $C \to C$** |
| **非线性** | ReLU + Sigmoid | ReLU + Sigmoid | Sigmoid | GELU | ReLU | **无** |
| **参数量** | $2C^2/r$ | $2C^2/r + k^2$ | $k$ ($\approx 3$) | $3d^2 + d^2$ | 多层 Conv | **$3C^2$** |
| **通道信息来源** | 全局 GAP | 全局 GAP+GMP | 全局 GAP | Token 内部 | **已解码 slice** | **同 slice 内部** |
| **是否解决信息不对称** | N/A | N/A | N/A | ✅ (token间) | **✅ (已知→未知)** | **❌** |

### 核心发现

#### 发现 1: 通道 Attention 的主流做法是 Reweighting，不是 Full Attention

SENet、CBAM、ECA-Net 三篇最著名的 channel attention 论文，**都不用 Q/K/V**，都是算一个权重然后乘。你的代码用 full attention（$QK^TV$ 矩阵乘法）是"过度设计"。

#### 发现 2: 所有论文都有非线性

SENet 用 ReLU，CBAM 用 ReLU，ECA-Net 用 Sigmoid（隐含在卷积中），ViT 用 GELU。**没有任何一个只做纯线性变换**。你的 `Conv1d(C, C, 1)` 是纯线性的，连 ReLU 都没有。

#### 发现 3: Embedding 要么升维、要么已经高维

- 低维输入 → 必须升维（Swin: $48 \to 96$，BERT: $1 \to 768$）
- 高维输入 → 可以同维（ViT: $768 \to 768$）
- 你的输入 $C=25$ 属于低维，但没有升维

#### 发现 4: 图像压缩领域的通道上下文是跨 Slice 的

ELIC 用"已解码通道 → 条件预测当前通道"的方式做通道上下文。这是**真正有意义的通道交互**——存在信息不对称。你在同一个 slice 内部做 channel attention，不存在这种不对称。

---

## 对你代码的改进建议

基于以上 5 篇论文的归纳，提出三个方向：

### 方向 1: 如果保留 Channel Attention（最小改动）

至少要做到：
- 升维：$w^2 \to d_{embed}$（例如 $25 \to 100$）
- 加非线性：ReLU / GELU
- 或者改用 SENet 风格的 reweighting（更简单、更有效）

### 方向 2: 改为 SENet 风格的通道 Reweighting（推荐）

```python
# 在 spatial attention 输出上做通道缩放
class ChannelReweight(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # (B, C, w, w) → (B, C, 1, 1)
            nn.Flatten(),
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )
    def forward(self, x):
        w = self.fc(x).view(x.size(0), x.size(1), 1, 1)
        return x * w
```

### 方向 3: 改为 ELIC 风格的跨 Slice 通道上下文（最有意义）

将 channel context 的输入从"当前 slice 自身"改为"前面所有已解码 slice 的拼接"，这才是真正回答了"通道交互的信息从哪里来"的问题。

> [!CAUTION]
> 以上是基于源码分析的建议，**在实际修改代码之前，先跟导师讨论你的理解和方向选择**。导师的要求是"你先理解，再动手"。
