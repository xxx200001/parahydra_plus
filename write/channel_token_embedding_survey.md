# Token Embedding 设计调研：5 篇做了 Embedding 的论文

项目：ParaHydra+ 并行熵编码图像压缩
整理人：薛剑
整理日期：2026-04-19

---

## 调研背景

在 `SpatialChannelLocalContext` 模块中，channel attention 需要把每个通道的 w×w 局部窗口展平为 w²=25 维向量作为 channel token。

导师要求：**搜 5 篇做了 embedding 的文章，看他们的源码怎么做的**。

本文档聚焦于 **真正做了 token embedding（维度变换/特征丰富化）** 的论文，分析它们为什么做、怎么做、embedding 的前后维度关系。

---

## 论文 1: Swin Transformer — Patch Embedding (48→96, 2× 升维)

论文: Swin Transformer: Hierarchical Vision Transformer using Shifted Windows (ICCV 2021)
作者: Ze Liu et al. (Microsoft Research Asia)
GitHub: microsoft/Swin-Transformer

### 为什么要做 Embedding

Swin 用 4×4 的小 patch（不像 ViT 用 16×16），展平后只有 4×4×3=**48 维**。48 维太低，不足以支撑 multi-head attention（Swin-T 用 3 个 head，每 head 才 16 维）。

### Embedding 怎么做

```python
# Swin Transformer 的 Patch Embedding
# 文件: models/swin_transformer.py

class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        # ═══ 核心：Conv2d 同时完成切 patch + 升维 ═══
        self.proj = nn.Conv2d(
            in_chans,      # 3
            embed_dim,     # 96  ← 升维目标
            kernel_size=patch_size,  # 4
            stride=patch_size        # 4, 不重叠
        )
        # 等价于: 展平 4×4×3=48 → Linear(48, 96)
        
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)

    def forward(self, x):
        # x: (B, 3, 224, 224)
        x = self.proj(x)            # (B, 96, 56, 56)  48→96 升维 2×
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # (B, 3136, 96)
        if self.norm is not None:
            x = self.norm(x)         # LayerNorm 归一化
        return x
```

### 阶段间升维：PatchMerging（Swin 特有）

Swin 不只在输入做 embedding，每个阶段之间还做一次 **PatchMerging**：

```python
class PatchMerging(nn.Module):
    """把 2×2 个相邻 token 拼接起来，然后降维"""
    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        # 4 个 token 拼接 → 4C 维，然后 Linear 降到 2C
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x):
        B, L, C = x.shape
        H = W = int(L ** 0.5)
        x = x.view(B, H, W, C)
        # 取 2×2 邻域的 4 个 token 拼接
        x0 = x[:, 0::2, 0::2, :]  # 左上
        x1 = x[:, 1::2, 0::2, :]  # 右上  
        x2 = x[:, 0::2, 1::2, :]  # 左下
        x3 = x[:, 1::2, 1::2, :]  # 右下
        x = torch.cat([x0, x1, x2, x3], -1)  # (B, H/2, W/2, 4C)
        x = self.norm(x)
        x = self.reduction(x)  # (B, H/2, W/2, 2C)  4C → 2C
        return x
```

### 维度流分析

| 阶段 | 操作 | 输入维度 | 输出维度 | 升维比 |
|------|------|---------|---------|-------|
| Stage 1 入口 | PatchEmbed (Conv2d) | 48 (=4×4×3) | **96** | **2×** |
| Stage 1→2 | PatchMerging (拼4个→Linear) | 96×4=384 | **192** | 0.5× (降维) |
| Stage 2→3 | PatchMerging | 192×4=768 | **384** | 0.5× |
| Stage 3→4 | PatchMerging | 384×4=1536 | **768** | 0.5× |

### 关键设计要点

1. **升维发生在入口**：48→96，因为原始 patch 信息量不够
2. **用 Conv2d 做 embedding**：不是简单的 Linear，而是卷积（隐式包含空间感受野）
3. **后续阶段用 PatchMerging 做"融合+降维"**：4C→2C，不是升维
4. **LayerNorm 紧跟 embedding**：归一化 embedding 输出

### 对我们的启示

> Swin 的 embedding 升维比 = 2×（48→96）。
> 升维的目的是**让每个 head 有足够的维度**。
> 我们的 channel token 是 25 维，如果用 2 个 head，每 head 才 12.5 维，确实太低。
> 但 Swin 的 embedding 是**一次性的**，进入 attention 后就不再升降维了。

---

## 论文 2: CvT — Convolutional Vision Transformer (卷积式 Token Embedding)

论文: CvT: Introducing Convolutions to Vision Transformers (ICCV 2021)
作者: Haiping Wu et al. (Microsoft)
GitHub: microsoft/CvT

### 为什么要做 Embedding

CvT 认为 ViT 的 Linear patch embedding 丢失了局部空间结构。用卷积替代 Linear 可以：
1. 保留局部空间关系
2. 引入重叠感受野（overlapping）
3. 在每个 stage 之间逐步升维

### Embedding 怎么做

```python
class ConvEmbed(nn.Module):
    """Image to Conv Embedding — 用重叠卷积做 token embedding"""

    def __init__(self, patch_size=7, in_chans=3, embed_dim=64, 
                 stride=4, padding=2, norm_layer=None):
        super().__init__()
        # ═══ 核心：用大卷积核 + 重叠步长做 embedding ═══
        self.proj = nn.Conv2d(
            in_chans,       # 输入通道
            embed_dim,      # 输出维度（升维目标）
            kernel_size=patch_size,  # 7 — 比 Swin 的 4 更大
            stride=stride,           # 4 — 有重叠！(7-4=3 像素重叠)
            padding=padding          # 2 — 保持尺寸
        )
        self.norm = norm_layer(embed_dim) if norm_layer else None

    def forward(self, x):
        x = self.proj(x)       # Conv2d 升维
        B, C, H, W = x.shape
        x = rearrange(x, 'b c h w -> b (h w) c')
        if self.norm:
            x = self.norm(x)   # LayerNorm
        x = rearrange(x, 'b (h w) c -> b c h w', h=H, w=W)
        return x
```

### CvT 的 QKV 也用卷积投影（Convolutional Projection）

CvT 不只在入口做卷积 embedding，**QKV 投影也用 DWConv 增强**：

```python
class Attention(nn.Module):
    def __init__(self, dim_in, dim_out, num_heads, method='dw_bn', 
                 kernel_size=3, stride_kv=1, stride_q=1, ...):
        # ═══ QKV 之前先做 DWConv — 注入局部空间信息 ═══
        self.conv_proj_q = self._build_projection(dim_in, dim_out, kernel_size, ...)
        self.conv_proj_k = self._build_projection(dim_in, dim_out, kernel_size, ...)
        self.conv_proj_v = self._build_projection(dim_in, dim_out, kernel_size, ...)
        
        # 然后再做 Linear QKV
        self.proj_q = nn.Linear(dim_in, dim_out, bias=qkv_bias)
        self.proj_k = nn.Linear(dim_in, dim_out, bias=qkv_bias)
        self.proj_v = nn.Linear(dim_in, dim_out, bias=qkv_bias)

    def _build_projection(self, dim_in, dim_out, kernel_size, padding, stride, method):
        if method == 'dw_bn':
            proj = nn.Sequential(
                # DWConv: 每通道独立卷积，注入局部空间信息
                nn.Conv2d(dim_in, dim_in, kernel_size=kernel_size,
                          padding=padding, stride=stride,
                          bias=False, groups=dim_in),  # ← groups=dim_in: 深度可分离
                nn.BatchNorm2d(dim_in),
                Rearrange('b c h w -> b (h w) c'),
            )
        return proj

    def forward(self, x, h, w):
        # Step 1: DWConv 增强空间信息
        q, k, v = self.forward_conv(x, h, w)
        
        # Step 2: Linear 投影到 QKV 空间
        q = self.proj_q(q)  # (B, N, dim_out)
        k = self.proj_k(k)
        v = self.proj_v(v)
        
        # Step 3: 标准 attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        ...
```

### 维度流分析（CvT-13 配置）

| 阶段 | 操作 | 输入维度 | 输出维度 | 升维比 |
|------|------|---------|---------|-------|
| Stage 1 | ConvEmbed(k=7,s=4, 3→64) | 3 (RGB) | **64** | **21×** |
| Stage 2 | ConvEmbed(k=3,s=2, 64→192) | 64 | **192** | **3×** |
| Stage 3 | ConvEmbed(k=3,s=2, 192→384) | 192 | **384** | **2×** |
| QKV 投影 | DWConv + Linear | C | C | 1× (不升维) |

### 关键设计要点

1. **Embedding 用重叠卷积**：kernel_size > stride，有感受野重叠
2. **每阶段都做一次升维 embedding**：逐步 2~3× 升维
3. **QKV 之前也用 DWConv**：但这里不升维，只注入空间信息
4. **两步走**：先 Conv embedding（改变维度），再 DWConv + Linear QKV（不改维度）

### 对我们的启示

> CvT 的核心洞察：**Embedding 和 QKV 投影是两件不同的事**。
> Embedding 负责"把原始信号变到合适的维度"。
> QKV 负责"在已有维度上做投影"。
> **不应该把两件事混在一起**（这正是我们之前的错误——把 embedding 和 QKV 堆在一起变成 2 层 MLP）。

---

## 论文 3: CrossFormer — Cross-Scale Embedding (多尺度卷积拼接)

论文: CrossFormer: A Versatile Vision Transformer Hinging on Cross-scale Attention (ICLR 2022)
作者: Wenxiao Wang et al.
GitHub: cheerss/CrossFormer

### 为什么要做 Embedding

CrossFormer 认为单一尺度的 patch embedding 丢失了跨尺度信息。同一个位置用不同大小的卷积核提取特征，然后拼接，可以捕获多尺度信息。

### Embedding 怎么做

```python
class PatchEmbed(nn.Module):
    """多尺度卷积拼接 Embedding"""
    def __init__(self, img_size=224, patch_size=[4], in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()

        # ═══ 核心：多个不同大小的卷积核，输出拼接 ═══
        self.projs = nn.ModuleList()
        for i, ps in enumerate(patch_size):
            if i == len(patch_size) - 1:
                dim = embed_dim // 2 ** i
            else:
                dim = embed_dim // 2 ** (i + 1)
            stride = patch_size[0]
            padding = (ps - patch_size[0]) // 2
            # 每个卷积核大小不同，但 stride 相同
            self.projs.append(nn.Conv2d(in_chans, dim, kernel_size=ps, 
                                        stride=stride, padding=padding))
        
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)

    def forward(self, x):
        xs = []
        for i in range(len(self.projs)):
            tx = self.projs[i](x).flatten(2).transpose(1, 2)
            xs.append(tx)
        x = torch.cat(xs, dim=2)  # ← 多尺度特征拼接
        if self.norm is not None:
            x = self.norm(x)
        return x
```

### 以 patch_size=[4, 8, 16] 为例

```
输入: (B, 3, 224, 224)

Conv2d(3, 24, k=4, s=4)   → (B, 56×56, 24)   小感受野，局部特征
Conv2d(3, 24, k=8, s=4)   → (B, 56×56, 24)   中感受野，中等特征
Conv2d(3, 48, k=16, s=4)  → (B, 56×56, 48)   大感受野，全局特征

拼接: (B, 56×56, 24+24+48=96)
```

### 阶段间升维：PatchMerging（也是多尺度的）

```python
class PatchMerging(nn.Module):
    """多尺度卷积做阶段间降采样 + 升维"""
    def __init__(self, input_resolution, dim, norm_layer, patch_size=[2], ...):
        self.reductions = nn.ModuleList()
        for i, ps in enumerate(patch_size):
            if i == len(patch_size) - 1:
                out_dim = 2 * dim // 2 ** i
            else:
                out_dim = 2 * dim // 2 ** (i + 1)
            stride = 2
            padding = (ps - stride) // 2
            # 多个不同 kernel 的 Conv2d，stride=2 降采样
            self.reductions.append(
                nn.Conv2d(dim, out_dim, kernel_size=ps, stride=stride, padding=padding)
            )

    def forward(self, x):
        x = self.norm(x)
        x = x.view(B, H, W, C).permute(0, 3, 1, 2)
        xs = []
        for i in range(len(self.reductions)):
            tmp_x = self.reductions[i](x).flatten(2).transpose(1, 2)
            xs.append(tmp_x)
        x = torch.cat(xs, dim=2)  # 多尺度拼接
        return x
```

### 关键设计要点

1. **多尺度卷积**：同一位置用不同 kernel size 提取特征
2. **拼接而非相加**：保留多尺度信息的独立性
3. **升维通过拼接实现**：不是单个 Linear 升维，而是多路特征拼接

### 对我们的启示

> CrossFormer 提供了一个**全新视角**：embedding 的升维不一定靠 Linear，可以靠**多尺度特征拼接**。
> 但这种方式需要输入有空间结构（2D feature map），我们的 25 维 channel token 是 1D 的，不太适用。

---

## 论文 4: CMT — CNN Meets Vision Transformer (Stem + Patch Embedding)

论文: CMT: Convolutional Neural Networks Meet Vision Transformers (CVPR 2022)
作者: Jianyuan Guo et al.
GitHub: ggjy/CMT.pytorch

### 为什么要做 Embedding

CMT 认为直接用大步长卷积 (stride=4) 做 embedding 太粗暴，丢失细节信息。应该先用 CNN stem 逐步提取低级特征，再做 patch embedding。

### Embedding 怎么做

```python
class CMT(nn.Module):
    def __init__(self, embed_dims=[46, 92, 184, 368], stem_channel=16, ...):
        # ═══ Step 1: CNN Stem — 3 层卷积逐步升维 ═══
        # 3→16, stride=2 (降采样)
        self.stem_conv1 = nn.Conv2d(3, stem_channel, kernel_size=3, stride=2, padding=1)
        self.stem_relu1 = nn.GELU()
        self.stem_norm1 = nn.BatchNorm2d(stem_channel)
        
        # 16→16, stride=1 (不降采样，深化特征)
        self.stem_conv2 = nn.Conv2d(stem_channel, stem_channel, kernel_size=3, stride=1, padding=1)
        self.stem_relu2 = nn.GELU()
        self.stem_norm2 = nn.BatchNorm2d(stem_channel)
        
        # 16→16, stride=1 (再深化)
        self.stem_conv3 = nn.Conv2d(stem_channel, stem_channel, kernel_size=3, stride=1, padding=1)
        self.stem_relu3 = nn.GELU()
        self.stem_norm3 = nn.BatchNorm2d(stem_channel)

        # ═══ Step 2: 阶段间 Patch Embedding — Conv2d 升维 ═══
        # 16→46, patch_size=2, stride=2
        self.patch_embed_a = PatchEmbed(patch_size=2, in_chans=stem_channel, embed_dim=embed_dims[0])
        # 46→92
        self.patch_embed_b = PatchEmbed(patch_size=2, in_chans=embed_dims[0], embed_dim=embed_dims[1])
        # 92→184
        self.patch_embed_c = PatchEmbed(patch_size=2, in_chans=embed_dims[1], embed_dim=embed_dims[2])
        # 184→368
        self.patch_embed_d = PatchEmbed(patch_size=2, in_chans=embed_dims[2], embed_dim=embed_dims[3])

class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        # Conv2d 做升维投影
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2)
        x = self.norm(x)  # LayerNorm
        return x, (H, W)
```

### CMT 的 QKV 也用 DWConv 增强

```python
class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qk_ratio=1, sr_ratio=1, ...):
        self.qk_dim = dim // qk_ratio  # Q/K 可以比 V 更低维
        
        # Q/K 投影到 qk_dim（可能降维），V 保持 dim
        self.q = nn.Linear(dim, self.qk_dim, bias=qkv_bias)
        self.k = nn.Linear(dim, self.qk_dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
        
        # Spatial Reduction (PVT 风格): 对 K/V 降采样减少计算
        if self.sr_ratio > 1:
            self.sr = nn.Sequential(
                nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio, groups=dim),
                nn.BatchNorm2d(dim),
            )
```

### 维度流分析（CMT-Ti 配置）

| 阶段 | 操作 | 输入维度 | 输出维度 | 升维比 |
|------|------|---------|---------|-------|
| Stem | 3 层 Conv3×3 | 3 (RGB) | 16 | 5.3× |
| Stage 1 | PatchEmbed(k=2,s=2) | 16 | **46** | **2.9×** |
| Stage 2 | PatchEmbed(k=2,s=2) | 46 | **92** | **2×** |
| Stage 3 | PatchEmbed(k=2,s=2) | 92 | **184** | **2×** |
| Stage 4 | PatchEmbed(k=2,s=2) | 184 | **368** | **2×** |

### 关键设计要点

1. **先 Stem 再 Embedding**：3 层 CNN 提取底层特征（边缘、纹理），再做 embedding
2. **每层 Embedding 都带 LayerNorm**：归一化很重要
3. **Embedding 后不再升维**：在同一个 stage 内维度固定
4. **Q/K 可以降维**：`qk_ratio` 参数让 Q/K 的维度低于 V

### 对我们的启示

> CMT 的核心思想：**embedding 之前先用 CNN 丰富特征**。
> 对我们来说：channel token 在进入 embedding 之前，已经经过了 spatial attention。
> spatial attention 的输出就是我们的 "stem"——已经融合了空间信息的特征。
> 所以我们的 embedding 应该在 spatial attention 之后做（这是对的）。

---

## 论文 5: TCM (LIC_TCM) — Transformer-based Compression Module

论文: Learned Image Compression with Transformer-Channel Module (CVPR 2023)
作者: JM Liu et al.
GitHub: jmliu206/LIC_TCM

### 为什么重要

TCM 是**图像压缩领域**的 Transformer 模块，和我们的场景最接近。它的 `WMSA` 模块（Window Multi-head Self-Attention）包含了 embedding 层。

### Embedding 怎么做

```python
class WMSA(nn.Module):
    """Self-attention module in Transform Coding"""

    def __init__(self, input_dim, output_dim, head_dim, window_size, type):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.head_dim = head_dim
        self.scale = self.head_dim ** -0.5
        self.n_heads = input_dim // head_dim
        self.window_size = window_size

        # ═══ 核心 Embedding Layer ═══
        # 一个 Linear 同时生成 Q, K, V（3倍升维）
        self.embedding_layer = nn.Linear(self.input_dim, 3 * self.input_dim, bias=True)
        
        # 相对位置编码
        self.relative_position_params = nn.Parameter(
            torch.zeros((2*window_size-1) * (2*window_size-1), self.n_heads)
        )
        
        # 输出投影
        self.linear = nn.Linear(self.input_dim, self.output_dim)

    def forward(self, x):
        # x: (B, H, W, C)
        
        # Step 1: 窗口分割 → (B, num_windows, window_size², C)
        x = rearrange(x, 'b (w1 p1) (w2 p2) c -> b (w1 w2) (p1 p2) c', 
                       p1=self.window_size, p2=self.window_size)

        # Step 2: Embedding — Linear(C → 3C)，然后拆成 Q, K, V
        qkv = self.embedding_layer(x)  # (B, nW, w², 3C)
        q, k, v = rearrange(qkv, 'b nw np (threeh c) -> threeh b nw np c', 
                             c=self.head_dim).chunk(3, dim=0)

        # Step 3: Attention
        sim = torch.einsum('hbwpc,hbwqc->hbwpq', q, k) * self.scale
        sim = sim + rearrange(self.relative_embedding(), 'h p q -> h 1 1 p q')
        probs = F.softmax(sim, dim=-1)
        output = torch.einsum('hbwij,hbwjc->hbwic', probs, v)

        # Step 4: 输出投影
        output = rearrange(output, 'h b w p c -> b w p (h c)')
        output = self.linear(output)  # (B, nW, w², output_dim)
        return output
```

### TCM 中 Embedding 的使用上下文

TCM 把通道分成 conv 部分和 trans 部分并行处理：

```python
class ConvTransBlock(nn.Module):
    def __init__(self, conv_dim, trans_dim, head_dim, window_size, drop_path, type='W'):
        # conv 分支: ResidualBlock（纯卷积）
        self.conv_block = ResidualBlock(self.conv_dim, self.conv_dim)
        # trans 分支: SwinBlock（包含 WMSA + embedding_layer）
        self.trans_block = Block(self.trans_dim, self.trans_dim, 
                                 self.head_dim, self.window_size, ...)
        # 1×1 卷积做通道融合
        self.conv1_1 = nn.Conv2d(conv_dim + trans_dim, conv_dim + trans_dim, 1)
        self.conv1_2 = nn.Conv2d(conv_dim + trans_dim, conv_dim + trans_dim, 1)

    def forward(self, x):
        conv_x, trans_x = torch.split(self.conv1_1(x), (self.conv_dim, self.trans_dim), dim=1)
        conv_x = self.conv_block(conv_x) + conv_x
        trans_x = self.trans_block(trans_x)  # 内部用 embedding_layer
        res = self.conv1_2(torch.cat((conv_x, trans_x), dim=1))
        return x + res
```

### 关键设计要点

1. **`embedding_layer` 就是 QKV 投影**：`Linear(C → 3C)`，不做升维，只拆成 Q/K/V
2. **虽然叫 "embedding_layer"，但维度不变**：input_dim → input_dim (每个 Q/K/V)
3. **Conv + Transformer 双路结构**：用 1×1 Conv 分割通道，一半走卷积一半走 attention
4. **和 Swin 几乎一样的窗口注意力**，只是用在图像压缩场景

### 对我们的启示

> TCM 是图像压缩领域的实际案例——它的 embedding 其实没有升维！
> `embedding_layer = Linear(C, 3C)` 只是 QKV 投影的另一种写法。
> 真正的维度丰富化来自 **Conv + Transformer 双路并行**，不是靠 embedding 升维。

---

## 横向对比总结

### 5 篇论文的 Embedding 策略对比

| 论文 | Embedding 方式 | 升维比 | 升维前后 | 是否有非线性 | 紧跟 Norm？ |
|------|---------------|-------|---------|------------|-----------|
| **Swin** | Conv2d(k=4,s=4) | **2×** | 48→96 | **否** | LayerNorm |
| **CvT** | Conv2d(k=7,s=4) 重叠 | **21×** (入口) / 2~3× (阶段间) | 3→64→192→384 | **否** | LayerNorm |
| **CrossFormer** | 多尺度 Conv 拼接 | **2×** (拼接实现) | 3→96 | **否** | LayerNorm |
| **CMT** | Stem(3层Conv) + PatchEmbed | **2×** (每阶段) | 16→46→92→184→368 | **GELU** (仅 Stem) | BN + LN |
| **TCM** | Linear(C→3C) 拆 QKV | **1×** (不升维) | C→C | **否** | LayerNorm |
| **我们(撤回的)** | Linear(25→50)+GELU | **2×** | 25→50 | **GELU** | 无 |

### 关键发现

**1. Embedding 的共同范式：Conv2d + LayerNorm，无非线性**

5 篇中有 4 篇用 Conv2d 做 embedding，而非 Linear。且 embedding 层**本身不加非线性**（GELU/ReLU），只加 LayerNorm。

原因：embedding 的目的是**线性投影到合适的工作空间**，非线性应该留给后续的 MLP/FFN。

**2. 升维发生在阶段入口，不发生在 QKV 之前**

所有论文都把升维放在"阶段入口"（stage transition），QKV 投影本身不改变维度。

**3. CMT 是唯一在 Stem 中用 GELU 的**

但那是 3 层 CNN stem，本质上是一个特征提取器，不是直接的 embedding。

**4. TCM 的 embedding_layer 其实不是真正的 embedding**

它只是 `nn.Linear(C, 3C)` + chunk(3) = QKV 投影。维度不变，不算升维。

---

## 对我们 Channel Token 的设计建议

### 我们的问题诊断

```
当前状态（revert 后）:
  channel token = 通道在 5×5 窗口的展平 = 25 维
  QKV 投影: Conv2d(C, C, k=1)  — 在通道维度上投影，空间维度不变
  
  导师的问题: 25 维太低，需要丰富语义

我们之前的尝试（已撤回）:
  Linear(25→50) + GELU + Linear(50→50) QKV
  问题: embedding + QKV = 2 层 MLP，不是真正的 embedding
```

### 基于调研的 3 个方案

#### 方案 A：Swin 风格 — Conv2d Embedding + LayerNorm（最推荐）

```python
# 已经在 2D 窗口上了：spatial_out shape = (B*L, C, w, w)
# 用 Conv2d(C, C*2, k=1) 做通道维的升维（像 Swin 的 PatchEmbed）
# 然后在升维后的空间做 channel attention

self.ch_embed = nn.Sequential(
    nn.Conv2d(dim, dim * 2, kernel_size=1),  # 通道升维 C→2C
    nn.GroupNorm(1, dim * 2),                 # 类似 LayerNorm
)
# QKV 在升维后的 2C 维度上做
self.ch_qkv = nn.Conv2d(dim * 2, dim * 2 * 3, kernel_size=1)
# 输出投影回 C
self.ch_proj = nn.Conv2d(dim * 2, dim, kernel_size=1)
```

优点：
- 完全遵循 Swin/CvT 的范式（Conv + Norm，无非线性）
- 先升维再 QKV，两步分离
- Conv2d 保留 2D 空间结构

#### 方案 B：CvT 风格 — DWConv 增强 + Linear QKV（推荐）

```python
# 不升维，但用 DWConv 在 QKV 之前注入空间信息
# 这在 CvT 和 Restormer 中都被验证有效

self.ch_qkv_conv = nn.Sequential(
    nn.Conv2d(dim, dim * 3, kernel_size=1),                          # 1×1 跨通道
    nn.Conv2d(dim * 3, dim * 3, kernel_size=3, padding=1, groups=dim * 3),  # 3×3 DWConv
    nn.BatchNorm2d(dim * 3),
)
```

优点：
- 不改变维度，参数少
- DWConv 在每个通道独立增强窗口内的空间响应模式
- Restormer (CVPR 2022) 和 CvT (ICCV 2021) 两篇顶会验证

#### 方案 C：CMT 风格 — 先卷积丰富，再 embedding

```python
# 在 spatial attention 输出后，先用 1~2 层卷积丰富特征
# 然后再做 channel attention

self.ch_stem = nn.Sequential(
    nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim),  # DWConv
    nn.GELU(),
    nn.Conv2d(dim, dim, kernel_size=1),  # 1×1 跨通道混合
    nn.GroupNorm(1, dim),
)
# 然后正常做 channel QKV（不升维）
```

优点：
- 把"丰富语义"和"做 attention"分开
- CMT 风格的 Stem 用 GELU 是可以接受的（因为它在 attention 之前，是独立模块）

### 推荐决策

**首选 方案 A（Conv2d 升维 + Norm）**。理由：
1. 导师要求"丰富语义"→ 需要升维
2. Swin 已验证 2× 升维 + LayerNorm 的有效性
3. **不加 GELU** — 遵循 4/5 篇论文的共同规律
4. Conv2d 保留空间结构，比 Linear 更适合 2D 窗口
5. 升维和 QKV 分开做，避免"两层 MLP"的问题
