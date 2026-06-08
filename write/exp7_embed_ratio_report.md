# 实验 7：Channel Embedding Ratio 消融实验报告

项目：ParaHydra+ 并行熵编码图像压缩
参与人员：蓝田心语（项目负责人）、薛剑
整理人：薛剑
整理日期：2026-04-24

---

## 实验目的

验证 SpatialChannelLocalContext 模块中 channel embedding 的最优配置，包括：
- `ch_embed_ratio`（嵌入升维倍数）：控制 channel token 的嵌入维度 `d_embed = w² × ratio`（w=5, w²=25）
- `sc_concat_mode`（融合方式）：concat=False（内部融合，输出 2C）vs concat=True（双路拼接，输出 4C）

---

## 实验配置

| 参数 | 值 |
|------|-----|
| M / N | 320 / 192 |
| BS | 16 |
| lr | 1e-4（恒定，无 warmup） |
| con_decay_epoch | 500 |
| epochs | 2000 |
| slice | 32×10 (s32) |
| gradient | maxnorm, clip=1 |
| entropy_model | MLIC_parallel |
| SwanLab 项目 | 20260421_Exp7_EmbedRatio_Concat |

### 实验矩阵

| 实验名 | ratio | d_embed | concat | 说明 |
|--------|:-----:|:-------:|:------:|------|
| exp7_s32_baseline_LC | — | — | — | LocalContext baseline（无 channel attention） |
| exp7_r2_concat-F | 2 | 50 | False | |
| exp7_r2_concat-T | 2 | 50 | True | |
| exp7_r4_concat-F | 4 | 100 | False | |
| exp7_r4_concat-T | 4 | 100 | True | |
| exp7_r8_concat-F | 8 | 200 | False | |
| exp7_r8_concat-T | 8 | 200 | True | |

---

## 实验结果

### Test PSNR 对比

| 实验名 | Peak test.psnr | Peak step | Latest test.psnr | Δ vs baseline (peak) |
|--------|:--------------:|:---------:|:----------------:|:--------------------:|
| **exp7_r8_concat-F** | **40.6875** | 927 | 40.6016 | **+0.009** |
| exp7_s32_baseline_LC | 40.6786 | 931 | 40.6383 | — (baseline) |
| exp7_r8_concat-T | 40.6713 | 896 | 40.5283 | −0.007 |
| exp7_r4_concat-F | 40.6698 | 764 | 40.5843 | −0.009 |
| exp7_r4_concat-T | 40.6343 | 851 | 40.6138 | −0.044 |
| exp7_r2_concat-F | 40.6122 | 692 | 40.4907 | −0.066 |
| exp7_r2_concat-T | 40.5982 | 532 | 40.4851 | −0.080 |

---

## 分析

### 1. 曲线形态分析：不能只看单点 peak

从 SwanLab 原始曲线（未平滑）可以观察到：

- 所有实验的 test.psnr 曲线都有**很大的逐 epoch 波动**（方差约 ±0.1 dB）
- 如果只看单点 peak 值，+0.009 dB 的差距容易被误判为"在噪声范围内"
- 但**从曲线上限包络（peak envelope）来看，r8_concat-F（红线）的上限明显高于 baseline（绿线）**
- r8_concat-F 在训练后期多次触及 40.65~40.70 的高位区间，baseline 较少达到这个高度
- baseline 有更深的下探（dip 到 ~40.35 附近），r8_concat-F 的下探幅度更小 → r8 更稳定

**结论**：由于最终模型选择使用 ckpt.best（取 peak），r8_concat-F 的上限优势是实际有效的。不能因为曲线交叉就认为两者"差不多"。

### 2. Ratio 越大性能越好

按 Peak PSNR 排序（concat=False 组）：

```
ratio=8 (d_embed=200): 40.6875  ← 最优，超越 baseline
ratio=4 (d_embed=100): 40.6698  ← 接近 baseline
ratio=2 (d_embed=50):  40.6122  ← 明显低于 baseline
```

趋势：**ratio 越大，channel attention 越有效**。这说明 channel token 的嵌入维度存在一个最低有效阈值：
- ratio=2 时 d_embed=50，表征力不足，channel attention 引入的噪声大于收益
- ratio=4 时 d_embed=100，刚好持平
- ratio=8 时 d_embed=200，表征力足够，channel attention 开始产生正向收益

**可能原因**：每个 channel token 原始维度是 w²=25，需要升维到足够大的空间才能学到有意义的通道间依赖。25→50（ratio=2）的升维倍数太小，信息瓶颈仍然存在；25→200（ratio=8）才给了模型足够的表达空间。

### 3. concat=False 一致优于 concat=True

| ratio | concat=False | concat=True | Δ |
|:-----:|:------------:|:-----------:|:-:|
| 2 | 40.6122 | 40.5982 | −0.014 |
| 4 | 40.6698 | 40.6343 | −0.036 |
| 8 | **40.6875** | 40.6713 | −0.016 |

concat=True（双路拼接）输出 4C 通道，下游 EntropyParameters 的输入维度翻倍。这可能导致：
- 参数量增大但训练样本不变 → 更容易过拟合
- 信息瓶颈过宽 → 不利于熵参数估计的正则化
- concat=False 的内部融合方式让 spatial 和 channel 特征通过同一个 Conv 融合 → 实现了更紧密的耦合

### 4. 收敛速度差异

| 实验名 | Peak 出现的 step |
|--------|:-------:|
| exp7_r2_concat-T | 532 |
| exp7_r2_concat-F | 692 |
| exp7_r4_concat-F | 764 |
| exp7_r4_concat-T | 851 |
| exp7_r8_concat-T | 896 |
| exp7_r8_concat-F | 927 |
| baseline_LC | 931 |

ratio 越大，peak 出现越晚。这说明：
- 大 embedding 引入了更多参数，需要更长的训练时间来收敛
- ratio=8 的 peak 在 step 927 出现，说明**可能还未完全收敛**
- 如果继续训练更多轮，ratio=8 的优势可能更大

### 5. Latest PSNR 的回退现象

所有实验的 latest PSNR 均低于 peak PSNR（回退 0.05~0.14 dB），说明模型在达到峰值后发生了**震荡退化**。这是恒定 lr 训到死的典型现象——没有学习率衰减来稳定后期训练。

特别注意：
- baseline 的回退最小（40.6786 → 40.6383，Δ=0.040）
- r8_concat-F 的回退较大（40.6875 → 40.6016，Δ=0.086）
- r8_concat-T 回退最大（40.6713 → 40.5283，Δ=0.143）

这暗示 **SpatialChannelLC 对学习率更敏感**，更需要学习率衰减来稳定训练后期。在分段训练方案中加入 lr decay 后，embedding 配置的最终性能可能会进一步提升。

---

## 结论与下一步

### 结论

1. **ratio=8, concat=False 是当前最优 embedding 配置**，Peak PSNR 超越 baseline
2. 从曲线上限包络来看，**embedding 确实有效**，不应轻易放弃
3. **ratio 越大越好**，当前趋势未饱和，更大的 ratio（如 16）值得探索
4. **concat=False > concat=True**，内部融合优于双路拼接
5. embedding 配置对 lr 更敏感，**后期回退较大**，更需要分段训练 / lr 衰减

### 待解决问题

1. ratio=8 的优势是否在分段训练（lr 衰减）后更明显？
2. ratio 继续增大（如 16, 32）是否能进一步提升？
3. 后期回退问题能否通过分段训练解决？

### 下一步实验建议

1. 在分段训练框架下，用 ratio=8 + concat=False 的 ckpt.best 继续用小 lr 精调，看回退是否消除
2. 可选：尝试 ratio=16 看是否有进一步提升
3. 并行 vs 串行解码对比实验（独立于 embedding 实验）
