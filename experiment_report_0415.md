# ParaHydra+ 梯度策略与切片数量消融实验报告

> 日期：2026-04-15  
> 作者：薛剑  

---

## 一、实验背景

ParaHydra+ 模型在高切片数量（slice=16, 32）配置下训练频繁发散失败。为定位失败原因并寻找稳定训练策略，设计了以下消融实验：

- 对比 **4 种梯度裁剪策略**在不同切片数下的表现
- 观察**切片数量**与**训练稳定性**的关系
- 分析失败的根本原因，制定后续改进方案

---

## 二、实验配置

### 2.1 公共参数

| 参数 | 值 |
|------|---|
| 模型 | ParaHydra_plus |
| 熵模型 | MLIC |
| N / M | 320 / 320 |
| batch_size | 8 |
| epochs | 800 |
| learning_rate | 1e-4 |
| warmup_steps | 400 |
| lr_decay | 0.5 @ epoch 200 |
| local_context | SpatialChannelLocalContext |
| 数据集 | WildTrack（3 视点） |
| λ | 4096 |

### 2.2 梯度策略

| 策略 | 类型 | milestones | 说明 |
|------|------|-----------|------|
| **A (温和 step)** | adaptive | 0:50 → 50:10 → 100:0.8 → 300:0.5 | 后期保留 0.5 的裁剪余量 |
| **B (激进 step)** | adaptive | 0:50 → 50:10 → 100:0.8 → 300:0.1 | 后期极度激进裁剪至 0.1 |
| **C (cosine)** | adaptive | 0:50 → 100:0.8 → 200:0.5 → 300:0.25 | cosine 平滑过渡 |
| **D (固定)** | maxnorm | clip=1 全程固定 | baseline 对照 |

### 2.3 切片配置

| 配置 | slice_sizes | 每片通道数 | 总通道数 |
|------|------------|-----------|---------|
| s4  | 80 × 4  | 80 | 320 |
| s8  | 40 × 8  | 40 | 320 |
| s12 | 27×8 + 26×4 | 27/26 | 320 |
| s16 | 20 × 16 | 20 | 320 |
| s32 | 10 × 32 | 10 | 320 |

---

## 三、实验结果

### 3.1 结果总览

| 切片数 \ 策略 | A (温和 step) | B (激进 step) | C (cosine) | D (固定 clip=1) |
|:---:|:---:|:---:|:---:|:---:|
| **s4** | ✅ 成功 | ✅ 成功 | ✅ 成功 | ✅ 成功 |
| **s8** | ✅ 成功 | ✅ 成功 | ✅ 成功 | ✅ 成功 |
| **s16** | ❌ 失败 | ❌ 失败 | ✅ 存活较久 | ✅ 存活较久 |
| **s32** | ❌ 早期失败 | ❌ 早期失败 | ❌ 失败（较晚）| ❌ 失败（较晚）|

### 3.2 关键观察

**观察 1**：在 s4 / s8 配置中，梯度裁剪不仅延长了训练稳定期，**还提升了 PSNR**。

**观察 2**：在 s32 配置中，方案 C（cosine）和 D（固定 clip=1）反而存活时间更长，方案 A/B 虽然梯度更小但更早失败。

**观察 3**：梯度裁剪在 s16 配置中，策略 C/D 成功存活，而策略 A/B 失败——说明**激进地压梯度不一定更好，过于激进反而可能导致优化困难**。

---

## 四、核心结论

### 结论一：切片越多，训练越容易失败，且失败越早

> s4 / s8 全部成功 → s16 部分成功 → s32 全部失败。
> 失败时间随切片数单调递减。

### 结论二：不同切片数下的最优梯度策略不同，不存在绝对最优方案

> - s4 / s8：策略 A/B（adaptive step）表现更好，提升了 PSNR
> - s16 / s32：策略 C/D（cosine / 固定裁剪）反而存活更久  
> - 小梯度在切片少时有效，但并不能从根本上解决高切片数的发散问题

---

## 五、原因分析

### 5.1 失败的因果链

```
梯度过大 → 参数更新步长大 → 熵模型产生极端值 (scales→0, means→∞)
                              → log-likelihood → NaN → loss = NaN → 训练崩溃
```

### 5.2 梯度裁剪为何有用？

- **本质原因**：限制梯度 → 限制参数更新量 → 模型不会"一大步跳进坑里"
- **感性理解**：熵模型的 likelihood 计算对参数敏感度极高，一次大的参数更新就可能让 scales 接近零或 means 出现极端值，导致 GaussianConditional 输出 NaN
- **切片少时有效**：因为每片通道数多（如 s4: dim=80），熵参数估计的冗余度高，容错空间大

### 5.3 为何切片多时仍然失败？

切片数增加带来的**结构性挑战**：

| 因素 | s4 (dim=80) | s32 (dim=10) | 影响 |
|------|------------|-------------|------|
| 每片通道数 | 80 | 10 | 通道少 → 熵参数估计不稳定 |
| 串行依赖链 | 4 步 | 32 步 | 长链 → 误差累积、梯度消失/爆炸 |
| channel_context 输入 | 逐步增长 | 逐步增长但步数更多 | 前后 slice 质量差异更大 |
| 模型参数量 | 4 组模块 | 32 组模块 | 过参数化 → 优化困难 |

> **核心洞察**：梯度裁剪只是治标——它限制了"步长"，但没有解决"每片通道太少导致熵参数估计本身不稳定"的根本问题。

### 5.4 影响训练稳定性的关键因素

| 因素 | 机制 | 调节方向 |
|------|------|---------|
| 梯度裁剪 | 直接限制梯度范数 | 更小 → 更稳定 |
| 学习率 | 直接乘以梯度得到更新量 | 更小 → 更稳定（与裁剪效果类似）|
| batch_size | 更大 batch → 梯度估计方差更低 | 更大 → 更稳定 |
| Lambda (λ) | 影响率失真权衡，但不直接影响更新量大小 | 影响较小 |

---

## 六、后续实验计划

### 6.1 实验 A：定位 s32 失败的"罪魁祸首"模块

> **目标**：在 32 片配置下，找出**第一个出现 NaN / 极端值的具体 slice 和模块**

- **方法**：使用已实现的 `SliceDebugger` 工具
- **配置**：`--debug_slices true --debug_verbose 2`，N=192, M=320, slice=32×10
- **关注指标**：
  - 哪个 slice 的 `scales` 最先接近零？
  - 哪个模块 (`channel_context` / `local_context` / `entropy_parameters`) 的梯度最先爆炸？
  - 是否存在误差累积模式（越靠后的 slice 异常率越高）？
- **运行命令**：

```bash
python -m parahydra_plus.train --epochs 800 --cuda --num_camera 3 --dir_num 3 --GPU_ID 5 --use_reorder \
  --batch_size 8 --data_path '/NEW_EDS/JJ_Group/zhanght2504/researchdata' --data_name "wildtrack" \
  --test_batch_size 1 --user_name zht --learning_rate 1e-4 --con_decay_epoch 200 --lr_decay_factor 0.5 \
  --warmup_steps 400 --gradient_type maxnorm --clip_max_norm 1 --lambda 4096 \
  --model_name ParaHydra_plus --use_swanlab true --use_eval true --eval_epoch 500 --N 192 --M 320 \
  --decay_strategy step --num_workers 8 --entropy_model MLIC \
  --local_context SpatialChannelLocalContext \
  --wandb_project '20260415_Debug_S32' \
  --wandb_displayname "debug_s32_locate_failure" \
  --output_reordername "debug_s32" --ckpt_save_dir ./checkpoints/debug_s32 \
  --use_tqdm true --save \
  --slice_sizes 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 \
  --debug_slices true --debug_verbose 2
```

### 6.2 实验 B：大 batch + N/M 参数修正

> **目标**：验证增大 batch_size 能否缓解 s16 / s32 的发散问题

- **修改点**（相对于已完成的实验）：

| 参数 | 旧值 | 新值 | 修改原因 |
|------|------|------|---------|
| batch_size | 8 | **16** | 降低梯度方差 |
| epochs | 800 | **1200** | 补偿每 epoch 更新次数减半 |
| warmup_steps | 400 | **600** | 等比例延长 |
| con_decay_epoch | 200 | **300** | 等比例延长 |
| N | 320 | **192** | 遵循 MLIC 原论文设定 |
| entropy_model | MLIC | **MLIC_parallel** | 开启并行模式 |

- **实验矩阵**：4 种梯度策略 × 2 种切片配置（s16, s32），共 8 组实验

### 6.3 参数设定修正说明

> ⚠️ **之前实验使用 N=M=320，缺乏依据。**
>
> MLIC 原论文设定为 **N=192, M=320**。N 控制超先验瓶颈宽度，不应与 M 相同。后续所有实验统一改为 N=192, M=320。

---

## 七、总结

1. 梯度裁剪对低切片数（s4 / s8）**有效**，能提升 PSNR 和训练稳定性
2. 高切片数（s32）的失败是**结构性问题**，不能仅靠梯度裁剪解决
3. 下一步需要通过 debug 工具**定位失败的具体模块和 slice**，从模型架构层面解决问题
4. 同时通过增大 batch_size、修正 N/M 设定来辅助提升训练稳定性
