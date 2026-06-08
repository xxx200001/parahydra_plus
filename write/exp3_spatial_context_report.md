# 实验 3：空间上下文模块对比

项目：ParaHydra+ 并行熵编码图像压缩
参与人员：蓝田心语（项目负责人）、薛剑
整理人：薛剑
整理日期：2026-04-16

---

## 实验环境

| 项目 | 配置 |
|------|------|
| 服务器 | 公司 A800 |
| GPU | 8× NVIDIA A800 |
| 数据集 | WildTrack (num_camera=3, dir_num=3) |
| Conda 环境 | parahydra |
| 日志平台 | SwanLab / WandB |
| WandB 项目 | 20260416_Exp3_SpatialContext |
| 脚本位置 | /mnt/data/zhanghaotian/runspace_para_exp3/run_exp3_spatial_context.sh |

---

## 实验动机

此前已将 QKV 投影从全连接层 (nn.Linear) 改为 2D 卷积 (nn.Conv2d)，以保留空间结构信息并使代码更符合 3D 特征图的处理习惯。性能可能有变化，需重新测试各种空间上下文方案。

模块中有一个可选的 `spatial_map` 层——在 channel attention 之前对每个窗口的 w² 维空间向量做一次 w²→w² 线性映射。导师指出：输入 25 维输出也是 25 维，信息"丰富不到哪里去"。利用空闲 GPU 6-7 测试其有无收益，用数据回答这个问题。

---

## 实验配置

### 固定参数

| 参数 | 值 | 说明 |
|------|-----|------|
| M | 320 | 总通道数 |
| N | 192 | 超先验瓶颈宽度 |
| batch_size | 16 | 大 batch |
| epochs | 1200 | 训练轮数 |
| learning_rate | **5e-4** | 高学习率 |
| warmup_steps | 120 (10%) | 快速升温 |
| con_decay_epoch | 540 (45%) | 高lr到 45% 开始衰减 |
| lr_decay_factor | 0.5 | StepLR 衰减系数 |
| decay_strategy | step | 阶梯式衰减 |
| eval_epoch | 800 | 评估起始轮次 |
| entropy_model | MLIC_parallel | 并行熵模型 |
| gradient | maxnorm, clip=1 | 固定梯度裁剪 |
| lambda | 4096 | 率失真权重 |
| num_workers | 8 | 数据加载线程 |

### 学习率时间线

```
lr
5e-4  ─────────────────────┐
                           │  ← 高lr: epoch 120~540 (420轮, 35%)
2.5e-4                     └───────────────────────────┐
                                                       │  ← 衰减: epoch 540~1200
warmup │                                               │
       0    120                                      540                          1200
```

### 自变量说明

本实验的唯一自变量是 **local_context 模块类型**，包含以下 4 种方案：

| 方案 | local_context 类型 | 说明 | 输出通道 |
|------|-------------------|------|---------|
| LC | LocalContext | 原始纯空间注意力 (baseline) | 2C |
| SCLC 融合 | SpatialChannelLocalContext (concat=F, sMap=F) | 串行 spatial + channel attention，内部融合 | 2C |
| SCLC 拼接 | SpatialChannelLocalContext (concat=T, sMap=F) | 串行 spatial + channel attention，双路拼接 | 4C |
| SCLC 融合+sMap | SpatialChannelLocalContext (concat=F, sMap=T) | 融合 + w²→w² 空间特征图映射层 | 2C |

### 8 组实验配置

| GPU | 切片配置 | local_context | spatial_map | sc_concat | 输出通道 |
|-----|---------|-------------|------------|-----------|---------|
| 0 | s32 (10×32) | LocalContext | — | — | 2C |
| 1 | s32 (10×32) | SCLC | False | False (融合) | 2C |
| 2 | s32 (10×32) | SCLC | False | True (拼接) | 4C |
| 3 | s16 (20×16) | LocalContext | — | — | 2C |
| 4 | s16 (20×16) | SCLC | False | False (融合) | 2C |
| 5 | s16 (20×16) | SCLC | False | True (拼接) | 4C |
| 6 | s32 (10×32) | SCLC | **True** | False (融合) | 2C |
| 7 | s16 (20×16) | SCLC | **True** | False (融合) | 2C |

### 严格控制变量

- 仅改变空间上下文模块类型（local_context + spatial_map + sc_concat_mode）
- 其他所有参数完全一致
- 不在拼接实验中同时引入并行 channel 模块，避免多变量交叉导致结论模糊

### 核心对比

1. **GPU 0 vs 1** (s32)：加入 channel attention 后是否有性能收益？
2. **GPU 1 vs 2** (s32)：内部融合 vs 双路拼接，哪种输出方式更优？
3. **GPU 0-2 vs 3-5**：结论是否在 s16 / s32 两种切片粒度下一致？
4. **GPU 1 vs 6** (s32)：spatial_map (w²→w² 映射) 是否有收益？
5. **GPU 4 vs 7** (s16)：spatial_map 在粗切片 s16 下的表现

---

## SwanLab / WandB 日志

| 项目 | 值 |
|------|-----|
| WandB Project | `20260416_Exp3_SpatialContext` |
| SwanLab | `--use_swanlab true` |
| 运行名称格式 | `exp3_{s32/s16}_{模块类型}` |

各 GPU 对应的 WandB display name:

| GPU | wandb_displayname |
|-----|-------------------|
| 0 | `exp3_s32_LocalContext` |
| 1 | `exp3_s32_SCLC_fuse` |
| 2 | `exp3_s32_SCLC_concat` |
| 3 | `exp3_s16_LocalContext` |
| 4 | `exp3_s16_SCLC_fuse` |
| 5 | `exp3_s16_SCLC_concat` |
| 6 | `exp3_s32_SCLC_fuse_spatialMap` |
| 7 | `exp3_s16_SCLC_fuse_spatialMap` |

---

## 实验指令

脚本位置: `/mnt/data/zhanghaotian/runspace_para_exp3/run_exp3_spatial_context.sh`

```bash
#!/bin/bash
set -eo pipefail

echo "========== Experiment 3: Spatial Context Comparison =========="
echo "目标: 对比 3 种空间上下文模块的性能 (QKV已改为卷积后重新测试)"
echo "控制变量: channel 模块统一用串行, M=320, 仅改变 local_context"

export PS1='dlc_fixed_env> '
if [ -f ~/.bashrc ]; then
    echo "Sourcing ~/.bashrc..."
    source ~/.bashrc
fi

echo "Current TMPDIR: ${TMPDIR:-Not Set (Check your .bashrc)}"
echo "FFmpeg Path: $(which ffmpeg || echo 'NOT FOUND')"
echo "Conda Env: $CONDA_DEFAULT_ENV"

conda activate parahydra

echo "Python: $(which python)"
python --version
echo "Conda env: $CONDA_DEFAULT_ENV"

cd /mnt/data/zhanghaotian/runspace_para_exp3

echo "Starting 8 training jobs (3 context types × 2 slice configs + 2 spatial_map tests)..."

DATA_PATH='/mnt/data/zhanghaotian/researchdata'
WANDB_PROJECT='20260416_Exp3_SpatialContext'

COMMON="--epochs 1200 --cuda --num_camera 3 --dir_num 3 --use_reorder \
  --batch_size 16 \
  --data_path $DATA_PATH --data_name wildtrack --test_batch_size 1 \
  --user_name zht --learning_rate 5e-4 \
  --con_decay_epoch 540 --lr_decay_factor 0.5 \
  --warmup_steps 120 \
  --lambda 4096 --model_name ParaHydra_plus \
  --use_swanlab true --use_eval true --eval_epoch 800 \
  --decay_strategy step --num_workers 8 \
  --wandb_project $WANDB_PROJECT --use_tqdm false --save \
  --entropy_model MLIC_parallel \
  --N 192 --M 320 \
  --gradient_type maxnorm --clip_max_norm 1"

S32="10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10"
S16="20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20"

# ═══ s32 组 (GPU 0-2): 3 种空间上下文 ═══

# GPU 0: LocalContext (原始, 纯空间注意力)
python -m parahydra_plus.train $COMMON --GPU_ID 0 \
  --local_context LocalContext \
  --ckpt_save_dir ./checkpoints/exp3_s32_lc \
  --wandb_displayname "exp3_s32_LocalContext" \
  --output_reordername "exp3_s32_lc" \
  --slice_sizes $S32 > train_exp3_s32_lc_gpu0.log 2>&1 &
pid0=$!
sleep 3

# GPU 1: SpatialChannelLocalContext 融合模式
python -m parahydra_plus.train $COMMON --GPU_ID 1 \
  --local_context SpatialChannelLocalContext \
  --enable_spatial_map False --sc_concat_mode False \
  --ckpt_save_dir ./checkpoints/exp3_s32_sclc_fuse \
  --wandb_displayname "exp3_s32_SCLC_fuse" \
  --output_reordername "exp3_s32_sclc_fuse" \
  --slice_sizes $S32 > train_exp3_s32_sclc_fuse_gpu1.log 2>&1 &
pid1=$!
sleep 3

# GPU 2: SpatialChannelLocalContext 拼接模式
python -m parahydra_plus.train $COMMON --GPU_ID 2 \
  --local_context SpatialChannelLocalContext \
  --enable_spatial_map False --sc_concat_mode True \
  --ckpt_save_dir ./checkpoints/exp3_s32_sclc_concat \
  --wandb_displayname "exp3_s32_SCLC_concat" \
  --output_reordername "exp3_s32_sclc_concat" \
  --slice_sizes $S32 > train_exp3_s32_sclc_concat_gpu2.log 2>&1 &
pid2=$!
sleep 3

# ═══ s16 组 (GPU 3-5): 3 种空间上下文 ═══

# GPU 3: LocalContext (原始) — s16
python -m parahydra_plus.train $COMMON --GPU_ID 3 \
  --local_context LocalContext \
  --ckpt_save_dir ./checkpoints/exp3_s16_lc \
  --wandb_displayname "exp3_s16_LocalContext" \
  --output_reordername "exp3_s16_lc" \
  --slice_sizes $S16 > train_exp3_s16_lc_gpu3.log 2>&1 &
pid3=$!
sleep 3

# GPU 4: SpatialChannelLocalContext 融合 — s16
python -m parahydra_plus.train $COMMON --GPU_ID 4 \
  --local_context SpatialChannelLocalContext \
  --enable_spatial_map False --sc_concat_mode False \
  --ckpt_save_dir ./checkpoints/exp3_s16_sclc_fuse \
  --wandb_displayname "exp3_s16_SCLC_fuse" \
  --output_reordername "exp3_s16_sclc_fuse" \
  --slice_sizes $S16 > train_exp3_s16_sclc_fuse_gpu4.log 2>&1 &
pid4=$!
sleep 3

# GPU 5: SpatialChannelLocalContext 拼接 — s16
python -m parahydra_plus.train $COMMON --GPU_ID 5 \
  --local_context SpatialChannelLocalContext \
  --enable_spatial_map False --sc_concat_mode True \
  --ckpt_save_dir ./checkpoints/exp3_s16_sclc_concat \
  --wandb_displayname "exp3_s16_SCLC_concat" \
  --output_reordername "exp3_s16_sclc_concat" \
  --slice_sizes $S16 > train_exp3_s16_sclc_concat_gpu5.log 2>&1 &
pid5=$!

# ═══ GPU 6-7: 测试 enable_spatial_map=True (w²→w² 特征图映射) ═══

# GPU 6: SCLC 融合 + spatial_map — s32
python -m parahydra_plus.train $COMMON --GPU_ID 6 \
  --local_context SpatialChannelLocalContext \
  --enable_spatial_map True --sc_concat_mode False \
  --ckpt_save_dir ./checkpoints/exp3_s32_sclc_fuse_smap \
  --wandb_displayname "exp3_s32_SCLC_fuse_spatialMap" \
  --output_reordername "exp3_s32_sclc_fuse_smap" \
  --slice_sizes $S32 > train_exp3_s32_sclc_fuse_smap_gpu6.log 2>&1 &
pid6=$!
sleep 3

# GPU 7: SCLC 融合 + spatial_map — s16
python -m parahydra_plus.train $COMMON --GPU_ID 7 \
  --local_context SpatialChannelLocalContext \
  --enable_spatial_map True --sc_concat_mode False \
  --ckpt_save_dir ./checkpoints/exp3_s16_sclc_fuse_smap \
  --wandb_displayname "exp3_s16_SCLC_fuse_spatialMap" \
  --output_reordername "exp3_s16_sclc_fuse_smap" \
  --slice_sizes $S16 > train_exp3_s16_sclc_fuse_smap_gpu7.log 2>&1 &
pid7=$!

wait $pid0 $pid1 $pid2 $pid3 $pid4 $pid5 $pid6 $pid7

echo "Experiment 3: All 8 jobs finished."
```

---

## 实验结果及分析

### s32 切片：不同 local_context 对比（GPU 0 vs 1 vs 2）

（待填写：PSNR 曲线截图）

（待填写：分析）

### s16 切片：不同 local_context 对比（GPU 3 vs 4 vs 5）

（待填写：PSNR 曲线截图）

（待填写：分析）

### spatial_map 有无对比

#### s32: GPU 1 (无 sMap) vs GPU 6 (有 sMap)

（待填写：PSNR 曲线截图）

#### s16: GPU 4 (无 sMap) vs GPU 7 (有 sMap)

（待填写：PSNR 曲线截图）

（待填写：分析 — 25→25 的同维映射是否有效？导师的质疑是否被数据验证？）

### 结论

（待填写）
