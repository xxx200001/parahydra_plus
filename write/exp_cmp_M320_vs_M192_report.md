# 实验 Cmp：M=320 vs M=N=192 性能对比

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
| WandB 项目 | 20260416_ExpCmp_M320_vs_M192 |
| 脚本位置 | /mnt/data/zhanghaotian/runspace_para_exp_cmp/run_exp_cmp_M320_vs_M192.sh |

---

## 实验动机

M=192 通道模型可使用较小 BS=8，收敛更快；M=320 通道模型需要 BS=16，收敛更慢但理论容量更大。需要实验数据判断哪个配置的性能天花板更高。

关键决策：**如果 M=192 的性能已经足够好，就没有必要坚持使用 320 通道**。因为 192 通道训练成本更低、收敛更快。

前一轮实验已验证：
- M=320 + BS=16 可稳定训练（不发散）
- 固定 maxnorm=1 是最优梯度策略
- s32 略优于 s16

本轮需要回答的核心问题：**M=320 的额外容量是否值得付出更长训练时间的代价？**

---

## 实验配置

### 公平对比原则

- 两组都使用各自较优的 BS（M=192 用 BS=8，M=320 用 BS=16）
- 标准组 + 延长训练组，充分探索两者性能上限
- 每组内测试 s16 和 s32 两种切片
- local_context / gradient / lr 等其他参数完全一致

### 固定参数

| 参数 | 值 | 说明 |
|------|-----|------|
| N | 192 | 超先验瓶颈宽度（两组相同） |
| learning_rate | **5e-4** | 高学习率（两组相同） |
| lr_decay_factor | 0.5 | StepLR 衰减系数 |
| decay_strategy | step | 阶梯式衰减 |
| entropy_model | MLIC_parallel | 并行熵模型 |
| local_context | SpatialChannelLocalContext | 串行 spatial + channel |
| enable_spatial_map | False | 不开 w²→w² 映射 |
| sc_concat_mode | False | 融合模式 |
| gradient | maxnorm, clip=1 | 固定梯度裁剪 |
| lambda | 4096 | 率失真权重 |
| num_workers | 8 | 数据加载线程 |

### 8 组实验配置

| GPU | M | N | BS | epochs | warmup | con_decay | 切片 | eval | 说明 |
|-----|---|---|-----|--------|--------|-----------|------|------|------|
| 0 | 192 | 192 | 8 | 800 | 80 (10%) | 360 (45%) | s16 (12×16) | 500 | M=192 标准 |
| 1 | 192 | 192 | 8 | 800 | 80 (10%) | 360 (45%) | s32 (6×32) | 500 | M=192 标准 |
| 2 | 192 | 192 | 8 | 1200 | 120 (10%) | 540 (45%) | s16 (12×16) | 800 | M=192 延长训练 |
| 3 | 192 | 192 | 8 | 1200 | 120 (10%) | 540 (45%) | s32 (6×32) | 800 | M=192 延长训练 |
| 4 | 320 | 192 | 16 | 1200 | 120 (10%) | 540 (45%) | s16 (20×16) | 800 | M=320 标准 |
| 5 | 320 | 192 | 16 | 1200 | 120 (10%) | 540 (45%) | s32 (10×32) | 800 | M=320 标准 |
| 6 | 320 | 192 | 16 | 2000 | 200 (10%) | 900 (45%) | s16 (20×16) | 1400 | M=320 延长训练 |
| 7 | 320 | 192 | 16 | 2000 | 200 (10%) | 900 (45%) | s32 (10×32) | 1400 | M=320 延长训练 |

### 学习率时间线

**M=192 标准组 (ep=800):**

```
lr
5e-4  ────────────┐
                  │  ← 高lr: epoch 80~360 (280轮, 35%)
2.5e-4            └──────────────┐
                                 │  ← 衰减: epoch 360~800
warmup │                         │
       0     80                360                          800
```

**M=320 延长组 (ep=2000):**

```
lr
5e-4  ──────────────────────────────┐
                                    │  ← 高lr: epoch 200~900 (700轮, 35%)
2.5e-4                              └───────────────────────────────┐
                                                                    │  ← 衰减: epoch 900~2000
warmup │                                                            │
       0     200                                                  900                        2000
```

### 核心对比

1. **GPU 0 vs 4**：M=192 (BS=8, ep=800) vs M=320 (BS=16, ep=1200) 在 s16 下
2. **GPU 1 vs 5**：M=192 vs M=320 在 s32 下
3. **GPU 2 vs 6**：延长训练后，M=320 (ep=2000) 能否反超 M=192 (ep=1200)？
4. **GPU 0 vs 2**：M=192 延长训练 (800→1200) 是否还有提升空间？（收敛是否已经饱和）
5. **GPU 4 vs 6**：M=320 延长训练 (1200→2000) 的提升幅度有多大？

---

## SwanLab / WandB 日志

| 项目 | 值 |
|------|-----|
| WandB Project | `20260416_ExpCmp_M320_vs_M192` |
| SwanLab | `--use_swanlab true` |
| 运行名称格式 | `cmp_M{通道}_{s16/s32}_{配置}` |

各 GPU 对应的 WandB display name:

| GPU | wandb_displayname |
|-----|-------------------|
| 0 | `cmp_M192_s16_12x16` |
| 1 | `cmp_M192_s32_6x32` |
| 2 | `cmp_M192_s16_12x16_ep1200` |
| 3 | `cmp_M192_s32_6x32_ep1200` |
| 4 | `cmp_M320_s16_20x16` |
| 5 | `cmp_M320_s32_10x32` |
| 6 | `cmp_M320_s16_20x16_ep2000` |
| 7 | `cmp_M320_s32_10x32_ep2000` |

---

## 实验指令

脚本位置: `/mnt/data/zhanghaotian/runspace_para_exp_cmp/run_exp_cmp_M320_vs_M192.sh`

```bash
#!/bin/bash
set -eo pipefail

echo "========== Experiment Extra: M=320 vs M=N=192 Performance Comparison =========="
echo "目标: 对比 M=320,N=192 与 M=N=192 的性能上限, 决定是否值得使用 320 通道"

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

cd /mnt/data/zhanghaotian/runspace_para_exp_cmp

echo "Starting 8 training jobs (M=320 vs M=192, 各 4 种配置)..."

DATA_PATH='/mnt/data/zhanghaotian/researchdata'
WANDB_PROJECT='20260416_ExpCmp_M320_vs_M192'

# ═══ GPU 0-3: M=N=192, BS=8 ═══

COMMON_192="--epochs 800 --cuda --num_camera 3 --dir_num 3 --use_reorder \
  --batch_size 8 \
  --data_path $DATA_PATH --data_name wildtrack --test_batch_size 1 \
  --user_name zht --learning_rate 5e-4 \
  --con_decay_epoch 360 --lr_decay_factor 0.5 \
  --warmup_steps 80 \
  --lambda 4096 --model_name ParaHydra_plus \
  --use_swanlab true --use_eval true --eval_epoch 500 \
  --decay_strategy step --num_workers 8 \
  --wandb_project $WANDB_PROJECT --use_tqdm false --save \
  --entropy_model MLIC_parallel \
  --local_context SpatialChannelLocalContext --enable_spatial_map False \
  --N 192 --M 192 \
  --gradient_type maxnorm --clip_max_norm 1"

S16_192="12 12 12 12 12 12 12 12 12 12 12 12 12 12 12 12"
S32_192="6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6"

# GPU 0: M=192, s16 (12×16=192)
python -m parahydra_plus.train $COMMON_192 --GPU_ID 0 \
  --ckpt_save_dir ./checkpoints/cmp_M192_s16 \
  --wandb_displayname "cmp_M192_s16_12x16" \
  --output_reordername "cmp_M192_s16" \
  --slice_sizes $S16_192 > train_cmp_M192_s16_gpu0.log 2>&1 &
pid0=$!
sleep 3

# GPU 1: M=192, s32 (6×32=192)
python -m parahydra_plus.train $COMMON_192 --GPU_ID 1 \
  --ckpt_save_dir ./checkpoints/cmp_M192_s32 \
  --wandb_displayname "cmp_M192_s32_6x32" \
  --output_reordername "cmp_M192_s32" \
  --slice_sizes $S32_192 > train_cmp_M192_s32_gpu1.log 2>&1 &
pid1=$!
sleep 3

# GPU 2: M=192, s16, 延长训练 (ep=1200)
python -m parahydra_plus.train \
  --epochs 1200 --cuda --num_camera 3 --dir_num 3 --use_reorder \
  --batch_size 8 \
  --data_path $DATA_PATH --data_name wildtrack --test_batch_size 1 \
  --user_name zht --learning_rate 5e-4 \
  --con_decay_epoch 540 --lr_decay_factor 0.5 \
  --warmup_steps 120 \
  --lambda 4096 --model_name ParaHydra_plus \
  --use_swanlab true --use_eval true --eval_epoch 800 \
  --decay_strategy step --num_workers 8 \
  --wandb_project $WANDB_PROJECT --use_tqdm false --save \
  --entropy_model MLIC_parallel \
  --local_context SpatialChannelLocalContext --enable_spatial_map False \
  --N 192 --M 192 \
  --gradient_type maxnorm --clip_max_norm 1 \
  --GPU_ID 2 \
  --ckpt_save_dir ./checkpoints/cmp_M192_s16_long \
  --wandb_displayname "cmp_M192_s16_12x16_ep1200" \
  --output_reordername "cmp_M192_s16_long" \
  --slice_sizes $S16_192 > train_cmp_M192_s16_long_gpu2.log 2>&1 &
pid2=$!
sleep 3

# GPU 3: M=192, s32, 延长训练 (ep=1200)
python -m parahydra_plus.train \
  --epochs 1200 --cuda --num_camera 3 --dir_num 3 --use_reorder \
  --batch_size 8 \
  --data_path $DATA_PATH --data_name wildtrack --test_batch_size 1 \
  --user_name zht --learning_rate 5e-4 \
  --con_decay_epoch 540 --lr_decay_factor 0.5 \
  --warmup_steps 120 \
  --lambda 4096 --model_name ParaHydra_plus \
  --use_swanlab true --use_eval true --eval_epoch 800 \
  --decay_strategy step --num_workers 8 \
  --wandb_project $WANDB_PROJECT --use_tqdm false --save \
  --entropy_model MLIC_parallel \
  --local_context SpatialChannelLocalContext --enable_spatial_map False \
  --N 192 --M 192 \
  --gradient_type maxnorm --clip_max_norm 1 \
  --GPU_ID 3 \
  --ckpt_save_dir ./checkpoints/cmp_M192_s32_long \
  --wandb_displayname "cmp_M192_s32_6x32_ep1200" \
  --output_reordername "cmp_M192_s32_long" \
  --slice_sizes $S32_192 > train_cmp_M192_s32_long_gpu3.log 2>&1 &
pid3=$!
sleep 3

# ═══ GPU 4-7: M=320, N=192, BS=16 ═══

COMMON_320="--epochs 1200 --cuda --num_camera 3 --dir_num 3 --use_reorder \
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
  --local_context SpatialChannelLocalContext --enable_spatial_map False \
  --N 192 --M 320 \
  --gradient_type maxnorm --clip_max_norm 1"

S16_320="20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20"
S32_320="10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10"

# GPU 4: M=320, s16 (20×16=320)
python -m parahydra_plus.train $COMMON_320 --GPU_ID 4 \
  --ckpt_save_dir ./checkpoints/cmp_M320_s16 \
  --wandb_displayname "cmp_M320_s16_20x16" \
  --output_reordername "cmp_M320_s16" \
  --slice_sizes $S16_320 > train_cmp_M320_s16_gpu4.log 2>&1 &
pid4=$!
sleep 3

# GPU 5: M=320, s32 (10×32=320)
python -m parahydra_plus.train $COMMON_320 --GPU_ID 5 \
  --ckpt_save_dir ./checkpoints/cmp_M320_s32 \
  --wandb_displayname "cmp_M320_s32_10x32" \
  --output_reordername "cmp_M320_s32" \
  --slice_sizes $S32_320 > train_cmp_M320_s32_gpu5.log 2>&1 &
pid5=$!
sleep 3

# GPU 6: M=320, s16, 延长训练 (ep=2000, 探索极限)
python -m parahydra_plus.train \
  --epochs 2000 --cuda --num_camera 3 --dir_num 3 --use_reorder \
  --batch_size 16 \
  --data_path $DATA_PATH --data_name wildtrack --test_batch_size 1 \
  --user_name zht --learning_rate 5e-4 \
  --con_decay_epoch 900 --lr_decay_factor 0.5 \
  --warmup_steps 200 \
  --lambda 4096 --model_name ParaHydra_plus \
  --use_swanlab true --use_eval true --eval_epoch 1400 \
  --decay_strategy step --num_workers 8 \
  --wandb_project $WANDB_PROJECT --use_tqdm false --save \
  --entropy_model MLIC_parallel \
  --local_context SpatialChannelLocalContext --enable_spatial_map False \
  --N 192 --M 320 \
  --gradient_type maxnorm --clip_max_norm 1 \
  --GPU_ID 6 \
  --ckpt_save_dir ./checkpoints/cmp_M320_s16_long \
  --wandb_displayname "cmp_M320_s16_20x16_ep2000" \
  --output_reordername "cmp_M320_s16_long" \
  --slice_sizes $S16_320 > train_cmp_M320_s16_long_gpu6.log 2>&1 &
pid6=$!
sleep 3

# GPU 7: M=320, s32, 延长训练 (ep=2000, 探索极限)
python -m parahydra_plus.train \
  --epochs 2000 --cuda --num_camera 3 --dir_num 3 --use_reorder \
  --batch_size 16 \
  --data_path $DATA_PATH --data_name wildtrack --test_batch_size 1 \
  --user_name zht --learning_rate 5e-4 \
  --con_decay_epoch 900 --lr_decay_factor 0.5 \
  --warmup_steps 200 \
  --lambda 4096 --model_name ParaHydra_plus \
  --use_swanlab true --use_eval true --eval_epoch 1400 \
  --decay_strategy step --num_workers 8 \
  --wandb_project $WANDB_PROJECT --use_tqdm false --save \
  --entropy_model MLIC_parallel \
  --local_context SpatialChannelLocalContext --enable_spatial_map False \
  --N 192 --M 320 \
  --gradient_type maxnorm --clip_max_norm 1 \
  --GPU_ID 7 \
  --ckpt_save_dir ./checkpoints/cmp_M320_s32_long \
  --wandb_displayname "cmp_M320_s32_10x32_ep2000" \
  --output_reordername "cmp_M320_s32_long" \
  --slice_sizes $S32_320 > train_cmp_M320_s32_long_gpu7.log 2>&1 &
pid7=$!

wait $pid0 $pid1 $pid2 $pid3 $pid4 $pid5 $pid6 $pid7

echo "Experiment Cmp: All 8 jobs finished."
```

---

## 实验结果及分析

### 标准训练对比：M=192 vs M=320

#### s16 切片：GPU 0 vs GPU 4

（待填写：PSNR 曲线截图）

#### s32 切片：GPU 1 vs GPU 5

（待填写：PSNR 曲线截图）

### 延长训练对比

#### s16 切片：GPU 2 (M=192, ep=1200) vs GPU 6 (M=320, ep=2000)

（待填写：PSNR 曲线截图）

#### s32 切片：GPU 3 (M=192, ep=1200) vs GPU 7 (M=320, ep=2000)

（待填写：PSNR 曲线截图）

### 收敛饱和度分析

#### M=192 是否已收敛饱和？（GPU 0 vs 2, GPU 1 vs 3）

（待填写）

#### M=320 延长训练提升幅度？（GPU 4 vs 6, GPU 5 vs 7）

（待填写）

### 结论

（待填写：最终判断 — 是否值得使用 320 通道？）
