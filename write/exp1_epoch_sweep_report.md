# 实验 1：M=320 性能上限探索（训练轮数 Sweep）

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
| WandB 项目 | 20260416_Exp1_M320_EpochSweep |
| 脚本位置 | /mnt/data/zhanghaotian/runspace_para_exp1/run_exp1_epoch_sweep.sh |

---

## 实验动机

前一轮实验发现：M=320, N=192 的模型在大 batch (BS=16) 下可稳定训练，但收敛速度慢于 M=192。核心问题：**给足训练时间后，M=320 的性能上限是否能超过 M=192？**

讨论中明确了关键策略：
- 学习率提升至 5e-4，尽量延长高学习率阶段
- 如果大 BS 能解决稳定性问题，就不再使用学习率收紧策略（收紧对最终性能伤害太大）

---

## 实验配置

### 固定参数

| 参数 | 值 | 说明 |
|------|-----|------|
| M | 320 | 总通道数 |
| N | 192 | 超先验瓶颈宽度 |
| batch_size | 16 | 大 batch，降低梯度方差 |
| learning_rate | **5e-4** | 比默认 1e-4 提升 5 倍 |
| lr_decay_factor | 0.5 | StepLR 衰减系数 |
| decay_strategy | step | 阶梯式衰减 |
| slice | 32×10 (均匀) | 32 切片，每片 10 通道 |
| entropy_model | MLIC_parallel | 并行熵模型 |
| local_context | SpatialChannelLocalContext | 串行 spatial + channel attention |
| enable_spatial_map | False | 不开 w²→w² 映射 |
| sc_concat_mode | False | 融合模式 |
| gradient | maxnorm, clip=1 | 固定梯度裁剪（前轮验证最优） |
| lambda | 4096 | 率失真权重 |
| num_workers | 8 | 数据加载线程 |

### 8 组变量配置

| GPU | epochs | warmup | con_decay | 高lr时长 | 衰减时长 | eval_epoch | 说明 |
|-----|--------|--------|-----------|---------|---------|-----------|------|
| 0 | 800 | 80 (10%) | 360 (45%) | 280 (35%) | 360 (45%) | 500 | baseline |
| 1 | 1200 | 120 (10%) | 540 (45%) | 420 (35%) | 540 (45%) | 800 | 1.5x |
| 2 | 1600 | 160 (10%) | 720 (45%) | 560 (35%) | 720 (45%) | 1100 | 2x |
| 3 | 2000 | 200 (10%) | 900 (45%) | 700 (35%) | 900 (45%) | 1400 | 2.5x |
| 4 | 2400 | 200 (8%) | 1100 (46%) | 900 (38%) | 1100 (46%) | 1700 | 3x |
| 5 | 2000 | 200 (10%) | 1200 (60%) | 1000 (50%) | 600 (30%) | 1400 | 2.5x + 超长高lr |
| 6 | 2400 | 200 (8%) | 1500 (63%) | 1300 (54%) | 700 (29%) | 1700 | 3x + 超长高lr |
| 7 | 3000 | 200 (7%) | 1800 (60%) | 1600 (53%) | 1000 (33%) | 2200 | 3.75x + 超长高lr |

### 学习率时间线（以 GPU 7 为例）

```
lr
5e-4  ─────────────────────────────────────┐
                                           │  ← 高lr阶段: epoch 200~1800 (1600轮, 53%)
                                           │
2.5e-4                                     └────────────────────┐
                                                                │  ← 衰减阶段: epoch 1800~3000
       ┌──────┐                                                 │
warmup │      │                                                 │
5e-5→  │      │                                                 │
       0     200                                              1800                          3000
```

### 核心对比

- GPU 0~4：相同高lr比例 (45%)，看 **总轮数** 对性能的影响
- GPU 3 vs 5：相同 2000 轮，但 GPU 5 高lr比例从 45% 提到 60%，看 **高lr阶段延长** 的效果
- GPU 4 vs 6：相同 2400 轮，GPU 6 高lr比例从 46% 提到 63%

---

## SwanLab / WandB 日志

| 项目 | 值 |
|------|-----|
| WandB Project | `20260416_Exp1_M320_EpochSweep` |
| SwanLab | `--use_swanlab true` |
| 运行名称格式 | `exp1_ep{轮数}_lr5e4_w{warmup}_d{decay}` |

各 GPU 对应的 WandB display name:

| GPU | wandb_displayname |
|-----|-------------------|
| 0 | `exp1_ep800_lr5e4_w80_d360` |
| 1 | `exp1_ep1200_lr5e4_w120_d540` |
| 2 | `exp1_ep1600_lr5e4_w160_d720` |
| 3 | `exp1_ep2000_lr5e4_w200_d900` |
| 4 | `exp1_ep2400_lr5e4_w200_d1100` |
| 5 | `exp1_ep2000_lr5e4_w200_d1200_longHiLr` |
| 6 | `exp1_ep2400_lr5e4_w200_d1500_longHiLr` |
| 7 | `exp1_ep3000_lr5e4_w200_d1800_longHiLr` |

---

## 实验指令

脚本位置: `/mnt/data/zhanghaotian/runspace_para_exp1/run_exp1_epoch_sweep.sh`

```bash
#!/bin/bash
set -eo pipefail

echo "========== Experiment 1: M=320 Performance Ceiling — Epoch Sweep =========="
echo "目标: 探索 M=320, N=192 在大 batch 下，不同训练轮数的性能上限"
echo "要点: 学习率提升至 5e-4，高学习率阶段尽可能延长，验证性能上限"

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

cd /mnt/data/zhanghaotian/runspace_para_exp1

echo "Starting 8 training jobs (8 epoch configs)..."

DATA_PATH='/mnt/data/zhanghaotian/researchdata'
WANDB_PROJECT='20260416_Exp1_M320_EpochSweep'

S32="10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10"

# GPU 0: baseline — 800 epochs
python -m parahydra_plus.train \
  --epochs 800 --cuda --num_camera 3 --dir_num 3 --use_reorder \
  --batch_size 16 \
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
  --N 192 --M 320 \
  --gradient_type maxnorm --clip_max_norm 1 \
  --GPU_ID 0 \
  --ckpt_save_dir ./checkpoints/exp1_ep800 \
  --wandb_displayname "exp1_ep800_lr5e4_w80_d360" \
  --output_reordername "exp1_ep800" \
  --slice_sizes $S32 > train_exp1_ep800_gpu0.log 2>&1 &
pid0=$!
sleep 3

# GPU 1: 1200 epochs (1.5x)
python -m parahydra_plus.train \
  --epochs 1200 --cuda --num_camera 3 --dir_num 3 --use_reorder \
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
  --gradient_type maxnorm --clip_max_norm 1 \
  --GPU_ID 1 \
  --ckpt_save_dir ./checkpoints/exp1_ep1200 \
  --wandb_displayname "exp1_ep1200_lr5e4_w120_d540" \
  --output_reordername "exp1_ep1200" \
  --slice_sizes $S32 > train_exp1_ep1200_gpu1.log 2>&1 &
pid1=$!
sleep 3

# GPU 2: 1600 epochs (2x)
python -m parahydra_plus.train \
  --epochs 1600 --cuda --num_camera 3 --dir_num 3 --use_reorder \
  --batch_size 16 \
  --data_path $DATA_PATH --data_name wildtrack --test_batch_size 1 \
  --user_name zht --learning_rate 5e-4 \
  --con_decay_epoch 720 --lr_decay_factor 0.5 \
  --warmup_steps 160 \
  --lambda 4096 --model_name ParaHydra_plus \
  --use_swanlab true --use_eval true --eval_epoch 1100 \
  --decay_strategy step --num_workers 8 \
  --wandb_project $WANDB_PROJECT --use_tqdm false --save \
  --entropy_model MLIC_parallel \
  --local_context SpatialChannelLocalContext --enable_spatial_map False \
  --N 192 --M 320 \
  --gradient_type maxnorm --clip_max_norm 1 \
  --GPU_ID 2 \
  --ckpt_save_dir ./checkpoints/exp1_ep1600 \
  --wandb_displayname "exp1_ep1600_lr5e4_w160_d720" \
  --output_reordername "exp1_ep1600" \
  --slice_sizes $S32 > train_exp1_ep1600_gpu2.log 2>&1 &
pid2=$!
sleep 3

# GPU 3: 2000 epochs (2.5x)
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
  --GPU_ID 3 \
  --ckpt_save_dir ./checkpoints/exp1_ep2000 \
  --wandb_displayname "exp1_ep2000_lr5e4_w200_d900" \
  --output_reordername "exp1_ep2000" \
  --slice_sizes $S32 > train_exp1_ep2000_gpu3.log 2>&1 &
pid3=$!
sleep 3

# GPU 4: 2400 epochs (3x)
python -m parahydra_plus.train \
  --epochs 2400 --cuda --num_camera 3 --dir_num 3 --use_reorder \
  --batch_size 16 \
  --data_path $DATA_PATH --data_name wildtrack --test_batch_size 1 \
  --user_name zht --learning_rate 5e-4 \
  --con_decay_epoch 1100 --lr_decay_factor 0.5 \
  --warmup_steps 200 \
  --lambda 4096 --model_name ParaHydra_plus \
  --use_swanlab true --use_eval true --eval_epoch 1700 \
  --decay_strategy step --num_workers 8 \
  --wandb_project $WANDB_PROJECT --use_tqdm false --save \
  --entropy_model MLIC_parallel \
  --local_context SpatialChannelLocalContext --enable_spatial_map False \
  --N 192 --M 320 \
  --gradient_type maxnorm --clip_max_norm 1 \
  --GPU_ID 4 \
  --ckpt_save_dir ./checkpoints/exp1_ep2400 \
  --wandb_displayname "exp1_ep2400_lr5e4_w200_d1100" \
  --output_reordername "exp1_ep2400" \
  --slice_sizes $S32 > train_exp1_ep2400_gpu4.log 2>&1 &
pid4=$!
sleep 3

# GPU 5: 2000 epochs + 超长高lr (60% 训练时间在高lr)
python -m parahydra_plus.train \
  --epochs 2000 --cuda --num_camera 3 --dir_num 3 --use_reorder \
  --batch_size 16 \
  --data_path $DATA_PATH --data_name wildtrack --test_batch_size 1 \
  --user_name zht --learning_rate 5e-4 \
  --con_decay_epoch 1200 --lr_decay_factor 0.5 \
  --warmup_steps 200 \
  --lambda 4096 --model_name ParaHydra_plus \
  --use_swanlab true --use_eval true --eval_epoch 1400 \
  --decay_strategy step --num_workers 8 \
  --wandb_project $WANDB_PROJECT --use_tqdm false --save \
  --entropy_model MLIC_parallel \
  --local_context SpatialChannelLocalContext --enable_spatial_map False \
  --N 192 --M 320 \
  --gradient_type maxnorm --clip_max_norm 1 \
  --GPU_ID 5 \
  --ckpt_save_dir ./checkpoints/exp1_ep2000_longHiLr \
  --wandb_displayname "exp1_ep2000_lr5e4_w200_d1200_longHiLr" \
  --output_reordername "exp1_ep2000_longHiLr" \
  --slice_sizes $S32 > train_exp1_ep2000_longHiLr_gpu5.log 2>&1 &
pid5=$!
sleep 3

# GPU 6: 2400 epochs + 超长高lr (63% 训练时间在高lr)
python -m parahydra_plus.train \
  --epochs 2400 --cuda --num_camera 3 --dir_num 3 --use_reorder \
  --batch_size 16 \
  --data_path $DATA_PATH --data_name wildtrack --test_batch_size 1 \
  --user_name zht --learning_rate 5e-4 \
  --con_decay_epoch 1500 --lr_decay_factor 0.5 \
  --warmup_steps 200 \
  --lambda 4096 --model_name ParaHydra_plus \
  --use_swanlab true --use_eval true --eval_epoch 1700 \
  --decay_strategy step --num_workers 8 \
  --wandb_project $WANDB_PROJECT --use_tqdm false --save \
  --entropy_model MLIC_parallel \
  --local_context SpatialChannelLocalContext --enable_spatial_map False \
  --N 192 --M 320 \
  --gradient_type maxnorm --clip_max_norm 1 \
  --GPU_ID 6 \
  --ckpt_save_dir ./checkpoints/exp1_ep2400_longHiLr \
  --wandb_displayname "exp1_ep2400_lr5e4_w200_d1500_longHiLr" \
  --output_reordername "exp1_ep2400_longHiLr" \
  --slice_sizes $S32 > train_exp1_ep2400_longHiLr_gpu6.log 2>&1 &
pid6=$!
sleep 3

# GPU 7: 3000 epochs + 超长高lr (60% 训练时间在高lr)
python -m parahydra_plus.train \
  --epochs 3000 --cuda --num_camera 3 --dir_num 3 --use_reorder \
  --batch_size 16 \
  --data_path $DATA_PATH --data_name wildtrack --test_batch_size 1 \
  --user_name zht --learning_rate 5e-4 \
  --con_decay_epoch 1800 --lr_decay_factor 0.5 \
  --warmup_steps 200 \
  --lambda 4096 --model_name ParaHydra_plus \
  --use_swanlab true --use_eval true --eval_epoch 2200 \
  --decay_strategy step --num_workers 8 \
  --wandb_project $WANDB_PROJECT --use_tqdm false --save \
  --entropy_model MLIC_parallel \
  --local_context SpatialChannelLocalContext --enable_spatial_map False \
  --N 192 --M 320 \
  --gradient_type maxnorm --clip_max_norm 1 \
  --GPU_ID 7 \
  --ckpt_save_dir ./checkpoints/exp1_ep3000_longHiLr \
  --wandb_displayname "exp1_ep3000_lr5e4_w200_d1800_longHiLr" \
  --output_reordername "exp1_ep3000_longHiLr" \
  --slice_sizes $S32 > train_exp1_ep3000_longHiLr_gpu7.log 2>&1 &
pid7=$!

wait $pid0 $pid1 $pid2 $pid3 $pid4 $pid5 $pid6 $pid7

echo "Experiment 1: All 8 jobs finished."
```

---

## 实验结果及分析

### 整体结果

（待填写：PSNR 曲线截图）

### 不同训练轮数对比（GPU 0~4）

（待填写）

### 超长高lr对比（GPU 3 vs 5, GPU 4 vs 6）

（待填写）

### 结论

（待填写）
