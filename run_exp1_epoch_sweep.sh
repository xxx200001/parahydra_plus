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

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ 实验 1 设计说明                                                         ║
# ║                                                                          ║
# ║ 固定配置: M=320, N=192, slice=32×10, batch_size=16, MLIC_parallel      ║
# ║ 梯度策略: 固定 clip=1 (前期实验中 s32 存活最久的策略)                   ║
# ║                                                                          ║
# ║ 学习率策略 (核心改进):                                                  ║
# ║   - learning_rate = 5e-4 (比默认1e-4提升5倍)                            ║
# ║   - warmup: 仅 10% 的总 epoch 数 (快速到达峰值)                        ║
# ║   - 高学习率阶段: 尽可能延长 (~50-70% 训练时间在高 lr)                 ║
# ║   - 衰减: StepLR, decay_factor=0.5                                     ║
# ║                                                                          ║
# ║ LR 时间线: warmup → 峰值5e-4 → (con_decay后) 2.5e-4 → ...             ║
# ║                                                                          ║
# ║ 变量: 训练总轮数 & 高学习率阶段长度                                     ║
# ╚════════════════════════════════════════════════════════════════════════════╝

S32="10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10"

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ 8 种配置 — 学习率 5e-4，warmup 短，高 lr 阶段按比例拉长                ║
# ║                                                                          ║
# ║ GPU | epochs | warmup | con_decay | 高lr时长 | 衰减时长 | eval_epoch    ║
# ║  0  |   800  |   80   |    360    |   360    |   360    | 500           ║
# ║  1  |  1200  |  120   |    540    |   540    |   540    | 800           ║
# ║  2  |  1600  |  160   |    720    |   720    |   720    | 1100          ║
# ║  3  |  2000  |  200   |    900    |   900    |   900    | 1400          ║
# ║  4  |  2400  |  200   |   1100    |  1100    |  1100    | 1700          ║
# ║  5  |  2000  |  200   |   1200    |  1200    |   600    | 1400 超长高lr║
# ║  6  |  2400  |  200   |   1500    |  1500    |   700    | 1700 超长高lr║
# ║  7  |  3000  |  200   |   1800    |  1800    |  1000    | 2200 超长高lr║
# ╚════════════════════════════════════════════════════════════════════════════╝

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

# GPU 5: 2000 epochs + 超长高lr (67% 训练时间在高lr)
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

# GPU 6: 2400 epochs + 超长高lr (68% 训练时间在高lr)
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

# GPU 7: 3000 epochs + 超长高lr (67% 训练时间在高lr)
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

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ 实验总览                                                                ║
# ╚════════════════════════════════════════════════════════════════════════════╝
echo ""
echo "Experiment 1: M=320 Performance Ceiling — Epoch Sweep"
echo "  固定: M=320, N=192, s32(10×32), BS=16, MLIC_parallel, SCLC, maxnorm=1"
echo "  学习率: 5e-4 (峰值), warmup 短 (~10%), 高lr阶段尽量延长"
echo ""
echo "╔═══════╦════════╦═════════╦════════════╦════════════╦════════════╦═══════════════╗"
echo "║  GPU  ║ epochs ║ warmup  ║ con_decay  ║ 高lr阶段  ║ 衰减阶段  ║ 说明          ║"
echo "╠═══════╬════════╬═════════╬════════════╬════════════╬════════════╬═══════════════╣"
echo "║   0   ║   800  ║    80   ║    360     ║  360 (45%) ║ 360 (45%) ║ baseline      ║"
echo "║   1   ║  1200  ║   120   ║    540     ║  540 (45%) ║ 540 (45%) ║ 1.5x          ║"
echo "║   2   ║  1600  ║   160   ║    720     ║  720 (45%) ║ 720 (45%) ║ 2x            ║"
echo "║   3   ║  2000  ║   200   ║    900     ║  900 (45%) ║ 900 (45%) ║ 2.5x          ║"
echo "║   4   ║  2400  ║   200   ║   1100     ║ 1100 (46%) ║ 1100(46%) ║ 3x            ║"
echo "║   5   ║  2000  ║   200   ║   1200     ║ 1200 (60%) ║  600(30%) ║ 2.5x+超长高lr ║"
echo "║   6   ║  2400  ║   200   ║   1500     ║ 1500 (63%) ║  700(29%) ║ 3x+超长高lr   ║"
echo "║   7   ║  3000  ║   200   ║   1800     ║ 1800 (60%) ║ 1000(33%) ║ 3.75x+超长高lr║"
echo "╚═══════╩════════╩═════════╩════════════╩════════════╩════════════╩═══════════════╝"
echo ""
echo "PIDs: $pid0 $pid1 $pid2 $pid3 $pid4 $pid5 $pid6 $pid7"
echo ""
echo "LR 时间线 (以 GPU7 为例):"
echo "  0-200: warmup 5e-5 → 5e-4"
echo "  200-2000: 高学习率 5e-4 (1800 epochs, 60% 训练时间)"
echo "  2000-3000: 衰减后 2.5e-4 (1000 epochs, 33%)"
echo ""

wait $pid0 $pid1 $pid2 $pid3 $pid4 $pid5 $pid6 $pid7

echo "Experiment 1: All 8 jobs finished."
