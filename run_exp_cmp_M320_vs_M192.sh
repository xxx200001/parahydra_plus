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

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ 对比实验设计说明                                                        ║
# ║                                                                          ║
# ║ 目的: M=320 vs M=N=192，哪个性能天花板更高？                            ║
# ║                                                                          ║
# ║ M=192 优势: BS 可以更小(=8), 收敛更快                                   ║
# ║ M=320 优势: 更大的通道容量, 但需要 BS=16, 收敛慢                        ║
# ║                                                                          ║
# ║ 公平对比原则:                                                           ║
# ║   - 两组都使用各自"较优"的 BS (192 用 BS=8, 320 用 BS=16)               ║
# ║   - 总梯度更新次数相当 (192: ep=800, 320: ep=1200)                      ║
# ║   - 每组内测试 s16 和 s32 两种切片                                      ║
# ║   - local_context / gradient 等其他参数完全一致                          ║
# ╚════════════════════════════════════════════════════════════════════════════╝

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ GPU 0-3: M=N=192, BS=8, epochs=800                                     ║
# ║ (192通道 → 切片数32时每片=6; 切片数16时每片=12)                         ║
# ╚════════════════════════════════════════════════════════════════════════════╝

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

# GPU 2: M=192, s16, 延长训练 (ep=1200, 看是否还有提升空间)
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

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ GPU 4-7: M=320, N=192, BS=16, epochs=1200                              ║
# ║ (320通道 → 切片数32时每片=10; 切片数16时每片=20)                        ║
# ╚════════════════════════════════════════════════════════════════════════════╝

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

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ 实验总览                                                                ║
# ╚════════════════════════════════════════════════════════════════════════════╝
echo ""
echo "Experiment Cmp: M=320 vs M=192 Performance Comparison"
echo "  公平原则: 各用各自较优的 BS, 总梯度更新次数相当"
echo ""
echo "╔═══════╦══════╦══════╦══════╦════════╦═════╦═══════════════════════════════╗"
echo "║  GPU  ║  M   ║  N   ║  BS  ║ epochs ║ 切片║ 说明                          ║"
echo "╠═══════╬══════╬══════╬══════╬════════╬═════╬═══════════════════════════════╣"
echo "║   0   ║ 192  ║ 192  ║  8   ║  800   ║ s16 ║ M=192 baseline               ║"
echo "║   1   ║ 192  ║ 192  ║  8   ║  800   ║ s32 ║ M=192 baseline               ║"
echo "║   2   ║ 192  ║ 192  ║  8   ║ 1200   ║ s16 ║ M=192 延长训练               ║"
echo "║   3   ║ 192  ║ 192  ║  8   ║ 1200   ║ s32 ║ M=192 延长训练               ║"
echo "║   4   ║ 320  ║ 192  ║ 16   ║ 1200   ║ s16 ║ M=320 标准                   ║"
echo "║   5   ║ 320  ║ 192  ║ 16   ║ 1200   ║ s32 ║ M=320 标准                   ║"
echo "║   6   ║ 320  ║ 192  ║ 16   ║ 2000   ║ s16 ║ M=320 延长训练               ║"
echo "║   7   ║ 320  ║ 192  ║ 16   ║ 2000   ║ s32 ║ M=320 延长训练               ║"
echo "╚═══════╩══════╩══════╩══════╩════════╩═════╩═══════════════════════════════╝"
echo ""
echo "PIDs: $pid0 $pid1 $pid2 $pid3 $pid4 $pid5 $pid6 $pid7"
echo ""
echo "核心对比:"
echo "  1. M=192 vs M=320 在 s16 下的 PSNR 差异"
echo "  2. M=192 vs M=320 在 s32 下的 PSNR 差异"
echo "  3. 延长训练能否弥补 M=320 的收敛劣势？"
echo "  4. M=192 是否已经足够好，不需要使用 320？"
echo ""

wait $pid0 $pid1 $pid2 $pid3 $pid4 $pid5 $pid6 $pid7

echo "Experiment Cmp: All 8 jobs finished."
