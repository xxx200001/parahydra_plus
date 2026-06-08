#!/bin/bash
set -eo pipefail

echo "========== Machine C: N320 slice=32 × 4 Gradient Strategies =========="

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

cd /mnt/data/zhanghaotian/runspace2

echo "Starting 4 training jobs on Machine C..."

DATA_PATH='/mnt/data/zhanghaotian/researchdata'
WANDB_PROJECT='20260413_ValidateAdaptiveGrad'

COMMON="--epochs 800 --cuda --num_camera 3 --dir_num 3 --use_reorder --batch_size 8 --data_path $DATA_PATH --data_name wildtrack --test_batch_size 1 --user_name zht --learning_rate 1e-4 --con_decay_epoch 200 --lr_decay_factor 0.5 --warmup_steps 400 --lambda 4096 --model_name ParaHydra_plus --use_swanlab true --use_eval true --eval_epoch 500 --decay_strategy step --num_workers 8 --wandb_project $WANDB_PROJECT --use_tqdm false --save --entropy_model MLIC --local_context SpatialChannelLocalContext --enable_spatial_map False --N 320 --M 320"

GRAD_A="--gradient_type adaptive --adaptive_milestones 0:50,50:10,100:0.8,300:0.5 --adaptive_interpolation step"
GRAD_B="--gradient_type adaptive --adaptive_milestones 0:50,50:10,100:0.8,300:0.1 --adaptive_interpolation step"
GRAD_C="--gradient_type adaptive --adaptive_milestones 0:50,100:0.8,200:0.5,300:0.25 --adaptive_interpolation cosine"
GRAD_D="--gradient_type maxnorm --clip_max_norm 1"

# ============================================
# GPU 0-3: N=320, slice=32 (10×32)
# ============================================

# GPU 0: slice=32, 策略A (温和 step)
python -m parahydra_plus.train $COMMON $GRAD_A --GPU_ID 0 \
  --ckpt_save_dir ./checkpoints/N320_s32_gradA \
  --wandb_displayname "N320_s32_gradA" \
  --output_reordername "N320_s32_gradA" \
  --slice_sizes 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 > train_N320_s32_gradA_gpu0.log 2>&1 &
pid0=$!
sleep 3

# GPU 1: slice=32, 策略B (激进 step)
python -m parahydra_plus.train $COMMON $GRAD_B --GPU_ID 1 \
  --ckpt_save_dir ./checkpoints/N320_s32_gradB \
  --wandb_displayname "N320_s32_gradB" \
  --output_reordername "N320_s32_gradB" \
  --slice_sizes 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 > train_N320_s32_gradB_gpu1.log 2>&1 &
pid1=$!
sleep 3

# GPU 2: slice=32, 策略C (cosine)
python -m parahydra_plus.train $COMMON $GRAD_C --GPU_ID 2 \
  --ckpt_save_dir ./checkpoints/N320_s32_gradC \
  --wandb_displayname "N320_s32_gradC" \
  --output_reordername "N320_s32_gradC" \
  --slice_sizes 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 > train_N320_s32_gradC_gpu2.log 2>&1 &
pid2=$!
sleep 3

# GPU 3: slice=32, 策略D (固定 clip=1)
python -m parahydra_plus.train $COMMON $GRAD_D --GPU_ID 3 \
  --ckpt_save_dir ./checkpoints/N320_s32_gradD \
  --wandb_displayname "N320_s32_gradD" \
  --output_reordername "N320_s32_gradD" \
  --slice_sizes 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 > train_N320_s32_gradD_gpu3.log 2>&1 &
pid3=$!

# ============================================
# GPU 4-7: 空闲，可用于其他消融实验
# ============================================
echo ""
echo "Machine C: 4 experiments launched (GPU 0-3)"
echo "  GPU 0-3: N320, slice=32 (10×32), 策略 A/B/C/D"
echo "  GPU 4-7: 空闲，可用于 SCLC 组件消融等"
echo ""
echo "PIDs: $pid0 $pid1 $pid2 $pid3"
echo ""

wait $pid0 $pid1 $pid2 $pid3

echo "Machine C: All 4 jobs finished."
