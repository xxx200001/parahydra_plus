#!/bin/bash
set -eo pipefail

echo "========== Machine A: N320 slice=4/8 × 4 Gradient Strategies =========="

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

echo "Starting 8 training jobs on Machine A..."

DATA_PATH='/mnt/data/zhanghaotian/researchdata'
WANDB_PROJECT='20260413_ValidateAdaptiveGrad'

COMMON="--epochs 800 --cuda --num_camera 3 --dir_num 3 --use_reorder --batch_size 8 --data_path $DATA_PATH --data_name wildtrack --test_batch_size 1 --user_name zht --learning_rate 1e-4 --con_decay_epoch 200 --lr_decay_factor 0.5 --warmup_steps 400 --lambda 4096 --model_name ParaHydra_plus --use_swanlab true --use_eval true --eval_epoch 500 --decay_strategy step --num_workers 8 --wandb_project $WANDB_PROJECT --use_tqdm false --save --entropy_model MLIC --local_context SpatialChannelLocalContext --enable_spatial_map False --N 320 --M 320"

GRAD_A="--gradient_type adaptive --adaptive_milestones 0:50,50:10,100:0.8,300:0.5 --adaptive_interpolation step"
GRAD_B="--gradient_type adaptive --adaptive_milestones 0:50,50:10,100:0.8,300:0.1 --adaptive_interpolation step"
GRAD_C="--gradient_type adaptive --adaptive_milestones 0:50,100:0.8,200:0.5,300:0.25 --adaptive_interpolation cosine"
GRAD_D="--gradient_type maxnorm --clip_max_norm 1"

# ============================================
# GPU 0-3: N=320, slice=4 (dim=80×4)
# ============================================

# GPU 0: slice=4, 策略A (温和 step)
python -m parahydra_plus.train $COMMON $GRAD_A --GPU_ID 0 \
  --ckpt_save_dir ./checkpoints/N320_s4_gradA \
  --wandb_displayname "N320_s4_gradA" \
  --output_reordername "N320_s4_gradA" \
  --slice_sizes 80 80 80 80 > train_N320_s4_gradA_gpu0.log 2>&1 &
pid0=$!
sleep 3

# GPU 1: slice=4, 策略B (激进 step)
python -m parahydra_plus.train $COMMON $GRAD_B --GPU_ID 1 \
  --ckpt_save_dir ./checkpoints/N320_s4_gradB \
  --wandb_displayname "N320_s4_gradB" \
  --output_reordername "N320_s4_gradB" \
  --slice_sizes 80 80 80 80 > train_N320_s4_gradB_gpu1.log 2>&1 &
pid1=$!
sleep 3

# GPU 2: slice=4, 策略C (cosine)
python -m parahydra_plus.train $COMMON $GRAD_C --GPU_ID 2 \
  --ckpt_save_dir ./checkpoints/N320_s4_gradC \
  --wandb_displayname "N320_s4_gradC" \
  --output_reordername "N320_s4_gradC" \
  --slice_sizes 80 80 80 80 > train_N320_s4_gradC_gpu2.log 2>&1 &
pid2=$!
sleep 3

# GPU 3: slice=4, 策略D (固定 clip=1)
python -m parahydra_plus.train $COMMON $GRAD_D --GPU_ID 3 \
  --ckpt_save_dir ./checkpoints/N320_s4_gradD \
  --wandb_displayname "N320_s4_gradD" \
  --output_reordername "N320_s4_gradD" \
  --slice_sizes 80 80 80 80 > train_N320_s4_gradD_gpu3.log 2>&1 &
pid3=$!
sleep 3

# ============================================
# GPU 4-7: N=320, slice=8 (dim=40×8)
# ============================================

# GPU 4: slice=8, 策略A
python -m parahydra_plus.train $COMMON $GRAD_A --GPU_ID 4 \
  --ckpt_save_dir ./checkpoints/N320_s8_gradA \
  --wandb_displayname "N320_s8_gradA" \
  --output_reordername "N320_s8_gradA" \
  --slice_sizes 40 40 40 40 40 40 40 40 > train_N320_s8_gradA_gpu4.log 2>&1 &
pid4=$!
sleep 3

# GPU 5: slice=8, 策略B
python -m parahydra_plus.train $COMMON $GRAD_B --GPU_ID 5 \
  --ckpt_save_dir ./checkpoints/N320_s8_gradB \
  --wandb_displayname "N320_s8_gradB" \
  --output_reordername "N320_s8_gradB" \
  --slice_sizes 40 40 40 40 40 40 40 40 > train_N320_s8_gradB_gpu5.log 2>&1 &
pid5=$!
sleep 3

# GPU 6: slice=8, 策略C
python -m parahydra_plus.train $COMMON $GRAD_C --GPU_ID 6 \
  --ckpt_save_dir ./checkpoints/N320_s8_gradC \
  --wandb_displayname "N320_s8_gradC" \
  --output_reordername "N320_s8_gradC" \
  --slice_sizes 40 40 40 40 40 40 40 40 > train_N320_s8_gradC_gpu6.log 2>&1 &
pid6=$!
sleep 3

# GPU 7: slice=8, 策略D
python -m parahydra_plus.train $COMMON $GRAD_D --GPU_ID 7 \
  --ckpt_save_dir ./checkpoints/N320_s8_gradD \
  --wandb_displayname "N320_s8_gradD" \
  --output_reordername "N320_s8_gradD" \
  --slice_sizes 40 40 40 40 40 40 40 40 > train_N320_s8_gradD_gpu7.log 2>&1 &
pid7=$!

# ============================================
echo ""
echo "Machine A: 8 experiments launched"
echo "  GPU 0-3: N320, slice=4 (80×4), 策略 A/B/C/D"
echo "  GPU 4-7: N320, slice=8 (40×8), 策略 A/B/C/D"
echo ""
echo "PIDs: $pid0 $pid1 $pid2 $pid3 $pid4 $pid5 $pid6 $pid7"
echo ""

wait $pid0 $pid1 $pid2 $pid3 $pid4 $pid5 $pid6 $pid7

echo "Machine A: All 8 jobs finished."
