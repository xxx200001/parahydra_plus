#!/bin/bash
set -eo pipefail

echo "========== Validate Adaptive Gradient Strategies =========="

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

echo "Starting 20 training jobs (4 grad strategies × 5 model configs)..."

DATA_PATH='/mnt/data/zhanghaotian/researchdata'
WANDB_PROJECT='20260413_ValidateAdaptiveGrad'

# 公共参数（N=320 固定）
COMMON="--epochs 800 --cuda --num_camera 3 --dir_num 3 --use_reorder --batch_size 8 --data_path $DATA_PATH --data_name wildtrack --test_batch_size 1 --user_name zht --learning_rate 1e-4 --con_decay_epoch 200 --lr_decay_factor 0.5 --warmup_steps 400 --lambda 4096 --model_name ParaHydra_plus --use_swanlab true --use_eval true --eval_epoch 500 --decay_strategy step --num_workers 8 --wandb_project $WANDB_PROJECT --use_tqdm false --save --entropy_model MLIC --local_context SpatialChannelLocalContext --enable_spatial_map False --N 320 --M 320"

# 四种梯度策略
#   A: 温和递减，后期 0.5
#   B: 与A前半段相同，后期压到 0.1
#   C: cosine 平滑过渡 0.8→0.5→0.25
#   D: 全程固定 clip=1 (baseline)
GRAD_A="--gradient_type adaptive --adaptive_milestones 0:50,50:10,100:0.8,300:0.5 --adaptive_interpolation step"
GRAD_B="--gradient_type adaptive --adaptive_milestones 0:50,50:10,100:0.8,300:0.1 --adaptive_interpolation step"
GRAD_C="--gradient_type adaptive --adaptive_milestones 0:50,100:0.8,200:0.5,300:0.25 --adaptive_interpolation cosine"
GRAD_D="--gradient_type maxnorm --clip_max_norm 1"

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ Config 1: N=320, slice=4 (dim=80×4)  — 粗粒度                           ║
# ╚════════════════════════════════════════════════════════════════════════════╝

# GPU 0: N=320, slice=4, 策略A (温和 step)
python -m parahydra_plus.train $COMMON $GRAD_A --GPU_ID 0 \
  --ckpt_save_dir ./checkpoints/N320_s4_gradA \
  --wandb_displayname "N320_s4_gradA" \
  --output_reordername "N320_s4_gradA" \
  --slice_sizes 80 80 80 80 > train_N320_s4_gradA_gpu0.log 2>&1 &
pid0=$!
sleep 3

# GPU 1: N=320, slice=4, 策略B (激进 step)
python -m parahydra_plus.train $COMMON $GRAD_B --GPU_ID 1 \
  --ckpt_save_dir ./checkpoints/N320_s4_gradB \
  --wandb_displayname "N320_s4_gradB" \
  --output_reordername "N320_s4_gradB" \
  --slice_sizes 80 80 80 80 > train_N320_s4_gradB_gpu1.log 2>&1 &
pid1=$!
sleep 3

# GPU 2: N=320, slice=4, 策略C (cosine 平滑)
python -m parahydra_plus.train $COMMON $GRAD_C --GPU_ID 2 \
  --ckpt_save_dir ./checkpoints/N320_s4_gradC \
  --wandb_displayname "N320_s4_gradC" \
  --output_reordername "N320_s4_gradC" \
  --slice_sizes 80 80 80 80 > train_N320_s4_gradC_gpu2.log 2>&1 &
pid2=$!
sleep 3

# GPU 3: N=320, slice=4, 策略D (固定 clip=1)
python -m parahydra_plus.train $COMMON $GRAD_D --GPU_ID 3 \
  --ckpt_save_dir ./checkpoints/N320_s4_gradD \
  --wandb_displayname "N320_s4_gradD" \
  --output_reordername "N320_s4_gradD" \
  --slice_sizes 80 80 80 80 > train_N320_s4_gradD_gpu3.log 2>&1 &
pid3=$!
sleep 3

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ Config 2: N=320, slice=8 (dim=40×8)  — 中粒度                           ║
# ╚════════════════════════════════════════════════════════════════════════════╝

# GPU 4: N=320, slice=8, 策略A (温和 step)
python -m parahydra_plus.train $COMMON $GRAD_A --GPU_ID 4 \
  --ckpt_save_dir ./checkpoints/N320_s8_gradA \
  --wandb_displayname "N320_s8_gradA" \
  --output_reordername "N320_s8_gradA" \
  --slice_sizes 40 40 40 40 40 40 40 40 > train_N320_s8_gradA_gpu4.log 2>&1 &
pid4=$!
sleep 3

# GPU 5: N=320, slice=8, 策略B (激进 step)
python -m parahydra_plus.train $COMMON $GRAD_B --GPU_ID 5 \
  --ckpt_save_dir ./checkpoints/N320_s8_gradB \
  --wandb_displayname "N320_s8_gradB" \
  --output_reordername "N320_s8_gradB" \
  --slice_sizes 40 40 40 40 40 40 40 40 > train_N320_s8_gradB_gpu5.log 2>&1 &
pid5=$!
sleep 3

# GPU 6: N=320, slice=8, 策略C (cosine 平滑)
python -m parahydra_plus.train $COMMON $GRAD_C --GPU_ID 6 \
  --ckpt_save_dir ./checkpoints/N320_s8_gradC \
  --wandb_displayname "N320_s8_gradC" \
  --output_reordername "N320_s8_gradC" \
  --slice_sizes 40 40 40 40 40 40 40 40 > train_N320_s8_gradC_gpu6.log 2>&1 &
pid6=$!
sleep 3

# GPU 7: N=320, slice=8, 策略D (固定 clip=1)
python -m parahydra_plus.train $COMMON $GRAD_D --GPU_ID 7 \
  --ckpt_save_dir ./checkpoints/N320_s8_gradD \
  --wandb_displayname "N320_s8_gradD" \
  --output_reordername "N320_s8_gradD" \
  --slice_sizes 40 40 40 40 40 40 40 40 > train_N320_s8_gradD_gpu7.log 2>&1 &
pid7=$!
sleep 3

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ Config 3: N=320, slice=12 (dim≈27×12) — 中细粒度 (非均匀: 27×8+26×4)    ║
# ╚════════════════════════════════════════════════════════════════════════════╝

# GPU 8: N=320, slice=12, 策略A (温和 step)
python -m parahydra_plus.train $COMMON $GRAD_A --GPU_ID 8 \
  --ckpt_save_dir ./checkpoints/N320_s12_gradA \
  --wandb_displayname "N320_s12_gradA" \
  --output_reordername "N320_s12_gradA" \
  --slice_sizes 27 27 27 27 27 27 27 27 26 26 26 26 > train_N320_s12_gradA_gpu8.log 2>&1 &
pid8=$!
sleep 3

# GPU 9: N=320, slice=12, 策略B (激进 step)
python -m parahydra_plus.train $COMMON $GRAD_B --GPU_ID 9 \
  --ckpt_save_dir ./checkpoints/N320_s12_gradB \
  --wandb_displayname "N320_s12_gradB" \
  --output_reordername "N320_s12_gradB" \
  --slice_sizes 27 27 27 27 27 27 27 27 26 26 26 26 > train_N320_s12_gradB_gpu9.log 2>&1 &
pid9=$!
sleep 3

# GPU 10: N=320, slice=12, 策略C (cosine 平滑)
python -m parahydra_plus.train $COMMON $GRAD_C --GPU_ID 10 \
  --ckpt_save_dir ./checkpoints/N320_s12_gradC \
  --wandb_displayname "N320_s12_gradC" \
  --output_reordername "N320_s12_gradC" \
  --slice_sizes 27 27 27 27 27 27 27 27 26 26 26 26 > train_N320_s12_gradC_gpu10.log 2>&1 &
pid10=$!
sleep 3

# GPU 11: N=320, slice=12, 策略D (固定 clip=1)
python -m parahydra_plus.train $COMMON $GRAD_D --GPU_ID 11 \
  --ckpt_save_dir ./checkpoints/N320_s12_gradD \
  --wandb_displayname "N320_s12_gradD" \
  --output_reordername "N320_s12_gradD" \
  --slice_sizes 27 27 27 27 27 27 27 27 26 26 26 26 > train_N320_s12_gradD_gpu11.log 2>&1 &
pid11=$!
sleep 3

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ Config 4: N=320, slice=16 (dim=20×16) — 细粒度                          ║
# ╚════════════════════════════════════════════════════════════════════════════╝

# GPU 12: N=320, slice=16, 策略A (温和 step)
python -m parahydra_plus.train $COMMON $GRAD_A --GPU_ID 12 \
  --ckpt_save_dir ./checkpoints/N320_s16_gradA \
  --wandb_displayname "N320_s16_gradA" \
  --output_reordername "N320_s16_gradA" \
  --slice_sizes 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 > train_N320_s16_gradA_gpu12.log 2>&1 &
pid12=$!
sleep 3

# GPU 13: N=320, slice=16, 策略B (激进 step)
python -m parahydra_plus.train $COMMON $GRAD_B --GPU_ID 13 \
  --ckpt_save_dir ./checkpoints/N320_s16_gradB \
  --wandb_displayname "N320_s16_gradB" \
  --output_reordername "N320_s16_gradB" \
  --slice_sizes 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 > train_N320_s16_gradB_gpu13.log 2>&1 &
pid13=$!
sleep 3

# GPU 14: N=320, slice=16, 策略C (cosine 平滑)
python -m parahydra_plus.train $COMMON $GRAD_C --GPU_ID 14 \
  --ckpt_save_dir ./checkpoints/N320_s16_gradC \
  --wandb_displayname "N320_s16_gradC" \
  --output_reordername "N320_s16_gradC" \
  --slice_sizes 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 > train_N320_s16_gradC_gpu14.log 2>&1 &
pid14=$!
sleep 3

# GPU 15: N=320, slice=16, 策略D (固定 clip=1)
python -m parahydra_plus.train $COMMON $GRAD_D --GPU_ID 15 \
  --ckpt_save_dir ./checkpoints/N320_s16_gradD \
  --wandb_displayname "N320_s16_gradD" \
  --output_reordername "N320_s16_gradD" \
  --slice_sizes 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 > train_N320_s16_gradD_gpu15.log 2>&1 &
pid15=$!
sleep 3

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ Config 5: N=320, slice=32 (dim=10×32) — 极细粒度 (hardest)              ║
# ╚════════════════════════════════════════════════════════════════════════════╝

# GPU 16: N=320, slice=32, 策略A (温和 step)
python -m parahydra_plus.train $COMMON $GRAD_A --GPU_ID 16 \
  --ckpt_save_dir ./checkpoints/N320_s32_gradA \
  --wandb_displayname "N320_s32_gradA" \
  --output_reordername "N320_s32_gradA" \
  --slice_sizes 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 > train_N320_s32_gradA_gpu16.log 2>&1 &
pid16=$!
sleep 3

# GPU 17: N=320, slice=32, 策略B (激进 step)
python -m parahydra_plus.train $COMMON $GRAD_B --GPU_ID 17 \
  --ckpt_save_dir ./checkpoints/N320_s32_gradB \
  --wandb_displayname "N320_s32_gradB" \
  --output_reordername "N320_s32_gradB" \
  --slice_sizes 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 > train_N320_s32_gradB_gpu17.log 2>&1 &
pid17=$!
sleep 3

# GPU 18: N=320, slice=32, 策略C (cosine 平滑)
python -m parahydra_plus.train $COMMON $GRAD_C --GPU_ID 18 \
  --ckpt_save_dir ./checkpoints/N320_s32_gradC \
  --wandb_displayname "N320_s32_gradC" \
  --output_reordername "N320_s32_gradC" \
  --slice_sizes 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 > train_N320_s32_gradC_gpu18.log 2>&1 &
pid18=$!
sleep 3

# GPU 19: N=320, slice=32, 策略D (固定 clip=1)
python -m parahydra_plus.train $COMMON $GRAD_D --GPU_ID 19 \
  --ckpt_save_dir ./checkpoints/N320_s32_gradD \
  --wandb_displayname "N320_s32_gradD" \
  --output_reordername "N320_s32_gradD" \
  --slice_sizes 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 > train_N320_s32_gradD_gpu19.log 2>&1 &
pid19=$!

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ 实验总览 & 等待完成                                                      ║
# ╚════════════════════════════════════════════════════════════════════════════╝
echo ""
echo "Started 20 experiments (4 grad strategies × 5 model configs, all N=320)"
echo ""
echo "梯度策略说明:"
echo "  A (温和step):   0:50 → 50:10 → 100:0.8 → 300:0.5        step"
echo "  B (激进step):   0:50 → 50:10 → 100:0.8 → 300:0.1        step"
echo "  C (cosine):     0:50 → 100:0.8 → 200:0.5 → 300:0.25     cosine"
echo "  D (固定):       maxnorm=1 全程固定"
echo ""
echo "╔═══════════════════════╦═══════════╦═══════════╦═══════════╦═══════════╗"
echo "║ Config                ║  A(温和)  ║  B(激进)  ║  C(余弦)  ║  D(固定)  ║"
echo "╠═══════════════════════╬═══════════╬═══════════╬═══════════╬═══════════╣"
echo "║ N320 s4   80×4        ║ GPU0  $pid0 ║ GPU1  $pid1 ║ GPU2  $pid2 ║ GPU3  $pid3 ║"
echo "║ N320 s8   40×8        ║ GPU4  $pid4 ║ GPU5  $pid5 ║ GPU6  $pid6 ║ GPU7  $pid7 ║"
echo "║ N320 s12  27×8+26×4   ║ GPU8  $pid8 ║ GPU9  $pid9 ║ GPU10 $pid10 ║ GPU11 $pid11 ║"
echo "║ N320 s16  20×16       ║ GPU12 $pid12 ║ GPU13 $pid13 ║ GPU14 $pid14 ║ GPU15 $pid15 ║"
echo "║ N320 s32  10×32       ║ GPU16 $pid16 ║ GPU17 $pid17 ║ GPU18 $pid18 ║ GPU19 $pid19 ║"
echo "╚═══════════════════════╩═══════════╩═══════════╩═══════════╩═══════════╝"
echo ""
echo "核心对比:"
echo "  A vs B → 后期 0.5 vs 0.1，压多狠合适？"
echo "  A vs C → step 跳变 vs cosine 平滑过渡"
echo "  A/B/C vs D → adaptive 早期放宽(50→10)是否加速收敛？"
echo "  跨 slice → 粒度越细(s32 dim=10)，对梯度策略越敏感？"
echo ""

wait $pid0 $pid1 $pid2 $pid3 $pid4 $pid5 $pid6 $pid7 \
     $pid8 $pid9 $pid10 $pid11 $pid12 $pid13 $pid14 $pid15 \
     $pid16 $pid17 $pid18 $pid19

echo "All 20 training jobs finished."
