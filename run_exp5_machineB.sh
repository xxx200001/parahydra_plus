#!/bin/bash
set -eo pipefail

echo "========== Experiment 5B: Full Ablation (Machine B, concat=True, s32) =========="

# ── 1. 环境初始化 ──
export PS1='dlc_fixed_env> '
set +u
if [ -f ~/.bashrc ]; then
    echo "Sourcing ~/.bashrc..."
    source ~/.bashrc
fi

echo "Current TMPDIR: ${TMPDIR:-Not Set (Check your .bashrc)}"
echo "FFmpeg Path: $(which ffmpeg || echo 'NOT FOUND')"
echo "Conda Env: $CONDA_DEFAULT_ENV"

conda activate parahydra
set -u

echo "Python: $(which python)"
python --version
echo "Conda env: $CONDA_DEFAULT_ENV"

cd /mnt/data/zhanghaotian/runspace_para_2

DATA_PATH='/mnt/data/zhanghaotian/researchdata'
WANDB_PROJECT='20260420_Exp5_FullAblation'

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ Machine B (8 GPU, s32, concat=True): 全部 embed 组合                    ║
# ║                                                                          ║
# ║   GPU 0: SCLC, ratio=0, concat=T  (无embedding + 拼接)                 ║
# ║   GPU 1: SCLC, Linear,  ratio=2, concat=T                               ║
# ║   GPU 2: SCLC, Linear,  ratio=4, concat=T                               ║
# ║   GPU 3: SCLC, Linear,  ratio=8, concat=T                               ║
# ║   GPU 4: SCLC, Conv,    ratio=2, concat=T                               ║
# ║   GPU 5: SCLC, Conv,    ratio=4, concat=T                               ║
# ║   GPU 6: SCLC, Conv,    ratio=8, concat=T                               ║
# ║   GPU 7: LocalContext baseline (s16 验证)                                ║
# ╚════════════════════════════════════════════════════════════════════════════╝

COMMON="--epochs 800 --cuda --num_camera 3 --dir_num 3 --use_reorder \
  --batch_size 16 \
  --data_path $DATA_PATH --data_name wildtrack --test_batch_size 1 \
  --user_name zht --learning_rate 1e-4 \
  --con_decay_epoch 150 --lr_decay_factor 0.5 \
  --warmup_steps 80 \
  --lambda 4096 --model_name ParaHydra_plus \
  --use_swanlab true --use_eval true --eval_epoch 500 \
  --decay_strategy step --num_workers 8 \
  --wandb_project $WANDB_PROJECT --use_tqdm false --save \
  --entropy_model MLIC_parallel \
  --N 192 --M 320 \
  --gradient_type maxnorm --clip_max_norm 1"

S32="10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10"
S16="20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20"

# GPU 0: SCLC, ratio=0, concat=True
python -m parahydra_plus.train $COMMON --GPU_ID 0 \
  --local_context SpatialChannelLocalContext \
  --ch_embed_ratio 0 --sc_concat_mode True \
  --ckpt_save_dir ./checkpoints/exp5_s32_r0_concat \
  --wandb_displayname "exp5_s32_SCLC_r0_concat" \
  --output_reordername "exp5_s32_r0_concat" \
  --slice_sizes $S32 > train_exp5_s32_r0_concat_gpu0.log 2>&1 &
pid0=$!
sleep 3

# GPU 1: SCLC, Linear, ratio=2, concat=True
python -m parahydra_plus.train $COMMON --GPU_ID 1 \
  --local_context SpatialChannelLocalContext \
  --ch_embed_type linear --ch_embed_ratio 2 --sc_concat_mode True \
  --ckpt_save_dir ./checkpoints/exp5_s32_lin_r2_concat \
  --wandb_displayname "exp5_s32_Linear_r2_concat" \
  --output_reordername "exp5_s32_lin_r2_concat" \
  --slice_sizes $S32 > train_exp5_s32_lin_r2_concat_gpu1.log 2>&1 &
pid1=$!
sleep 3

# GPU 2: SCLC, Linear, ratio=4, concat=True
python -m parahydra_plus.train $COMMON --GPU_ID 2 \
  --local_context SpatialChannelLocalContext \
  --ch_embed_type linear --ch_embed_ratio 4 --sc_concat_mode True \
  --ckpt_save_dir ./checkpoints/exp5_s32_lin_r4_concat \
  --wandb_displayname "exp5_s32_Linear_r4_concat" \
  --output_reordername "exp5_s32_lin_r4_concat" \
  --slice_sizes $S32 > train_exp5_s32_lin_r4_concat_gpu2.log 2>&1 &
pid2=$!
sleep 3

# GPU 3: SCLC, Linear, ratio=8, concat=True
python -m parahydra_plus.train $COMMON --GPU_ID 3 \
  --local_context SpatialChannelLocalContext \
  --ch_embed_type linear --ch_embed_ratio 8 --sc_concat_mode True \
  --ckpt_save_dir ./checkpoints/exp5_s32_lin_r8_concat \
  --wandb_displayname "exp5_s32_Linear_r8_concat" \
  --output_reordername "exp5_s32_lin_r8_concat" \
  --slice_sizes $S32 > train_exp5_s32_lin_r8_concat_gpu3.log 2>&1 &
pid3=$!
sleep 3

# GPU 4: SCLC, Conv, ratio=2, concat=True
python -m parahydra_plus.train $COMMON --GPU_ID 4 \
  --local_context SpatialChannelLocalContext \
  --ch_embed_type conv --ch_embed_ratio 2 --sc_concat_mode True \
  --ckpt_save_dir ./checkpoints/exp5_s32_conv_r2_concat \
  --wandb_displayname "exp5_s32_Conv_r2_concat" \
  --output_reordername "exp5_s32_conv_r2_concat" \
  --slice_sizes $S32 > train_exp5_s32_conv_r2_concat_gpu4.log 2>&1 &
pid4=$!
sleep 3

# GPU 5: SCLC, Conv, ratio=4, concat=True
python -m parahydra_plus.train $COMMON --GPU_ID 5 \
  --local_context SpatialChannelLocalContext \
  --ch_embed_type conv --ch_embed_ratio 4 --sc_concat_mode True \
  --ckpt_save_dir ./checkpoints/exp5_s32_conv_r4_concat \
  --wandb_displayname "exp5_s32_Conv_r4_concat" \
  --output_reordername "exp5_s32_conv_r4_concat" \
  --slice_sizes $S32 > train_exp5_s32_conv_r4_concat_gpu5.log 2>&1 &
pid5=$!
sleep 3

# GPU 6: SCLC, Conv, ratio=8, concat=True
python -m parahydra_plus.train $COMMON --GPU_ID 6 \
  --local_context SpatialChannelLocalContext \
  --ch_embed_type conv --ch_embed_ratio 8 --sc_concat_mode True \
  --ckpt_save_dir ./checkpoints/exp5_s32_conv_r8_concat \
  --wandb_displayname "exp5_s32_Conv_r8_concat" \
  --output_reordername "exp5_s32_conv_r8_concat" \
  --slice_sizes $S32 > train_exp5_s32_conv_r8_concat_gpu6.log 2>&1 &
pid6=$!
sleep 3

# GPU 7: LocalContext baseline (s16 验证)
python -m parahydra_plus.train $COMMON --GPU_ID 7 \
  --local_context LocalContext \
  --ckpt_save_dir ./checkpoints/exp5_s16_baseline \
  --wandb_displayname "exp5_s16_baseline_LC" \
  --output_reordername "exp5_s16_baseline" \
  --slice_sizes $S16 > train_exp5_s16_baseline_gpu7.log 2>&1 &
pid7=$!

echo ""
echo "Experiment 5B (Machine B): s32, concat=True + s16 baseline"
echo ""
echo "╔═══════╦══════════════════╦═══════╦══════╦════════════════════════════════╗"
echo "║  GPU  ║ embed_type       ║ ratio ║ cat  ║ 说明                           ║"
echo "╠═══════╬══════════════════╬═══════╬══════╬════════════════════════════════╣"
echo "║   0   ║ SCLC (no embed) ║   0   ║  T   ║ 无embedding + 拼接            ║"
echo "║   1   ║ SCLC Linear     ║   2   ║  T   ║ d_embed=50                    ║"
echo "║   2   ║ SCLC Linear     ║   4   ║  T   ║ d_embed=100                   ║"
echo "║   3   ║ SCLC Linear     ║   8   ║  T   ║ d_embed=200                   ║"
echo "║   4   ║ SCLC Conv       ║   2   ║  T   ║ d_embed=50                    ║"
echo "║   5   ║ SCLC Conv       ║   4   ║  T   ║ d_embed=100                   ║"
echo "║   6   ║ SCLC Conv       ║   8   ║  T   ║ d_embed=200                   ║"
echo "║   7   ║ LocalContext     ║   —   ║  —   ║ s16 baseline 验证             ║"
echo "╚═══════╩══════════════════╩═══════╩══════╩════════════════════════════════╝"
echo ""
echo "PIDs: $pid0 $pid1 $pid2 $pid3 $pid4 $pid5 $pid6 $pid7"
echo ""
echo "与 Machine A 对比:"
echo "  A(GPU1) vs B(GPU0): ratio=0 concat 有无收益？"
echo "  A(GPU3) vs B(GPU2): Linear r4 concat 有无收益？"
echo "  A(GPU6) vs B(GPU5): Conv r4 concat 有无收益？"

wait $pid0 $pid1 $pid2 $pid3 $pid4 $pid5 $pid6 $pid7
echo "Experiment 5B: All 8 jobs finished."
