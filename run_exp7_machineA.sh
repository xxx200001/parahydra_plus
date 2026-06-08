#!/bin/bash
set -eo pipefail

echo "========== Exp7A: Embedding Ratio × Concat 核心消融（Machine A）=========="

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

cd /mnt/data/zhanghaotian/runspace_para_1

DATA_PATH='/mnt/data/zhanghaotian/researchdata'
WANDB_PROJECT='20260421_Exp7_EmbedRatio_Concat'

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║  Machine A: 核心消融，所有关键对比在同一台机器上                         ║
# ║                                                                          ║
# ║  设计原则: 每个 ratio 的 concat=F 和 concat=T 成对配置                   ║
# ║           → concat 对比不跨机器，同机器内直接比                          ║
# ║                                                                          ║
# ║  lr schedule: lr=1e-4, con_decay_epoch=500 (800ep内只衰减1次)            ║
# ║  无预热: warmup_steps=0, Constant                                       ║
# ║                                                                          ║
# ║   GPU 0: LocalContext baseline                                          ║
# ║   GPU 1: ratio=2, concat=F   ┐                                          ║
# ║   GPU 2: ratio=2, concat=T   ┘ 成对对比                                 ║
# ║   GPU 3: ratio=4, concat=F   ┐                                          ║
# ║   GPU 4: ratio=4, concat=T   ┘ 成对对比                                 ║
# ║   GPU 5: ratio=8, concat=F   ┐                                          ║
# ║   GPU 6: ratio=8, concat=T   ┘ 成对对比                                 ║
# ║   GPU 7: 空闲                                                           ║
# ╚════════════════════════════════════════════════════════════════════════════╝

COMMON="--epochs 2000 --cuda --num_camera 3 --dir_num 3 --use_reorder \
  --batch_size 16 \
  --data_path $DATA_PATH --data_name wildtrack --test_batch_size 1 \
  --user_name zht --learning_rate 1e-4 \
  --con_decay_epoch 500 --lr_decay_factor 0.5 \
  --warmup_steps 0 --lr_warmup_strategy Constant \
  --lambda 4096 --model_name ParaHydra_plus \
  --use_swanlab true --use_eval true --eval_epoch 1000 \
  --decay_strategy step --num_workers 8 \
  --wandb_project $WANDB_PROJECT --use_tqdm false --save \
  --entropy_model MLIC_parallel \
  --N 192 --M 320 \
  --gradient_type maxnorm --clip_max_norm 1"

S32="10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10"

# GPU 0: LocalContext baseline (s32)
python -m parahydra_plus.train $COMMON --GPU_ID 0 \
  --local_context LocalContext \
  --ckpt_save_dir ./checkpoints/exp7_s32_baseline \
  --wandb_displayname "exp7_s32_baseline_LC" \
  --output_reordername "exp7_s32_baseline" \
  --slice_sizes $S32 > train_exp7_baseline_gpu0.log 2>&1 &
pid0=$!
sleep 3

# GPU 1: ratio=2, concat=False
python -m parahydra_plus.train $COMMON --GPU_ID 1 \
  --local_context SpatialChannelLocalContext \
  --ch_embed_ratio 2 --sc_concat_mode False \
  --ckpt_save_dir ./checkpoints/exp7_r2_concatF \
  --wandb_displayname "exp7_r2_concat-F" \
  --output_reordername "exp7_r2_concatF" \
  --slice_sizes $S32 > train_exp7_r2_F_gpu1.log 2>&1 &
pid1=$!
sleep 3

# GPU 2: ratio=2, concat=True
python -m parahydra_plus.train $COMMON --GPU_ID 2 \
  --local_context SpatialChannelLocalContext \
  --ch_embed_ratio 2 --sc_concat_mode True \
  --ckpt_save_dir ./checkpoints/exp7_r2_concatT \
  --wandb_displayname "exp7_r2_concat-T" \
  --output_reordername "exp7_r2_concatT" \
  --slice_sizes $S32 > train_exp7_r2_T_gpu2.log 2>&1 &
pid2=$!
sleep 3

# GPU 3: ratio=4, concat=False
python -m parahydra_plus.train $COMMON --GPU_ID 3 \
  --local_context SpatialChannelLocalContext \
  --ch_embed_ratio 4 --sc_concat_mode False \
  --ckpt_save_dir ./checkpoints/exp7_r4_concatF \
  --wandb_displayname "exp7_r4_concat-F" \
  --output_reordername "exp7_r4_concatF" \
  --slice_sizes $S32 > train_exp7_r4_F_gpu3.log 2>&1 &
pid3=$!
sleep 3

# GPU 4: ratio=4, concat=True
python -m parahydra_plus.train $COMMON --GPU_ID 4 \
  --local_context SpatialChannelLocalContext \
  --ch_embed_ratio 4 --sc_concat_mode True \
  --ckpt_save_dir ./checkpoints/exp7_r4_concatT \
  --wandb_displayname "exp7_r4_concat-T" \
  --output_reordername "exp7_r4_concatT" \
  --slice_sizes $S32 > train_exp7_r4_T_gpu4.log 2>&1 &
pid4=$!
sleep 3

# GPU 5: ratio=8, concat=False
python -m parahydra_plus.train $COMMON --GPU_ID 5 \
  --local_context SpatialChannelLocalContext \
  --ch_embed_ratio 8 --sc_concat_mode False \
  --ckpt_save_dir ./checkpoints/exp7_r8_concatF \
  --wandb_displayname "exp7_r8_concat-F" \
  --output_reordername "exp7_r8_concatF" \
  --slice_sizes $S32 > train_exp7_r8_F_gpu5.log 2>&1 &
pid5=$!
sleep 3

# GPU 6: ratio=8, concat=True
python -m parahydra_plus.train $COMMON --GPU_ID 6 \
  --local_context SpatialChannelLocalContext \
  --ch_embed_ratio 8 --sc_concat_mode True \
  --ckpt_save_dir ./checkpoints/exp7_r8_concatT \
  --wandb_displayname "exp7_r8_concat-T" \
  --output_reordername "exp7_r8_concatT" \
  --slice_sizes $S32 > train_exp7_r8_T_gpu6.log 2>&1 &
pid6=$!

echo ""
echo "Exp7A: 核心消融（Machine A, 同机器内对比）"
echo "lr=1e-4, con_decay_epoch=500 (衰减3次), warmup=0, epochs=2000"
echo ""
echo "╔═══════╦═══════╦════════╦══════════════════════════════════════════════╗"
echo "║  GPU  ║ ratio ║ concat ║ 说明                                       ║"
echo "╠═══════╬═══════╬════════╬══════════════════════════════════════════════╣"
echo "║   0   ║   —   ║   —    ║ LocalContext baseline                      ║"
echo "║   1   ║   2   ║   F    ║ d_embed=50   ┐                             ║"
echo "║   2   ║   2   ║   T    ║ d_embed=50   ┘ concat 对比                 ║"
echo "║   3   ║   4   ║   F    ║ d_embed=100  ┐                             ║"
echo "║   4   ║   4   ║   T    ║ d_embed=100  ┘ concat 对比                 ║"
echo "║   5   ║   8   ║   F    ║ d_embed=200  ┐                             ║"
echo "║   6   ║   8   ║   T    ║ d_embed=200  ┘ concat 对比                 ║"
echo "║   7   ║   —   ║   —    ║ 空闲                                       ║"
echo "╚═══════╩═══════╩════════╩══════════════════════════════════════════════╝"
echo ""
echo "PIDs: $pid0 $pid1 $pid2 $pid3 $pid4 $pid5 $pid6"
echo ""
echo "同机器内分析路径:"
echo "  1. GPU0 vs GPU{1,3,5}: SpatialChannelLC 比 LC 好多少？(concat=F)"
echo "  2. GPU1 vs GPU3 vs GPU5: ratio=2 vs 4 vs 8 (concat=F)"
echo "  3. GPU1 vs GPU2: ratio=2 concat F vs T"
echo "  4. GPU3 vs GPU4: ratio=4 concat F vs T"
echo "  5. GPU5 vs GPU6: ratio=8 concat F vs T"

wait $pid0 $pid1 $pid2 $pid3 $pid4 $pid5 $pid6
echo "Exp7A: All 7 jobs finished."
