#!/bin/bash
set -eo pipefail

echo "========== Exp7B: Embedding 边界探索（Machine B）=========="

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
# ║  Machine B: 边界探索，自带 baseline 参考                                ║
# ║                                                                          ║
# ║  设计原则:                                                               ║
# ║    - 自带 LocalContext baseline，不需要跨机器对比                        ║
# ║    - ratio=1（最小 embedding）和 ratio=16（大容量）                      ║
# ║    - 每个 ratio 的 concat F/T 成对配置                                   ║
# ║                                                                          ║
# ║  与 Machine A 互补:                                                      ║
# ║    A: ratio=2,4,8（核心区间）                                            ║
# ║    B: ratio=1,16  （边界区间）                                           ║
# ║    各自有独立 baseline，可独立分析                                        ║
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

# GPU 0: LocalContext baseline（Machine B 自己的参考线）
python -m parahydra_plus.train $COMMON --GPU_ID 0 \
  --local_context LocalContext \
  --ckpt_save_dir ./checkpoints/exp7B_baseline \
  --wandb_displayname "exp7B_baseline_LC" \
  --output_reordername "exp7B_baseline" \
  --slice_sizes $S32 > train_exp7B_baseline_gpu0.log 2>&1 &
pid0=$!
sleep 3

# GPU 1: ratio=1, concat=False
python -m parahydra_plus.train $COMMON --GPU_ID 1 \
  --local_context SpatialChannelLocalContext \
  --ch_embed_ratio 1 --sc_concat_mode False \
  --ckpt_save_dir ./checkpoints/exp7_r1_concatF \
  --wandb_displayname "exp7_r1_concat-F" \
  --output_reordername "exp7_r1_concatF" \
  --slice_sizes $S32 > train_exp7_r1_F_gpu1.log 2>&1 &
pid1=$!
sleep 3

# GPU 2: ratio=1, concat=True
python -m parahydra_plus.train $COMMON --GPU_ID 2 \
  --local_context SpatialChannelLocalContext \
  --ch_embed_ratio 1 --sc_concat_mode True \
  --ckpt_save_dir ./checkpoints/exp7_r1_concatT \
  --wandb_displayname "exp7_r1_concat-T" \
  --output_reordername "exp7_r1_concatT" \
  --slice_sizes $S32 > train_exp7_r1_T_gpu2.log 2>&1 &
pid2=$!
sleep 3

# GPU 3: ratio=16, concat=False
python -m parahydra_plus.train $COMMON --GPU_ID 3 \
  --local_context SpatialChannelLocalContext \
  --ch_embed_ratio 16 --sc_concat_mode False \
  --ckpt_save_dir ./checkpoints/exp7_r16_concatF \
  --wandb_displayname "exp7_r16_concat-F" \
  --output_reordername "exp7_r16_concatF" \
  --slice_sizes $S32 > train_exp7_r16_F_gpu3.log 2>&1 &
pid3=$!
sleep 3

# GPU 4: ratio=16, concat=True
python -m parahydra_plus.train $COMMON --GPU_ID 4 \
  --local_context SpatialChannelLocalContext \
  --ch_embed_ratio 16 --sc_concat_mode True \
  --ckpt_save_dir ./checkpoints/exp7_r16_concatT \
  --wandb_displayname "exp7_r16_concat-T" \
  --output_reordername "exp7_r16_concatT" \
  --slice_sizes $S32 > train_exp7_r16_T_gpu4.log 2>&1 &
pid4=$!

echo ""
echo "Exp7B: 边界探索（Machine B, 自带 baseline）"
echo "lr=1e-4, con_decay_epoch=500 (衰减3次), warmup=0, epochs=2000"
echo ""
echo "╔═══════╦═══════╦════════╦══════════════════════════════════════════════╗"
echo "║  GPU  ║ ratio ║ concat ║ 说明                                       ║"
echo "╠═══════╬═══════╬════════╬══════════════════════════════════════════════╣"
echo "║   0   ║   —   ║   —    ║ LocalContext baseline（本机参考）           ║"
echo "║   1   ║   1   ║   F    ║ d_embed=25  (最小) ┐                       ║"
echo "║   2   ║   1   ║   T    ║ d_embed=25         ┘ concat 对比           ║"
echo "║   3   ║  16   ║   F    ║ d_embed=400 (最大) ┐                       ║"
echo "║   4   ║  16   ║   T    ║ d_embed=400        ┘ concat 对比           ║"
echo "║  5-7  ║   —   ║   —    ║ 空闲（可另跑 M=320 / Exp6）               ║"
echo "╚═══════╩═══════╩════════╩══════════════════════════════════════════════╝"
echo ""
echo "PIDs: $pid0 $pid1 $pid2 $pid3 $pid4"
echo ""
echo "同机器内分析路径:"
echo "  1. GPU0 vs GPU{1,3}: SpatialChannelLC 比 LC 好多少？"
echo "  2. GPU1 vs GPU3: ratio=1 vs 16 (concat=F) → 容量影响多大？"
echo "  3. GPU1 vs GPU2: ratio=1 concat F vs T"
echo "  4. GPU3 vs GPU4: ratio=16 concat F vs T"
echo ""
echo "跨机器可做的分析（非强制）:"
echo "  A机 ratio=2,4,8 + B机 ratio=1,16 → 完整 ratio 趋势曲线"
echo "  两机各有独立 baseline → 可归一化后合并"

wait $pid0 $pid1 $pid2 $pid3 $pid4
echo "Exp7B: All 5 jobs finished. GPU 5-7 空闲。"
