#!/bin/bash
set -eo pipefail

echo "========== Exp6A: M=320 上限探索 — lr sweep 保守区 =========="

# ── 1. 环境初始化 ──
export PS1='dlc_fixed_env> '
set +u
if [ -f ~/.bashrc ]; then
    echo "Sourcing ~/.bashrc..."
    source ~/.bashrc
fi

echo "Current TMPDIR: ${TMPDIR:-Not Set (Check your .bashrc)}"
echo "FFmpeg Path: $(which ffmpeg || echo 'NOT FOUND')"
conda activate parahydra
set -u

echo "Python: $(which python)"
python --version
echo "Conda env: $CONDA_DEFAULT_ENV"

cd /mnt/data/zhanghaotian/runspace_para_2

DATA_PATH='/mnt/data/zhanghaotian/researchdata'
WANDB_PROJECT='20260420_Exp6_M320_UpperBound'

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║  Machine A: lr sweep 保守区（1e-4 → 1e-3）                              ║
# ║                                                                          ║
# ║  固定: M=320, N=192, BS=16, s32, ep=2000, maxnorm=1                     ║
# ║  无衰减: con_decay_epoch=9999 → 全程满 lr，不衰减                        ║
# ║  无预热: warmup_steps=0, Constant                                       ║
# ║  变量: learning_rate — 从 1e-4 到 1e-3，找最大稳定 lr                     ║
# ║                                                                          ║
# ║  策略: 大 lr 决定性能上限，不衰减训到底                                   ║
# ║        出现 NaN/Inf 才算真正失败，psnr<0 不算                            ║
# ╚════════════════════════════════════════════════════════════════════════════╝

S32="10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10"

COMMON="--epochs 4000 --cuda --num_camera 3 --dir_num 3 --use_reorder \
  --batch_size 16 \
  --warmup_steps 0 --lr_warmup_strategy Constant \
  --con_decay_epoch 9999 --lr_decay_factor 0.5 \
  --lambda 4096 --model_name ParaHydra_plus \
  --data_path $DATA_PATH --data_name wildtrack --test_batch_size 1 \
  --user_name zht \
  --use_swanlab true --use_eval true --eval_epoch 2000 \
  --decay_strategy step --num_workers 8 \
  --wandb_project $WANDB_PROJECT --use_tqdm false --save \
  --entropy_model MLIC_parallel \
  --local_context LocalContext \
  --N 192 --M 320 \
  --gradient_type maxnorm --clip_max_norm 1 \
  --slice_sizes $S32"

# ╔═══════╦══════════════╦═══════════════════════════════════════════╗
# ║ GPU   ║ learning_rate ║ 说明                                     ║
# ╠═══════╬══════════════╬═══════════════════════════════════════════╣
# ║   0   ║    1e-4      ║ 已知安全基线                              ║
# ║   1   ║    2e-4      ║ 2× 基线                                  ║
# ║   2   ║    3e-4      ║ 3× 基线                                  ║
# ║   3   ║    4e-4      ║ 4× 基线                                  ║
# ║   4   ║    5e-4      ║ 5× 基线（前轮实验用过）                   ║
# ║   5   ║    6e-4      ║ 6× 基线                                  ║
# ║   6   ║    8e-4      ║ 8× 基线                                  ║
# ║   7   ║    1e-3      ║ 10× 基线                                 ║
# ╚═══════╩══════════════╩═══════════════════════════════════════════╝

# GPU 0: lr=1e-4 (安全基线)
python -m parahydra_plus.train $COMMON --learning_rate 1e-4 --GPU_ID 0 \
  --ckpt_save_dir ./checkpoints/exp6A_lr1e4 \
  --wandb_displayname "exp6A_lr1e-4_nodecay" \
  --output_reordername "exp6A_lr1e4" \
  > train_exp6A_gpu0.log 2>&1 &
pid0=$!
sleep 3

# GPU 1: lr=2e-4
python -m parahydra_plus.train $COMMON --learning_rate 2e-4 --GPU_ID 1 \
  --ckpt_save_dir ./checkpoints/exp6A_lr2e4 \
  --wandb_displayname "exp6A_lr2e-4_nodecay" \
  --output_reordername "exp6A_lr2e4" \
  > train_exp6A_gpu1.log 2>&1 &
pid1=$!
sleep 3

# GPU 2: lr=3e-4
python -m parahydra_plus.train $COMMON --learning_rate 3e-4 --GPU_ID 2 \
  --ckpt_save_dir ./checkpoints/exp6A_lr3e4 \
  --wandb_displayname "exp6A_lr3e-4_nodecay" \
  --output_reordername "exp6A_lr3e4" \
  > train_exp6A_gpu2.log 2>&1 &
pid2=$!
sleep 3

# GPU 3: lr=4e-4
python -m parahydra_plus.train $COMMON --learning_rate 4e-4 --GPU_ID 3 \
  --ckpt_save_dir ./checkpoints/exp6A_lr4e4 \
  --wandb_displayname "exp6A_lr4e-4_nodecay" \
  --output_reordername "exp6A_lr4e4" \
  > train_exp6A_gpu3.log 2>&1 &
pid3=$!
sleep 3

# GPU 4: lr=5e-4
python -m parahydra_plus.train $COMMON --learning_rate 5e-4 --GPU_ID 4 \
  --ckpt_save_dir ./checkpoints/exp6A_lr5e4 \
  --wandb_displayname "exp6A_lr5e-4_nodecay" \
  --output_reordername "exp6A_lr5e4" \
  > train_exp6A_gpu4.log 2>&1 &
pid4=$!
sleep 3

# GPU 5: lr=6e-4
python -m parahydra_plus.train $COMMON --learning_rate 6e-4 --GPU_ID 5 \
  --ckpt_save_dir ./checkpoints/exp6A_lr6e4 \
  --wandb_displayname "exp6A_lr6e-4_nodecay" \
  --output_reordername "exp6A_lr6e4" \
  > train_exp6A_gpu5.log 2>&1 &
pid5=$!
sleep 3

# GPU 6: lr=8e-4
python -m parahydra_plus.train $COMMON --learning_rate 8e-4 --GPU_ID 6 \
  --ckpt_save_dir ./checkpoints/exp6A_lr8e4 \
  --wandb_displayname "exp6A_lr8e-4_nodecay" \
  --output_reordername "exp6A_lr8e4" \
  > train_exp6A_gpu6.log 2>&1 &
pid6=$!
sleep 3

# GPU 7: lr=1e-3
python -m parahydra_plus.train $COMMON --learning_rate 1e-3 --GPU_ID 7 \
  --ckpt_save_dir ./checkpoints/exp6A_lr1e3 \
  --wandb_displayname "exp6A_lr1e-3_nodecay" \
  --output_reordername "exp6A_lr1e3" \
  > train_exp6A_gpu7.log 2>&1 &
pid7=$!

echo ""
echo "Exp6A: M=320 上限探索 — lr sweep 保守区，全程不衰减"
echo "固定: s32, BS=16, ep=2000, maxnorm=1, NO DECAY"
echo ""
echo "╔═══════╦══════════════╦════════════════════╗"
echo "║  GPU  ║ learning_rate ║ 说明              ║"
echo "╠═══════╬══════════════╬════════════════════╣"
echo "║   0   ║    1e-4      ║ 安全基线           ║"
echo "║   1   ║    2e-4      ║ 2× 基线            ║"
echo "║   2   ║    3e-4      ║ 3× 基线            ║"
echo "║   3   ║    4e-4      ║ 4× 基线            ║"
echo "║   4   ║    5e-4      ║ 5× 基线            ║"
echo "║   5   ║    6e-4      ║ 6× 基线            ║"
echo "║   6   ║    8e-4      ║ 8× 基线            ║"
echo "║   7   ║    1e-3      ║ 10× 基线           ║"
echo "╚═══════╩══════════════╩════════════════════╝"
echo ""
echo "PIDs: $pid0 $pid1 $pid2 $pid3 $pid4 $pid5 $pid6 $pid7"

wait $pid0 $pid1 $pid2 $pid3 $pid4 $pid5 $pid6 $pid7
echo "Exp6A: All 8 jobs finished."
