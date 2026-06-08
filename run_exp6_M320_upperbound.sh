#!/bin/bash
set -eo pipefail

echo "========== Exp6: M=320 性能上限探索 (s32 only) =========="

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

eval "$(conda shell.bash hook)"
conda activate parahydra
set -u

echo "Python: $(which python)"
python --version
echo "Conda env: $CONDA_DEFAULT_ENV"

cd /mnt/data/zhanghaotian/runspace_para_2

DATA_PATH='/mnt/data/zhanghaotian/researchdata'
WANDB_PROJECT='20260420_Exp6_M320_UpperBound'

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║  M=320 性能上限探索: 4×2 全因子 (s32 only)                               ║
# ║                                                                          ║
# ║  变量 1: lr = {1e-4, 1.5e-4, 2e-4, 3e-4}    大BS允许更高lr              ║
# ║  变量 2: 高lr占比 = {75%, 87.5%}             延长高lr阶段                ║
# ║                                                                          ║
# ║  固定: M=320, N=192, BS=16, s32, epochs=1200, maxnorm=1                 ║
# ║        LocalContext, MLIC_parallel                                       ║
# ║                                                                          ║
# ║  核心策略: 大BS确保稳定 → 尝试更高lr加速收敛 → 最后一次mild衰减          ║
# ╚════════════════════════════════════════════════════════════════════════════╝

S32="10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10"

BASE="--epochs 1200 --cuda --num_camera 3 --dir_num 3 --use_reorder \
  --batch_size 16 \
  --data_path $DATA_PATH --data_name wildtrack --test_batch_size 1 \
  --user_name zht \
  --lr_decay_factor 0.5 \
  --lambda 4096 --model_name ParaHydra_plus \
  --use_swanlab true --use_eval true --eval_epoch 800 \
  --decay_strategy step --num_workers 8 \
  --wandb_project $WANDB_PROJECT --use_tqdm false --save \
  --entropy_model MLIC_parallel \
  --local_context LocalContext \
  --N 192 --M 320 \
  --gradient_type maxnorm --clip_max_norm 1 \
  --slice_sizes $S32"

# Schedule A: 75%高lr → warmup=600, con_decay=300 → 前900ep全速
SCHED_A="--warmup_steps 600 --con_decay_epoch 300"
# Schedule B: 87.5%高lr → warmup=750, con_decay=300 → 前1050ep全速
SCHED_B="--warmup_steps 750 --con_decay_epoch 300"

# ── GPU 0: lr=1e-4, Schedule A (75%) ──
python -m parahydra_plus.train $BASE $SCHED_A --GPU_ID 0 \
  --learning_rate 1e-4 \
  --ckpt_save_dir ./checkpoints/exp6_lr1e4_75pct \
  --wandb_displayname "exp6_lr1e4_75pct_s32" \
  --output_reordername "exp6_lr1e4_75pct" \
  > train_exp6_gpu0.log 2>&1 &
pid0=$!
sleep 3

# ── GPU 1: lr=1e-4, Schedule B (87.5%) ──
python -m parahydra_plus.train $BASE $SCHED_B --GPU_ID 1 \
  --learning_rate 1e-4 \
  --ckpt_save_dir ./checkpoints/exp6_lr1e4_87pct \
  --wandb_displayname "exp6_lr1e4_87pct_s32" \
  --output_reordername "exp6_lr1e4_87pct" \
  > train_exp6_gpu1.log 2>&1 &
pid1=$!
sleep 3

# ── GPU 2: lr=1.5e-4, Schedule A (75%) ──
python -m parahydra_plus.train $BASE $SCHED_A --GPU_ID 2 \
  --learning_rate 1.5e-4 \
  --ckpt_save_dir ./checkpoints/exp6_lr15e4_75pct \
  --wandb_displayname "exp6_lr1.5e4_75pct_s32" \
  --output_reordername "exp6_lr15e4_75pct" \
  > train_exp6_gpu2.log 2>&1 &
pid2=$!
sleep 3

# ── GPU 3: lr=1.5e-4, Schedule B (87.5%) ──
python -m parahydra_plus.train $BASE $SCHED_B --GPU_ID 3 \
  --learning_rate 1.5e-4 \
  --ckpt_save_dir ./checkpoints/exp6_lr15e4_87pct \
  --wandb_displayname "exp6_lr1.5e4_87pct_s32" \
  --output_reordername "exp6_lr15e4_87pct" \
  > train_exp6_gpu3.log 2>&1 &
pid3=$!
sleep 3

# ── GPU 4: lr=2e-4, Schedule A (75%) ──
python -m parahydra_plus.train $BASE $SCHED_A --GPU_ID 4 \
  --learning_rate 2e-4 \
  --ckpt_save_dir ./checkpoints/exp6_lr2e4_75pct \
  --wandb_displayname "exp6_lr2e4_75pct_s32" \
  --output_reordername "exp6_lr2e4_75pct" \
  > train_exp6_gpu4.log 2>&1 &
pid4=$!
sleep 3

# ── GPU 5: lr=2e-4, Schedule B (87.5%) ──
python -m parahydra_plus.train $BASE $SCHED_B --GPU_ID 5 \
  --learning_rate 2e-4 \
  --ckpt_save_dir ./checkpoints/exp6_lr2e4_87pct \
  --wandb_displayname "exp6_lr2e4_87pct_s32" \
  --output_reordername "exp6_lr2e4_87pct" \
  > train_exp6_gpu5.log 2>&1 &
pid5=$!
sleep 3

# ── GPU 6: lr=3e-4, Schedule A (75%) ──
python -m parahydra_plus.train $BASE $SCHED_A --GPU_ID 6 \
  --learning_rate 3e-4 \
  --ckpt_save_dir ./checkpoints/exp6_lr3e4_75pct \
  --wandb_displayname "exp6_lr3e4_75pct_s32" \
  --output_reordername "exp6_lr3e4_75pct" \
  > train_exp6_gpu6.log 2>&1 &
pid6=$!
sleep 3

# ── GPU 7: lr=3e-4, Schedule B (87.5%) ──
python -m parahydra_plus.train $BASE $SCHED_B --GPU_ID 7 \
  --learning_rate 3e-4 \
  --ckpt_save_dir ./checkpoints/exp6_lr3e4_87pct \
  --wandb_displayname "exp6_lr3e4_87pct_s32" \
  --output_reordername "exp6_lr3e4_87pct" \
  > train_exp6_gpu7.log 2>&1 &
pid7=$!

echo ""
echo "Exp6: M=320 上限探索 (s32, BS=16, 1200ep, N=192, maxnorm=1, LocalContext)"
echo ""
echo "LR 变化规律:"
echo "  Schedule A (75%高lr):   epoch 0-899  → full lr, epoch 900-1199  → ×0.5"
echo "  Schedule B (87.5%高lr): epoch 0-1049 → full lr, epoch 1050-1199 → ×0.5"
echo ""
echo "╔═══════╦══════════════════════╦══════════════════════╗"
echo "║  lr   ║ 75%高lr (Sched A)    ║ 87.5%高lr (Sched B)  ║"
echo "╠═══════╬══════════════════════╬══════════════════════╣"
echo "║ 1e-4  ║ GPU0  $pid0          ║ GPU1  $pid1          ║"
echo "║ 1.5e-4║ GPU2  $pid2          ║ GPU3  $pid3          ║"
echo "║ 2e-4  ║ GPU4  $pid4          ║ GPU5  $pid5          ║"
echo "║ 3e-4  ║ GPU6  $pid6          ║ GPU7  $pid7          ║"
echo "╚═══════╩══════════════════════╩══════════════════════╝"
echo ""
echo "核心问题: 更高lr + 更长高lr阶段 → M=320 能否超 M=192？"
echo "PIDs: $pid0 $pid1 $pid2 $pid3 $pid4 $pid5 $pid6 $pid7"

wait $pid0 $pid1 $pid2 $pid3 $pid4 $pid5 $pid6 $pid7
echo "Exp6: All 8 jobs finished."
