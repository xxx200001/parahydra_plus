#!/bin/bash
set -eo pipefail

echo "========== Exp6C: M=320 两阶段训练 — lr=1e-4 (1300ep) → 8卡 decay lr sweep (训到死) =========="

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
WANDB_PROJECT='20260422_Exp6C_M320_LRDecay'

S32="10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10"

COMMON_BASE="--cuda --num_camera 3 --dir_num 3 --use_reorder \
  --batch_size 16 \
  --warmup_steps 0 --lr_warmup_strategy Constant \
  --con_decay_epoch 9999 --lr_decay_factor 0.5 \
  --lambda 4096 --model_name ParaHydra_plus \
  --data_path $DATA_PATH --data_name wildtrack --test_batch_size 1 \
  --user_name zht \
  --use_swanlab true --use_eval true \
  --decay_strategy step --num_workers 8 \
  --wandb_project $WANDB_PROJECT --use_tqdm false --save \
  --entropy_model MLIC_parallel \
  --local_context LocalContext \
  --N 192 --M 320 \
  --gradient_type maxnorm --clip_max_norm 1 \
  --slice_sizes $S32"

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║  阶段 1: lr=1e-4 从头训 1300 轮（复现 Exp6A，已知 ~1300 轮收敛）          ║
# ║  仅使用 GPU 0，同步执行                                                  ║
# ╚════════════════════════════════════════════════════════════════════════════╝

echo ""
echo "===== 阶段 1: lr=1e-4, 从头训 1300 轮 (GPU 0) ====="
echo ""

CKPT_DIR_P1="./checkpoints/exp6C_phase1_lr1e4"

python -m parahydra_plus.train $COMMON_BASE \
  --epochs 1300 --eval_epoch 1000 \
  --learning_rate 1e-4 --GPU_ID 0 \
  --ckpt_save_dir $CKPT_DIR_P1 \
  --wandb_displayname "exp6C_phase1_lr1e-4_1300ep" \
  --output_reordername "exp6C_phase1_lr1e4" \
  > train_exp6C_phase1.log 2>&1

echo "===== 阶段 1 完成 ====="

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║  阶段 2: 加载阶段1的 ckpt，8卡并行，每卡不同 decay lr，全部训到死          ║
# ║                                                                          ║
# ║  目的: 找最优 decay lr + 确定衰减后还能训多久                              ║
# ╚════════════════════════════════════════════════════════════════════════════╝

# 自动检测阶段1的 ckpt
LATEST_RUN=$(ls -d ${CKPT_DIR_P1}/train-run* 2>/dev/null | sort -t'-' -k2 -V | tail -n1)
if [ -z "$LATEST_RUN" ]; then
    echo "[ERROR] 未找到 ${CKPT_DIR_P1}/train-run* 目录"
    exit 1
fi
if [ -f "${LATEST_RUN}/ckpt.best.pth.tar" ]; then
    CKPT_PATH="${LATEST_RUN}/ckpt.best.pth.tar"
elif [ -f "${LATEST_RUN}/ckpt.pth.tar" ]; then
    CKPT_PATH="${LATEST_RUN}/ckpt.pth.tar"
else
    echo "[ERROR] 在 ${LATEST_RUN} 中未找到 ckpt 文件"
    exit 1
fi

echo ""
echo "===== 阶段 2: 加载 $CKPT_PATH, 8卡 decay lr sweep ====="
echo ""

COMMON_P2="$COMMON_BASE \
  --epochs 4000 --eval_epoch 1 \
  --i_model_path $CKPT_PATH \
  --reset_lr true \
  --reset_bestloss true"

# ╔═══════╦══════════════╦═══════════════════════════════════════════╗
# ║ GPU   ║ decay_lr     ║ 说明                                     ║
# ╠═══════╬══════════════╬═══════════════════════════════════════════╣
# ║   0   ║    7.5e-5    ║ 0.75× 原 lr                              ║
# ║   1   ║    5e-5      ║ 0.50× 原 lr（标准衰减）                   ║
# ║   2   ║    3e-5      ║ 0.30× 原 lr                              ║
# ║   3   ║    2e-5      ║ 0.20× 原 lr                              ║
# ║   4   ║    1e-5      ║ 0.10× 原 lr                              ║
# ║   5   ║    7.5e-6    ║ 0.075× 原 lr                             ║
# ║   6   ║    5e-6      ║ 0.05× 原 lr                              ║
# ║   7   ║    1e-6      ║ 0.01× 原 lr                              ║
# ╚═══════╩══════════════╩═══════════════════════════════════════════╝

# GPU 0: decay lr=7.5e-5
python -m parahydra_plus.train $COMMON_P2 --learning_rate 7.5e-5 --GPU_ID 0 \
  --ckpt_save_dir ./checkpoints/exp6C_p2_lr7.5e5 \
  --wandb_displayname "exp6C_p2_lr7.5e-5" \
  --output_reordername "exp6C_p2_lr7.5e5" \
  > train_exp6C_p2_gpu0.log 2>&1 &
pid0=$!
sleep 3

# GPU 1: decay lr=5e-5
python -m parahydra_plus.train $COMMON_P2 --learning_rate 5e-5 --GPU_ID 1 \
  --ckpt_save_dir ./checkpoints/exp6C_p2_lr5e5 \
  --wandb_displayname "exp6C_p2_lr5e-5" \
  --output_reordername "exp6C_p2_lr5e5" \
  > train_exp6C_p2_gpu1.log 2>&1 &
pid1=$!
sleep 3

# GPU 2: decay lr=3e-5
python -m parahydra_plus.train $COMMON_P2 --learning_rate 3e-5 --GPU_ID 2 \
  --ckpt_save_dir ./checkpoints/exp6C_p2_lr3e5 \
  --wandb_displayname "exp6C_p2_lr3e-5" \
  --output_reordername "exp6C_p2_lr3e5" \
  > train_exp6C_p2_gpu2.log 2>&1 &
pid2=$!
sleep 3

# GPU 3: decay lr=2e-5
python -m parahydra_plus.train $COMMON_P2 --learning_rate 2e-5 --GPU_ID 3 \
  --ckpt_save_dir ./checkpoints/exp6C_p2_lr2e5 \
  --wandb_displayname "exp6C_p2_lr2e-5" \
  --output_reordername "exp6C_p2_lr2e5" \
  > train_exp6C_p2_gpu3.log 2>&1 &
pid3=$!
sleep 3

# GPU 4: decay lr=1e-5
python -m parahydra_plus.train $COMMON_P2 --learning_rate 1e-5 --GPU_ID 4 \
  --ckpt_save_dir ./checkpoints/exp6C_p2_lr1e5 \
  --wandb_displayname "exp6C_p2_lr1e-5" \
  --output_reordername "exp6C_p2_lr1e5" \
  > train_exp6C_p2_gpu4.log 2>&1 &
pid4=$!
sleep 3

# GPU 5: decay lr=7.5e-6
python -m parahydra_plus.train $COMMON_P2 --learning_rate 7.5e-6 --GPU_ID 5 \
  --ckpt_save_dir ./checkpoints/exp6C_p2_lr7.5e6 \
  --wandb_displayname "exp6C_p2_lr7.5e-6" \
  --output_reordername "exp6C_p2_lr7.5e6" \
  > train_exp6C_p2_gpu5.log 2>&1 &
pid5=$!
sleep 3

# GPU 6: decay lr=5e-6
python -m parahydra_plus.train $COMMON_P2 --learning_rate 5e-6 --GPU_ID 6 \
  --ckpt_save_dir ./checkpoints/exp6C_p2_lr5e6 \
  --wandb_displayname "exp6C_p2_lr5e-6" \
  --output_reordername "exp6C_p2_lr5e6" \
  > train_exp6C_p2_gpu6.log 2>&1 &
pid6=$!
sleep 3

# GPU 7: decay lr=1e-6
python -m parahydra_plus.train $COMMON_P2 --learning_rate 1e-6 --GPU_ID 7 \
  --ckpt_save_dir ./checkpoints/exp6C_p2_lr1e6 \
  --wandb_displayname "exp6C_p2_lr1e-6" \
  --output_reordername "exp6C_p2_lr1e6" \
  > train_exp6C_p2_gpu7.log 2>&1 &
pid7=$!

echo ""
echo "Exp6C 阶段 2: 8卡 decay lr sweep，全部训到死"
echo "CKPT: $CKPT_PATH"
echo ""
echo "╔═══════╦══════════════╦════════════════════════════════════════╗"
echo "║  GPU  ║ decay_lr     ║ 说明                                  ║"
echo "╠═══════╬══════════════╬════════════════════════════════════════╣"
echo "║   0   ║    7.5e-5    ║ 0.75× 原 lr                           ║"
echo "║   1   ║    5e-5      ║ 0.50× 原 lr（标准衰减）                ║"
echo "║   2   ║    3e-5      ║ 0.30× 原 lr                           ║"
echo "║   3   ║    2e-5      ║ 0.20× 原 lr                           ║"
echo "║   4   ║    1e-5      ║ 0.10× 原 lr                           ║"
echo "║   5   ║    7.5e-6    ║ 0.075× 原 lr                          ║"
echo "║   6   ║    5e-6      ║ 0.05× 原 lr                           ║"
echo "║   7   ║    1e-6      ║ 0.01× 原 lr                           ║"
echo "╚═══════╩══════════════╩════════════════════════════════════════╝"
echo ""
echo "PIDs: $pid0 $pid1 $pid2 $pid3 $pid4 $pid5 $pid6 $pid7"

wait $pid0 $pid1 $pid2 $pid3 $pid4 $pid5 $pid6 $pid7
echo "Exp6C: All jobs finished."
