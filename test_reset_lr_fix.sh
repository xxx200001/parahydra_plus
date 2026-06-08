#!/bin/bash
set -eo pipefail

echo "========== 测试 reset_lr 修复: 1轮训练 → 2卡不同lr验证 =========="

DATA_PATH='/data8/data/NEW_EDS/zhanght2504/researchdata'

COMMON="--cuda --num_camera 3 --dir_num 3 --use_reorder \
  --batch_size 8 \
  --warmup_steps 0 --lr_warmup_strategy Constant \
  --con_decay_epoch 9999 --lr_decay_factor 0.5 \
  --lambda 4096 --model_name ParaHydra_plus \
  --data_path $DATA_PATH --data_name wildtrack --test_batch_size 1 \
  --user_name zht \
  --use_swanlab true --use_eval true --eval_epoch 1 \
  --decay_strategy step --num_workers 4 \
  --wandb_project '20260423_test_reset_lr' --use_tqdm true --save \
  --entropy_model MLIC \
  --N 192 --M 192 \
  --gradient_type maxnorm --clip_max_norm 50 \
  --learning_rate 1e-4"

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║  阶段 1: lr=1e-4 训 1 轮，保存 ckpt (GPU 4)                              ║
# ╚════════════════════════════════════════════════════════════════════════════╝

echo ""
echo "===== 阶段 1: lr=1e-4, 训 1 轮 (GPU 4) ====="
echo ""

CKPT_DIR_P1="./checkpoints/test_resetlr_phase1"

python -m parahydra_plus.train $COMMON \
  --epochs 1 --GPU_ID 4 \
  --ckpt_save_dir $CKPT_DIR_P1 \
  --wandb_displayname "test_p1_lr1e-4_1ep" \
  --output_reordername "test_resetlr_p1"

echo "===== 阶段 1 完成 ====="

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║  阶段 2: 加载阶段1 ckpt，GPU 4 用 lr=5e-5, GPU 5 用 lr=1e-6             ║
# ║  如果修复生效，两卡的实际 lr 应该不同                                      ║
# ╚════════════════════════════════════════════════════════════════════════════╝

# 自动检测阶段1的 ckpt
LATEST_RUN=$(ls -d ${CKPT_DIR_P1}/train-run* 2>/dev/null | sort -t'-' -k2 -V | tail -n1)
if [ -z "$LATEST_RUN" ]; then
    echo "[ERROR] 未找到 ${CKPT_DIR_P1}/train-run* 目录"
    exit 1
fi
if [ -f "${LATEST_RUN}/ckpt.pth.tar" ]; then
    CKPT_PATH="${LATEST_RUN}/ckpt.pth.tar"
else
    echo "[ERROR] 在 ${LATEST_RUN} 中未找到 ckpt.pth.tar"
    exit 1
fi

echo ""
echo "===== 阶段 2: 加载 $CKPT_PATH, 2卡验证 lr 是否真正不同 ====="
echo ""

COMMON_P2="$COMMON \
  --epochs 5 \
  --i_model_path $CKPT_PATH \
  --reset_lr true \
  --reset_bestloss true"

# GPU 4: lr=5e-5
python -m parahydra_plus.train $COMMON_P2 --learning_rate 5e-5 --GPU_ID 4 \
  --ckpt_save_dir ./checkpoints/test_resetlr_p2_lr5e5 \
  --wandb_displayname "test_p2_lr5e-5" \
  --output_reordername "test_resetlr_p2_lr5e5" &
pid4=$!
sleep 3

# GPU 5: lr=1e-6
python -m parahydra_plus.train $COMMON_P2 --learning_rate 1e-6 --GPU_ID 5 \
  --ckpt_save_dir ./checkpoints/test_resetlr_p2_lr1e6 \
  --wandb_displayname "test_p2_lr1e-6" \
  --output_reordername "test_resetlr_p2_lr1e6" &
pid5=$!

echo ""
echo "╔═══════╦══════════════╦════════════════════════════════════════╗"
echo "║  GPU  ║ lr           ║ 验证目的                              ║"
echo "╠═══════╬══════════════╬════════════════════════════════════════╣"
echo "║   4   ║    5e-5      ║ 较大 lr，loss 应明显变化               ║"
echo "║   5   ║    1e-6      ║ 极小 lr，loss 应几乎不变               ║"
echo "╚═══════╩══════════════╩════════════════════════════════════════╝"
echo ""
echo "PIDs: $pid4 $pid5"
echo "检查方式: 看 swanlab 上两条曲线是否分叉"
echo "        或 grep 'Learning rate' output/test_resetlr_p2_lr*.txt"
echo ""

wait $pid4 $pid5
echo "测试完成。请检查两卡的 learning rate 和 loss 曲线是否不同。"
