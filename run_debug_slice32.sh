#!/bin/bash
# ============================================================
# run_debug_slice32.sh
# 用于诊断 32 片 (slice=32) 训练失败问题的 debug 脚本
# ============================================================
set -eo pipefail

echo "========== Debug Slice32 =========="

# 如果有 conda 环境
if [ -f ~/.bashrc ]; then
    source ~/.bashrc
fi
conda activate parahydra 2>/dev/null || true

echo "Python: $(which python)"
python --version

cd /mnt/data/zhanghaotian/runspace2

DATA_PATH='/mnt/data/zhanghaotian/researchdata'

# ── 32 片 debug 配置 ──
# M=192, 32片 → 每片 6 通道
# M=320, 32片 → 每片 10 通道
# 以 N=M=192 为例
N=192
M=192
SLICE_SIZE=6
SLICE_NUM=32

# 生成 slice_sizes 参数 (32个6)
SLICE_SIZES=""
for i in $(seq 1 $SLICE_NUM); do
    SLICE_SIZES="$SLICE_SIZES $SLICE_SIZE"
done

echo "Slice config: ${SLICE_NUM} x ${SLICE_SIZE} = $((SLICE_NUM * SLICE_SIZE))"
echo "N=${N}, M=${M}"

# ── 训练命令 ──
python -m parahydra_plus.train \
    --epochs 20 \
    --cuda \
    --num_camera 3 \
    --dir_num 3 \
    --batch_size 4 \
    --data_path $DATA_PATH \
    --data_name wildtrack \
    --test_batch_size 1 \
    --user_name zht \
    --learning_rate 1e-4 \
    --con_decay_epoch 200 \
    --lr_decay_factor 0.5 \
    --warmup_steps 5 \
    --gradient_type adaptive \
    --adaptive_milestones "0:50,5:20,10:5,15:1" \
    --adaptive_interpolation step \
    --lambda 4096 \
    --model_name ParaHydra_plus \
    --entropy_model MLIC \
    --local_context SpatialChannelLocalContext \
    --N $N --M $M \
    --GPU_ID 0 \
    --num_workers 4 \
    --use_swanlab false \
    --use_eval false \
    --use_tqdm true \
    --save \
    --ckpt_save_dir "./checkpoints/debug_slice32_N${N}" \
    --wandb_displayname "debug_slice32_N${N}" \
    --output_reordername "debug_slice32_N${N}" \
    --slice_sizes $SLICE_SIZES \
    --debug_slices true \
    --debug_verbose 2 \
    2>&1 | tee "debug_slice32_N${N}.log"

echo "Debug run finished. Check debug logs in ./checkpoints/debug_slice32_N${N}/*/debug_logs/"
