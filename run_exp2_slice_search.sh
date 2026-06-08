#!/bin/bash
set -u

echo "========== Experiment 2: Non-uniform Slice Search (Optuna, 参考 SoLAR) =========="
echo "目标: 32切片下，搜索最优的非均匀通道分配方式"
echo "方法: 8卡 × 8子空间 × 每子空间5配置 (optuna TPESampler)"
echo "参考: SoLAR 超参数搜索框架 (Cut_Roasted_Beef_P帧实验)"

export PS1='dlc_fixed_env> '
if [ -f ~/.bashrc ]; then
    echo "Sourcing ~/.bashrc..."
    source ~/.bashrc
fi

echo "Current TMPDIR: ${TMPDIR:-Not Set}"
echo "FFmpeg Path: $(which ffmpeg || echo 'NOT FOUND')"

conda activate parahydra

echo "Python: $(which python)"
python --version
echo "Conda env: $CONDA_DEFAULT_ENV"

cd /mnt/data/zhanghaotian/runspace_para_exp2

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ 实验 2 设计说明 (参考 SoLAR 搜索框架)                                  ║
# ║                                                                          ║
# ║ 固定: M=320, N=192, batch_size=16, epochs=1200, slice_count=32          ║
# ║ 搜索变量: 32 个切片的通道分配方式 (sum=320)                             ║
# ║                                                                          ║
# ║ 搜索框架: optuna + subspace_id (同 SoLAR)                              ║
# ║   - 8 张卡, 每张卡 1 个子空间                                           ║
# ║   - 每个子空间 5 个 trial (可调)                                        ║
# ║   - 使用 TPESampler 做贝叶斯优化                                       ║
# ║   - 带自动重启 (参考 SoLAR 的 while true + cleanup 模式)               ║
# ║                                                                          ║
# ║ 8 个子空间的搜索策略:                                                   ║
# ║   0: 均匀扰动 (在 10×32 附近搜索)                                      ║
# ║   1: 递增模式 (前少后多)                                               ║
# ║   2: 递减模式 (前多后少)                                               ║
# ║   3: V 形 (两端多中间少)                                               ║
# ║   4: 倒V形 (中间多两端少)                                              ║
# ║   5: 阶梯递增 (分组, 组间递增)                                         ║
# ║   6: 分组非均匀 (少数大 + 多数小)                                      ║
# ║   7: 自由搜索 (4段式, 完全由 optuna 决定)                              ║
# ║                                                                          ║
# ║ 预计耗时: ~半周 (40个训练任务, 每个 ~3h)                               ║
# ╚════════════════════════════════════════════════════════════════════════════╝

DATA_PATH='/mnt/data/zhanghaotian/researchdata'
WANDB_PROJECT='20260416_Exp2_SliceSearch'
N_TRIALS=5
RESTART_DELAY=5

# ═══════════════════════════════════════════════════════════════════════════
# 通用搜索参数
# ═══════════════════════════════════════════════════════════════════════════
SEARCH_COMMON="--data_path $DATA_PATH \
  --wandb_project $WANDB_PROJECT \
  --epochs 1200 --batch_size 16 \
  --warmup_steps 120 --con_decay_epoch 540 --eval_epoch 800 \
  --n_trials $N_TRIALS \
  --base_model_path ./slice_search_models \
  --log_dir ./slice_search_logs \
  --delete_model_after"

# ═══════════════════════════════════════════════════════════════════════════
# 参考 SoLAR: 资源占位 + 自动重启 + 子空间搜索
# ═══════════════════════════════════════════════════════════════════════════

# --- GPU 资源占位函数 (参考 SoLAR 的 alloc/train_alloc.py) ---
ALLOC_PIDS=()

cleanup_alloc() {
    for pid in "${ALLOC_PIDS[@]}"; do
        if [[ -n "$pid" ]] && ps -p "$pid" > /dev/null 2>&1; then
            echo "清理资源占位进程 PID=$pid"
            kill "$pid" 2>/dev/null
            wait "$pid" 2>/dev/null
        fi
    done
    ALLOC_PIDS=()
}

on_interrupt() {
    echo "收到中断信号, 清理并退出..."
    cleanup_alloc
    # 终止所有子搜索进程
    for pid in "${SEARCH_PIDS[@]}"; do
        if [[ -n "$pid" ]] && ps -p "$pid" > /dev/null 2>&1; then
            kill "$pid" 2>/dev/null
        fi
    done
    exit 0
}
trap on_interrupt SIGINT SIGTERM

# ═══════════════════════════════════════════════════════════════════════════
# 启动 8 个子空间搜索 (每个 GPU 一个子空间)
# ═══════════════════════════════════════════════════════════════════════════
SEARCH_PIDS=()

for SUBSPACE_ID in 0 1 2 3 4 5 6 7; do
    GPU_ID=$SUBSPACE_ID

    echo ""
    echo "╔═══════════════════════════════════════╗"
    echo "║ 启动子空间 $SUBSPACE_ID (GPU $GPU_ID)         ║"
    echo "╚═══════════════════════════════════════╝"

    # 参考 SoLAR: 每个子空间用 while true 包裹, 失败自动重启
    (
        RUN_COUNT=0
        while true; do
            RUN_COUNT=$((RUN_COUNT + 1))
            echo "[$(date)] 子空间 $SUBSPACE_ID - 第 ${RUN_COUNT} 次启动"

            # 清理可能残留的 optuna db lock
            # rm -f "./slice_search_logs/slice_search_subspace${SUBSPACE_ID}.db-journal"

            CUDA_VISIBLE_DEVICES=${GPU_ID} python search_slice_distribution.py \
                --subspace_id $SUBSPACE_ID \
                $SEARCH_COMMON

            EXIT_CODE=$?
            echo "[$(date)] 子空间 $SUBSPACE_ID 退出 (code=${EXIT_CODE})"

            if [[ ${EXIT_CODE} -eq 0 ]]; then
                echo "子空间 $SUBSPACE_ID 搜索完成"
                break
            else
                echo "检测到异常退出, ${RESTART_DELAY}s 后重试..."
                sleep "${RESTART_DELAY}"
            fi
        done
    ) > "./slice_search_logs/subspace${SUBSPACE_ID}_wrapper.log" 2>&1 &

    SEARCH_PIDS+=($!)
    echo "子空间 $SUBSPACE_ID PID: ${SEARCH_PIDS[-1]}"
    sleep 2
done

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ 实验总览                                                                ║
# ╚════════════════════════════════════════════════════════════════════════════╝
echo ""
echo "Experiment 2: Slice Distribution Search (Optuna, 参考 SoLAR)"
echo ""
echo "╔═══════╦══════════════════════════╦═══════════════════════╗"
echo "║  GPU  ║ 子空间策略              ║ 搜索范围              ║"
echo "╠═══════╬══════════════════════════╬═══════════════════════╣"
echo "║   0   ║ 均匀扰动               ║ 10±[1,3] 附近        ║"
echo "║   1   ║ 递增 (前少后多)         ║ start:[5,8]→end:[12,16]║"
echo "║   2   ║ 递减 (前多后少)         ║ start:[12,16]→end:[5,8]║"
echo "║   3   ║ V形 (两端多)           ║ edge:[12,16], ctr:[5,8]║"
echo "║   4   ║ 倒V形 (中间多)         ║ edge:[5,8], ctr:[12,16]║"
echo "║   5   ║ 阶梯递增               ║ groups:[2,8], ch:[6,15]║"
echo "║   6   ║ 分组非均匀             ║ n_large:[2,8], ch:[14,20]║"
echo "║   7   ║ 自由搜索 (4段式)       ║ seg_ch:[5,18]         ║"
echo "╚═══════╩══════════════════════════╩═══════════════════════╝"
echo ""
echo "PIDs: ${SEARCH_PIDS[*]}"
echo "每子空间 ${N_TRIALS} 个 trial, 共 $((N_TRIALS * 8)) 个训练任务"
echo "结果保存: ./slice_search_logs/results_subspace*.json"
echo ""
echo "等待所有子空间搜索完成..."

wait "${SEARCH_PIDS[@]}"

echo ""
echo "========== 所有子空间搜索完成 =========="
echo "汇总最佳结果:"
for i in 0 1 2 3 4 5 6 7; do
    RESULT_FILE="./slice_search_logs/results_subspace${i}.json"
    if [[ -f "$RESULT_FILE" ]]; then
        echo "  子空间 $i: $(python -c "import json; d=json.load(open('$RESULT_FILE')); print(f'PSNR={d[\"best_psnr\"]:.4f}, slices={d[\"best_slice_sizes\"]}')")"
    else
        echo "  子空间 $i: 无结果"
    fi
done
echo ""
