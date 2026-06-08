# 实验 2：非均匀通道切片搜索（Optuna 超参数搜索）

项目：ParaHydra+ 并行熵编码图像压缩
参与人员：蓝田心语（项目负责人）、薛剑
整理人：薛剑
整理日期：2026-04-16

---

## 实验环境

| 项目 | 配置 |
|------|------|
| 服务器 | 公司 A800 |
| GPU | 8× NVIDIA A800 |
| 数据集 | WildTrack (num_camera=3, dir_num=3) |
| Conda 环境 | parahydra |
| 日志平台 | SwanLab / WandB |
| WandB 项目 | 20260416_Exp2_SliceSearch |
| 启动脚本 | /mnt/data/zhanghaotian/runspace_para_exp2/run_exp2_slice_search.sh |
| 搜索引擎 | search_slice_distribution.py |

---

## 实验动机

当前模型使用均匀切片 (32×10=320)，但不同切片承担的信息量可能不同——early slice 包含更多低频信息，later slice 包含更多高频细节。非均匀分配通道可能更合理。

参考 SoLAR 项目中 Cut_Roasted_Beef P帧实验的 optuna + subspace_id 并行搜索框架，系统搜索最优的非均匀通道分配方式。

---

## 实验配置

### 固定参数

| 参数 | 值 | 说明 |
|------|-----|------|
| M | 320 | 总通道数 |
| N | 192 | 超先验瓶颈宽度 |
| batch_size | 16 | 大 batch |
| epochs | 1200 | 每个 trial 的训练轮数 |
| learning_rate | **5e-4** | 高学习率 |
| warmup_steps | 120 (10%) | 快速升温 |
| con_decay_epoch | 540 (45%) | 高lr到 45% 开始衰减 |
| lr_decay_factor | 0.5 | StepLR 衰减系数 |
| decay_strategy | step | 阶梯式衰减 |
| eval_epoch | 800 | 评估起始轮次 |
| entropy_model | MLIC_parallel | 并行熵模型 |
| local_context | SpatialChannelLocalContext | 串行 spatial + channel |
| enable_spatial_map | False | 不开 w²→w² 映射 |
| sc_concat_mode | False | 融合模式 |
| gradient | maxnorm, clip=1 | 固定梯度裁剪 |
| lambda | 4096 | 率失真权重 |
| num_workers | 8 | 数据加载线程 |
| 搜索引擎 | optuna (TPESampler) | 贝叶斯优化 |
| 搜索约束 | sum(slices)=320, len(slices)=32 | 切片总数和通道总数固定 |

### 学习率时间线

```
lr
5e-4  ─────────────────────┐
                           │  ← 高lr: epoch 120~540 (420轮, 35%)
2.5e-4                     └───────────────────────────┐
                                                       │  ← 衰减: epoch 540~1200
warmup │                                               │
       0    120                                      540                          1200
```

### 8 个搜索子空间

| GPU | 子空间 | 搜索策略 | 搜索范围 | n_trials |
|-----|--------|---------|---------|----------|
| 0 | 均匀扰动 | 在 10×32 附近小幅扰动 | s_i ∈ [10±perturbation], perturbation ∈ [1,3] | 5 |
| 1 | 递增模式 | 前面 slice 少通道，后面多 | start:[5,8] → end:[12,16] | 5 |
| 2 | 递减模式 | 前面 slice 多通道，后面少 | start:[12,16] → end:[5,8] | 5 |
| 3 | V 形 | 两端多，中间少 | edge:[12,16], center:[5,8] | 5 |
| 4 | 倒V形 | 中间多，两端少 | edge:[5,8], center:[12,16] | 5 |
| 5 | 阶梯递增 | 分 n 组，组间递增 | groups:[2,8], ch:[6,15] | 5 |
| 6 | 分组非均匀 | 少数大 slice + 多数小 slice | n_large:[2,8], large_ch:[14,20] | 5 |
| 7 | 自由搜索 | 4 段式，完全由 optuna 决定 | seg_ch:[5,18] | 5 |

共 8×5 = 40 个训练任务。预计耗时约半周。

### 搜索框架设计（参考 SoLAR）

| 特性 | 实现方式 |
|------|---------|
| 搜索引擎 | optuna (search_slice_distribution.py) |
| 并行方式 | 8卡×8子空间，CUDA_VISIBLE_DEVICES + --subspace_id |
| 采样器 | TPESampler (seed=42+subspace_id) |
| 自动重启 | while true + EXIT_CODE 检查，失败后 5s 重试 |
| 资源占位 | CUDA_VISIBLE_DEVICES 映射 |
| 结果存储 | sqlite db + JSON (results_subspace*.json) |

### 核心对比

- 均匀 (10×32) vs 各子空间最优配置
- 递增 vs 递减：信息量从高频到低频的分布规律
- V 形 vs 倒V形：边缘 slice vs 中间 slice 哪个更需要大通道
- 自由搜索能否找到超越手工设计的方案

---

## SwanLab / WandB 日志

| 项目 | 值 |
|------|-----|
| WandB Project | `20260416_Exp2_SliceSearch` |
| SwanLab | `--use_swanlab true`（在 search_slice_distribution.py 内部传入） |
| 运行名称格式 | 由搜索引擎自动命名，含 subspace_id 和 trial_id |

---

## 实验指令

启动脚本: `/mnt/data/zhanghaotian/runspace_para_exp2/run_exp2_slice_search.sh`
搜索引擎: `search_slice_distribution.py`

```bash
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

DATA_PATH='/mnt/data/zhanghaotian/researchdata'
WANDB_PROJECT='20260416_Exp2_SliceSearch'
N_TRIALS=5
RESTART_DELAY=5

# 通用搜索参数
SEARCH_COMMON="--data_path $DATA_PATH \
  --wandb_project $WANDB_PROJECT \
  --epochs 1200 --batch_size 16 \
  --warmup_steps 120 --con_decay_epoch 540 --eval_epoch 800 \
  --n_trials $N_TRIALS \
  --base_model_path ./slice_search_models \
  --log_dir ./slice_search_logs \
  --delete_model_after"

# GPU 资源占位函数 (参考 SoLAR)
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
    for pid in "${SEARCH_PIDS[@]}"; do
        if [[ -n "$pid" ]] && ps -p "$pid" > /dev/null 2>&1; then
            kill "$pid" 2>/dev/null
        fi
    done
    exit 0
}
trap on_interrupt SIGINT SIGTERM

# 启动 8 个子空间搜索 (每个 GPU 一个子空间)
SEARCH_PIDS=()

for SUBSPACE_ID in 0 1 2 3 4 5 6 7; do
    GPU_ID=$SUBSPACE_ID

    echo ""
    echo "╔═══════════════════════════════════════╗"
    echo "║ 启动子空间 $SUBSPACE_ID (GPU $GPU_ID)         ║"
    echo "╚═══════════════════════════════════════╝"

    # 每个子空间用 while true 包裹, 失败自动重启
    (
        RUN_COUNT=0
        while true; do
            RUN_COUNT=$((RUN_COUNT + 1))
            echo "[$(date)] 子空间 $SUBSPACE_ID - 第 ${RUN_COUNT} 次启动"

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
```

---

## 实验结果及分析

### 各子空间最佳结果

| 子空间 | 策略 | 最佳 PSNR | 最佳切片配置 |
|--------|------|----------|------------|
| 0 (均匀扰动) | | | |
| 1 (递增) | | | |
| 2 (递减) | | | |
| 3 (V形) | | | |
| 4 (倒V) | | | |
| 5 (阶梯) | | | |
| 6 (分组) | | | |
| 7 (自由) | | | |

### 最优配置 vs 均匀分配

（待填写）

### 结论

（待填写）
