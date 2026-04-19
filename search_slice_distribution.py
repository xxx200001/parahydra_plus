"""
实验 2: 非均匀通道切片搜索 (参考 SoLAR 的 optuna 搜索框架)

搜索目标: 32 个切片的非均匀通道分配方式
搜索约束: sum(slice_sizes) == 320, len(slice_sizes) == 32
搜索方式: 8 个子空间 × 每子空间 4~5 个配置 (optuna TPESampler)

使用方式:
    CUDA_VISIBLE_DEVICES=0 python search_slice_distribution.py --subspace_id 0
    CUDA_VISIBLE_DEVICES=1 python search_slice_distribution.py --subspace_id 1
    ...依此类推

每个子空间有不同的搜索策略:
    - subspace 0: 均匀扰动 (在均匀分配 10×32 附近搜索)
    - subspace 1: 递增模式 (前少后多)
    - subspace 2: 递减模式 (前多后少)
    - subspace 3: V 形 (两端多中间少)
    - subspace 4: 倒V形 (中间多两端少)
    - subspace 5: 阶梯递增
    - subspace 6: 分组非均匀 (few大 + many小)
    - subspace 7: 自由搜索 (完全由 optuna 决定)
"""

import argparse
import os
import subprocess
import json
import time
from pathlib import Path

try:
    import optuna
except ImportError:
    print("请先安装 optuna: pip install optuna")
    exit(1)


# ═══════════════════════════════════════════════════════════════════════════
# 子空间定义: 每个子空间有不同的搜索策略
# ═══════════════════════════════════════════════════════════════════════════

def generate_slice_sizes_subspace0(trial):
    """均匀扰动: 在均匀分配 10×32 附近做小幅扰动"""
    # 生成 32 个在 [7, 13] 范围内的值, 然后调整使 sum=320
    base = 10
    perturbation = trial.suggest_int("perturbation_range", 1, 3)  # 扰动幅度
    slices = []
    for i in range(32):
        s = trial.suggest_int(f"s{i}", base - perturbation, base + perturbation)
        slices.append(s)
    return _normalize_to_sum(slices, 320)


def generate_slice_sizes_subspace1(trial):
    """递增模式: 前面 slice 少通道, 后面多通道"""
    start = trial.suggest_int("start_ch", 5, 8)   # 第一个 slice 的通道数
    end = trial.suggest_int("end_ch", 12, 16)      # 最后一个 slice 的通道数
    slices = [int(start + (end - start) * i / 31) for i in range(32)]
    return _normalize_to_sum(slices, 320)


def generate_slice_sizes_subspace2(trial):
    """递减模式: 前面 slice 多通道, 后面少通道"""
    start = trial.suggest_int("start_ch", 12, 16)
    end = trial.suggest_int("end_ch", 5, 8)
    slices = [int(start + (end - start) * i / 31) for i in range(32)]
    return _normalize_to_sum(slices, 320)


def generate_slice_sizes_subspace3(trial):
    """V 形: 两端多, 中间少"""
    edge = trial.suggest_int("edge_ch", 12, 16)
    center = trial.suggest_int("center_ch", 5, 8)
    slices = []
    for i in range(32):
        # V 形: 离中心越远, 通道越多
        dist = abs(i - 15.5) / 15.5  # [0, 1]
        s = int(center + (edge - center) * dist)
        slices.append(s)
    return _normalize_to_sum(slices, 320)


def generate_slice_sizes_subspace4(trial):
    """倒V形: 中间多, 两端少"""
    edge = trial.suggest_int("edge_ch", 5, 8)
    center = trial.suggest_int("center_ch", 12, 16)
    slices = []
    for i in range(32):
        dist = abs(i - 15.5) / 15.5
        s = int(center - (center - edge) * dist)
        slices.append(s)
    return _normalize_to_sum(slices, 320)


def generate_slice_sizes_subspace5(trial):
    """阶梯递增: 分 n_groups 组, 每组内均匀, 组间递增"""
    n_groups = trial.suggest_int("n_groups", 2, 8)
    group_size = 32 // n_groups
    remainder = 32 % n_groups

    # 每组的通道数递增
    min_ch = trial.suggest_int("min_group_ch", 6, 9)
    max_ch = trial.suggest_int("max_group_ch", 11, 15)

    slices = []
    for g in range(n_groups):
        ch = int(min_ch + (max_ch - min_ch) * g / max(n_groups - 1, 1))
        count = group_size + (1 if g < remainder else 0)
        slices.extend([ch] * count)

    return _normalize_to_sum(slices, 320)


def generate_slice_sizes_subspace6(trial):
    """分组非均匀: 少数大 slice + 多数小 slice"""
    n_large = trial.suggest_int("n_large", 2, 8)  # 大 slice 的数量
    large_ch = trial.suggest_int("large_ch", 14, 20)  # 大 slice 的通道数
    n_small = 32 - n_large

    # 小 slice 均分剩余通道
    remaining = 320 - n_large * large_ch
    if remaining <= 0 or remaining < n_small:
        # 无效配置, 返回均匀分配
        return [10] * 32

    small_ch = remaining // n_small
    extra = remaining % n_small

    slices = [large_ch] * n_large
    slices.extend([small_ch + (1 if i < extra else 0) for i in range(n_small)])
    return slices


def generate_slice_sizes_subspace7(trial):
    """自由搜索: 完全由 optuna 决定 (4 段式)"""
    # 分 4 段, 每段 8 个 slice, 每段内均匀
    seg_sizes = []
    for seg in range(4):
        ch = trial.suggest_int(f"seg{seg}_ch", 5, 18)
        seg_sizes.append(ch)

    slices = []
    for seg in range(4):
        slices.extend([seg_sizes[seg]] * 8)

    return _normalize_to_sum(slices, 320)


SUBSPACE_GENERATORS = {
    0: generate_slice_sizes_subspace0,
    1: generate_slice_sizes_subspace1,
    2: generate_slice_sizes_subspace2,
    3: generate_slice_sizes_subspace3,
    4: generate_slice_sizes_subspace4,
    5: generate_slice_sizes_subspace5,
    6: generate_slice_sizes_subspace6,
    7: generate_slice_sizes_subspace7,
}


def _normalize_to_sum(slices, target_sum):
    """调整 slice 列表使其和恰好等于 target_sum, 每个值 >= 1"""
    slices = [max(1, s) for s in slices]
    current_sum = sum(slices)
    diff = target_sum - current_sum

    # 逐个调整差值
    idx = 0
    while diff != 0:
        if diff > 0:
            slices[idx % len(slices)] += 1
            diff -= 1
        else:
            if slices[idx % len(slices)] > 1:
                slices[idx % len(slices)] -= 1
                diff += 1
        idx += 1
        if idx > len(slices) * 100:  # 防止死循环
            break

    assert sum(slices) == target_sum, f"Normalization failed: sum={sum(slices)}, target={target_sum}"
    return slices


# ═══════════════════════════════════════════════════════════════════════════
# 训练目标函数
# ═══════════════════════════════════════════════════════════════════════════

def objective(trial, args):
    """Optuna 目标函数: 生成 slice 配置 → 训练 → 返回 metric"""

    # 1. 生成 slice 配置
    generator = SUBSPACE_GENERATORS[args.subspace_id]
    slice_sizes = generator(trial)

    slice_str = " ".join(str(s) for s in slice_sizes)
    print(f"\n{'='*60}")
    print(f"Trial {trial.number} | Subspace {args.subspace_id}")
    print(f"Slice sizes: {slice_sizes}")
    print(f"Sum: {sum(slice_sizes)}, Count: {len(slice_sizes)}")
    print(f"{'='*60}\n")

    # 2. 构建训练命令
    run_name = f"search_sub{args.subspace_id}_trial{trial.number}"
    ckpt_dir = os.path.join(args.base_model_path, run_name)

    cmd = [
        "python", "-m", "parahydra_plus.train",
        "--epochs", str(args.epochs),
        "--cuda",
        "--num_camera", "3", "--dir_num", "3", "--use_reorder",
        "--batch_size", str(args.batch_size),
        "--data_path", args.data_path,
        "--data_name", "wildtrack",
        "--test_batch_size", "1",
        "--user_name", "zht",
        "--learning_rate", "5e-4",
        "--con_decay_epoch", str(args.con_decay_epoch),
        "--lr_decay_factor", "0.5",
        "--warmup_steps", str(args.warmup_steps),
        "--lambda", "4096",
        "--model_name", "ParaHydra_plus",
        "--use_swanlab", "true",
        "--use_eval", "true",
        "--eval_epoch", str(args.eval_epoch),
        "--decay_strategy", "step",
        "--num_workers", "8",
        "--wandb_project", args.wandb_project,
        "--use_tqdm", "false",
        "--save",
        "--entropy_model", "MLIC_parallel",
        "--local_context", "SpatialChannelLocalContext",
        "--enable_spatial_map", "False",
        "--N", "192", "--M", "320",
        "--gradient_type", "maxnorm", "--clip_max_norm", "1",
        "--GPU_ID", "0",  # CUDA_VISIBLE_DEVICES 已映射
        "--ckpt_save_dir", ckpt_dir,
        "--wandb_displayname", run_name,
        "--output_reordername", run_name,
        "--slice_sizes",
    ] + [str(s) for s in slice_sizes]

    # 3. 执行训练
    log_file = os.path.join(args.log_dir, f"{run_name}.log")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    print(f"Training log: {log_file}")
    with open(log_file, "w") as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)

    if result.returncode != 0:
        print(f"Trial {trial.number} failed with return code {result.returncode}")
        raise optuna.TrialPruned()

    # 4. 从日志中提取最终 PSNR (需要根据你的输出格式调整)
    psnr = _extract_best_psnr(log_file)
    if psnr is None:
        raise optuna.TrialPruned()

    # 5. 保存 trial 结果
    trial.set_user_attr("slice_sizes", slice_sizes)
    trial.set_user_attr("psnr", psnr)

    print(f"Trial {trial.number} finished: PSNR={psnr:.4f}")
    return psnr  # optuna maximize


def _extract_best_psnr(log_file):
    """从训练日志中提取最佳 PSNR 值"""
    best_psnr = None
    try:
        with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                # 根据你的日志格式调整匹配规则
                if "psnr" in line.lower() and "best" in line.lower():
                    # 尝试提取数值
                    import re
                    matches = re.findall(r"psnr[:\s]*([0-9]+\.?[0-9]*)", line, re.IGNORECASE)
                    if matches:
                        val = float(matches[-1])
                        if best_psnr is None or val > best_psnr:
                            best_psnr = val
                # 也匹配 eval 输出中的 PSNR
                if "Average" in line and "PSNR" in line:
                    import re
                    matches = re.findall(r"([0-9]+\.[0-9]+)", line)
                    if matches:
                        val = float(matches[0])
                        if best_psnr is None or val > best_psnr:
                            best_psnr = val
    except Exception as e:
        print(f"Error reading log: {e}")
    return best_psnr


# ═══════════════════════════════════════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="非均匀通道切片搜索 (参考 SoLAR)")
    parser.add_argument("--subspace_id", type=int, required=True,
                        help="子搜索空间编号 (0-7)")
    parser.add_argument("--n_trials", type=int, default=5,
                        help="每个子空间搜索的试验数")
    parser.add_argument("--data_path", type=str,
                        default="/mnt/data/zhanghaotian/researchdata")
    parser.add_argument("--base_model_path", type=str,
                        default="./slice_search_models")
    parser.add_argument("--log_dir", type=str,
                        default="./slice_search_logs")
    parser.add_argument("--wandb_project", type=str,
                        default="20260416_SliceSearch")
    parser.add_argument("--epochs", type=int, default=1200)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--warmup_steps", type=int, default=120)
    parser.add_argument("--con_decay_epoch", type=int, default=540)
    parser.add_argument("--eval_epoch", type=int, default=800)
    parser.add_argument("--delete_model_after", action="store_true",
                        help="搜索完成后删除模型文件以节省空间")

    args = parser.parse_args()

    assert 0 <= args.subspace_id <= 7, f"subspace_id 应在 0-7 之间, 实际: {args.subspace_id}"

    # 创建输出目录
    os.makedirs(args.base_model_path, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    # 创建 optuna study
    study_name = f"slice_search_subspace{args.subspace_id}"
    storage = f"sqlite:///{args.log_dir}/{study_name}.db"

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="maximize",  # 最大化 PSNR
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42 + args.subspace_id),
    )

    print(f"\n{'#'*60}")
    print(f"# 非均匀通道切片搜索")
    print(f"# 子空间: {args.subspace_id}")
    print(f"# 策略: {SUBSPACE_GENERATORS[args.subspace_id].__doc__.strip()}")
    print(f"# 试验数: {args.n_trials}")
    print(f"# Study: {study_name}")
    print(f"{'#'*60}\n")

    # 执行搜索
    study.optimize(
        lambda trial: objective(trial, args),
        n_trials=args.n_trials,
        catch=(Exception,),  # 捕获异常, 不中断搜索
    )

    # 输出最佳结果
    print(f"\n{'='*60}")
    print(f"搜索完成! 子空间 {args.subspace_id}")
    print(f"最佳试验: {study.best_trial.number}")
    print(f"最佳 PSNR: {study.best_value:.4f}")
    print(f"最佳配置: {study.best_trial.user_attrs.get('slice_sizes', 'N/A')}")
    print(f"{'='*60}")

    # 保存结果到 JSON
    results = {
        "subspace_id": args.subspace_id,
        "best_trial": study.best_trial.number,
        "best_psnr": study.best_value,
        "best_slice_sizes": study.best_trial.user_attrs.get("slice_sizes"),
        "all_trials": [
            {
                "number": t.number,
                "psnr": t.value,
                "slice_sizes": t.user_attrs.get("slice_sizes"),
                "state": str(t.state),
            }
            for t in study.trials
        ],
    }
    result_file = os.path.join(args.log_dir, f"results_subspace{args.subspace_id}.json")
    with open(result_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"结果已保存: {result_file}")


if __name__ == "__main__":
    main()
