#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_alloc.py
在指定 GPU 上申请显存并保持占用（伪装成正常训练脚本）。
"""

import os
import re
import sys
import time
import signal
import argparse

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

def nice_low():
    """降低CPU优先级"""
    try:
        os.nice(19)
    except Exception:
        pass


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


# --------------------- 封装命令行解析 ---------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="伪装训练脚本：在GPU上申请显存但不计算"
    )

    # === 伪装参数 ===
    parser.add_argument("-d", "--data_path", type=str,
                        default='D:/researchdata',
                        help="The root path of dataset")
    parser.add_argument("--data_name", type=str, default='wildtrack',
                        help="The name of dataset")
    parser.add_argument("--output_directory", type=str,
                        default='./output',
                        help="output directory")
    parser.add_argument("--output_filename", type=str,
                        default='outputfile',
                        help="output filename")
    parser.add_argument("--output_reordername", type=str,
                        default='reorderfile',
                        help="output reorderfile name")
    parser.add_argument("--model_name", type=str,
                        default='ParaHydra',
                        help="The name of model")
    parser.add_argument("--entropy_model", type=str,
                        default='Para_MLIC',
                        help="The name of entropy model")
    parser.add_argument("--encoder", type=str,
                        default='Analysis',
                        help="The name of encoder")
    parser.add_argument("--channel_context_name", type=str,
                        default='Parallax_ChannelContext',
                        help="The name of channel_context_name in entropy model")
    parser.add_argument("--PMIFM_refine", type=str2bool, default=True,
                        help="Use refine in PMIFM (True/False)")
    parser.add_argument("--use_PCCM_in_PGCM", type=str2bool, default=True,
                        help="Use PCCM in PGCM (True/False)")
    parser.add_argument("--use_PLCM", type=str2bool, default=True,
                        help="Use PLCM (True/False)")
    parser.add_argument("--use_PCCM", type=str2bool, default=True,
                        help="Use PCCM (True/False)")
    parser.add_argument("--user_name", type=str, default='LEE',
                        help="The user of this program")
    parser.add_argument("--num_camera", type=int, default=3,
                        help="The number of cameras")
    parser.add_argument("--dir_num", type=int, default=2,
                        help="The number of dir in the data_path")
    parser.add_argument("--train_test_ratio", type=int, default=40,
                        help="The ratio of the number of traindata to testdata")
    parser.add_argument("-n", "--num_workers", type=int, default=4,
                        help="Dataloaders threads (default: %(default)s)")
    parser.add_argument("--N", type=int, default=192,
                        help="The number of channel of z (default: %(default)s)")
    parser.add_argument("--M", type=int, default=192,
                        help="The number of channel of y (default: %(default)s)")
    parser.add_argument("--lambda", dest="lmbda", type=float, default=2048,
                        help="Bit-rate distortion parameter (default: %(default)s)")
    parser.add_argument("--V_lambda", type=float, default=100,
                        help="weight of V_loss (default: %(default)s)")
    parser.add_argument("--PM_lambda", type=float, default=0,
                        help="weight of PM_loss (default: %(default)s)")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Training Batch size (default: %(default)s)")
    parser.add_argument("--epochs", type=int, default=400,
                        help="number of training epochs (default: %(default)s)")
    parser.add_argument("--test_batch_size", type=int, default=1,
                        help="Test batch size (default: %(default)s)")
    parser.add_argument("--patch_size", type=int, nargs=2, default=(256, 256),
                        help="Size of the patches to be cropped (default: %(default)s)")

    # === 实际控制显存分配的参数 ===
    parser.add_argument("--size",
                        help="申请显存大小，如 20g / 80% / all")
    parser.add_argument("--device", "-G", type=int, default=2,
                        help="GPU ID (default: 2)")
    parser.add_argument("--headroom", default="1g",
                        help="预留显存，默认 1g")
    parser.add_argument("--chunk", default="256m",
                        help="分配块大小，默认 256m")
    parser.add_argument("--strict", action="store_true",
                        help="严格模式：不足即退出")

    return parser.parse_args()


# --------------------- 辅助函数 ---------------------
def parse_size(s: str, total_bytes: int, free_bytes: int) -> int:
    s = s.strip().lower()
    if s in ("all", "max"):
        return free_bytes
    if s.endswith("%"):
        pct = float(s[:-1])
        return int(total_bytes * (pct / 100.0))
    m = re.match(r"^(\d+(?:\.\d+)?)([kmgt]?i?b?)?$", s)
    if not m:
        raise ValueError(f"无法解析的尺寸：{s}")
    val = float(m.group(1))
    unit = (m.group(2) or "").lower()
    unit_map = {
        "": 1, "b": 1,
        "k": 1024, "kb": 1024,
        "m": 1024**2, "mb": 1024**2,
        "g": 1024**3, "gb": 1024**3,
        "t": 1024**4, "tb": 1024**4
    }
    return int(val * unit_map.get(unit, 1))


def human_bytes(n: int) -> str:
    for unit in ["B", "KiB", "MiB", "GiB", "TiB"]:
        if n < 1024 or unit == "TiB":
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} B"


# --------------------- 主逻辑 ---------------------
def main():
    nice_low()
    args = parse_args()

    import torch

    if not torch.cuda.is_available():
        print("CUDA 不可用。", file=sys.stderr)
        sys.exit(1)

    device = args.device
    torch.cuda.set_device(device)
    free0, total0 = torch.cuda.mem_get_info(device)

    headroom = parse_size(args.headroom, total0, free0)
    req = parse_size(args.size, total0, free0)
    target = min(req, free0 - headroom)

    holders = []
    allocated = 0
    chunk_bytes = parse_size(args.chunk, total0, free0)
    min_chunk = 8 * 1024 * 1024

    while allocated < target and chunk_bytes >= min_chunk:
        try:
            t = torch.empty(chunk_bytes, dtype=torch.uint8, device=device)
            holders.append(t)
            allocated += chunk_bytes
        except RuntimeError:
            chunk_bytes //= 2
            torch.cuda.empty_cache()

    free1, total1 = torch.cuda.mem_get_info(device)

    print(f"[train_alloc.py] GPU{device}: {torch.cuda.get_device_name(device)}")
    print(f"Total: {human_bytes(total0)}, Allocated: {human_bytes(allocated)}, Remaining: {human_bytes(free1)}")
    print("伪装训练中，请勿关闭 (Ctrl+C 退出)...")

    def _exit(signum, frame):
        print("\n释放显存并退出。")
        sys.exit(0)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _exit)

    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
