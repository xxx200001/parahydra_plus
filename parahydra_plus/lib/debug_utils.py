"""
Debug utilities for diagnosing training failures with high slice counts (e.g., 32 slices).

Usage:
    在训练脚本中添加 --debug_slices True 参数来启用 debug 模式。
    Debug 信息会同时打印到控制台和保存到 debug_slices.log 文件中。

监控内容：
    1. 每个 slice 的前向传播中间值统计（mean, std, min, max, NaN/Inf 比例）
    2. 每个 slice 的 likelihood 分布
    3. 每个 slice 的 bpp 贡献
    4. 反向传播后每个模块的梯度范数
    5. 每个 slice 的 scales/means 统计（entropy parameters 输出）
    6. loss 各项分解
"""

import torch
import torch.nn as nn
import math
import os
from datetime import datetime


class SliceDebugger:
    """用于收集和报告 32 片训练 debug 信息的工具类。"""
    
    def __init__(self, log_dir=None, enabled=True, verbose_level=1):
        """
        Args:
            log_dir: 日志保存路径，默认 None 时打印到标准输出
            enabled: 是否启用 debug
            verbose_level: 
                0 = 仅在检测到异常时打印
                1 = 每个 epoch 打印摘要
                2 = 每个 batch 打印详细信息
        """
        self.enabled = enabled
        self.verbose_level = verbose_level
        self.log_file = None
        self.slice_stats_history = []
        self.batch_count = 0
        self.anomaly_count = 0
        
        if log_dir and enabled:
            os.makedirs(log_dir, exist_ok=True)
            log_path = os.path.join(log_dir, f'debug_slices_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
            self.log_file = open(log_path, 'a', encoding='utf-8')
            self._log(f"[SliceDebugger] 日志文件: {log_path}")
    
    def _log(self, msg):
        """写日志到文件和控制台。"""
        print(msg)
        if self.log_file:
            self.log_file.write(msg + '\n')
            self.log_file.flush()
    
    def close(self):
        if self.log_file:
            self.log_file.close()
    
    @staticmethod
    def tensor_stats(t, name="tensor"):
        """返回张量的统计信息字典。"""
        if t is None:
            return {"name": name, "status": "None"}
        
        with torch.no_grad():
            stats = {
                "name": name,
                "shape": list(t.shape),
                "dtype": str(t.dtype),
                "device": str(t.device),
                "mean": t.mean().item(),
                "std": t.std().item() if t.numel() > 1 else 0.0,
                "min": t.min().item(),
                "max": t.max().item(),
                "abs_mean": t.abs().mean().item(),
                "nan_count": torch.isnan(t).sum().item(),
                "inf_count": torch.isinf(t).sum().item(),
                "zero_ratio": (t == 0).float().mean().item(),
                "numel": t.numel(),
            }
            # 计算异常比例
            stats["nan_ratio"] = stats["nan_count"] / max(stats["numel"], 1)
            stats["inf_ratio"] = stats["inf_count"] / max(stats["numel"], 1)
            stats["has_anomaly"] = stats["nan_count"] > 0 or stats["inf_count"] > 0
        return stats
    
    def _format_stats(self, stats):
        """格式化统计信息为可读字符串。"""
        if stats.get("status") == "None":
            return f"  {stats['name']}: None"
        
        anomaly_flag = " ⚠️ ANOMALY!" if stats["has_anomaly"] else ""
        return (
            f"  {stats['name']}: shape={stats['shape']}, "
            f"mean={stats['mean']:.6f}, std={stats['std']:.6f}, "
            f"min={stats['min']:.6f}, max={stats['max']:.6f}, "
            f"abs_mean={stats['abs_mean']:.6f}, "
            f"zero%={stats['zero_ratio']*100:.1f}%, "
            f"nan={stats['nan_count']}, inf={stats['inf_count']}"
            f"{anomaly_flag}"
        )
    
    def check_forward_slice(self, idx, slice_num, y_slice, slice_anchor, slice_nonanchor,
                            scales_anchor, means_anchor, scales_nonanchor, means_nonanchor,
                            y_hat_slice, y_slice_likelihoods, local_ctx, channel_ctx=None,
                            epoch=None, batch_idx=None):
        """
        在 MLIC_our.forward 的每个 slice 处理完后调用。
        
        监控项：
        - y_slice: 当前 slice 的原始值
        - slice_anchor / slice_nonanchor: ckbd 分割后的锚/非锚
        - scales_anchor / means_anchor / scales_nonanchor / means_nonanchor: 熵参数
        - y_hat_slice: 当前 slice 的重建值
        - y_slice_likelihoods: 当前 slice 的似然值
        - local_ctx: 局部上下文
        - channel_ctx: 通道上下文（idx > 0 时）
        """
        if not self.enabled:
            return
        
        all_stats = {
            "y_slice": self.tensor_stats(y_slice, f"slice[{idx}].y_slice"),
            "anchor": self.tensor_stats(slice_anchor, f"slice[{idx}].anchor"),
            "nonanchor": self.tensor_stats(slice_nonanchor, f"slice[{idx}].nonanchor"),
            "scales_a": self.tensor_stats(scales_anchor, f"slice[{idx}].scales_anchor"),
            "means_a": self.tensor_stats(means_anchor, f"slice[{idx}].means_anchor"),
            "scales_na": self.tensor_stats(scales_nonanchor, f"slice[{idx}].scales_nonanchor"),
            "means_na": self.tensor_stats(means_nonanchor, f"slice[{idx}].means_nonanchor"),
            "y_hat": self.tensor_stats(y_hat_slice, f"slice[{idx}].y_hat"),
            "likelihoods": self.tensor_stats(y_slice_likelihoods, f"slice[{idx}].likelihoods"),
            "local_ctx": self.tensor_stats(local_ctx, f"slice[{idx}].local_ctx"),
        }
        if channel_ctx is not None:
            all_stats["channel_ctx"] = self.tensor_stats(channel_ctx, f"slice[{idx}].channel_ctx")
        
        # 检测是否有异常
        has_anomaly = any(s.get("has_anomaly", False) for s in all_stats.values())
        
        # scales 接近 0 的问题（会导致 likelihood 计算中的数值问题）
        scales_near_zero = False
        if all_stats["scales_a"].get("min", 1.0) < 1e-7 or all_stats["scales_na"].get("min", 1.0) < 1e-7:
            scales_near_zero = True
            has_anomaly = True
        
        # likelihood 极小值问题（可能导致 bpp 爆炸）
        likelihood_issue = False
        if all_stats["likelihoods"].get("min", 1.0) < 1e-9:
            likelihood_issue = True
        
        if has_anomaly:
            self.anomaly_count += 1
        
        # 根据 verbose_level 决定是否输出
        should_print = (
            (self.verbose_level >= 2) or
            (self.verbose_level >= 1 and (idx == 0 or idx == slice_num - 1)) or
            has_anomaly
        )
        
        if should_print:
            header = f"[DEBUG] Epoch={epoch}, Batch={batch_idx}, Slice {idx}/{slice_num}"
            if has_anomaly:
                header += " ⚠️ ANOMALY DETECTED!"
            self._log(header)
            
            for key, stats in all_stats.items():
                line = self._format_stats(stats)
                # 仅在异常或 verbose 时打印每个统计
                if stats.get("has_anomaly", False) or self.verbose_level >= 2:
                    self._log(line)
            
            if scales_near_zero:
                self._log(f"  ⚠️ WARNING: scales 接近零! scales_anchor.min={all_stats['scales_a']['min']:.2e}, "
                         f"scales_nonanchor.min={all_stats['scales_na']['min']:.2e}")
                self._log(f"     → 这会导致 GaussianConditional 中的数值不稳定")
            
            if likelihood_issue:
                self._log(f"  ⚠️ WARNING: likelihoods 极小值! min={all_stats['likelihoods']['min']:.2e}")
                self._log(f"     → log(likelihood) 可能产生极大的 bpp loss")
        
        # 缓存统计用于 epoch 结束汇总
        self.slice_stats_history.append({
            "epoch": epoch,
            "batch": batch_idx,
            "slice_idx": idx,
            "has_anomaly": has_anomaly,
            "scales_near_zero": scales_near_zero,
            "likelihood_issue": likelihood_issue,
            "y_hat_mean": all_stats["y_hat"]["mean"] if "mean" in all_stats["y_hat"] else None,
            "y_hat_std": all_stats["y_hat"]["std"] if "std" in all_stats["y_hat"] else None,
            "scales_a_min": all_stats["scales_a"].get("min"),
            "scales_na_min": all_stats["scales_na"].get("min"),
            "likelihood_min": all_stats["likelihoods"].get("min"),
        })
    
    def check_loss_components(self, out_criterion, epoch, batch_idx, num_camera):
        """检查 loss 各项的数值是否正常。"""
        if not self.enabled:
            return
            
        self._log(f"\n[DEBUG-LOSS] Epoch={epoch}, Batch={batch_idx}")
        
        # 总 loss
        loss_val = out_criterion["loss"].item()
        bpp_val = out_criterion["bpp_loss"].item() if isinstance(out_criterion["bpp_loss"], torch.Tensor) else out_criterion["bpp_loss"]
        
        self._log(f"  total_loss={loss_val:.6f}, bpp_loss={bpp_val:.6f}")
        
        if not math.isfinite(loss_val):
            self._log(f"  ⚠️ CRITICAL: loss 不是有限值! loss={loss_val}")
        
        if bpp_val > 100:
            self._log(f"  ⚠️ WARNING: bpp_loss 异常大 ({bpp_val:.4f})，可能有 likelihood 数值问题")
        
        # 逐视点 bpp
        for i in range(num_camera):
            key = f"bpp{i}"
            if key in out_criterion:
                bpp_i = out_criterion[key].item() if isinstance(out_criterion[key], torch.Tensor) else out_criterion[key]
                self._log(f"  camera_{i}: bpp={bpp_i:.6f}")
        
        # MSE / MS-SSIM
        for key in ["mse_loss", "ms_ssim_loss", "psnr", "ms_db"]:
            if key in out_criterion:
                val = out_criterion[key]
                if isinstance(val, torch.Tensor):
                    val = val.item()
                self._log(f"  {key}={val:.6f}")
    
    def check_gradient_per_module(self, model, epoch, batch_idx):
        """检查每个子模块的梯度范数，定位梯度消失/爆炸的具体位置。"""
        if not self.enabled:
            return
        
        self._log(f"\n[DEBUG-GRAD] Epoch={epoch}, Batch={batch_idx}")
        
        # 关注的模块前缀
        module_groups = {}
        
        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            
            grad_norm = param.grad.data.norm(2).item()
            has_nan = torch.isnan(param.grad).any().item()
            has_inf = torch.isinf(param.grad).any().item()
            
            # 按模块分组
            parts = name.split('.')
            if len(parts) >= 3:
                # e.g., entropy_model.local_context.0.qkv_proj.weight
                group = '.'.join(parts[:3])
            else:
                group = '.'.join(parts[:2]) if len(parts) >= 2 else parts[0]
            
            if group not in module_groups:
                module_groups[group] = {
                    "total_norm": 0.0,
                    "param_count": 0,
                    "max_norm": 0.0,
                    "max_norm_param": "",
                    "has_nan": False,
                    "has_inf": False,
                }
            
            module_groups[group]["total_norm"] += grad_norm ** 2
            module_groups[group]["param_count"] += 1
            module_groups[group]["has_nan"] = module_groups[group]["has_nan"] or has_nan
            module_groups[group]["has_inf"] = module_groups[group]["has_inf"] or has_inf
            if grad_norm > module_groups[group]["max_norm"]:
                module_groups[group]["max_norm"] = grad_norm
                module_groups[group]["max_norm_param"] = name
        
        # 排序并报告
        sorted_groups = sorted(module_groups.items(), key=lambda x: x[1]["total_norm"], reverse=True)
        
        self._log(f"  {'Module':<60} {'L2 Norm':>12} {'Max Param Norm':>15} {'#Params':>8} {'Anomaly':>8}")
        self._log(f"  {'-'*60} {'-'*12} {'-'*15} {'-'*8} {'-'*8}")
        
        for group_name, info in sorted_groups[:30]:  # 只显示 top 30
            total = info["total_norm"] ** 0.5
            anomaly = ""
            if info["has_nan"]:
                anomaly += "NaN "
            if info["has_inf"]:
                anomaly += "Inf "
            if total > 100:
                anomaly += "HUGE "
            elif total < 1e-8 and info["param_count"] > 0:
                anomaly += "VANISH "
            
            self._log(f"  {group_name:<60} {total:>12.6f} {info['max_norm']:>15.6f} {info['param_count']:>8} {anomaly:>8}")
        
        # 特别关注 entropy_model 中按 slice 索引的模块
        self._log(f"\n  --- 按 slice 索引的梯度分布 ---")
        slice_modules = ['local_context', 'channel_context', 'entropy_parameters_anchor', 
                        'entropy_parameters_nonanchor', 'lrp_anchor', 'lrp_nonanchor']
        
        for mod_name in slice_modules:
            norms_per_idx = {}
            for name, param in model.named_parameters():
                if param.grad is None:
                    continue
                if mod_name in name:
                    # 提取 slice index
                    parts = name.split('.')
                    for j, p in enumerate(parts):
                        if p == mod_name and j + 1 < len(parts):
                            try:
                                idx = int(parts[j + 1])
                                if idx not in norms_per_idx:
                                    norms_per_idx[idx] = 0.0
                                norms_per_idx[idx] += param.grad.data.norm(2).item() ** 2
                            except ValueError:
                                pass
            
            if norms_per_idx:
                self._log(f"  {mod_name}:")
                for idx in sorted(norms_per_idx.keys()):
                    norm = norms_per_idx[idx] ** 0.5
                    flag = " ⚠️" if norm > 50 or norm < 1e-8 else ""
                    self._log(f"    [{idx:>2}]: grad_norm={norm:.6f}{flag}")
    
    def check_model_params(self, model, epoch, batch_idx):
        """检查模型参数本身是否有异常（NaN/Inf in weights）。"""
        if not self.enabled:
            return
        
        anomalies = []
        for name, param in model.named_parameters():
            if torch.isnan(param).any():
                anomalies.append(f"  ⚠️ NaN in param: {name}")
            if torch.isinf(param).any():
                anomalies.append(f"  ⚠️ Inf in param: {name}")
        
        if anomalies:
            self._log(f"\n[DEBUG-PARAMS] Epoch={epoch}, Batch={batch_idx}: {len(anomalies)} 个参数异常!")
            for a in anomalies:
                self._log(a)
    
    def epoch_summary(self, epoch):
        """Epoch 结束时打印该 epoch 的汇总信息。"""
        if not self.enabled:
            return
        
        epoch_stats = [s for s in self.slice_stats_history if s["epoch"] == epoch]
        if not epoch_stats:
            return
        
        total_batches = len(set(s["batch"] for s in epoch_stats))
        anomaly_batches = len(set(s["batch"] for s in epoch_stats if s["has_anomaly"]))
        
        self._log(f"\n{'='*80}")
        self._log(f"[DEBUG-SUMMARY] Epoch {epoch}")
        self._log(f"  总 batch 数: {total_batches}")
        self._log(f"  异常 batch 数: {anomaly_batches}")
        self._log(f"  异常 slice 事件总数: {sum(1 for s in epoch_stats if s['has_anomaly'])}")
        
        # 按 slice_idx 汇总
        slice_indices = sorted(set(s["slice_idx"] for s in epoch_stats))
        self._log(f"\n  --- 每个 Slice 的统计汇总 ---")
        self._log(f"  {'Slice':>6} {'Anomaly%':>10} {'ScalesNearZero%':>16} {'LikehoodIssue%':>16} "
                  f"{'y_hat_mean':>12} {'y_hat_std':>12} {'scales_a_min':>14} {'lkh_min':>12}")
        
        for idx in slice_indices:
            idx_stats = [s for s in epoch_stats if s["slice_idx"] == idx]
            n = len(idx_stats)
            anomaly_pct = sum(1 for s in idx_stats if s["has_anomaly"]) / n * 100
            snz_pct = sum(1 for s in idx_stats if s["scales_near_zero"]) / n * 100
            li_pct = sum(1 for s in idx_stats if s["likelihood_issue"]) / n * 100
            
            y_hat_means = [s["y_hat_mean"] for s in idx_stats if s["y_hat_mean"] is not None]
            y_hat_stds = [s["y_hat_std"] for s in idx_stats if s["y_hat_std"] is not None]
            sa_mins = [s["scales_a_min"] for s in idx_stats if s["scales_a_min"] is not None]
            lkh_mins = [s["likelihood_min"] for s in idx_stats if s["likelihood_min"] is not None]
            
            avg_yhat_mean = sum(y_hat_means) / len(y_hat_means) if y_hat_means else float('nan')
            avg_yhat_std = sum(y_hat_stds) / len(y_hat_stds) if y_hat_stds else float('nan')
            min_sa = min(sa_mins) if sa_mins else float('nan')
            min_lkh = min(lkh_mins) if lkh_mins else float('nan')
            
            self._log(f"  {idx:>6} {anomaly_pct:>9.1f}% {snz_pct:>15.1f}% {li_pct:>15.1f}% "
                      f"{avg_yhat_mean:>12.6f} {avg_yhat_std:>12.6f} {min_sa:>14.2e} {min_lkh:>12.2e}")
        
        self._log(f"{'='*80}\n")
        
        # 清空历史（节省内存）
        self.slice_stats_history = [s for s in self.slice_stats_history if s["epoch"] != epoch]
    
    def reset(self):
        """重置统计信息。"""
        self.slice_stats_history = []
        self.batch_count = 0
        self.anomaly_count = 0


# ─── 全局单例 ───────────────────────────────────────────────────────────────────
_debugger = None

def get_debugger():
    """获取全局 SliceDebugger 实例。"""
    global _debugger
    return _debugger

def init_debugger(log_dir=None, enabled=True, verbose_level=1):
    """初始化全局 SliceDebugger。"""
    global _debugger
    _debugger = SliceDebugger(log_dir=log_dir, enabled=enabled, verbose_level=verbose_level)
    return _debugger
