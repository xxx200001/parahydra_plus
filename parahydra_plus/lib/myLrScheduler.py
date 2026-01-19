import types
import math
from torch import inf
from functools import wraps, partial
import warnings
import weakref
from collections import Counter
import numpy as np
import math
import warnings
from typing import Optional, Tuple

import torch
from torch.optim.optimizer import Optimizer
from torch.optim import lr_scheduler as lrs

def _set_optimizer_lr(optimizer: Optimizer, factor: float) -> None:
    """Multiply each param_group lr by factor in-place."""
    for pg in optimizer.param_groups:
        pg["lr"] = pg["lr"] * factor


def _make_warmup_scheduler(
    optimizer: Optimizer,
    warmup_strategy: str,
    warmup_steps: int,
    scale_factor: float,
    interval_size: Optional[int] = None,
    last_epoch: int = -1,
) -> Tuple[lrs.LRScheduler, float]:
    """
    Returns (warmup_scheduler, start_factor).
    - warmup_scheduler is a torch built-in scheduler (LambdaLR).
    - start_factor is the lr multiplier used at warmup start.
    """
    warmup_strategy = (warmup_strategy or "Constant").strip().lower()

    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")

    # start factor: base_lr / scale_factor  -> factor = 1/scale_factor
    # For Constant warmup, we keep lr unchanged (factor=1.0).
    if warmup_strategy == "constant":
        start_factor = 1.0
    else:
        if scale_factor <= 0:
            raise ValueError(f"scale_factor must be > 0, got {scale_factor}")
        start_factor = 1.0 / float(scale_factor)

    # No warmup stage: still return a scheduler that keeps lr unchanged
    if warmup_steps == 0:
        return lrs.LambdaLR(optimizer, lr_lambda=lambda _: 1.0, last_epoch=last_epoch), 1.0

    # We want warmup to reach factor==1.0 at epoch warmup_steps-1 (no jump at boundary).
    denom = max(1, warmup_steps - 1)

    def linear_factor(epoch: int) -> float:
        p = min(max(epoch, 0), warmup_steps - 1) / denom
        return start_factor + (1.0 - start_factor) * p

    def exp_factor(epoch: int) -> float:
        p = min(max(epoch, 0), warmup_steps - 1) / denom
        # start_factor * (1/start_factor)^p
        return start_factor * ((1.0 / start_factor) ** p)

    def sqrt_factor(epoch: int) -> float:
        p = min(max(epoch, 0), warmup_steps - 1) / denom
        return start_factor + (1.0 - start_factor) * math.sqrt(p)

    def interval_factor(epoch: int) -> float:
        # Piecewise-constant warmup: increase every interval_size steps.
        # If interval_size is None/invalid -> fallback to linear.
        if interval_size is None or interval_size <= 0:
            return linear_factor(epoch)

        epoch = min(max(epoch, 0), warmup_steps - 1)
        n_bins = max(1, math.ceil(warmup_steps / interval_size))
        # bin index in [0, n_bins-1]
        b = min(n_bins - 1, epoch // interval_size)
        if n_bins == 1:
            p = 1.0
        else:
            p = b / (n_bins - 1)
        return start_factor + (1.0 - start_factor) * p

    if warmup_strategy == "linear":
        fn = linear_factor
    elif warmup_strategy == "exponential":
        fn = exp_factor
    elif warmup_strategy == "sqrt":
        fn = sqrt_factor
    elif warmup_strategy == "interval":
        fn = interval_factor
    elif warmup_strategy == "constant":
        fn = lambda _: 1.0
    else:
        raise ValueError(
            f"Unknown warmup strategy '{warmup_strategy}'. "
            f"Supported: Linear, Constant, Exponential, Interval, Sqrt"
        )

    warmup = lrs.LambdaLR(optimizer, lr_lambda=fn, last_epoch=last_epoch)
    return warmup, start_factor


def _make_decay_scheduler(
    optimizer: Optimizer,
    decay_strategy: str,
    decay_factor: float,
    con_decay_epoch: int,
    last_epoch: int = -1,
    **kwargs,
) -> lrs.LRScheduler:
    """
    Build decay scheduler (torch built-ins only).
    - step: StepLR(step_size=con_decay_epoch, gamma=decay_factor)
    - else: cosine or cosine warm restarts (based on kwargs['restart'])
    """
    ds = (decay_strategy or "step").strip().lower()

    if con_decay_epoch <= 0:
        raise ValueError(f"con_decay_epoch must be > 0, got {con_decay_epoch}")

    if ds == "step":
        if not (0.0 < decay_factor <= 1.0):
            warnings.warn(
                f"decay_factor typically in (0,1]. Got {decay_factor}.",
                RuntimeWarning,
            )
        return lrs.StepLR(optimizer, step_size=con_decay_epoch, gamma=decay_factor, last_epoch=last_epoch)

    # "ABELScheduler" in your old code: here we map to cosine (optionally with restarts)
    restart = bool(kwargs.get("restart", False))
    eta_min = kwargs.get("eta_min", 0.0)

    if restart:
        # CosineAnnealingWarmRestarts: periodic cosine cycles
        # T_0 default uses con_decay_epoch. T_mult default 1 unless specified.
        T_0 = int(kwargs.get("T_0", con_decay_epoch))
        T_mult = int(kwargs.get("T_mult", 1))
        if T_0 <= 0:
            raise ValueError(f"T_0 must be > 0, got {T_0}")
        if T_mult <= 0:
            raise ValueError(f"T_mult must be > 0, got {T_mult}")
        return lrs.CosineAnnealingWarmRestarts(
            optimizer, T_0=T_0, T_mult=T_mult, eta_min=eta_min, last_epoch=last_epoch
        )

    # No restart: a single cosine decay over T_max=con_decay_epoch
    T_max = int(kwargs.get("T_max", con_decay_epoch))
    if T_max <= 0:
        raise ValueError(f"T_max must be > 0, got {T_max}")
    return lrs.CosineAnnealingLR(optimizer, T_max=T_max, eta_min=eta_min, last_epoch=last_epoch)

def set_LrScheduler(
    optimizer: Optimizer,
    aux_optimizer: Optional[Optimizer] = None,
    warmup_strategy: str = "Constant",
    scale_factor: float = 10.0,
    warmup_steps: int = 50,
    last_epoch: int = -1,
    decay_strategy: str = "step",
    decay_factor: float = 0.1,
    con_decay_epoch: int = 100,
    **kwargs,
):
    """
    Build LR schedulers using ONLY torch built-in schedulers.

    Warmup stage (strategy):
      - 'Linear'       : linear warmup from base_lr/scale_factor -> base_lr
      - 'Constant'     : keep base_lr constant for warmup_steps (acts like "delay decay")
      - 'Exponential'  : exponential warmup from base_lr/scale_factor -> base_lr
      - 'Interval'     : staircase warmup (needs interval_size in kwargs, else linear fallback)
      - 'Sqrt'         : sqrt warmup from base_lr/scale_factor -> base_lr

    Decay stage (decay_strategy):
      - 'step'         : StepLR(step_size=con_decay_epoch, gamma=decay_factor)
      - otherwise      : cosine decay; if kwargs['restart']=True -> CosineAnnealingWarmRestarts

    Notes:
      - bounce_decay_limit is not directly supported by torch built-ins; kept for API compatibility.
      - interval warmup: pass interval_size=... in kwargs.
      - cosine: pass eta_min=..., and if restart=True, you may pass T_0, T_mult.
    """
    if not isinstance(optimizer, Optimizer):
        raise TypeError("optimizer must be a torch.optim.Optimizer")



    interval_size = kwargs.get("interval_size", None)

    # --- main optimizer ---
    warmup_sched, start_factor = _make_warmup_scheduler(
        optimizer=optimizer,
        warmup_strategy=warmup_strategy,
        warmup_steps=warmup_steps,
        scale_factor=scale_factor,
        interval_size=interval_size,
        last_epoch=last_epoch,
    )

    decay_sched = _make_decay_scheduler(
        optimizer=optimizer,
        decay_strategy=decay_strategy,
        decay_factor=decay_factor,
        con_decay_epoch=con_decay_epoch,
        last_epoch=-1,  # SequentialLR will manage epoch offsets
        **kwargs,
    )

    if warmup_steps > 0:
        lr_scheduler = lrs.SequentialLR(
            optimizer,
            schedulers=[warmup_sched, decay_sched],
            milestones=[warmup_steps],
            last_epoch=last_epoch,
        )
    else:
        lr_scheduler = decay_sched

    # Set initial lr to warmup start (so training starts at base_lr/scale_factor for non-constant warmup)
    # We do it AFTER scheduler construction so base_lrs remain the original base lr.
    if warmup_steps > 0 and start_factor != 1.0:
        _set_optimizer_lr(optimizer, start_factor)

    # --- aux optimizer (optional) ---
    lr_scheduler_aux = None
    if aux_optimizer is not None:
        if not isinstance(aux_optimizer, Optimizer):
            raise TypeError("aux_optimizer must be a torch.optim.Optimizer")

        warmup_aux, start_factor_aux = _make_warmup_scheduler(
            optimizer=aux_optimizer,
            warmup_strategy=warmup_strategy,
            warmup_steps=warmup_steps,
            scale_factor=scale_factor,
            interval_size=interval_size,
            last_epoch=last_epoch,
        )

        decay_aux = _make_decay_scheduler(
            optimizer=aux_optimizer,
            decay_strategy=decay_strategy,
            decay_factor=decay_factor,
            con_decay_epoch=con_decay_epoch,
            last_epoch=-1,
            **kwargs,
        )

        if warmup_steps > 0:
            lr_scheduler_aux = lrs.SequentialLR(
                aux_optimizer,
                schedulers=[warmup_aux, decay_aux],
                milestones=[warmup_steps],
                last_epoch=last_epoch,
            )
        else:
            lr_scheduler_aux = decay_aux

        if warmup_steps > 0 and start_factor_aux != 1.0:
            _set_optimizer_lr(aux_optimizer, start_factor_aux)

    return lr_scheduler, lr_scheduler_aux