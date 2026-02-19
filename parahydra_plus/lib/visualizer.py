from bytecode import Bytecode, Instr
import torch

class get_local(object):
    cache = {}
    is_activate = False

    # 新增：是否同时缓存 torch 版本（给 ERF 用）
    save_torch = True
    torch_suffix = "__torch"

    def __init__(self, varname):
        self.varname = varname

    def __call__(self, func):
        if not type(self).is_activate:
            return func

        # 原 key：numpy 版本（兼容你原来的可视化代码）
        type(self).cache.setdefault(func.__qualname__, [])

        # 新 key：torch 版本（给 ERF）
        if type(self).save_torch:
            type(self).cache.setdefault(func.__qualname__ + type(self).torch_suffix, [])

        c = Bytecode.from_code(func.__code__)
        extra_code = [
            Instr('STORE_FAST', '_res'),
            Instr('LOAD_FAST', self.varname),
            Instr('STORE_FAST', '_value'),
            Instr('LOAD_FAST', '_res'),
            Instr('LOAD_FAST', '_value'),
            Instr('BUILD_TUPLE', 2),
            Instr('STORE_FAST', '_result_tuple'),
            Instr('LOAD_FAST', '_result_tuple'),
        ]
        c[-1:-1] = extra_code
        func.__code__ = c.to_code()

        def wrapper(*args, **kwargs):
            res, values = func(*args, **kwargs)

            # 1) numpy 版本：保持你原先逻辑不变
            processed_np = self._process_value_np(values)
            type(self).cache.setdefault(func.__qualname__, []).append(processed_np)

            # 2) torch 版本：用于 ERF（不 detach，不 cpu，不 numpy）
            if type(self).save_torch:
                processed_torch = self._process_value_torch(values)
                type(self).cache.setdefault(func.__qualname__ + type(self).torch_suffix, []).append(processed_torch)

            return res
        return wrapper

    # ---- 原行为：转 numpy（用于画图）----
    def _process_value_np(self, val):
        if isinstance(val, torch.Tensor):
            return val.detach().cpu().numpy()
        elif isinstance(val, dict):
            return {k: self._process_value_np(v) for k, v in val.items()}
        elif isinstance(val, (list, tuple)):
            return [self._process_value_np(v) for v in val]
        else:
            return val

    # ---- 新增：保留 torch Tensor（用于 ERF）----
    def _process_value_torch(self, val):
        if isinstance(val, torch.Tensor):
            return val  # 关键：不 detach
        elif isinstance(val, dict):
            return {k: self._process_value_torch(v) for k, v in val.items()}
        elif isinstance(val, (list, tuple)):
            return [self._process_value_torch(v) for v in val]
        else:
            return val

    @classmethod
    def clear(cls):
        for key in list(cls.cache.keys()):
            cls.cache[key] = []

    @classmethod
    def activate(cls):
        cls.is_activate = True
