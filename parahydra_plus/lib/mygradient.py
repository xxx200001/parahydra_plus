import torch
import torch.nn as nn
import math

def calgradient_L2(model):
    
    # 计算全损失梯度的 L2 范数
    total_norm = 0.0
    with torch.no_grad():  # 禁用梯度计算
        for p in model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)  # 计算每个参数的梯度的 L2 范数
                total_norm += param_norm.item() ** 2  # 平方并累加
    total_norm = total_norm ** 0.5  # 取平方根得到全损失梯度的 L2 范数
    
    return total_norm
    #pass


def _parse_adaptive_milestones(milestones_str):
    """解析自适应梯度裁剪的里程碑字符串。
    
    格式: "epoch1:norm1,epoch2:norm2,..."
    例如: "0:50,100:20,200:5,300:1" 
    含义: 0~99轮用50, 100~199轮用20, 200~299轮用5, 300轮之后用1
    
    返回: 按epoch排序的 [(epoch, norm), ...] 列表
    """
    pairs = []
    for item in milestones_str.split(','):
        item = item.strip()
        if ':' in item:
            e, n = item.split(':')
            pairs.append((int(e.strip()), float(n.strip())))
        else:
            raise ValueError(f"Invalid adaptive milestone format: '{item}'. Expected 'epoch:norm'.")
    pairs.sort(key=lambda x: x[0])
    return pairs


def _get_adaptive_clip_norm(epoch, milestones, interpolation='step'):
    """根据当前epoch和里程碑列表，计算自适应的clip_max_norm值。
    
    Args:
        epoch: 当前训练轮数
        milestones: [(epoch, norm), ...] 按epoch排序的里程碑列表
        interpolation: 插值方式
            - 'step': 阶梯式，直接使用当前阶段的norm值（最简单）
            - 'linear': 在两个里程碑之间线性插值（平滑过渡）
            - 'cosine': 在两个里程碑之间余弦退火插值（先慢后快再慢）
    
    Returns:
        当前epoch应使用的clip_max_norm值

    使用方法：
    --gradient_type adaptive   --adaptive_milestones "0:50,100:20,200:5,300:1" --adaptive_interpolation step
    --gradient_type adaptive → 启用"自适应梯度裁剪"模式

    --adaptive_milestones "0:50,100:20,200:5,300:1" → 设定4个里程碑，格式是 轮数:裁剪阈值：

    Epoch 范围	clip_max_norm	含义
    0 ~ 99 轮	50	放得很开，让模型快速学习
    100 ~ 199 轮	20	开始收紧
    200 ~ 299 轮	5	性能高了（接近鞍点），裁得狠
    300 轮以后	1	极度保守，防止掉下悬崖
    --adaptive_interpolation step → 插值方式选"阶梯式"，就是到了里程碑直接切换，不做平滑过渡。比如 epoch=99 还是50，epoch=100 直接跳到20。
    """
    if not milestones:
        return float('inf')
    
    # 如果epoch在第一个里程碑之前，使用第一个里程碑的值
    if epoch <= milestones[0][0]:
        return milestones[0][1]
    
    # 如果epoch在最后一个里程碑之后，使用最后一个里程碑的值
    if epoch >= milestones[-1][0]:
        return milestones[-1][1]
    
    # 找到当前epoch所在的区间 [left, right)
    for i in range(len(milestones) - 1):
        e_left, n_left = milestones[i]
        e_right, n_right = milestones[i + 1]
        if e_left <= epoch < e_right:
            if interpolation == 'step':
                return n_left
            elif interpolation == 'linear':
                # 线性插值
                ratio = (epoch - e_left) / (e_right - e_left)
                return n_left + ratio * (n_right - n_left)
            elif interpolation == 'cosine':
                # 余弦退火插值：从 n_left 平滑过渡到 n_right
                ratio = (epoch - e_left) / (e_right - e_left)
                return n_right + 0.5 * (n_left - n_right) * (1 + math.cos(math.pi * ratio))
            else:
                raise ValueError(f"Unknown interpolation type: '{interpolation}'")
    
    # fallback
    return milestones[-1][1]


class gradient_scheduler:
    
    def __init__(self, scale_facotr = 1, clip_max_norm = 1, scheduler_type = None, phase_length = 0,
                 adaptive_milestones = None, adaptive_interpolation = 'step'):
        
        self.scale_factor = scale_facotr
        self.lastepoch_gradient = float("inf")
        self.currentepoch_gradient = float("inf")
        self.clip_max_norm = clip_max_norm
        self.base_clip_max_norm = clip_max_norm  # 保存初始值用于非adaptive模式
        self.scheduler_type = scheduler_type
        self.phase_length = phase_length
        
        # 自适应里程碑配置
        self.adaptive_milestones = None
        self.adaptive_interpolation = adaptive_interpolation
        if scheduler_type == 'adaptive' and adaptive_milestones is not None:
            if isinstance(adaptive_milestones, str):
                self.adaptive_milestones = _parse_adaptive_milestones(adaptive_milestones)
            elif isinstance(adaptive_milestones, list):
                self.adaptive_milestones = adaptive_milestones
            print(f'[gradient_scheduler] Adaptive milestones: {self.adaptive_milestones}')
            print(f'[gradient_scheduler] Interpolation: {self.adaptive_interpolation}')
        
        print(f'Using the gradient_scheduler tpye: {scheduler_type}')

        
    def __call__(self, model, epoch, currentepoch_gradient):
        
        self.currentepoch_gradient = currentepoch_gradient
        
        if(self.scheduler_type == 'scale'):
        
            self.clip_max_norm = self.scale_factor * self.lastepoch_gradient

        elif(self.scheduler_type == 'maxnorm'):
            self.clip_max_norm = self.base_clip_max_norm
        
        elif(self.scheduler_type == None):  #* 此时不使用任何梯度裁剪
            
            self.clip_max_norm = float("inf")
        
        elif(self.scheduler_type == 'twophase'):
            if(epoch < self.phase_length):
                self.clip_max_norm = self.base_clip_max_norm
            else:
                self.clip_max_norm = self.scale_factor * self.lastepoch_gradient
        
        elif(self.scheduler_type == 'adaptive'):
            #* 根据预设的里程碑，随着训练推进逐步收紧梯度裁剪阈值
            #* 早期放大 -> 快速收敛; 后期收紧 -> 避免掉下悬崖
            if self.adaptive_milestones is not None:
                self.clip_max_norm = _get_adaptive_clip_norm(
                    epoch, self.adaptive_milestones, self.adaptive_interpolation
                )
            else:
                # 如果没有配置里程碑，回退为maxnorm
                self.clip_max_norm = self.base_clip_max_norm
        
        # NaN/Inf 保护：梯度已经是异常值时，强制裁剪
        if not math.isfinite(self.currentepoch_gradient):
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.clip_max_norm)
            return
        if(self.currentepoch_gradient > self.clip_max_norm):

            # print(f'In training epoch {epoch}, current_gradient is : {self.currentepoch_gradient}, clip_max_norm is {self.clip_max_norm}, Using the gradient clipping')
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.clip_max_norm)
        
    def update(self, lastepochgradient):
        
        self.lastepoch_gradient = lastepochgradient
        

