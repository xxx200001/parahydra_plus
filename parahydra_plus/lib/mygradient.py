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


class gradient_scheduler:
    
    def __init__(self, scale_facotr = 1, clip_max_norm = 1, scheduler_type = None, phase_length = 0):
        
        self.scale_factor = scale_facotr
        self.lastepoch_gradient = float("inf")
        self.currentepoch_gradient = float("inf")
        self.clip_max_norm = clip_max_norm
        self.scheduler_type = scheduler_type
        self.phase_length = phase_length
        print(f'Using the gradient_scheduler tpye: {scheduler_type}')

        
    def __call__(self, model, epoch, currentepoch_gradient):
        
        self.currentepoch_gradient = currentepoch_gradient
        
        if(self.scheduler_type == 'scale'):
        
            self.clip_max_norm = self.scale_factor * self.lastepoch_gradient

        elif(self.scheduler_type == 'maxnorm'):
            self.clip_max_norm = self.clip_max_norm
        
        elif(self.scheduler_type == None):  #* 此时不使用任何梯度裁剪
            
            self.clip_max_norm = float("inf")
        
        elif(self.scheduler_type == 'twophase'):
            if(epoch < self.phase_length):
                self.clip_max_norm = self.clip_max_norm
            else:
                self.clip_max_norm = self.scale_factor * self.lastepoch_gradient
        
        # NaN/Inf 保护：梯度已经是异常值时，强制裁剪
        if not math.isfinite(self.currentepoch_gradient):
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.clip_max_norm)
            return
        if(self.currentepoch_gradient > self.clip_max_norm):

            # print(f'In training epoch {epoch}, current_gradient is : {self.currentepoch_gradient}, clip_max_norm is {self.clip_max_norm}, Using the gradient clipping')
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.clip_max_norm)
        
    def update(self, lastepochgradient):
        
        self.lastepoch_gradient = lastepochgradient
        
