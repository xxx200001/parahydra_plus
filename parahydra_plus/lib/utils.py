import os
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torch.nn as nn
import torch
import torchvision.transforms.functional as tf
from typing import Dict
from torch import Tensor
import numpy as np
import json
from PIL import Image
import random
import torch
from functools import reduce
import time
import math
from math import exp
from torch.autograd import Variable
import torch.nn.functional as F
import platform
import argparse
import ast
import subprocess
import re


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')
    
class CropCityscapesArtefacts:
    """Crop Cityscapes images to remove artefacts"""

    def __init__(self):
        self.top = 64
        self.left = 128
        self.right = 128
        self.bottom = 256

    def __call__(self, image):
        """Crops a PIL image.
        Args:
            image (PIL.Image): Cityscapes image (or disparity map)
        Returns:
            PIL.Image: Cropped PIL Image
        """
        w, h = image.size
        assert w == 2048 and h == 1024, f'Expected (2048, 1024) image but got ({w}, {h}). Maybe the ordering of transforms is wrong?'
        #w, h = 1792, 704
        return image.crop((self.left, self.top, w-self.right, h-self.bottom))


def save_eval_results_to_json(args, val_loss, metric_dB_name, outputdir):
    result_dict = {
        "model_name": args.model_name,
        "data_name": args.data_name,
        "num_camera": args.num_camera,
        "dir_num": args.dir_num,
        "lambda": args.lmbda,
        f"{metric_dB_name}": val_loss[metric_dB_name],
        "bpp": val_loss["bpp_loss"]
    }

    output_path = Path(outputdir) / f"{args.model_name}_{args.lmbda}_{args.data_name}{args.num_camera}_eval_result.json"
    with open(output_path, "w") as f:
        json.dump(result_dict, f, indent=2)
    print(f"✅ 评估结果已保存至: {output_path}")

def save_args_to_json(args, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # 构建一个只包含可序列化字段的 dict
    safe_dict = {}
    for k, v in vars(args).items():
        try:
            json.dumps(v)  # 尝试序列化
            safe_dict[k] = v
        except (TypeError, OverflowError):
            print(f"[WARNING] Skipping non-serializable field in args: {k}")

    with open(save_path, 'w') as f:
        json.dump(safe_dict, f, indent=4)

    print(f"[INFO] Saved config to: {save_path}")

def load_args_from_json(config_path):
    import json
    with open(config_path, 'r') as f:
        return json.load(f)  # ✅ 返回 dict 而不是 Namespace

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')



class MinimalCrop:
    """
    Performs the minimal center crop such that height and width are both divisible by min_div.
    Supports:
      - PIL.Image (W,H)
      - torch.Tensor (C,H,W)
    """
    def __init__(self, min_div=16):
        self.min_div = int(min_div)

    def __call__(self, image):
        # --- PIL path ---
        if isinstance(image, Image.Image):
            w, h = image.size
            h_new = h - (h % self.min_div)
            w_new = w - (w % self.min_div)

            # 原逻辑：如果 h_new==0 and w_new==0 才 return
            # 这里保持一致（虽然一般不会出现 0）
            if h_new == 0 and w_new == 0:
                return image

            h_diff = h - h_new
            w_diff = w - w_new
            top = h_diff // 2
            left = w_diff // 2
            bottom = h_diff - top
            right = w_diff - left

            return image.crop((left, top, w - right, h - bottom))

        # --- Tensor path (C,H,W) ---
        if torch.is_tensor(image):
            if image.dim() != 3:
                raise ValueError(f"MinimalCrop expects a 3D tensor (C,H,W), got shape {tuple(image.shape)}")

            C, H, W = image.shape
            h_new = H - (H % self.min_div)
            w_new = W - (W % self.min_div)

            if h_new == 0 and w_new == 0:
                return image

            h_diff = H - h_new
            w_diff = W - w_new
            top = h_diff // 2
            left = w_diff // 2

            # Tensor slicing: [C, top:top+h_new, left:left+w_new]
            return image[:, top:top + h_new, left:left + w_new]

        raise TypeError(f"MinimalCrop expects PIL.Image or torch.Tensor, got {type(image)}")
    



def weight_norm(model: nn.Module) -> float:
    """
    计算 PyTorch 模型的权重范数（所有层权重的 L2 范数平方和），不保留计算图
    
    Args:
        model (nn.Module): 输入的 PyTorch 模型
    
    Returns:
        float: 权重范数值（纯数值，无梯度信息）
    """
    total_norm = 0.0
    with torch.no_grad():  # 禁用梯度计算
        for param in model.parameters():
            if param.requires_grad:  # 只计算可训练参数
                param_norm = param.norm(p=2) ** 2  # L2 范数的平方
                total_norm += param_norm.item()  # 转换为 Python float
    return total_norm





class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)

    



def get_output_folder(parent_dir, env_name, output_current_folder=False):
    """Return save folder.
    Assumes folders in the parent_dir have suffix -run{run
    number}. Finds the highest run number and sets the output folder
    to that number + 1. This is just convenient so that if you run the
    same script multiple times tensorboard can plot all of the results
    on the same plots with different names.
    Parameters
    ----------
    parent_dir: str
      Path of the directory containing all experiment runs.
    Returns
    -------
    parent_dir/run_dir
      Path to this run's save directory.
    """
    os.makedirs(parent_dir, exist_ok=True)
    experiment_id = 0
    for folder_name in os.listdir(parent_dir):
        if not os.path.isdir(os.path.join(parent_dir, folder_name)):
            continue
        try:
            folder_name = int(folder_name.split('-run')[-1])
            if folder_name > experiment_id:
                experiment_id = folder_name
        except:
            pass
    if not output_current_folder: 
        experiment_id += 1

    parent_dir = os.path.join(parent_dir, env_name)
    parent_dir = parent_dir + '-run{}'.format(experiment_id)
    os.makedirs(parent_dir, exist_ok=True)
    return parent_dir, experiment_id

def save_tensors_to_file(tensors, filename):
    """
    将 PyTorch 张量变量写入文本文件。
    
    参数:
    tensors -- 一个字典，其中键是张量的名称，值是 PyTorch 张量。
    filename -- 要写入的文件名。
    """
    with open(filename, 'a') as f:
        for name, tensor in tensors.items():
            # 将张量转换为 NumPy 数组，然后写入文件
            f.write(f"{name}: {tensor.numpy()}\n")


def save_checkpoint(state, is_best=False, log_dir=None, filename="ckpt.pth.tar"):


    # ✅ 保存模型文件
    save_file_dir = os.path.join(log_dir, filename)
    print("save model in:", save_file_dir)
    torch.save(state, save_file_dir)

    # ✅ 如果是最优模型，也保存一份副本
    if is_best:
        best_path = os.path.join(log_dir, filename.replace(".pth.tar", ".best.pth.tar"))
        torch.save(state, best_path)




def check_train_fail(epoch , out, model):
    is_fail = 0
        # 检查 loss 是否为 nan 或 inf
        
    loss =  out['loss']
    if torch.isnan(loss) or torch.isinf(loss):
        print(f"训练失败：在第 {epoch + 1} 轮发现 loss 为 nan 或 inf，停止训练。")
        is_fail = 1
        return is_fail
    
    # psnr_value = out['psnr']
    # if psnr_value <=0 :
    #     print(f'psnr_value is {psnr_value}')
    #     print(f"训练失败：在第 {epoch + 1} 轮发现 psnr <0，停止训练。")
    #     is_fail = 1
    #     return is_fail
    
    # 检查梯度是否为 nan 或 inf
    for p in model.parameters():
        if p.grad is not None:
            if torch.isnan(p.grad).any() or torch.isinf(p.grad).any():
                print(f"训练失败：在第 {epoch + 1} 轮发现梯度为 nan 或 inf，停止训练。")
                is_fail = 1
                return is_fail
    return is_fail


def parse_list_of_ints(s):
    # 解析像 "[2,4,6]" 这样的字符串
    try:
        return list(ast.literal_eval(s))
    except Exception as e:
        raise argparse.ArgumentTypeError(f"Invalid list format: {s}")
def parse_tuple_list(s):
    # 解析一个字符串 '(256,512)' 直接成 tuple
    try:
        return tuple(map(int, s.strip('()').split(',')))
    except Exception as e:
        raise argparse.ArgumentTypeError(f"Invalid tuple format: {s}")

# def parse_tuple_list(s):
#     """将输入字符串解析为元组列表（如"320,320 480,480"转为[(320,320), (480,480)]）"""
#     tuples = []
#     for item in s.split():# 按空格分割字符串
#         parts = item.split(',') # 按逗号分割元组内的数值
#         if len(parts) != 2:
#             raise ValueError(f"无效元组格式: {item}，需为'w,h'形式")
#         try:
#             # 转换为整数元组
#             tuples.append( (int(parts[0]), int(parts[1])) )
#         except ValueError:
#             raise ValueError(f"元组数值必须为整数: {item}")
#     return tuples

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    g = torch.Generator()
    g.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return g


def seed_worker(worker_id):
    # 每个 worker 的随机种子 = base_seed + worker_id
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)


# def get_seed_worker(base_seed):
#     def seed_worker(worker_id):
#         worker_seed = base_seed + worker_id
#         np.random.seed(worker_seed)
#         random.seed(worker_seed)
#         torch.manual_seed(worker_seed)
#     return seed_worker


def print_current_memory(if_print = True):
    allocated_memory = torch.cuda.memory_allocated()  # 当前已分配显存
    allocated_memory = allocated_memory/1024/1024
    reserved_memory = torch.cuda.memory_reserved()    # 当前预留的显存
    reserved_memory = reserved_memory/1024/1024
    # 打印最大分配的显存
    max_allocated_memory = torch.cuda.max_memory_allocated()    #* 返回程序运行期间的最大分配
    max_allocated_memory = max_allocated_memory/1024/1024
    max_reserved_memory = torch.cuda.max_memory_reserved()  # 最大保留显存。这对于检查程序是否有显存泄漏或者训练过程中的内存需求非常有用。
    max_reserved_memory = max_reserved_memory/1024/1024
    device = torch.cuda.current_device()
    total_memory = torch.cuda.get_device_properties(device).total_memory
    total_memory_MB = total_memory / (1024 ** 2)
    if(if_print):
        print(f'current device is {device}')
        print(f"GPU 总显存容量: {total_memory_MB:.2f} MB")
        print(f"当前已分配显存 (MB): {allocated_memory} MB")
        print(f"当前预留显存 (MB): {reserved_memory} MB")
        print(f"最大已分配显存 (MB): {max_allocated_memory} MB")
        print(f"最大预留显存 (MB): {max_reserved_memory} MB")
    
    return allocated_memory, reserved_memory, max_allocated_memory , max_reserved_memory

def weighted_average(x):
    """
    计算列表 x 的加权平均值。
    
    参数:
        x (list): 输入列表。
    
    返回:
        float: 加权平均值。
    """
    total = sum(x)  # 计算总和
    if total == 0:
        return 0 # 避免除零错误
    
    w = [xi / total for xi in x]  # 计算每个元素的归一化权重
    s = sum(wi * xi for wi, xi in zip(w, x))  # 计算加权平均值
    return s

class one_conv(nn.Module):
    """_summary_
    ### 整体介绍 `one_conv` 类的功能

    `one_conv` 类是一个简单的卷积模块，其主要功能是对输入特征进行卷积操作，并通过激活函数（SiLU）增强非线性表达能力。
    此外，该模块还将输入特征与卷积后的输出特征在通道维度上进行拼接，从而增加特征的丰富性。

    """
    def __init__(self, in_dim, growth_rate):
        """_summary_
    `__init__` 函数是 `one_conv` 类的构造函数，用于初始化该类的实例属性。它的主要功能是定义并初始化卷积层和激活函数，这些组件将在 `forward` 函数中使用，以对输入特征进行卷积操作和非线性变换。


    ### 分析 `__init__` 函数的参数

    `__init__` 函数有两个参数：

    1. **in_dim (int)**: 输入特征的通道数。
    2. **growth_rate (int)**: 输出特征的通道数,在RDB的调用中，显示为每个卷积层的增长率。

    ### 分析 `__init__` 函数的返回值

    `__init__` 函数没有显式的返回值。它的主要作用是初始化 `one_conv` 类的实例属性，包括卷积层和激活函数。
        """
        super(one_conv, self).__init__()
        self.conv = nn.Conv2d(in_dim, growth_rate, kernel_size=3, stride=1, padding=1, bias=True)
        #*定义一个二维卷积层 self.conv，用于对输入特征进行卷积操作。卷积核大小为 3x3，步长为 1，填充为 1，确保输出特征图的空间尺寸与输入相同。输入通道数为 in_dim，输出通道数为 growth_rate。使用偏置项（bias=True）
        #* 输入特征 x 的形状为 (batch_size, in_dim, height, width)。
        #*卷积输出 output 的形状为 (batch_size, growth_rate, height, width)。
        self.relu = nn.SiLU(inplace=True)   #* 定义一个 SiLU（Sigmoid Linear Unit）激活函数 self.relu，用于对卷积后的输出特征进行非线性变换。inplace=True 表示在原地修改输入数据，以节省内存。
        #* 输入 output 的形状为 (batch_size, growth_rate, height, width)。
        #* 输出 output 的形状保持不变，仍为 (batch_size, growth_rate, height, width)
    def forward(self, x):
        """_summary_
        输入参数：
        输入x的形状为 (batch_size, in_dim, height, width)。
        output的形状为 (batch_size, growth_rate, height, width)。

        输出张量的形状为 (batch_size, in_dim + growth_rate, height, width)。
        """
        output = self.relu(self.conv(x))    #* 先对输入特征x做一个二维卷积，然后用self.relu激活函数对其进行处理，得到output
        #* 输入 x 的形状为 (batch_size, in_dim, height, width)。
        #* output 的形状为 (batch_size, growth_rate, height, width)。
        #*  再对x和output在通道维度进行拼接，得到输出张量的维度为:    (batch_size, G0 + G, height, width)   
        return torch.cat((x, output), dim=1)




class RateDistortionLoss(nn.Module):
    """Custom rate distortion loss with a Lagrangian parameter."""

    def __init__(self, lmbda=1e-2):
        super().__init__()
        self.mse = nn.MSELoss()
        self.lmbda = lmbda

    def forward(self, output, target):
        N, _, H, W = target.size()
        out = {}
        num_pixels = N * H * W

        out["bpp_loss"] = sum(
            (torch.log(likelihoods).sum() / (-math.log(2) * num_pixels))
            for likelihoods in output["likelihoods"].values()
        )
        out["mse_loss"] = self.mse(output["x_hat"], target)
        out["loss"] = self.lmbda * 255 ** 2 * out["mse_loss"] + out["bpp_loss"]

        return out
    
    
class RB(nn.Module):
	def __init__(self, channels):
		super(RB, self).__init__()

		self.body = nn.Sequential(
			nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
			nn.ReLU(inplace=True),
			nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
		)
	def forward(self, x):
		return self.body(x) + x







class CALayer(nn.Module):
    """_summary_
    通道注意力模块
    """
    def __init__(self, channel, CA_ratio = 16):
        """_summary_
        CALayer要求 channel的数目必须大于等于8
        """
        super(CALayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        self.conv_du = nn.Sequential(
            nn.Conv2d(channel, channel // CA_ratio, 1, padding=0, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channel // CA_ratio, channel, 1, padding=0, bias=True),
            nn.Sigmoid())

    def forward(self, x):
        """_summary_

        输入: x : (batch_size, channel, height, width)
        
        输出: (batch_size, channel, height, width)
        """
        
        y = self.avg_pool(x)    
        # 对每个通道的空间维度（高度和宽度）进行平均池化，压缩为 1x1; 含义：每个通道的值被压缩为一个标量。
        #* 输出 y 的形状：(batch_size, channel, 1, 1)
        y = self.conv_du(y) #* 最终输出 y 的形状：(batch_size, channel, 1, 1)； 含义：每个通道的权重值，范围在 [0, 1] 之间。
        return x * y    #* 输出形状：(batch_size, channel, height, width)



def min_max_normalize(image: torch.Tensor) -> torch.Tensor:
    """
    将输入的图像张量归一化到 [0, 1] 范围（基于最大-最小归一化）。
    
    参数:
        image: 输入张量，形状为 (C, H, W)，数据类型为 float32 或 float64。
    
    返回:
        normalized_image: 归一化后的张量，形状与输入相同，范围在 [0, 1]。
    """
    if not isinstance(image, torch.Tensor):
        raise TypeError("输入必须是 PyTorch 张量")
    if image.dim() != 3:
        raise ValueError("输入张量的形状必须是 (C, H, W)")
    
    # 计算每通道的最小值和最大值（保持维度以便广播）
    min_vals = image.view(image.size(0), -1).min(dim=1)[0].view(-1, 1, 1)
    max_vals = image.view(image.size(0), -1).max(dim=1)[0].view(-1, 1, 1)
    
    # 避免除以零（如果 max == min，则赋值为 0 或 1）
    normalized_image = torch.where(
        max_vals != min_vals,
        (image - min_vals) / (max_vals - min_vals),
        torch.zeros_like(image) if torch.all(min_vals == 0) else torch.ones_like(image)
    )
    
    return normalized_image



def get_gpu_name():
    try:
        result = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
            encoding='utf-8'
        )
        # 多块 GPU 取第一块的型号，并移除空格
        gpu_name = result.strip().split('\n')[0]
        gpu_name = re.sub(r'[^A-Za-z0-9]', '', gpu_name)  # 清理特殊字符
        return gpu_name
    except Exception as e:
        return "UnknownGPU"