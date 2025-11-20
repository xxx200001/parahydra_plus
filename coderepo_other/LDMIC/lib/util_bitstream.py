import argparse
import struct
import sys
import os
import time
from PIL import Image
from pathlib import Path
import numpy as np
import torch
from torchvision.transforms import ToPILImage, ToTensor
from compressai.ops import compute_padding
import torch.nn.functional as F
from torch import Tensor
import torch.nn as nn
from pytorch_msssim import ms_ssim
from typing import Tuple
from thop import profile
from thop import clever_format

def filesize(filepath: str) -> int:
    if not Path(filepath).is_file():
        raise ValueError(f'Invalid file "{filepath}".')
    return Path(filepath).stat().st_size

def write_bytes(fd, values, fmt=">{:d}s"):
    if len(values) == 0:
        return
    fd.write(struct.pack(fmt.format(len(values)), values))
    return len(values) * 1

def write_uchars(fd, values, fmt=">{:d}B"):
    """_summary_
    功能
    将无符号字符（unsigned char，即 1 字节的无符号整数）数据写入文件描述符 fd。

    参数
    fd：文件描述符。
    values：无符号字符数据，通常是一个整数列表（如 [1, 2, 3]）。

    fmt：格式化字符串，默认为 ">{:d}B"，表示以大端模式（>）打包长度为 len(values) 的无符号字符数据。

    实现细节
    打包数据：使用 struct.pack 将 values 打包为二进制格式。

    fmt.format(len(values)) 动态生成格式化字符串。例如，如果 values 的长度为 3，则格式化字符串为 ">3B"，表示打包 3 个无符号字符。
    因为fmt为">{:d}B" , 由于len(values)==3, 就会把3填入到{:d}的位置，变成“>3B” 表示要以大端方式填入3个无符号字符(1个字节的无符号字符)
    
    *values 将列表解包为多个参数传递给 struct.pack。

    写入文件：使用 fd.write 将打包后的二进制数据写入文件。

    返回值：
    返回写入的字节数，即 len(values) * 1（每个无符号字符占 1 个字节）。

    举例" 
    with open("output.bin", "wb") as fd:
        write_uchars(fd, [1, 2, 3])  # 写入无符号字符数据 [1, 2, 3]
        
    
    struct.pack 的介绍:   
    struct.pack 是 Python 标准库 struct 模块中的一个函数，用于将 Python 的数据类型（如整数、浮点数、字符串等）打包为二进制数据。
    struct.pack(fmt, v1, v2, ...)
    fmt：格式化字符串，指定如何将数据打包为二进制格式。
    v1, v2, ...：要打包的数据，可以是整数、浮点数、字符串等    
        
    # 打包两个无符号短整数（2 字节）和一个无符号整数（4 字节）
    data = struct.pack(">HHI", 256, 512, 1024)
    print(data)  # 输出: b'\x01\x00\x02\x00\x00\x00\x04\x00'    
    """    
    
    #* 首先，values 是一个列表，里面存放了你要写入的数据； 一共要写入len(values) 这么多个数据
    #* g = fmt.format(len(values)) 就表示:  fmt=">{:d}B", 这里的{:d} 用len(values)填入； 
    #* struct.pack(g, *values) 就表示，将values这个列表中的数字看成是无符号字符，依次写入到码流中；一共有g个无符号字符，每一个字符是1B，因此一共写入了g 个B
    fd.write(struct.pack(fmt.format(len(values)), *values))
    return len(values) * 1

def write_uints(fd, values, fmt=">{:d}I"):
    """_summary_
    功能
    将无符号整数（unsigned int，即 4 字节的无符号整数）数据写入文件描述符 fd。

    """
    
    #* 首先，values 是一个列表，里面存放了你要写入的数据； 一共要写入len(values) 这么多个数据
    #* g = fmt.format(len(values)) 就表示:  fmt=">{:d}I", 这里的{:d} 用len(values)填入； 
    #* struct.pack(g, *values) 就表示，将values这个列表中的数字看成是无符号整数，依次写入到码流中；一共有g个无符号整数，每一个字符是4B，因此一共写入了4g 个B
    fd.write(struct.pack(fmt.format(len(values)), *values))
    return len(values) * 4

def write_body(fd, shape, out_strings, num_camera, args):
    """_summary_
    功能: 将码流字符串out_strings 写入到码流fd中
    
    
    
    参数: 
    shape: 表示 z的后2维: H,W
    out_strings : [y_strings, z_strings]
    num_camera: 表示 摄像机数目
    
    进一步
    z_strings 是一个长度为num_camera*B 的列表, 列表中的每一个元素都代表z[i]压缩得到的码流字符串; 因为这里的B=1， 因此: z_strings 是一个长度为num_camera的列表
    y_strings 是一个长度为num_camera*B 的列表, 列表中的每一个元素都代表y[i]压缩得到的码流字符串; 因为这里的B=1， 因此: y_strings 是一个长度为num_camera的列表
    """
    bytes_cnt = 0   #* bytes_cnt 表示一共写入了码流文件多少字节的内容
    if args.model_name == 'MIMT':
        bytes_cnt = write_uints(fd, (
            int(shape[0][0]), int(shape[0][1]),
            int(shape[1][0]), int(shape[1][1]), int(shape[1][2]), int(shape[1][3]),
            int(shape[2][0]), int(shape[2][1]), int(shape[2][2]), int(shape[2][3]),
            int(len(out_strings))
        ))
    else:
        bytes_cnt = write_uints(fd, (int(shape[0]), int(shape[1]), int(len(out_strings)))) #* 向码流文件fd写入 一个长度为3的列表: (shape[0], shape[1], len(out_strings))
    #* 分别表示 (H,W, len(out_strings) = 2); 这里的H，W是变量z的高度和宽度； len(out_strings) 表示 模型输出的结果中字符串的种类数(2): y_strings, z_strings
    if args.model_name == 'MIMT':
        for s in out_strings:
            #*分别遍历模型输出的字符串种类, i.e. s = y_strings , z_strings.
            #* 下面的注释以y_strings 为例
            for j in range(num_camera):
                seg_cnt = len(s[j]) #获取 s[j]中码流字符串段的个数
                bytes_cnt += write_uints(fd, (seg_cnt,)) #* 先向码流中写入s[j]的段数 i.e. 码流字符串被分成了seg_cnt 段
                for k in range(seg_cnt): #* 下面需要将s[j][k](这是个码流字符串段) 写入到码流
                    seg = s[j][k]
                    bytes_cnt += write_uints(fd, (len(s[j][k]),))  
                    bytes_cnt += write_bytes(fd, s[j][k])
    else:
        for s in out_strings:
        #*分别遍历模型输出的字符串种类, i.e. s = y_strings , z_strings.
        #* 下面的注释以y_strings 为例
            for j in range(num_camera):
                #* 下面需要将s[j](这是个码流字符串) 写入到码流
                bytes_cnt += write_uints(fd, (len(s[j]),))  #* 先向码流中写入s[j]的长度 i.e. 码流字符串的字节数
                bytes_cnt += write_bytes(fd, s[j])  #* 将s[j]这个码流字符串写入到码流中，一共写了 len(s[j]) 这么多个字节。
    return bytes_cnt    #* 返回写入的字节数





def read_bytes(fd, n, fmt=">{:d}s"):
    """_summary_
    从码流中读取n个字节，组成一个字符串； 
    
    返回这个二进制字符串: 返回值的类型是 bytes（二进制字节串类型）; 这个二进制字符串，由n个字节构成。
    struct.unpack 的 "s" 格式符 返回的是 bytes 类型（不是 str）
    
    bytes vs str：
    - bytes：二进制数据（如 b'\x01\x02'）。
    - str：文本数据（如 "hello"）。
    
    data = read_bytes(fd, 4)  # 读取 4 字节
    print(data)  # 输出 b'\x01\x02\x03\x04'

    """
    sz = struct.calcsize("s")   #"s" 是 struct 模块的格式字符，表示 字节（bytes）。 但 "s" 实际上代表 固定长度的字符串，其大小取决于后面的数字（如 "10s" 表示 10 字节）
    #* fd.read(n * sz) 从文件描述符 fd 中读取 n * sz 字节的数据。
    return struct.unpack(fmt.format(n), fd.read(n * sz))[0] #* struct.unpack(fmt.format(n), ...) 返回的是一个元组，所以我们使用 [0] 来提取元组中的第一个元素，即字节串。

def read_uints(fd, n, fmt=">{:d}I"):
    """_summary_
    功能: 从一个文件描述符（fd）中读取 n 个无符号整数（unsigned integers）
    
    返回值: 解析后的整数元组。
    
    
    struct.unpack(fmt, buffer) 是 Python struct 模块的关键函数，用于将二进制数据（bytes）解析为 Python 数据类型。
    fmt: 格式字符串，指定如何解析二进制数据。 buffer: 二进制数据（通常是 bytes 对象），由 fd.read(n * sz) 提供。
    返回一个 元组，包含解析后的数据。

    例如，如果读取 [0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02]（8 字节），解析 ">2I" 会返回 (1, 2)。
    
    """
    sz = struct.calcsize("I")
    #* "I" 是 struct 模块的格式字符，表示 无符号整数（unsigned int）。 calcsize 计算该类型占用的字节数（通常 "I" 是 4 字节，但取决于平台）
    
    #* fd.read(n * sz) 从文件描述符 fd 中读取 n * sz 字节的数据, 用作二进制数据的buffer
    #* fmt.format(n)  会将n 填入到fmt=">{:d}I"中，从而: fmt=">nI"; 表示将buffer拆分为一个含有n个无符号整数的元组(x1,x2,...,xn)。
    return struct.unpack(fmt.format(n), fd.read(n * sz))

def read_uchars(fd, n, fmt=">{:d}B"):
    sz = struct.calcsize("B")
    #* "B" 是 struct 模块的格式字符，表示 无符号字符（unsigned char）。 calcsize 计算该类型占用的字节数（通常 "B" 是 1 字节，但取决于平台）
    
    #* fd.read(n * sz) 从文件描述符 fd 中读取 n * sz 字节的数据, 用作二进制数据的buffer
    #* fmt.format(n)  会将n 填入到fmt=">{:d}I"中，从而: fmt=">nI"; 表示将buffer拆分为一个含有n个无符号字符的元组(x1,x2,...,xn)。
    return struct.unpack(fmt.format(n), fd.read(n * sz))

def read_body(fd, num_camera,args):
    """_summary_
    功能: 从码流fd中读取出码流字符串z_strings 和 y_strings
    
    返回值
    lstrings = [y_strings, z_strings]
    shape: (H,W) 表示 z的高度和宽度
    
    参数: 
    fd : 码流文件指针
    num_camera: 表示 摄像机数目
    
    进一步
    z_strings 是一个长度为num_camera*B 的列表, 列表中的每一个元素都代表z[i]压缩得到的码流字符串; 因为这里的B=1， 因此: z_strings 是一个长度为num_camera的列表
    y_strings 是一个长度为num_camera*B 的列表, 列表中的每一个元素都代表y[i]压缩得到的码流字符串; 因为这里的B=1， 因此: y_strings 是一个长度为num_camera的列表
    """
    lstrings = []
    if args.model_name == 'MIMT':
        raw_shape = read_uints(fd, 10)   #* shape 被读取出来后，是一个元组: (z_H,z_W, x_B,x_C,x_H,x_W, y_B,y_C,y_H,y_W)
        shape = [
            torch.Size(raw_shape[0:2]),   # 前2个
            torch.Size(raw_shape[2:6]),   # 中间4个
            torch.Size(raw_shape[6:10])   # 最后4个
        ]
    else:
        shape = read_uints(fd, 2)   #* shape 被读取出来后，是一个元组: (H,W) 表示 超先验z的高度和宽度
    n_strings = read_uints(fd, 1)[0]    #* n_strings = 2； 这里read_uints(fd, 1) 返回的是一个含有一个元素的元组(因为是struct.unpack的返回值)， 因此需要用[0]来取得其中的那个整数元素。
    #* 实际上 n_strings = 2 ， 因为我在写码流的时候写入了 y_strings 和 z_strings 这两种码流元素
    if args.model_name == 'MIMT':
        for _ in range(n_strings):
            s = []
            for j in range(num_camera):
                seg_cnt = read_uints(fd, 1)[0]
                parts = []
                for k in range(seg_cnt):
                    nbytes = read_uints(fd, 1)[0]
                    seg = read_bytes(fd, nbytes)  # 必须返回 bytes
                    parts.append(seg)
                s.append(parts)    #* 从码流中读取len_string这么多个元素； 返回值是一个长度为len_string的二进制字符串，他就是s[j];
            lstrings.append(s)
    else:
        for _ in range(n_strings):
            s = []
            for j in range(num_camera):
                len_string = read_uints(fd, 1)[0] #* 首先从码流中读取一个字节的元素，得到码流字符串s[j] 的长度len_string 
                s.append(read_bytes(fd,len_string ))    #* 从码流中读取len_string这么多个元素； 返回值是一个长度为len_string的二进制字符串，他就是s[j];
            lstrings.append(s)

    return lstrings, shape



def torch2img(tensor):
    # 假设 tensor 的形状为 (C, H, W)，其中 C=3，H 和 W 是图像的高度和宽度
    tensor = tensor.permute(1, 2, 0).contiguous()  # 转换为 HWC 格式
    tensor = tensor.cpu().numpy()  # 转换为 NumPy 数组
    tensor = np.clip(tensor * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(tensor,mode='RGB')


def get_image(input, crop_transform = None , num_camera=2):
    input = Path(input)
    image_lists = [[] for i in range(num_camera)]  
    for idx in range(1, num_camera + 1):
        path = input / f"C{idx}"
        for image_path in path.glob('*.png'):
            image = Image.open(image_path).convert("RGB")
            tensor_image = ToTensor()(image)
            tensor_image = tensor_image.unsqueeze(0)
            tensor_image = pad(tensor_image, p = 64)
            image_lists[idx - 1].append(tensor_image)
    image_lists = [torch.cat(images, dim=0) for images in image_lists]
    return image_lists

def get_image_sizes(input_path):
    input_path = Path(input_path)
    c1_dir = input_path / 'C1'

    for image_path in c1_dir.glob('*.png'):
        with Image.open(image_path) as img:
            width, height = img.size
    return width, height


def pad(x, p=2**6):
    h, w = x.size(2), x.size(3)
    pad, _ = compute_padding(h, w, min_div=p)
    return F.pad(x, pad, mode="constant", value=0)

def crop(x, size):
    H, W = x.size(2), x.size(3)
    h, w = size
    _, unpad = compute_padding(h, w, out_h=H, out_w=W)
    return F.pad(x, unpad, mode="constant", value=0)

# def compute_metrics(#计算psnr和ms-ssim
#     org_frame: Tensor,
#     rec_frame: Tensor,
#     device: str = "cpu",
#     max_val=255.0 ):
#     """_summary_

#     org_frame: (C,H,W);
#     rec_frame: (C,H,W);
#     """

#     #psnr_float = -10 * torch.log10(F.mse_loss(org_frame, rec_frame))
#     #ms_ssim_float = ms_ssim(org_frame, rec_frame, data_range=1.0)
#     # 检查输入范围并标准化到 [0, max_val]
#     if org_frame.max() <= 1.0:
#         org_frame = (org_frame * max_val).clamp(0, max_val)
#         rec_frame = (rec_frame * max_val).clamp(0, max_val)
#     max_val = torch.tensor(max_val, device=org_frame.device)  # 转为 Tensor
#     mse = (org_frame - rec_frame).pow(2).mean()
#     psnr = 20 * torch.log10(max_val) - 10 * torch.log10(mse)
    
#     org_batch = org_frame.unsqueeze(0)  # (1, C, H, W)
#     rec_batch = rec_frame.unsqueeze(0)
#     ms_ssim_val = ms_ssim(org_batch, rec_batch, data_range=max_val)

#     return psnr, ms_ssim_val


def compute_metrics(
    a,
    b,
    max_val: float = 255.0,
) -> Tuple[float, float]:
    """Returns PSNR and MS-SSIM between images `a` and `b`. """
    if isinstance(a, Image.Image):
        a = np.asarray(a)
    if isinstance(b, Image.Image):
        b = np.asarray(b)

    a = torch.from_numpy(a.copy()).float().unsqueeze(0)
    if a.size(3) == 3:
        a = a.permute(0, 3, 1, 2)
    b = torch.from_numpy(b.copy()).float().unsqueeze(0)
    if b.size(3) == 3:
        b = b.permute(0, 3, 1, 2)

    mse = torch.mean((a - b) ** 2).item()
    p = 20 * np.log10(max_val) - 10 * np.log10(mse)
    ms_ssim_val = ms_ssim(a, b, data_range=max_val).item()
    ms_ssim_db = -10 * np.log10(1 - ms_ssim_val + 1e-8)
    return p, ms_ssim_db


def ms_ssim_to_db(ms_ssim: float) -> float:
    """
    将 MS-SSIM 转换为 dB
    
    参数:
        ms_ssim (float): MS-SSIM 值 (0~1之间)
    返回:
        float: 转换后的 dB 值
    """
    if ms_ssim >= 1.0:
        return float("inf")  # MS-SSIM=1 表示完美，没有失真
    if ms_ssim <= 0.0:
        return 0.0  # 极端情况，直接返回0
    
    return -10 * np.log10(1 - ms_ssim + 1e-8)


def compress_one_image(model, x, stream_path, H, W, img_name, args):
    """_summary_
    功能: 压缩一组图像，这是一组多视点图像，每个视点1张图像； 压缩的码流存放到stream_path 这个路径下
    
    
    x: 是一个长度为num_camera的列表，列表中每一个元素为(B,C,H,W)的输入图像x； B=1
    H,W 表示 输入图像x的高度和宽度

    Returns:
        _type_: _description_
    """
    with torch.no_grad():
        out = model.compress(x)
    #* out  = {"strings": [y_strings, z_strings], "shape": z_hat.size()[-2:]} 
    shape = out["shape"]
    output = os.path.join(stream_path, img_name)    #* 创建一个码流文件
    with Path(output).open("wb") as f:  #* 打开这个码流文件
        write_uints(f, (H, W))  #* 先向码流写入输入图像x的高度和宽度
        write_body(f, shape, out["strings"], args.num_camera,args)   #* 再将out[strings] 写入到码流fd中

    size = filesize(output)
    bpp = float(size) * 8 / (H * W) #* 计算 平均bpp。 注意，这个bpp是num_camera个图像一共使用的码率
    return bpp  , out["cost_time"]


def decompress_one_image(model, stream_path, img_name, args):
    output = os.path.join(stream_path, img_name)
    with Path(output).open("rb") as f:
        original_size = read_uints(f, 2)     #* 先从码流读取输入图像x的高度和宽度
        strings, shape = read_body(f,args.num_camera,args)   #* 再将out[strings] 从码流fd中读出， strings = [y_strings, z_strings]

    out_dict = {"strings": strings, "shape": shape}
    with torch.no_grad():
        out = model.decompress(out_dict)

    x_hat_list = out['x_hat_list']
    #* x_hat_list 是一个长度为num_camera的列表，列表中每一个元素为(B,C,H,W)的重建图像x_hat
    x_hat_list = [
        x_hat[:, :, :original_size[0], :original_size[1]]  # 确保维度匹配 (B, C, H, W)
        for x_hat in x_hat_list
    ]
    cost_time = out["cost_time"]
    return x_hat_list , cost_time

# 自定义 BN hook（忽略 BN FLOPs）
def bn_flops_counter_hook(m, input, output):
    if not hasattr(m, "total_ops"):
        m.total_ops = torch.zeros(1).to(output.device)
    else:
        m.total_ops += torch.zeros(1).to(output.device)

custom_ops = {
    nn.BatchNorm2d: bn_flops_counter_hook,
    nn.BatchNorm1d: bn_flops_counter_hook,
    nn.BatchNorm3d: bn_flops_counter_hook,
}

def get_model_info(model, sample_inputs):
    total_params = 0
    total_size_bytes = 0
    dtype_size_map = {
        torch.float32: 4, torch.float: 4,
        torch.float64: 8, torch.double: 8,
        torch.float16: 2, torch.half: 2,
        torch.bfloat16: 2,
        torch.int8: 1, torch.uint8: 1,
        torch.int16: 2, torch.short: 2,
        torch.int32: 4, torch.int: 4,
        torch.int64: 8, torch.long: 8,
        torch.bool: 1
    }

    dtype_info = {}
    for p in model.parameters():
        numel = p.numel()
        dtype = p.dtype
        size_per_param = dtype_size_map.get(dtype, 4)
        size_bytes = numel * size_per_param

        total_params += numel
        total_size_bytes += size_bytes
        dtype_info[dtype] = dtype_info.get(dtype, 0) + size_bytes

    print(f"总参数量: {total_params:,} 个参数")
    print(f"参数总大小: {total_size_bytes / (1024**2):.2f} MB")
    print("不同 dtype 的大小分布:")
    for dtype, size_bytes in dtype_info.items():
        print(f"  {dtype}: {size_bytes / (1024**2):.2f} MB")

    # ===== FLOPs 统计 =====
    if isinstance(sample_inputs, (list, tuple)):
        inputs = (sample_inputs,)
    else:
        inputs = (sample_inputs,)

    try:
        flops, _ = profile(model, inputs=inputs, verbose=False)
    except AttributeError as e:
        print("⚠️ thop 在 BatchNorm 上报错，使用 custom_ops 跳过 BN FLOPs")
        flops, _ = profile(model, inputs=inputs, custom_ops=custom_ops, verbose=False)

    flops = clever_format([flops], "%.3f")

    print(f"FLOPs (单次 forward): {flops}")

    return total_params, total_size_bytes / (1024**2), flops

