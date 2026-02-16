import torch
import math
from torch import nn
from compressai.models.utils import update_registered_buffers, conv, deconv
from compressai.entropy_models import GaussianConditional
from compressai.models import CompressionModel, get_scale_table
from compressai.ops import quantize_ste,quantize_ste
from compressai.layers import  MaskedConv2d
import torch.nn.functional as F
import copy
import time
from compressai.ans import BufferedRansEncoder, RansDecoder

class CheckMaskedConv2d(nn.Conv2d):
    """
    if kernel_size == (5, 5)
    then mask: A
        [[0., 1., 0., 1., 0.],
        [1., 0., 1., 0., 1.],
        [0., 1., 0., 1., 0.],
        [1., 0., 1., 0., 1.],
        [0., 1., 0., 1., 0.]]
    0: non-anchor
    1: anchor
    """
    def __init__(self, *args, mask_type: str = "A", **kwargs):
        super().__init__(*args, **kwargs)

        if mask_type not in ("A", "B"):
            raise ValueError(f'Invalid "mask_type" value "{mask_type}"')
        self.register_buffer("mask", torch.zeros_like(self.weight.data))

        if mask_type == "A":
            self.mask[:, :, 0::2, 1::2] = 1
            self.mask[:, :, 1::2, 0::2] = 1
        else:
            self.mask[:, :, 0::2, 0::2] = 1
            self.mask[:, :, 1::2, 1::2] = 1

    def forward(self, x):
        self.weight.data *= self.mask
        out = super().forward(x)
        return out

class Hyperprior(CompressionModel):
    
    def __init__(self, in_planes: int = 192, mid_planes: int = 192, out_planes: int=192):
        """_summary_
        
        in_planes=M, mid_planes=N, out_planes=M*2
        
        整体介绍 __init__ 函数的功能
        __init__ 函数是 Python 中类的构造函数，用于初始化类的实例。
        在 Hyperprior 类中，__init__ 函数的主要功能是初始化超先验模型（Hyperprior Model）的网络结构。
        具体来说，它定义了超先验编码器（hyper_encoder）和超先验解码器（hyper_decoder）的结构，并调用了父类 CompressionModel 的构造函数来初始化熵瓶颈层（entropy_bottleneck）。
        #! Hpyerprior 从父类CompressionModel 中继承了一个属性 self.entropy_bottleneck = EntropyBottleneck, 是一个熵瓶颈网络层实例
        分析 __init__ 函数的参数
        __init__ 函数有三个参数：
        - in_planes (int, 默认值: 192): 输入特征图的通道数。
        - mid_planes (int, 默认值: 192): 中间特征图的通道数，通常用于编码器和解码器的中间层。
        - out_planes (int, 默认值: 192): 输出特征图的通道数。

        分析 __init__ 函数的返回值
        __init__ 函数没有显式的返回值。它的主要作用是初始化类的实例属性，特别是 hyper_encoder 和 hyper_decoder 这两个神经网络模块。

        高度概括 __init__ 函数的整体执行逻辑
        调用父类 CompressionModel 的构造函数，初始化熵瓶颈层。
        定义超先验编码器 hyper_encoder，它由多个卷积层和激活函数组成。
        根据 out_planes 的值，定义超先验解码器 hyper_decoder，它由多个反卷积层、激活函数和卷积层组成。
        """
        super().__init__(entropy_bottleneck_channels=mid_planes)    #* 这行代码调用了父类 CompressionModel 的构造函数，并传递了 entropy_bottleneck_channels=mid_planes 参数。mid_planes 是中间特征图的通道数，用于初始化熵瓶颈层
        #* 表明初始化了一个CompressionModel,他的超先验隐变量z的维度为通道数为mid_planes
        self.hyper_encoder = nn.Sequential(
            conv(in_planes, mid_planes, stride=1, kernel_size=3),
            nn.LeakyReLU(inplace=True),
            conv(mid_planes, mid_planes, stride=2, kernel_size=5),
            nn.LeakyReLU(inplace=True),
            conv(mid_planes, mid_planes, stride=2, kernel_size=5),
        )   #* 定义超先验编码器 hyper_encoder
        
        #* 下面是定义超先验解码器 hyper_decoder, 会根据out_planes的取值来定义hyper_decoder的结构
        if out_planes == 2 * in_planes:
            self.hyper_decoder = nn.Sequential(
                deconv(mid_planes, mid_planes, stride=2, kernel_size=5),
                nn.LeakyReLU(inplace=True),
                deconv(mid_planes, in_planes * 3 // 2, stride=2, kernel_size=5),
                nn.LeakyReLU(inplace=True),
                conv(in_planes * 3 // 2, out_planes, stride=1, kernel_size=3),
            )
        else:
            self.hyper_decoder = nn.Sequential(
                deconv(mid_planes, mid_planes, stride=2, kernel_size=5),
                nn.LeakyReLU(inplace=True),
                deconv(mid_planes, mid_planes, stride=2, kernel_size=5),
                nn.LeakyReLU(inplace=True),
                conv(mid_planes, out_planes, stride=1, kernel_size=3),
            )

    def forward(self, y, out_z=False):
        """_summary_


        """
        #* y: (num_camera * batch_size, M, H/16, W/16)
        z = self.hyper_encoder(y)   #* z: (num_camera * batch_size, N, H/64, W/64)
        _, z_likelihoods = self.entropy_bottleneck(z)   #* 调用self.entropy_bottlenect(EntropyBottleneck类的对象)的forward函数，返回 量化后超先验 hat_z 和 量化后超先验的似然  z_likelihoods
        #* z_likelihoods 的形状与 z 相同，即 (num_camera * batch_size, N, H/64, W/64)
        z_offset = self.entropy_bottleneck._get_medians()   #* 得到分布的中位值
        z_hat = quantize_ste(z - z_offset) + z_offset   #* 使用 quantize_ste 函数对 z - z_offset 进行量化（STE 表示 Straight-Through Estimator，直通估计器）。将偏移量加回，得到量化后的潜在表示 z_hat。
        #* 量化后的超先验表示 z_hat 的维度为: (num_camera * batch_size, N, H/64, W/64)
        params = self.hyper_decoder(z_hat)  #* params维度为: (num_camera * batch_size, 2M, H/16, W/16)
        #* 根据 out_z 参数决定返回值
        if out_z:   #* 如果 out_z 为 True:返回 params, z_likelihoods, z_hat
            return params, z_likelihoods, z_hat
        else:   #* #* 如果 out_z 为 False:返回 params, z_likelihoods,
            return params, z_likelihoods

    def compress(self, y):
        """_summary_
        ### 整体介绍 `compress` 函数的功能

        `compress` 函数用于将输入数据 `y` 压缩为二进制字符串（`z_strings`），并生成量化后的潜在表示 `z_hat` 和输出参数 `params`。
        该函数的主要作用是在编码阶段对输入数据进行压缩，以便于存储或传输。


        ### 分析 `compress` 函数的参数

        `compress` 函数有一个参数：

        1. **y (Tensor)**: 输入的特征图，通常是从主编码器输出的潜在表示。其形状为 `(batch_size, in_planes, H, W)`，其中：
        - `batch_size` 是批量大小。
        - `in_planes` 是输入通道数（默认为 192）。
        - `H` 和 `W` 分别是特征图的高度和宽度。


        ### 分析 `compress` 函数的返回值

        `compress` 函数返回一个元组 `(params, z_hat, z_strings)`，其中：

        1. **params (Tensor)**: 超先验解码器生成的输出参数，形状为 `(batch_size, out_planes, H, W)`。
        2. **z_hat (Tensor)**: 量化后的潜在表示，形状为 `(batch_size, mid_planes, H/4, W/4)`。
        3. **z_strings (list)**: 压缩后的二进制字符串列表，用于存储或传输。


        ### 高度概括 `compress` 函数的整体执行逻辑

        1. 通过超先验编码器 `hyper_encoder` 对输入 `y` 进行编码，得到潜在表示 `z`。
        2. 使用熵瓶颈层 `entropy_bottleneck` 对 `z` 进行压缩，生成二进制字符串 `z_strings`。
        3. 使用熵瓶颈层对 `z_strings` 进行解压缩，得到量化后的潜在表示 `z_hat`。
        4. 通过超先验解码器 `hyper_decoder` 对 `z_hat` 进行解码，生成输出参数 `params`。
        5. 返回 `params`、`z_hat` 和 `z_strings`。
        """
        z = self.hyper_encoder(y)   #* 通过超先验编码器 `hyper_encoder` 对输入 `y` 进行编码，得到超先验隐表示 `z`； 输出 z 的形状: (batch_size, mid_planes, H/4, W/4)
        z_strings = self.entropy_bottleneck.compress(z) #* 调用self.entropy_bottlenect(EntropyBottleneck类的对象)的compress函数对潜在表示 z 进行压缩，生成二进制字符串 z_strings
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])    #* 使用self.entropy_bottlenect(EntropyBottleneck类的对象)的decompress 方法对 z_strings 进行解压缩，得到量化后的潜在表示 z_hat
        params = self.hyper_decoder(z_hat)  #*  通过超先验解码器生成输出参数, 输出 params 的形状: (batch_size, out_planes, H, W)
        return params, z_hat, z_strings #{"strings": z_string, "shape": z.size()[-2:]}
        # 返回值:
        # params: 输出参数，形状为 (batch_size, out_planes, H, W)。
        # z_hat: 量化后的潜在表示，形状为 (batch_size, mid_planes, H/4, W/4)。
        # z_strings: 压缩后的二进制字符串列表。

    def decompress(self, strings, shape):
        #assert isinstance(strings, list) and len(strings) == 2
        z_hat = self.entropy_bottleneck.decompress(strings, shape)
        params = self.hyper_decoder(z_hat)
        return params, z_hat
    





class AutoRegressEntropy_model(nn.Module):
    def __init__(self, num_camera , N = 192, M = 32):
        """_summary_
        Note: N=192, M=32 is the best parameter so far
        """
        super().__init__()
        self.num_camera = num_camera
        self.M = M
        
        self.hyperprior = Hyperprior(in_planes=M, mid_planes=N, out_planes=M*2)
        self.context_prediction = MaskedConv2d(
            M, M*2, kernel_size=5, padding=2, stride=1
        )
        self.entropy_parameters = nn.Sequential(
            nn.Conv2d(M * 12 // 3, M * 10 // 3, 1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(M * 10 // 3, M * 8 // 3, 1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(M * 8 // 3, M * 6 // 3, 1),
        )
        self.gaussian_conditional = GaussianConditional(None)

    def forward(self, x):


        y = x   #* y: (num_camera * batch_size, M, H/16, W/16)
        params, z_likelihoods = self.hyperprior(y)  
        #* params维度为: (num_camera * batch_size, 2M, H/16, W/16)
        #* z_likelihoods 的形状为 (num_camera * batch_size, N, H/64, W/64)
        y_hat = self.gaussian_conditional.quantize(
            y, "noise" if self.training else "dequantize"
        ) #* y_hat: (num_camera * batch_size, M, H/16, W/16)
        ctx_params = self.context_prediction(y_hat) #* ctx_params :(num_camera * batch_size, 2M, H/16, W/16)
        #* torch.cat([params, ctx_params], 1) 结果: (num_camera * batch_size, 4M, H/16, W/16)
        gaussian_params = self.entropy_parameters(torch.cat([params, ctx_params], 1))   #* gaussian_params:(num_camera * batch_size, 2M, H/16, W/16)
        means_hat, scales_hat = gaussian_params.chunk(2, 1)
        #* means_hat:(num_camera * batch_size, M, H/16, W/16)
        #* scales_hat:(num_camera * batch_size, M, H/16, W/16)
        _, y_likelihoods = self.gaussian_conditional(y, scales_hat, means=means_hat)
        #* y_likelihoods (num_camera * batch_size, M, H/16, W/16)
        y_ste = quantize_ste(y-means_hat)+means_hat #* y_ste (num_camera * batch_size, M, H/16, W/16)

        return y_ste,y_likelihoods,z_likelihoods


    def aux_loss(self):
        """Return a list of the auxiliary entropy bottleneck over module(s)."""
        aux_loss_list = []
        for m in self.modules():
            if isinstance(m, CompressionModel):
                aux_loss_list.append(m.aux_loss())
        return aux_loss_list

    def fix_encoder(self):
        for p in self.hyperprior.parameters():
            p.requires_grad = False
        for p in self.context_prediction.parameters():
            p.requires_grad = False
        for p in self.entropy_parameters.parameters():
            p.requires_grad = False
        for p in self.gaussian_conditional.parameters():
            p.requires_grad = False

    def load_encoder(self, current_state_dict, checkpoint):
        
        context_prediction_dict = {k: v for k, v in checkpoint.items() if "context_prediction" in k}
        entropy_parameters_dict = {k: v for k, v in checkpoint.items() if "entropy_parameters" in k}
        gaussian_conditional_dict = {k: v for k, v in checkpoint.items() if "gaussian_conditional" in k}
        hyperprior_dict = {}
        for k, v in checkpoint.items():
            if "h_a" in k:
                hyperprior_dict[k.replace("h_a", "hyperprior.hyper_encoder")] = v
            elif "h_s" in k:
                hyperprior_dict[k.replace("h_s", "hyperprior.hyper_decoder")] = v
            elif "entropy_bottleneck" in k:
                hyperprior_dict[k.replace("entropy_bottleneck", "hyperprior.entropy_bottleneck")] = v
                
        return {"hyperprior_dict": hyperprior_dict, 
                "context_prediction_dict": context_prediction_dict, 
                "entropy_parameters_dict": entropy_parameters_dict, 
                "gaussian_conditional_dict": gaussian_conditional_dict, 
                }

    def load_state_dict(self, state_dict, strict = True):
        update_registered_buffers(
            self.gaussian_conditional,
            "gaussian_conditional",
            ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"],
            state_dict,
        )
        update_registered_buffers(
            self.hyperprior.entropy_bottleneck,
            "hyperprior.entropy_bottleneck",
            ["_quantized_cdf", "_offset", "_cdf_length"],
            state_dict,
        )
        
        hyperprior_prefix = "hyperprior."
        hyperprior_state_dict = {
            k[len(hyperprior_prefix):]: v
            for k, v in state_dict.items()
            if k.startswith(hyperprior_prefix)
        }
        # 2. 给 entropy_model 加载子字典
        self.hyperprior.load_state_dict(hyperprior_state_dict)
        
        
        super().load_state_dict(state_dict)

    def update(self, scale_table=None, force=False):
        if scale_table is None:
            scale_table = get_scale_table()
        updated = self.gaussian_conditional.update_scale_table(scale_table, force=force)
        updated |= self.hyperprior.entropy_bottleneck.update(force=force)
        #updated |= super().update(force=force)  #! 需要调用父类CompressionModel的update函数来更新他的entropy_bottle_neck
        return updated
    def compress(self,x):
        y = x
        #* 输入 y 的维度为 (batch_size, M, height/16, width/16)。
        params, z_hat, z_strings = self.hyperprior.compress(y)  
        #! z_hat 维度为: (batch_size, N, height/64, width/64), 
        #* params 维度为: (batch_size, 2 M, height/16, width/16), z_strings 是一个长度为batch的列表，z_strings[i] 表示z_hat[i]经过压缩得到的二进制码流
        #* 使用超先验模块对编码后的特征图 y 进行压缩，得到: 经过超先验解码器处理后的特征params(用于后续预测熵模型参数), 超先验特征图 z_hat 及其压缩表示 z_strings。
        
        
        
        
        
        s = 4  # scaling factor between z and y
        kernel_size = 5  # context prediction kernel size
        padding = (kernel_size - 1) // 2

        y_height = z_hat.size(2) * s    #* y_height = height/16
        y_width = z_hat.size(3) * s  #* y_width = width/16

        y_hat = F.pad(y, (padding, padding, padding, padding))  #* 对隐特征y的上下左右进行填充，得到y_hat(填充后隐特征)
        #* 使用 PyTorch 的 F.pad 函数对编码特征图 y 进行填充，以便后续的上下文预测。
        #* y_hat 的维度为 (batch_size, M, height/16 + 4, width/16 + 4)。

        # F.pad 是 PyTorch 中的一个函数，用于对张量进行填充（padding）。填充操作通常用于在张量的边界添加额外的值，以便在卷积操作中保持张量的尺寸不变，或者为某些操作提供额外的上下文信息。
        # torch.nn.functional.pad(input, pad, mode='constant', value=0) input：需要填充的张量。 pad：一个元组，指定填充的大小。对于二维张量（如图像），pad 通常是一个长度为 4 的元组 (left, right, top, bottom)，分别表示在左边、右边、顶部和底部填充的大小。
        # 变量维度：
        # 输入 y 的维度为 (batch_size, M, height/16, width/16)。
        # 输出 y_hat 的维度为 (batch_size, M, height/16 + 2*padding, width/16 + 2*padding)。
        # 举例：
        # 假设输入特征图大小为 (1, 192, 16, 16)，padding=2。
        # 输出特征图的大小为 (1, 192, 20, 20)。        
        masked_weight = self.context_prediction.weight * self.context_prediction.mask
        y_strings = []
        for i in range(y.size(0)):
            string = self._compress_ar(
                y_hat[i : i + 1],
                params[i : i + 1],
                y_height,
                y_width,
                kernel_size,
                padding,
            )   #*  _compress_ar 函数的作用是实现自回归（Auto-Regressive）压缩。它通过上下文预测模块和熵参数模块，对输入的特征图 y_hat 进行逐像素的压缩。 
            #* 该函数利用高斯条件模块计算每个像素的量化值，并通过 RANS 编码器（Range Asymmetric Numeral Systems）将这些量化值编码为一个字符串。
            y_strings.append(string)
        
        #* 至此， y_strings 是一个 长度为batch的列表，y_strings[i] 表示y_hat[i]经过压缩得到的二进制码流
        return y_strings, z_strings, z_hat     
    def _compress_ar(self, y_hat, params, height, width, kernel_size, padding):
        """_summary_
        整体功能介绍
        _compress_ar 函数的作用是实现自回归（Auto-Regressive）压缩。它通过上下文预测模块和熵参数模块，对输入的特征图 y_hat 进行逐像素的压缩。
        该函数利用高斯条件模块计算每个像素的量化值，并通过 RANS 编码器（Range Asymmetric Numeral Systems）将这些量化值编码为一个字符串。
        
        参数分析：
        y_hat：填充后的特征图张量，维度为 (1, M, height + 4, width + 4)
        params：超先验模块生成的参数张量，维度为 (1, M*2, height, width)。
        height：编码特征图的高度。 
        width：编码特征图的宽度。
        kernel_size：上下文预测模块的卷积核大小。
        padding：填充大小。
        
        返回值：
        返回一个字符串，表示压缩后的特征图。
        
        整体执行逻辑:
        - 提取高斯条件模块的相关参数(cdf, cdf_length, offsets等)
        - 初始化 RANS 编码器。
        - 逐像素遍历特征图，对每个像素进行上下文预测和熵参数计算。 
        具体来说，我们遍历每一个像素位置，然后考虑该像素附近的一个小片(5x5的区域)，这个小片称为这个像素的“上下文”，对这个小片做一个二维卷积，得到一个1x1的“上下文预测值”，作为当前像素位置的上下文信息 ctx_p；
        另一方面，使用超先验解码器得到的处理后超先验参数p; 将ctx_p 和 p 拼接起来，得到拼接后特征 g= [ctx_p , p ]
        - 将拼接后特征g 输入给 self.entropy_parameters 熵参数预测网络， 得到预测的熵参数 gaussian_params，再将gaussian_params拆分为均值参数 means_hat 和 方差参数 scales_hat
        - 使用高斯条件模块对每个像素进行量化得到y_q
        - 将量化值编码为码流字符串。
        """
        
        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        cdf_lengths = self.gaussian_conditional.cdf_length.tolist()
        offsets = self.gaussian_conditional.offset.tolist()
        #* 提取高斯条件模块的累积分布函数（CDF）、CDF长度和偏移量。
        # 变量维度：
        # cdf 是一个列表，表示量化后变量的 CDF。
        # cdf_lengths 是一个列表，表示每个 CDF 的长度。
        # offsets 是一个列表，表示偏移量。
        encoder = BufferedRansEncoder() #* 初始化 RANS 编码器，
        symbols_list = []
        indexes_list = []
        # 并创建用于存储符号和索引的列表。
        # 变量维度：
        # encoder 是一个 BufferedRansEncoder 对象。
        # symbols_list 和 indexes_list 是空列表，用于存储编码过程中的符号和索引。

        # Warning, this is slow...
        masked_weight = self.context_prediction.weight * self.context_prediction.mask   #* 带有掩码的权重
        
        #! 注意： 尽管_compress_ar的参数y_hat在输入时不是量化版本(i.e. 非量化隐变量y)，但是后通过下面的循环将y_hat变为量化后隐变量hat{y}
        #* 并且保证，对于每一个空间坐标(h,w)，y_hat[:][:][h][w]在被用到之前，都已经被更新为量化版本
        #* 因此，本质上这里的y_hat就是"量化后隐变量hat{y}"
        for h in range(height):  
            for w in range(width):
                #* 遍历特征图y_hat的每个像素位置 (h, w), 下面我们要来预测 y_hat的(h+padding,w+padding)这个位置的像素
                y_crop = y_hat[:, :, h : h + kernel_size, w : w + kernel_size]  #* 对每个像素位置，提取大小为 kernel_size x kernel_size 的局部特征图 y_crop
                #* y_crop : (1, M, 5, 5)
                ctx_p = F.conv2d(
                    y_crop,
                    masked_weight,
                    bias=self.context_prediction.bias,
                )   #* 使用上下文预测模块的权重和偏置对 y_crop 进行卷积操作(F.conv2d)，得到上下文预测值 ctx_p
                #* ctx_p : (1, 2 M, 1, 1)
                #* ctx_p 表示 使用(h+padding,w+padding)的左上角那些已经解码了的像素来预测当前位置的像素的结果
                # 1x1 conv for the entropy parameters prediction network, so
                # we only keep the elements in the "center"
                p = params[:, :, h : h + 1, w : w + 1] #* 提取超先验解码器处理后的参数 p:  (1, M*2, 1, 1)。
                gaussian_params = self.entropy_parameters(torch.cat((p, ctx_p), dim=1)) #* 将参数 p和上下文预测值ctx_p拼接后，通过熵参数模块计算高斯分布的参数。
                #* torch.cat((p, ctx_p), dim=1):  (1, 4 M, 1, 1) , gaussian_params: (1, 2 M, 1, 1)
                gaussian_params = gaussian_params.squeeze(3).squeeze(2) #* gaussian_params: (1, 2M)
                means_hat, scales_hat = gaussian_params.chunk(2, 1) #* 将高斯分布参数分离为均值 means_hat 和尺度 scales_hat
                #* means_hat: (1,M); scales_hat: (1,M); 
                    
                #* 变量维度分析：
                # p 的维度为 (batch_size, M*2, 1, 1)。
                # gaussian_params 的维度为 (batch_size, M*2, 1, 1)。
                # means_hat 和 scales_hat 的维度均为 (batch_size, M)。
                indexes = self.gaussian_conditional.build_indexes(scales_hat)    
                #* 使用高斯条件模块构建索引 indexes: (1,M)
                y_crop = y_crop[:, :, padding, padding] #*  提取中心像素值 y_crop: (1, M)
                y_q = self.gaussian_conditional.quantize(y_crop, "symbols", means_hat)  #* 使用高斯条件模块对中心像素值进行量化，得到量化值 y_q。
                #* y_q: (1, M)
                y_hat[:, :, h + padding, w + padding] = y_q + means_hat #* 更新特征图 y_hat 的(h+padding, w+padding)位置，
                
       
                                        
                
                #! i.e. y_hat的(h+padding, w+padding)位置已经被更新量化后版本了，它还尚未被用到，在用到它的时候他已经是代表 量化后隐变量hat{y}
                hp = h + padding 
                wp = w + padding
                symbols_list.extend(y_q.squeeze().tolist()) #* 将量化值压缩到码流进行传输
                indexes_list.extend(indexes.squeeze().tolist())

        encoder.encode_with_indexes(
            symbols_list, indexes_list, cdf, cdf_lengths, offsets
        )   #* 使用 RANS 编码器将符号和索引编码为字符串。
        string = encoder.flush()    #* string 是一个字节序列，表示压缩后的特征图。
        return string
        
    def decompress(self, out_dict):
        y_hat = self.decode(out_dict["strings"], out_dict["shape"])
        return y_hat

    def decode(self, strings, shape):
        """_summary_
        1. 功能概述
        decode 方法是一个解码函数，用于从编码的字符串（通常是字节序列）中恢复原始数据。
        
        2. 参数分析
        strings：一个包含编码数据的列表，通常包含两个元素：
        - strings[0]：编码后的数据，用于解码。
        - strings[1]：辅助数据，例如超参数或上下文信息。
        shape：解码后数据的形状，通常是一个元组，表示解码后张量的维度。
        
        3. 返回值
        返回解码后的张量 y_hat(量化后隐特征)，y_hat 的最终形状为 (batch_size, channels, y_height, y_width)
        
        4. 整体执行逻辑
        decode 方法的主要逻辑包括：
        验证输入：确保 strings 是一个包含两个元素的列表。
        解压超参数：从 strings[1] 中解压超参数。
        初始化解码张量：根据 shape 初始化解码张量 y_hat，并进行适当的填充。
        逐元素解码：使用自回归解码器逐元素解码 strings[0], 将解码得到的内容填到y_hat(量化后隐特征)
        去除填充：去除解码张量的填充部分，恢复原始形状。
        """
        assert isinstance(strings, list) and len(strings) == 2  #* 确保 strings 是一个包含两个元素的列表。如果不是，抛出 AssertionError。
        # FIXME: we don't respect the default entropy coder and directly call the
        # range ANS decoder
        params, z_hat = self.hyperprior.decompress(strings[1], shape)   #* 调用 self.hyperprior.decompress 方法，从 strings[1] 中解压超参数 params 和 z_hat。
        # z_hat 是解压后的张量，形状由 shape 参数决定。
        
        
        s = 4  # scaling factor between z and y
        kernel_size = 5  # context prediction kernel size
        padding = (kernel_size - 1) // 2    #* 填充padding == 2

        #* 计算 y_hat 的高度和宽度，根据 z_hat 的形状和缩放因子 s。
        y_height = z_hat.size(2) * s
        y_width = z_hat.size(3) * s

        # initialize y_hat to zeros, and pad it so we can directly work with
        # sub-tensors of size (N, C, kernel size, kernel_size)
        y_hat = torch.zeros(
            (z_hat.size(0), self.M, y_height + 2 * padding, y_width + 2 * padding),
            device=z_hat.device,
        )
        #* 初始化 y_hat 为零张量，并添加适当的填充，以便可以直接处理子张量。
        #* y_hat 的形状为 (batch_size, channels, y_height + 2 * padding, y_width + 2 * padding)
        masked_weight = self.context_prediction.weight * self.context_prediction.mask
        # torch.save(masked_weight, 'output/decompress_masked_weight.pt')
        for i, y_string in enumerate(strings[0]):   #* 遍历 strings[0] 中的每个编码字符串 y_string。
            self._decompress_ar(
                y_string,
                y_hat[i : i + 1],   #* y_hat[i:i+1] 表示y_hat当前小批量中的第i个样本，y_hat形状为(1,M,height/16+4, width/16+4)
                params[i : i + 1],
                y_height,
                y_width,
                kernel_size,
                padding,
            )   #* 调用 _decompress_ar 方法，逐元素解码 y_string，并将结果存储在 y_hat 中。
          

        y_hat = F.pad(y_hat, (-padding, -padding, -padding, -padding))  #* 使用 F.pad 方法去除 y_hat 的填充部分，恢复原始形状。
        #* y_hat 的最终形状为 (batch_size, channels, y_height, y_width)
        
   
        
        return y_hat
    def _decompress_ar(self, y_string, y_hat, params, height, width, kernel_size, padding):
        """_summary_
        1. 功能概述
        _decompress_ar 是一个自回归解码函数，用于逐像素解码输入的字节流 y_string，并恢复原始张量 y_hat。
        它利用上下文预测和高斯条件模型来解码每个像素值。这种方法通常用于图像压缩和视频编码中的熵解码。
        
        2. 参数分析
        y_string：编码后的字节流，用于解码。
        y_hat：初始化为零的张量，用于存储解码后的结果。
        params：超参数张量，包含解码所需的额外信息。
        height：解码后张量的高度。
        width：解码后张量的宽度。
        kernel_size：上下文预测卷积核的大小。
        padding：填充大小，用于处理边界情况。
        
        3. 返回值
        该方法没有返回值，但会直接修改输入张量 y_hat，将解码后的值填充到其中。
        
        4. 整体执行逻辑
        _decompress_ar 的主要逻辑包括：
        - 初始化解码器：创建 RansDecoder 实例并设置输入字节流。
        - 逐像素解码：通过上下文预测和高斯条件模型逐像素解码输入字节流。
        - 更新解码张量：将解码后的值填充到 y_hat 中。
        """
        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        cdf_lengths = self.gaussian_conditional.cdf_length.tolist()
        offsets = self.gaussian_conditional.offset.tolist()


        decoder = RansDecoder() #* 创建一个 RansDecoder 实例，用于解码输入字节流。
        decoder.set_stream(y_string)    #* 调用 set_stream 方法，将输入字节流 y_string 设置为解码器的输入。
        masked_weight = self.context_prediction.weight * self.context_prediction.mask
        # Warning: this is slow due to the auto-regressive nature of the
        # decoding... See more recent publication where they use an
        # auto-regressive module on chunks of channels for faster decoding...
        #* 下面这个循环，用(h,w)位置一个5x5的小片作为“上下文”来预测 (h+2,w+2)位置的y_hat
        for h in range(height):
            for w in range(width):
                #* 遍历每个像素位置 (h, w)
                # only perform the 5x5 convolution on a cropped tensor
                # centered in (h, w)
                
                y_crop = y_hat[:, :, h : h + kernel_size, w : w + kernel_size]  #* 从 y_hat 中裁剪出以 (h, w) 为中心的 kernel_size x kernel_size 的子张量 y_crop。
                #* y_crop : (1, M, 5, 5)
                ctx_p = F.conv2d(
                    y_crop,
                    masked_weight,
                    bias=self.context_prediction.bias,
                )   #* 使用上下文预测卷积层 self.context_prediction 对 y_crop 进行卷积，得到上下文预测值 ctx_p。
                #* ctx_p : (1, 2 M, 1, 1)
                # 1x1 conv for the entropy parameters prediction network, so
                # we only keep the elements in the "center"
                p = params[:, :, h : h + 1, w : w + 1]  #* p:  (1, M*2, 1, 1)。
                gaussian_params = self.entropy_parameters(torch.cat((p, ctx_p), dim=1)) #* 将 p 和 ctx_p 拼接起来，通过熵参数预测网络 self.entropy_parameters 得到高斯参数 means_hat 和 scales_hat。
                #* torch.cat((p, ctx_p), dim=1):  (1, 4 M, 1, 1) , gaussian_params: (1, 2 M, 1, 1)
                means_hat, scales_hat = gaussian_params.chunk(2, 1)
                #* means_hat: (1,M); scales_hat: (1,M,1,1);
                #* means_hat 表示 高斯分布的均值， scales_hat 表示高斯分布的方差
                indexes = self.gaussian_conditional.build_indexes(scales_hat)   #* 使用 self.gaussian_conditional.build_indexes 构建索引 indexes
                #* 使用高斯条件模块构建索引 indexes: (1,M,1,1)
                rv = decoder.decode_stream(
                    indexes.squeeze().tolist(), cdf, cdf_lengths, offsets
                )   #* 调用 decoder(RansDecoder).decode_stream 解码当前像素值 rv(i.e. 量化后隐特征y_hat)
                rv = torch.Tensor(rv).reshape(1, -1, 1, 1)
                rv = self.gaussian_conditional.dequantize(rv, means_hat)    #* 对rv进行反量化操作，rv = rv + means_hat
                #* rv: (1,M,1,1)
                hp = h + padding
                wp = w + padding
                y_hat[:, :, hp : hp + 1, wp : wp + 1] = rv  #* 将解码后的值 rv 填充到 y_hat 的相应位置, i.e. 空间位置为 (h+padding, w+padding)



