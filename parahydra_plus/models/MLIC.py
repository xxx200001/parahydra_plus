import torch
import math
from torch import nn
from compressai.models.utils import update_registered_buffers
from compressai.entropy_models import GaussianConditional
from compressai.models import CompressionModel, get_scale_table
from compressai.ops import quantize_ste,quantize_ste
import torch.nn.functional as F
import copy
import time
from compressai.ans import BufferedRansEncoder, RansDecoder
from parahydra_plus.lib.transform.analysis import HyperAnalysis
from parahydra_plus.lib.transform.synthesis import HyperSynthesis
from parahydra_plus.lib.transform.local_context import LocalContext
from parahydra_plus.lib.transform.channel_context import ChannelContext
from parahydra_plus.lib.transform.context import LinearGlobalInterContext,LinearGlobalIntraContext
from parahydra_plus.lib.transform.entropy import EntropyParameters
from parahydra_plus.lib.transform.quantization import LatentResidualPrediction
from parahydra_plus.lib.ckbd import ckbd_anchor,ckbd_nonanchor,ckbd_split,compress_anchor,compress_nonanchor,\
decompress_anchor,decompress_nonanchor,ckbd_merge


class MLIC(CompressionModel):
    """_summary_
    MLIC类实现了一种熵模型
    """
    def __init__(self, N=192,
        M=320,
        slice_sizes = None,
        context_window = 5,
        act = nn.GELU):
        """_summary_
        1. __init__ 方法的整体功能
        __init__ 方法是 MLIC类的初始化构造函数，用于初始 MLIC类的各参数与层结构。
        self.N:用于超先验网络的通道数
        self.M:输入特征的通道数
        self.context_window:局部窗口的尺寸
        self.slice_num:通道划分的数量
        self.slice_ch:每个划分所包含的通道数
        self.h_a:超先验合成变换网络，输入为y，输出为z，输入通道数为M，输出通道数为N
        self.h_s:超先验分析变换网络，输入为z_hat，输出为超先验参数，输入通道数为N，输出通道数为M*2
        self.gaussian_conditional:高斯条件熵模型网络
        self.local_context:一批局部空间上下文网络，输入通道数为slice_ch，输出通道数为slice_ch*2
        self.channel_context:一批通道上下文网络，输入通道数为slice_ch*i，输出通道数为slice_ch*2，当处理第一个切片时，无效
        self.global_inter_context:一批切片间全局上下文网络，输入通道数为slice_ch*i，输出通道数为slice_ch*2，当处理第一个切片时，无效
        self.global_intra_context:一批切片内全局上下文网络，输入通道数为slice_ch，输出通道数为slice_ch*2，当处理第一个切片时，无效
        self.entropy_parameters_anchor:一批用于生成锚点的熵参数网络，当处理第一个切片时，输入通道数为M*2，输出通道数为slice_ch*2，否则输入通道数为M*2+slice_ch*6，输出通道数为slice_ch*2
        self.entropy_parameters_nonanchor:一批用于生成非锚点的熵参数网络，当处理第一个切片时，输入通道数为M*2+slice_ch*2，输出通道数为slice_ch*2，否则输入通道数为M*2+slice_ch*10，输出通道数为slice_ch*2
        self.lrp_anchor:一批用于预测锚点因量化而产生的潜在残差的网络，输入通道数为M+(i+1)*slice_ch，输出通道数为slice_ch
        self.lrp_nonanchor:一批用于预测非锚点因量化而产生的潜在残差的网络，输入通道数为M+(i+1)*slice_ch，输出通道数为slice_ch
        2. __init__ 方法的参数
        N:超先验网络的通道数
        M:输入特征的通道数
        slice_num:切片的数量
        context_window:局部窗口的尺寸
        act:激活函数，默认为GELU
        """
        super().__init__(N)

        if slice_sizes is None:
            slice_sizes = [M // 4] * 4  # 默认均匀切分
        assert sum(slice_sizes) == M, f"slice_sizes之和({sum(slice_sizes)})必须等于M({M})"

        self.N = N
        self.M = M
        self.context_window = context_window
        self.slice_sizes = slice_sizes  #* 每个切片的通道数列表，支持非均匀切片
        self.slice_num = len(slice_sizes)

        # self.g_a = AnalysisTransform(N=N, M=M)
        # self.g_s = SynthesisTransform(N=N, M=M)

        self.h_a = HyperAnalysis(M=M, N=N)
        self.h_s = HyperSynthesis(M=M, N=N)

        # Gussian Conditional
        self.gaussian_conditional = GaussianConditional(None)

        self.local_context = nn.ModuleList(
            LocalContext(dim=slice_sizes[i])
            for i in range(self.slice_num)
        )

        # self.channel_context = Parallax_ChannelContext(in_dim = self.slice_ch , out_dim=self.slice_ch)
        self.channel_context = nn.ModuleList(
            ChannelContext(in_dim=sum(slice_sizes[:i]), out_dim=slice_sizes[i]) if i else None
            for i in range(self.slice_num)
        )

        # Global Reference for non-anchors
        # num_heads 必须整除 dim，否则 aggregated_values 通道数 < dim 导致 reprojection 崩溃
        def _safe_heads(dim, target):
            for n in range(target, 0, -1):
                if dim % n == 0:
                    return n
            return 1

        self.global_inter_context = nn.ModuleList(
            LinearGlobalInterContext(
                dim=sum(slice_sizes[:i]),
                out_dim=slice_sizes[i] * 2,
                num_heads=_safe_heads(sum(slice_sizes[:i]), sum(slice_sizes[:i]) // slice_sizes[i])
            ) if i else None
            for i in range(self.slice_num)
        )
        self.global_intra_context = nn.ModuleList(
            LinearGlobalIntraContext(dim=slice_sizes[i], dim_kq=slice_sizes[i-1]) if i else None
            for i in range(self.slice_num)
        )
        self.entropy_parameters_anchor = nn.ModuleList(
            EntropyParameters(in_dim=M * 2 + slice_sizes[i] * 3, out_dim=slice_sizes[i] * 2)
            if i else EntropyParameters(in_dim=M * 2, out_dim=slice_sizes[i] * 2)
            for i in range(self.slice_num)
        )
        self.entropy_parameters_nonanchor = nn.ModuleList(
            EntropyParameters(in_dim=M * 2 + slice_sizes[i] * 7, out_dim=slice_sizes[i] * 2)
            if i else EntropyParameters(in_dim=M * 2 + slice_sizes[i] * 2, out_dim=slice_sizes[i] * 2)
            for i in range(self.slice_num)
        )

        # Latent Residual Prediction
        self.lrp_anchor = nn.ModuleList(
            LatentResidualPrediction(in_dim=M + sum(slice_sizes[:i+1]), out_dim=slice_sizes[i])
            for i in range(self.slice_num)
        )
        self.lrp_nonanchor = nn.ModuleList(
            LatentResidualPrediction(in_dim=M + sum(slice_sizes[:i+1]), out_dim=slice_sizes[i])
            for i in range(self.slice_num)
        )


    def forward(self, x):
        """
        Using checkerboard context model with mask attention
        which divides y into anchor and non-anchor parts
        non-anchor use anchor as spatial context
        In addition, a channel-wise entropy model is used, too.
        Args:
            x: [B, 3, H, W]
        return:
            x_hat: [B, 3, H, W]
            y_likelihoods: [B, M, H // 16, W // 16]
            z_likelihoods: [B, N, H // 64, W // 64]
            likelihoods: y_likelihoods, z_likelihoods
        """
        # self.update_resolutions(x.size(2) // 16, x.size(3) // 16)
        self.update_resolutions(x.size(2) , x.size(3) )
        # y = self.g_a(x)
        y = x 
        #y的维度为（num_camera*B, M, H/16, W/16）
        z = self.h_a(y) #将y输入到超先验编码器中，得到z
        #z的维度为（num_camera*B, N, H/64, W/64）
        _, z_likelihoods = self.entropy_bottleneck(z)#将z输入到熵瓶颈网络中，得到z_likelihoods
        #z_likelihoods的维度为（num_camera*B, N, H/64, W/64）
        z_offset = self.entropy_bottleneck._get_medians()#得到分布的中位值作为偏移量
        #z_offset的维度为（num_camera*B, N, H/64, W/64）
        z_hat = quantize_ste(z - z_offset) + z_offset #将z减去偏移量后进行量化，再加上偏移量，得到z_hat
        #z_hat的维度为（num_camera*B, N, H/64, W/64）

        # Hyper-parameters
        hyper_params = self.h_s(z_hat) #将z_hat输入到超先验解码器中，得到超先验参数
        #hyper_params的维度为（num_camera*B, M*2, H/16, W/16）
        hyper_scales, hyper_means = hyper_params.chunk(2, 1) #将超先验参数分为两部分，分别为超先验的标准差和均值
        # hyper_scales的维度为（num_camera*B, M, H/16, W/16）

        y_slices = torch.split(y, self.slice_sizes, dim=1) #将y按slice_sizes切分（支持非均匀切片）
        # y_slices是一个长度为slice_num的列表，每个元素是一个维度为（num_camera*B, M/slice_num, H/16, W/16）的张量
        y_hat_slices = [] #初始化y_hat_slices为空列表，用于存储每个slice的预测值
        y_likelihoods = [] #初始化y_likelihoods为空列表，用于存储每个slice的似然值
        for idx, y_slice in enumerate(y_slices):#遍历每一个切片
            slice_anchor, slice_nonanchor = ckbd_split(y_slice) #将每个切片中的锚点与非锚点分开
            # slice_anchor 和 slice_nonanchor的维度为（num_camera*B, M/slice_num, H/16, W/16）
            #* 对于当前循环， y_hat_slices : 是一个长度为 idx的列表，列表中每个元素的维度为 （num_camera*B, slice_ch, H/16, W/16）
            if idx == 0:#对于第一个切片进行处理
                # Anchor
                params_anchor = self.entropy_parameters_anchor[idx](hyper_params)#利用得到的超先验参数生成锚点的熵参数
                # params_anchor的维度为（num_camera*B, slice_ch*2, H/16, W/16）
                scales_anchor, means_anchor = params_anchor.chunk(2, 1) #将锚点的熵参数分为两部分，分别为锚点的标准差和均值
                # split means and scales of anchor
                scales_anchor = ckbd_anchor(scales_anchor) #按照棋盘格模式对锚点的的标准差进行提取
                # scales_anchor的维度为（num_camera*B, slice_ch, H/16, W/16）
                means_anchor = ckbd_anchor(means_anchor) #按照棋盘格模式对锚点的均值进行提取
                # means_anchor的维度为（num_camera*B, slice_ch, H/16, W/16）
                # round anchor
                slice_anchor = quantize_ste(slice_anchor - means_anchor) + means_anchor #利用锚点的均值对锚点进行量化
                # predict residuals cause by round
                lrp_anchor = self.lrp_anchor[idx](torch.cat(([hyper_means] + y_hat_slices + [slice_anchor]), dim=1))
                #* hyper_means ： （num_camera*B, M, H/16, W/16）; y_hat_slices : 是一个长度为 idx的列表，列表中每个元素的维度为 （num_camera*B, slice_ch, H/16, W/16） ；slice_anchor: （num_camera*B, slice_ch, H/16, W/16）
                
                # 将超先验的均值，之前预测的切片，以及当前切片的锚点拼接后 torch.cat(([hyper_means] + y_hat_slices + [slice_anchor]), dim=1) ; 
                #* 得到变量的维度为: （num_camera*B, M + (idx+1)*slice_ch, H/16, W/16）; 输入到锚点的潜在残差预测网络中，得到潜在残差
                # lrp_anchor的维度为（num_camera*B, slice_ch, H/16, W/16）
                slice_anchor = slice_anchor + ckbd_anchor(lrp_anchor) #将锚点的潜在残差加到锚点上，进行修正
                #* slice_anchor 的维度为（num_camera*B, slice_ch, H/16, W/16）
                
                # Non-anchor
                # local_ctx: [B, H, W, 2 * C]
                local_ctx = self.local_context[idx](slice_anchor)#利用当前切片的锚点生成局部空间上下文
                # local_ctx的维度为（num_camera*B, slice_ch*2, H/16, W/16）
                params_nonanchor = self.entropy_parameters_nonanchor[idx](torch.cat([local_ctx, hyper_params], dim=1))
                #利用局部空间上下文和超先验参数生成非锚点的熵参数
                # params_nonanchor的维度为（num_camera*B, slice_ch*2, H/16, W/16）
                scales_nonanchor, means_nonanchor = params_nonanchor.chunk(2, 1)#将非锚点的熵参数分为两部分，分别为非锚点的标准差和均值
                # split means and scales of nonanchor
                #* scales_nonanchor, means_nonanchor 的维度均为: （num_camera*B, slice_ch, H/16, W/16）
                scales_nonanchor = ckbd_nonanchor(scales_nonanchor) #按照棋盘格模式对非锚点的的标准差进行提取
                means_nonanchor = ckbd_nonanchor(means_nonanchor)#按照棋盘格模式对非锚点的均值进行提取
                # merge means and scales of anchor and nonanchor
                scales_slice = ckbd_merge(scales_anchor, scales_nonanchor)
                means_slice = ckbd_merge(means_anchor, means_nonanchor)
                #将锚点和非锚点的标准差和均值进行合并
                #合并后的标准差和均值的维度为（num_camera*B, slice_ch, H/16, W/16）
                _, y_slice_likelihoods = self.gaussian_conditional(y_slice, scales_slice, means_slice)
                #将当前切片，合并后的标准差和均值输入到高斯条件熵模型中，得到当前切片的似然估计值
                #* y_slice_likelihoods的维度为（num_camera*B, slice_ch, H/16, W/16）
                # round slice_nonanchor
                slice_nonanchor = quantize_ste(slice_nonanchor - means_nonanchor) + means_nonanchor#利用非锚点的均值对非锚点进行量化
                y_hat_slice = slice_anchor + slice_nonanchor#将锚点和非锚点的量化结果相加，得到当前切片的初步重建值
                #* y_hat_slice的维度为（num_camera*B, slice_ch, H/16, W/16）
                # predict residuals cause by round
                lrp_nonanchor = self.lrp_nonanchor[idx](torch.cat(([hyper_means] + y_hat_slices + [y_hat_slice]), dim=1))
                #将超先验的均值，之前预测的切片，以及当前切片的初步重建值拼接后输入到非锚点的潜在残差预测网络中，得到潜在残差
                y_hat_slice = y_hat_slice + ckbd_nonanchor(lrp_nonanchor)#将潜在残差加到初步重建值上，进行修正
                #* y_hat_slice的维度为（num_camera*B, slice_ch, H/16, W/16）
                y_hat_slices.append(y_hat_slice)#将当前切片的重建值加入到y_hat_slices中
                y_likelihoods.append(y_slice_likelihoods)#将当前切片的似然估计值加入到y_likelihoods中

            else:#对于除第一个切片外的其他切片进行处理
                 
                global_inter_ctx = self.global_inter_context[idx](torch.cat(y_hat_slices, dim=1)) 
                #*torch.cat(y_hat_slices, dim=1) 得到的变量的维度为: （num_camera*B, slice_ch*idx, H/16, W/16）
                #将之前所有切片的重建值拼接后输入到切片间全局上下文网络中，得到切片间全局上下文
                #* global_inter_ctx的维度为（num_camera*B, slice_ch*2, H/16, W/16）
                channel_ctx = self.channel_context[idx](torch.cat(y_hat_slices, dim=1))
                #将之前所有切片的重建值拼接后输入到通道上下文网络中，得到通道上下文
                #* channel_ctx的维度为（num_camera*B, slice_ch*4, H/16, W/16）
                #* hyper_params： （num_camera*B, 2* M, H/16, W/16）
                #* Anchor(Use channel context and hyper params)
                params_anchor = self.entropy_parameters_anchor[idx](torch.cat([global_inter_ctx, channel_ctx, hyper_params], dim=1))
                #* torch.cat([global_inter_ctx, channel_ctx, hyper_params], dim=1) 的维度为: （num_camera*B, 2* M + 6*slice_ch, H/16, W/16）
                #利用通道上下文和超先验参数生成锚点的熵参数
                # params_anchor的维度为（num_camera*B, slice_ch*2, H/16, W/16）
                scales_anchor, means_anchor = params_anchor.chunk(2, 1)#将锚点的熵参数分为两部分，分别为锚点的标准差和均值
                # split means and scales of anchor
                scales_anchor = ckbd_anchor(scales_anchor)
                means_anchor = ckbd_anchor(means_anchor)
                #按照棋盘格模式对锚点的的标准差和均值进行提取
                # round anchor
                slice_anchor = quantize_ste(slice_anchor - means_anchor) + means_anchor #利用锚点的均值对锚点进行量化
                # predict residuals cause by round
                lrp_anchor = self.lrp_anchor[idx](torch.cat(([hyper_means] + y_hat_slices + [slice_anchor]), dim=1))
                #将超先验的均值，之前预测的切片，以及当前切片的锚点拼接后输入到锚点的潜在残差预测网络中，得到潜在残差
                slice_anchor = slice_anchor + ckbd_anchor(lrp_anchor)
                #将潜在残差加到锚点上，进行修正
                #slice_anchor的维度为（num_camera*B, slice_ch, H/16, W/16）

                #* Non-anchor(Use spatial context, channel context and hyper params)
                global_intra_ctx = self.global_intra_context[idx](y_hat_slices[-1], slice_anchor)
                #将前一个切片的重建值和当前切片的锚点输入到切片内全局上下文网络中，得到切片内全局上下文
                # ctx_params: [B, H, W, 2 * C]
                local_ctx = self.local_context[idx](slice_anchor)#利用当前切片的锚点生成局部空间上下文
                params_nonanchor = self.entropy_parameters_nonanchor[idx](torch.cat([local_ctx, global_intra_ctx, global_inter_ctx, channel_ctx, hyper_params], dim=1))
                #利用局部空间上下文，切片内全局上下文，切片间全局上下文，通道上下文和超先验参数生成非锚点的熵参数
                # params_nonanchor的维度为（num_camera*B, slice_ch*2, H/16, W/16）
                scales_nonanchor, means_nonanchor = params_nonanchor.chunk(2, 1)#将非锚点的熵参数分为两部分，分别为非锚点的标准差和均值
                # split means and scales of nonanchor
                scales_nonanchor = ckbd_nonanchor(scales_nonanchor)
                means_nonanchor = ckbd_nonanchor(means_nonanchor)
                #按照棋盘格模式对非锚点的的标准差和均值进行提取
                # merge means and scales of anchor and nonanchor
                scales_slice = ckbd_merge(scales_anchor, scales_nonanchor)
                means_slice = ckbd_merge(means_anchor, means_nonanchor)
                #将锚点和非锚点的标准差和均值进行合并
                _, y_slice_likelihoods = self.gaussian_conditional(y_slice, scales_slice, means_slice)
                #将当前切片，合并后的标准差和均值输入到高斯条件熵模型中，得到当前切片的似然估计值
                #y_slice_likelihoods的维度为（num_camera*B, slice_ch, H/16, W/16）
                # round slice_nonanchor
                slice_nonanchor = quantize_ste(slice_nonanchor - means_nonanchor) + means_nonanchor#利用非锚点的均值对非锚点进行量化
                y_hat_slice = slice_anchor + slice_nonanchor #将锚点和非锚点的量化结果相加，得到当前切片的初步重建值
                # predict residuals cause by round
                lrp_nonanchor = self.lrp_nonanchor[idx](torch.cat(([hyper_means] + y_hat_slices + [y_hat_slice]), dim=1))
                #将超先验的均值，之前预测的切片，以及当前切片的初步重建值拼接后输入到非锚点的潜在残差预测网络中，得到潜在残差
                y_hat_slice = y_hat_slice + ckbd_nonanchor(lrp_nonanchor)#将潜在残差加到初步重建值上，进行修正
                #y_hat_slice的维度为（num_camera*B, slice_ch, H/16, W/16）
                y_hat_slices.append(y_hat_slice)#将当前切片的重建值加入到y_hat_slices中
                y_likelihoods.append(y_slice_likelihoods)#将当前切片的似然估计值加入到y_likelihoods中

        y_hat = torch.cat(y_hat_slices, dim=1) #将所有切片的重建值拼接起来，得到最终的重建值
        #y_hat的维度为（num_camera*B, M, H/16, W/16）
        y_likelihoods = torch.cat(y_likelihoods, dim=1)#将所有切片的似然估计值拼接起来，得到最终的似然估计值
        #y_likelihoods的维度为（num_camera*B, M, H/16, W/16）

        return y_hat,  y_likelihoods,  z_likelihoods #返回y_hat, y_likelihoods, z_likelihoods
        #y_hat的维度为（num_camera*B, M, H/16, W/16）
        #y_likelihoods的维度为（num_camera*B, M, H/16, W/16）
        #z_likelihoods的维度为（num_camera*B, N, H/64, W/64）
        
        return {
            "x_hat": x_hat,
            "likelihoods": {"y_likelihoods": y_likelihoods, "z_likelihoods": z_likelihoods}
        }

    def update_resolutions(self, H, W):
        for i in range(len(self.global_intra_context)):
            if i == 0:
                self.local_context[i].update_resolution(H, W, next(self.parameters()).device, mask=None)
            else:
                self.local_context[i].update_resolution(H, W, next(self.parameters()).device, mask=self.local_context[0].attn_mask)

    def compress(self, x):
        torch.cuda.synchronize()
        start_time = time.time()
        y = x
        z = self.h_a(y)
        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])
        hyper_params = self.h_s(z_hat)
        y_strings = []
        for i in range(y.size(0)):
            y_string = self._compress_ar(y[i:i+1], hyper_params[i:i+1])
            y_strings.append(y_string)
        torch.cuda.synchronize()
        end_time = time.time()

        cost_time = end_time - start_time
        return y_strings, z_strings, z_hat
    
    def _compress_ar(self,y_hat,hyper_params):
        hyper_scales, hyper_means = hyper_params.chunk(2, 1)
        y_slices = torch.split(y_hat, self.slice_sizes, dim=1)
        y_hat_slices = []

        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        cdf_lengths = self.gaussian_conditional.cdf_length.reshape(-1).int().tolist()
        offsets = self.gaussian_conditional.offset.reshape(-1).int().tolist()
        encoder = BufferedRansEncoder()
        symbols_list = []
        indexes_list = []
        

        for idx, y_slice in enumerate(y_slices):
            slice_anchor, slice_nonanchor = ckbd_split(y_slice)
            if idx == 0:
                # Anchor
                params_anchor = self.entropy_parameters_anchor[idx](hyper_params)
                scales_anchor, means_anchor = params_anchor.chunk(2, 1)
                # split means and scales of anchor
                scales_anchor = ckbd_anchor(scales_anchor)
                means_anchor = ckbd_anchor(means_anchor)
                # round and compress anchor
                slice_anchor = compress_anchor(self.gaussian_conditional, slice_anchor, scales_anchor, means_anchor, symbols_list, indexes_list)
                # predict residuals caused by round
                lrp_anchor = self.lrp_anchor[idx](torch.cat(([hyper_means] + y_hat_slices + [slice_anchor]), dim=1))
                slice_anchor = slice_anchor + ckbd_anchor(lrp_anchor)
                # Non-anchor
                # local_ctx: [B,2 * C, H, W]
                local_ctx = self.local_context[idx](slice_anchor)
                params_nonanchor = self.entropy_parameters_nonanchor[idx](torch.cat([local_ctx, hyper_params], dim=1))
                scales_nonanchor, means_nonanchor = params_nonanchor.chunk(2, 1)
                # split means and scales of nonanchor
                scales_nonanchor = ckbd_nonanchor(scales_nonanchor)
                means_nonanchor = ckbd_nonanchor(means_nonanchor)
                # round and compress nonanchor
                slice_nonanchor = compress_nonanchor(self.gaussian_conditional, slice_nonanchor, scales_nonanchor, means_nonanchor, symbols_list, indexes_list)
                # predict residuals caused by round
                lrp_nonanchor = self.lrp_nonanchor[idx](torch.cat(([hyper_means] + y_hat_slices + [slice_nonanchor + slice_anchor]), dim=1))
                slice_nonanchor = slice_nonanchor + ckbd_nonanchor(lrp_nonanchor)
                y_hat_slices.append(slice_nonanchor + slice_anchor)

            else:
                # Anchor
                global_inter_ctx = self.global_inter_context[idx](torch.cat(y_hat_slices, dim=1))
                channel_ctx = self.channel_context[idx](torch.cat(y_hat_slices, dim=1))
                params_anchor = self.entropy_parameters_anchor[idx](torch.cat([global_inter_ctx, channel_ctx, hyper_params], dim=1))
                scales_anchor, means_anchor = params_anchor.chunk(2, 1)
                # split means and scales of anchor
                scales_anchor = ckbd_anchor(scales_anchor)
                means_anchor = ckbd_anchor(means_anchor)
                # round and compress anchor
                slice_anchor = compress_anchor(self.gaussian_conditional, slice_anchor, scales_anchor, means_anchor, symbols_list, indexes_list)
                # predict residuals caused by round
                lrp_anchor = self.lrp_anchor[idx](torch.cat(([hyper_means] + y_hat_slices + [slice_anchor]), dim=1))
                slice_anchor = slice_anchor + ckbd_anchor(lrp_anchor)
                # Non-anchor
                global_intra_ctx = self.global_intra_context[idx](y_hat_slices[-1], slice_anchor)
                # local_ctx: [B,2 * C, H, W]
                local_ctx = self.local_context[idx](slice_anchor)
                params_nonanchor = self.entropy_parameters_nonanchor[idx](torch.cat([local_ctx, global_intra_ctx, global_inter_ctx, channel_ctx, hyper_params], dim=1))
                scales_nonanchor, means_nonanchor = params_nonanchor.chunk(2, 1)
                # split means and scales of nonanchor
                scales_nonanchor = ckbd_nonanchor(scales_nonanchor)
                means_nonanchor = ckbd_nonanchor(means_nonanchor)
                # round and compress nonanchor
                slice_nonanchor = compress_nonanchor(self.gaussian_conditional, slice_nonanchor, scales_nonanchor, means_nonanchor, symbols_list, indexes_list)
                # predict residuals caused by round
                lrp_nonanchor = self.lrp_nonanchor[idx](torch.cat(([hyper_means] + y_hat_slices + [slice_nonanchor + slice_anchor]), dim=1))
                slice_nonanchor = slice_nonanchor + ckbd_nonanchor(lrp_nonanchor)
                y_hat_slices.append(slice_nonanchor + slice_anchor)

        encoder.encode_with_indexes(symbols_list, indexes_list, cdf, cdf_lengths, offsets)
        y_string = encoder.flush()
        return y_string
    
    def decompress(self, strings, shape):
        torch.cuda.synchronize()
        start_time = time.time()
        y_hat = []
        z_strings = strings[1]
        z_hat = self.entropy_bottleneck.decompress(z_strings, shape)
        self.update_resolutions(z_hat.size(2) * 4, z_hat.size(3) * 4)
        hyper_params = self.h_s(z_hat)
        for i, y_string in enumerate(strings[0]):
            y = self._decompress_ar(y_string, hyper_params[i:i+1])
            y_hat.append(y)
        y_hat = torch.cat(y_hat, dim=0)
        torch.cuda.synchronize()
        end_time = time.time()

        cost_time = end_time - start_time
        return y_hat
    
    def _decompress_ar(self,strings,hyper_params):
        hyper_scales, hyper_means = hyper_params.chunk(2, 1)
        y_hat_slices = []
        y_strings = strings
        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        cdf_lengths = self.gaussian_conditional.cdf_length.reshape(-1).int().tolist()
        offsets = self.gaussian_conditional.offset.reshape(-1).int().tolist()
        decoder = RansDecoder()
        decoder.set_stream(y_strings)

        for idx in range(self.slice_num):
            if idx == 0:
                # Anchor
                params_anchor = self.entropy_parameters_anchor[idx](hyper_params)
                scales_anchor, means_anchor = params_anchor.chunk(2, 1)
                # split means and scales of anchor
                scales_anchor = ckbd_anchor(scales_anchor)
                means_anchor = ckbd_anchor(means_anchor)
                # decompress anchor
                slice_anchor = decompress_anchor(self.gaussian_conditional, scales_anchor, means_anchor, decoder, cdf, cdf_lengths, offsets)
                # predict residuals caused by round
                lrp_anchor = self.lrp_anchor[idx](torch.cat(([hyper_means] + y_hat_slices + [slice_anchor]), dim=1))
                slice_anchor = slice_anchor + ckbd_anchor(lrp_anchor)
                # Non-anchor
                # local_ctx: [B,2 * C, H, W]
                local_ctx = self.local_context[idx](slice_anchor)
                params_nonanchor = self.entropy_parameters_nonanchor[idx](torch.cat([local_ctx, hyper_params], dim=1))
                scales_nonanchor, means_nonanchor = params_nonanchor.chunk(2, 1)
                # split means and scales of nonanchor
                scales_nonanchor = ckbd_nonanchor(scales_nonanchor)
                means_nonanchor = ckbd_nonanchor(means_nonanchor)
                # decompress non-anchor
                slice_nonanchor = decompress_nonanchor(self.gaussian_conditional, scales_nonanchor, means_nonanchor, decoder, cdf, cdf_lengths, offsets)
                # predict residuals caused by round
                lrp_nonanchor = self.lrp_nonanchor[idx](torch.cat(([hyper_means] + y_hat_slices + [slice_nonanchor + slice_anchor]), dim=1))
                slice_nonanchor = slice_nonanchor + ckbd_nonanchor(lrp_nonanchor)
                y_hat_slices.append(slice_nonanchor + slice_anchor)

            else:
                # Anchor
                global_inter_ctx = self.global_inter_context[idx](torch.cat(y_hat_slices, dim=1))
                channel_ctx = self.channel_context[idx](torch.cat(y_hat_slices, dim=1))
                params_anchor = self.entropy_parameters_anchor[idx](torch.cat([global_inter_ctx, channel_ctx, hyper_params], dim=1))
                scales_anchor, means_anchor = params_anchor.chunk(2, 1)
                # split means and scales of anchor
                scales_anchor = ckbd_anchor(scales_anchor)
                means_anchor = ckbd_anchor(means_anchor)
                # decompress anchor
                slice_anchor = decompress_anchor(self.gaussian_conditional, scales_anchor, means_anchor, decoder, cdf, cdf_lengths, offsets)
                # predict residuals caused by round
                lrp_anchor = self.lrp_anchor[idx](torch.cat(([hyper_means] + y_hat_slices + [slice_anchor]), dim=1))
                slice_anchor = slice_anchor + ckbd_anchor(lrp_anchor)
                # Non-anchor
                # Non-anchor
                global_intra_ctx = self.global_intra_context[idx](y_hat_slices[-1], slice_anchor)
                # local_ctx: [B,2 * C, H, W]
                local_ctx = self.local_context[idx](slice_anchor)
                params_nonanchor = self.entropy_parameters_nonanchor[idx](torch.cat([local_ctx, global_intra_ctx, global_inter_ctx, channel_ctx, hyper_params], dim=1))
                scales_nonanchor, means_nonanchor = params_nonanchor.chunk(2, 1)
                # split means and scales of nonanchor
                scales_nonanchor = ckbd_nonanchor(scales_nonanchor)
                means_nonanchor = ckbd_nonanchor(means_nonanchor)
                # decompress non-anchor
                slice_nonanchor = decompress_nonanchor(self.gaussian_conditional, scales_nonanchor, means_nonanchor, decoder, cdf, cdf_lengths, offsets)
                # predict residuals caused by round
                lrp_nonanchor = self.lrp_nonanchor[idx](torch.cat(([hyper_means] + y_hat_slices + [slice_nonanchor + slice_anchor]), dim=1))
                slice_nonanchor = slice_nonanchor + ckbd_nonanchor(lrp_nonanchor)
                y_hat_slices.append(slice_nonanchor + slice_anchor)

        y_hat = torch.cat(y_hat_slices, dim=1)
        return y_hat
    
    def load_state_dict(self, state_dict):
        # 手动过滤掉 checkpoint 中不存在的 buffer key
        buffer_list = ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"]
        prefix = "entropy_model.gaussian_conditional"

        # 只保留存在于 state_dict 的 buffer 名
        available_buffers = [
            b for b in buffer_list if f"{prefix}.{b}" in state_dict
        ]
        missing_buffers = set(buffer_list) - set(available_buffers)
        if missing_buffers:
            print(f"[Warning] Missing buffers when loading entropy_model: {missing_buffers}")

        # 仅更新存在的 buffer
        update_registered_buffers(
            self.gaussian_conditional,
            prefix,
            available_buffers,
            state_dict,
        )

        # 再加载权重参数
        super().load_state_dict(state_dict, strict=False)

    def update(self, scale_table=None, force=False):
        if scale_table is None:
            scale_table = get_scale_table()
        updated = self.gaussian_conditional.update_scale_table(scale_table, force=force)
        updated |= super().update(force=force)
        return updated

