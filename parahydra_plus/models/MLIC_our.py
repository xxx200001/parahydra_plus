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
from parahydra_plus.lib.debug_utils import get_debugger
from parahydra_plus.lib.transform.analysis import HyperAnalysis
from parahydra_plus.lib.transform.synthesis import HyperSynthesis
from parahydra_plus.lib.transform.local_context import LocalContext,Multi_Resolution_LocalContext,SpatialChannelLocalContext
from parahydra_plus.lib.transform.channel_context import ChannelContext,ChannelContext_BiWKV
from parahydra_plus.lib.transform.entropy import EntropyParameters
from parahydra_plus.lib.transform.quantization import LatentResidualPrediction
from parahydra_plus.lib.ckbd import ckbd_anchor,ckbd_nonanchor,ckbd_split,compress_anchor,compress_nonanchor,\
decompress_anchor,decompress_nonanchor,ckbd_merge

def build_schedule(slice_num):
    """
    生成并行调度表。
    slice_num=4  → [[0], [1], [2, 3]]
    slice_num=8  → [[0], [1], [2, 3], [4, 5, 6, 7]]
    slice_num=10 → [[0], [1], [2, 3], [4, 5, 6, 7], [8, 9]]
    """
    schedule = []
    idx = 0
    step = 0
    while idx < slice_num:
        if step <= 1:
            count = 1
        else:
            count = 2 ** (step - 1)
        count = min(count, slice_num - idx)
        schedule.append(list(range(idx, idx + count)))
        idx += count
        step += 1
    return schedule

class MLIC_our(CompressionModel):
    """_summary_
    MLIC类实现了一种熵模型
    """
    def __init__(self, N=192,
        M=320,
        slice_sizes = None,
        context_window = 5,
        act = nn.GELU, **kwargs):
        # debug 状态：由外部 training loop 设置
        # 仅在 self._debug_enabled=True 时执行 debug 采集
        """_summary_
        1. __init__ 方法的整体功能
        __init__ 方法是 MLIC类的初始化构造函数，用于初始 MLIC类的各参数与层结构。
        self.N:用于超先验网络的通道数
        self.M:输入特征的通道数
        self.context_window:局部窗口的尺寸
        self.slice_num:通道划分的数量
        self.slice_sizes:每个切片的通道数列表，支持非均匀切片
        self.h_a:超先验合成变换网络，输入为y，输出为z，输入通道数为M，输出通道数为N
        self.h_s:超先验分析变换网络，输入为z_hat，输出为超先验参数，输入通道数为N，输出通道数为M*2
        self.gaussian_conditional:高斯条件熵模型网络
        self.local_context:一批局部空间上下文网络，输入通道数为slice_sizes[i]，输出通道数为slice_sizes[i]*2
        self.channel_context:一批通道上下文网络，输入通道数为sum(slice_sizes[:i])，输出通道数为slice_sizes[i]*2，当处理第一个切片时，无效
        self.entropy_parameters_anchor:一批用于生成锚点的熵参数网络，当处理第一个切片时，输入通道数为M*2，输出通道数为slice_sizes[i]*2，否则输入通道数为M*2+slice_sizes[i]*1，输出通道数为slice_sizes[i]*2
        self.entropy_parameters_nonanchor:一批用于生成非锚点的熵参数网络，当处理第一个切片时，输入通道数为M*2+slice_sizes[i]*1，输出通道数为slice_sizes[i]*2，否则输入通道数为M*2+slice_sizes[i]*2，输出通道数为slice_sizes[i]*2
        self.lrp_anchor:一批用于预测锚点因量化而产生的潜在残差的网络，输入通道数为M+sum(slice_sizes[:i+1])，输出通道数为slice_sizes[i]
        self.lrp_nonanchor:一批用于预测非锚点因量化而产生的潜在残差的网络，输入通道数为M+sum(slice_sizes[:i+1])，输出通道数为slice_sizes[i]
        2. __init__ 方法的参数
        N:超先验网络的通道数
        M:输入特征的通道数
        slice_sizes:每个切片的通道数列表，支持非均匀切片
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

        # ── 局部上下文模块实例化 ────────────────────────────────────────────────────
        # 支持四种模式：
        #   1. LocalContext（默认，原版）：只利用当前通道内部的空间邻域信息
        #   2. LocalContext + enable_channel_branch=True：空间分支 + 通道间分支，通过自适应门控融合
        #   3. Multi_Resolution_LocalContext：多尺度窗口注意力
        #   4. SpatialChannelLocalContext：串行 spatial + channel 局部上下文（窗口内）
        # 从 kwargs 中提取 local_context 类型和 enable_channel_branch 开关
        lc_type = kwargs.get("local_context") if kwargs else None

        if lc_type == 'Multi_Resolution_LocalContext':
            self.sc_concat_mode = False
            print(f'Using Multi_Resolution_LocalContext')
            self.local_context = nn.ModuleList(
                Multi_Resolution_LocalContext(dim=slice_sizes[i])
                for i in range(self.slice_num)
            )
        elif lc_type == 'SpatialChannelLocalContext':
            self.sc_concat_mode = kwargs.get("sc_concat_mode", False)
            ch_embed_ratio = kwargs.get("ch_embed_ratio", 0)
            ch_embed_type = kwargs.get("ch_embed_type", "linear")
            print(f'Using SpatialChannelLocalContext (sc_concat_mode={self.sc_concat_mode}, ch_embed_ratio={ch_embed_ratio}, ch_embed_type={ch_embed_type})')
            self.local_context = nn.ModuleList(
                SpatialChannelLocalContext(dim=slice_sizes[i], sc_concat_mode=self.sc_concat_mode, ch_embed_ratio=ch_embed_ratio, ch_embed_type=ch_embed_type)
                for i in range(self.slice_num)
            )
        else:
            self.sc_concat_mode = False
            print(f'Using LocalContext')
            self.local_context = nn.ModuleList(
                LocalContext(
                    dim=slice_sizes[i]
                )
                for i in range(self.slice_num)
            )

        # self.channel_context = Parallax_ChannelContext(in_dim = self.slice_ch , out_dim=self.slice_ch)
        if kwargs and kwargs.get("channel_context") == 'ChannelContext_BiWKV':
            print(f'Using ChannelContext_BiWKV')
            self.channel_context = nn.ModuleList(
                ChannelContext_BiWKV(in_channel=sum(slice_sizes[:i]), out_channel=slice_sizes[i]) if i else None
                for i in range(self.slice_num)
            )
        else:
            print(f'Using ChannelContext')
            self.channel_context = nn.ModuleList(
                ChannelContext(in_dim=sum(slice_sizes[:i]), out_dim=slice_sizes[i]) if i else None
                for i in range(self.slice_num)
            )
        self.entropy_parameters_anchor = nn.ModuleList(
            EntropyParameters(in_dim=M * 2 + slice_sizes[i] * 1, out_dim=slice_sizes[i] * 2)
            if i else EntropyParameters(in_dim=M * 2, out_dim=slice_sizes[i] * 2)
            for i in range(self.slice_num)
        )
        # sc_concat_mode 时 local_context 内部拼接返回 (B, 4C, H, W)
        # 非锚点输入 = local_ctx(2C 或 4C) + channel_ctx(C) + hyper(2M)
        # 因此 sc_concat_mode 下每处 in_dim 增加 2C
        sc_extra = 2 if getattr(self, 'sc_concat_mode', False) else 0
        self.entropy_parameters_nonanchor = nn.ModuleList(
            EntropyParameters(in_dim=M * 2 + slice_sizes[i] * (3 + sc_extra), out_dim=slice_sizes[i] * 2)
            if i else EntropyParameters(in_dim=M * 2 + slice_sizes[i] * (2 + sc_extra), out_dim=slice_sizes[i] * 2)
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

        # debug 状态初始化
        self._debug_enabled = False
        self._debug_epoch = None
        self._debug_batch = None

    def set_debug_context(self, enabled, epoch=None, batch_idx=None):
        """由 training loop 调用，设置当前 batch 的 debug 上下文。"""
        self._debug_enabled = enabled
        self._debug_epoch = epoch
        self._debug_batch = batch_idx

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
        # y_slices是一个长度为slice_num的列表，每个元素是一个维度为（num_camera*B, slice_sizes[i], H/16, W/16）的张量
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
                local_ctx = self.local_context[idx](slice_anchor)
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

                # ── Debug: 记录 slice 0 的中间值 ──
                if self._debug_enabled:
                    dbg = get_debugger()
                    if dbg and dbg.enabled:
                        dbg.check_forward_slice(
                            idx=0, slice_num=self.slice_num,
                            y_slice=y_slice, slice_anchor=slice_anchor,
                            slice_nonanchor=slice_nonanchor,
                            scales_anchor=scales_anchor, means_anchor=means_anchor,
                            scales_nonanchor=scales_nonanchor, means_nonanchor=means_nonanchor,
                            y_hat_slice=y_hat_slice, y_slice_likelihoods=y_slice_likelihoods,
                            local_ctx=local_ctx, channel_ctx=None,
                            epoch=self._debug_epoch, batch_idx=self._debug_batch,
                        )

            else:#对于除第一个切片外的其他切片进行处理

                channel_ctx = self.channel_context[idx](torch.cat(y_hat_slices, dim=1))
                #将之前所有切片的重建值拼接后输入到通道上下文网络中，得到通道上下文
                #* channel_ctx的维度为（num_camera*B, slice_ch*4, H/16, W/16）
                #* hyper_params： （num_camera*B, 2* M, H/16, W/16）
                #* Anchor(Use channel context and hyper params)
                params_anchor = self.entropy_parameters_anchor[idx](torch.cat([channel_ctx, hyper_params], dim=1))
                #* torch.cat([channel_ctx, hyper_params], dim=1) 的维度为: （num_camera*B, 2* M + slice_ch, H/16, W/16）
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
                # ctx_params: [B, H, W, 2 * C]
                local_ctx = self.local_context[idx](slice_anchor)
                params_nonanchor = self.entropy_parameters_nonanchor[idx](torch.cat([local_ctx, channel_ctx, hyper_params], dim=1))
                #利用局部空间上下文，通道上下文和超先验参数生成非锚点的熵参数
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

                # ── Debug: 记录 slice idx>0 的中间值 ──
                if self._debug_enabled:
                    dbg = get_debugger()
                    if dbg and dbg.enabled:
                        dbg.check_forward_slice(
                            idx=idx, slice_num=self.slice_num,
                            y_slice=y_slice, slice_anchor=slice_anchor,
                            slice_nonanchor=slice_nonanchor,
                            scales_anchor=scales_anchor, means_anchor=means_anchor,
                            scales_nonanchor=scales_nonanchor, means_nonanchor=means_nonanchor,
                            y_hat_slice=y_hat_slice, y_slice_likelihoods=y_slice_likelihoods,
                            local_ctx=local_ctx, channel_ctx=channel_ctx,
                            epoch=self._debug_epoch, batch_idx=self._debug_batch,
                        )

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
        for i in range(self.slice_num):
            if i == 0:
                self.local_context[i].update_resolution(H, W, next(self.parameters()).device, mask=None)
            else:
                self.local_context[i].update_resolution(H, W, next(self.parameters()).device, mask=self.local_context[0].attn_mask)

    def compress(self, x):
        """_summary_
        x 是一个长度为num_camera的列表，列表中每一个元素为(B,C,H,W)的输入图像； B=1
        """
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.time()

        # x 已经是拼接好的 tensor，不需要再 cat
        x_batch = x if isinstance(x, torch.Tensor) else torch.cat(x, dim=0)  # (num_camera, C, H, W)

        self.update_resolutions(x_batch.size(2), x_batch.size(3))
        # y = self.g_a(x_batch)
        y = x_batch
        #y的维度为（num_camera, M, H/16, W/16）
        z = self.h_a(y)
        #z的维度为（num_camera, N, H/64, W/64）
        z_strings = self.entropy_bottleneck.compress(z)

        #* z_strings 是一个长度为num_camera 的列表, 列表中的每一个元素都代表z[i]压缩得到的码流字符串
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])    #* z_hat 维度为 (num_camera, N, H/64, W/64) ; 表示 解压缩得到的量化z
        hyper_params = self.h_s(z_hat)  #hyper_params的维度为（num_camera, M*2, H/16, W/16）
        y_strings=[]
        for i in range(y.size(0)):
            y_string = self._compress_one(y[i:i+1], hyper_params[i:i+1])    #* y[i:i+1]的维度为: (1, M, H/16, W/16); hyper_params[i:i+1]的维度为: (1, M*2, H/16, W/16)
            y_strings.append(y_string)

        #* y_strings 是一个长度为num_camera 的列表, 列表中的每一个元素都代表y[i]压缩得到的码流字符串
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end_time = time.time()

        cost_time = end_time - start_time
        return {"strings": [y_strings, z_strings], "shape": z_hat.size()[-2:], "cost_time": cost_time}
        
        
    def _compress_one(self, y, hyper_params):    
        """
        功能: 压缩一个样本符号，得到其对应的码流
        y的维度为(1,M, H/16, W/16)
        hyper_params的维度为(1,M*2, H/16, W/16)
        
        """
        
        hyper_scales, hyper_means = hyper_params.chunk(2, 1)
        #hyper_scales 的维度是 (1, M, H/16, W/16); hyper_means 的维度是 (1, M, H/16, W/16)
        
        y_slices = torch.split(y, self.slice_sizes, dim=1)
        y_hat_slices = []

        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        cdf_lengths = self.gaussian_conditional.cdf_length.reshape(-1).int().tolist()
        offsets = self.gaussian_conditional.offset.reshape(-1).int().tolist()
        encoder = BufferedRansEncoder()
        symbols_list = []
        indexes_list = []
        y_strings = []        

        for idx, y_slice in enumerate(y_slices):
            slice_anchor, slice_nonanchor = ckbd_split(y_slice)
            #* slice_anchor 和 slice_nonanchor的维度为(1, slice_ch H/16, W/16) 
            #* 对于当前循环， y_hat_slices : 是一个长度为 idx的列表，列表中每个元素的维度为 （1, slice_ch, H/16, W/16）
            if idx == 0:
                # Anchor
                params_anchor = self.entropy_parameters_anchor[idx](hyper_params)
                # params_anchor的维度为（1, slice_ch*2, H/16, W/16）
                scales_anchor, means_anchor = params_anchor.chunk(2, 1)
                # split means and scales of anchor
                scales_anchor = ckbd_anchor(scales_anchor)
                means_anchor = ckbd_anchor(means_anchor)
                # means_anchor的维度为(1, slice_ch, H/16, W/16)
                
                # round and compress anchor
                slice_anchor = compress_anchor(self.gaussian_conditional, slice_anchor, scales_anchor, means_anchor, symbols_list, indexes_list)
                #* slice_anchor 的维度为(1,slice_ch, H/16, W/16), 表示经过量化压缩后的 anchor部分
                
                # predict residuals caused by round
                lrp_anchor = self.lrp_anchor[idx](torch.cat(([hyper_means] + y_hat_slices + [slice_anchor]), dim=1))
                # lrp_anchor的维度为(1,slice_ch, H/16, W/16)
                slice_anchor = slice_anchor + ckbd_anchor(lrp_anchor)   #* 将残差加到anchor上面去
                #* slice_anchor 的维度为(1, slice_ch, H/16, W/16)
                
                # Non-anchor
                # local_ctx: [B,2 * C, H, W]
                local_ctx = self.local_context[idx](slice_anchor)
                params_nonanchor = self.entropy_parameters_nonanchor[idx](torch.cat([local_ctx, hyper_params], dim=1))
                # params_nonanchor的维度为(1, slice_ch*2, H/16, W/16)
                scales_nonanchor, means_nonanchor = params_nonanchor.chunk(2, 1)
                #* scales_nonanchor, means_nonanchor 的维度均为:(1,slice_ch, H/16, W/16)
                # split means and scales of nonanchor
                scales_nonanchor = ckbd_nonanchor(scales_nonanchor)
                means_nonanchor = ckbd_nonanchor(means_nonanchor)
                #* scales_nonanchor, means_nonanchor 的维度均为:(1,slice_ch, H/16, W/16)
                # round and compress nonanchor
                #* slice_nonanchor (1,slice_ch, H/16, W/16)
                slice_nonanchor = compress_nonanchor(self.gaussian_conditional, slice_nonanchor, scales_nonanchor, means_nonanchor, symbols_list, indexes_list)
                #* slice_nonanchor 的维度为(1, slice_ch, H/16, W/16), 表示非锚点部分的压缩量化
                y_hat_slice = slice_anchor + slice_nonanchor    #* 将anchor和非anchor的部分相加，就得到了当前这个slice的全部内容
                # predict residuals caused by round
                lrp_nonanchor = self.lrp_nonanchor[idx](torch.cat(([hyper_means] + y_hat_slices + [y_hat_slice]), dim=1))
                y_hat_slice = y_hat_slice + ckbd_nonanchor(lrp_nonanchor)
                #* y_hat_slice 的维度为(1, slice_ch, H/16, W/16)
                y_hat_slices.append(y_hat_slice)

            else:
                # Anchor
                #*torch.cat(y_hat_slices, dim=1) 得到的变量的维度为: （1, slice_ch*idx, H/16, W/16）
                channel_ctx = self.channel_context[idx](torch.cat(y_hat_slices, dim=1))
                params_anchor = self.entropy_parameters_anchor[idx](torch.cat([channel_ctx, hyper_params], dim=1))
                #* params_anchor的维度为(1, slice_ch*2, H/16, W/16)
                scales_anchor, means_anchor = params_anchor.chunk(2, 1)
                #* scales_anchor, means_anchor 的维度均为: (1, slice_ch, H/16, W/16)
                # split means and scales of anchor
                scales_anchor = ckbd_anchor(scales_anchor)
                means_anchor = ckbd_anchor(means_anchor)
                #* scales_anchor, means_anchor 的维度均为: (1, slice_ch, H/16, W/16)
                # round and compress anchor
                slice_anchor = compress_anchor(self.gaussian_conditional, slice_anchor, scales_anchor, means_anchor, symbols_list, indexes_list)
                #* slice_anchor 的维度为(1,slice_ch, H/16, W/16), 表示经过量化压缩后的 anchor部分
                # predict residuals caused by round
                lrp_anchor = self.lrp_anchor[idx](torch.cat(([hyper_means] + y_hat_slices + [slice_anchor]), dim=1))
                slice_anchor = slice_anchor + ckbd_anchor(lrp_anchor)   #* 将残差加到当前slice的anchor上来修正
                #* slice_anchor的维度为(1, slice_ch, H/16, W/16)
                
                #* Non-anchor(Use spatial context, channel context and hyper params)
                # local_ctx: [B,2 * C, H, W]
                local_ctx = self.local_context[idx](slice_anchor)
                params_nonanchor = self.entropy_parameters_nonanchor[idx](torch.cat([local_ctx, channel_ctx, hyper_params], dim=1))
                #* params_nonanchor的维度(1, slice_ch*2, H/16, W/16)
                
                scales_nonanchor, means_nonanchor = params_nonanchor.chunk(2, 1)
                #* scales_nonanchor, means_nonanchor的维度均为(1, slice_ch, H/16, W/16)
                # split means and scales of nonanchor
                scales_nonanchor = ckbd_nonanchor(scales_nonanchor)
                means_nonanchor = ckbd_nonanchor(means_nonanchor)
                #* scales_nonanchor, means_nonanchor的维度均为(1, slice_ch, H/16, W/16)
                # round and compress nonanchor
                slice_nonanchor = compress_nonanchor(self.gaussian_conditional, slice_nonanchor, scales_nonanchor, means_nonanchor, symbols_list, indexes_list)
                y_hat_slice = slice_anchor + slice_nonanchor
                # predict residuals caused by round
                lrp_nonanchor = self.lrp_nonanchor[idx](torch.cat(([hyper_means] + y_hat_slices + [y_hat_slice]), dim=1))
                y_hat_slice = y_hat_slice + ckbd_nonanchor(lrp_nonanchor)
                y_hat_slices.append(y_hat_slice)
        
        #* 至此:  y_hat_slices : 是一个长度为 slice_num 的列表，列表中每个元素的维度为 (1, slice_ch, H/16, W/16)
        #* symbols_list  是一个长度为: (slice_num * slice_ch * H//16 * W//32 * 2) 的列表
        encoder.encode_with_indexes(symbols_list, indexes_list, cdf, cdf_lengths, offsets)
        y_string = encoder.flush()
        return y_string
    
    def decompress(self, out_dict):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.time()

        strings = out_dict["strings"]
        shape = out_dict["shape"]

        y_hat = []
        z_strings = strings[1]  #* z_strings 是一个长度为num_camera 的列表, 列表中的每一个元素都代表z[i]压缩得到的码流字符串
        z_hat = self.entropy_bottleneck.decompress(z_strings, shape)
        self.update_resolutions(z_hat.size(2) * 4, z_hat.size(3) * 4)
        hyper_params = self.h_s(z_hat)
        #* y_strings = strings[0], 是一个长度为num_camera 的列表, 列表中的每一个元素都代表y[i]压缩得到的码流字符串
        for i, y_string in enumerate(strings[0]):
            y = self._decompress_one(y_string, hyper_params[i:i+1])
            y_hat.append(y)
        y_hat = torch.cat(y_hat, dim=0)  # (num_camera, M, H/16, W/16)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end_time = time.time()

        cost_time = end_time - start_time

        # 将 y_hat 拆分为列表
        x_hat_list = [y_hat[i:i+1] for i in range(y_hat.size(0))]

        return {"x_hat_list": x_hat_list, "cost_time": cost_time}
    
    def _decompress_one(self,strings,hyper_params):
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
                y_hat_slice = slice_anchor + slice_nonanchor    #* 将anchor和非anchor的部分相加，就得到了当前这个slice的全部内容
                # predict residuals caused by round
                lrp_nonanchor = self.lrp_nonanchor[idx](torch.cat(([hyper_means] + y_hat_slices + [y_hat_slice]), dim=1))
                y_hat_slice = y_hat_slice + ckbd_nonanchor(lrp_nonanchor)
                y_hat_slices.append(y_hat_slice)

            else:
                # Anchor
                channel_ctx = self.channel_context[idx](torch.cat(y_hat_slices, dim=1))
                params_anchor = self.entropy_parameters_anchor[idx](torch.cat([channel_ctx, hyper_params], dim=1))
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
                params_nonanchor = self.entropy_parameters_nonanchor[idx](torch.cat([local_ctx, channel_ctx, hyper_params], dim=1))
                scales_nonanchor, means_nonanchor = params_nonanchor.chunk(2, 1)
                # split means and scales of nonanchor
                scales_nonanchor = ckbd_nonanchor(scales_nonanchor)
                means_nonanchor = ckbd_nonanchor(means_nonanchor)
                # decompress non-anchor
                slice_nonanchor = decompress_nonanchor(self.gaussian_conditional, scales_nonanchor, means_nonanchor, decoder, cdf, cdf_lengths, offsets)
                y_hat_slice = slice_anchor + slice_nonanchor    #* 将anchor和非anchor的部分相加，就得到了当前这个slice的全部内容
                # predict residuals caused by round
                lrp_nonanchor = self.lrp_nonanchor[idx](torch.cat(([hyper_means] + y_hat_slices + [y_hat_slice]), dim=1))
                y_hat_slice = y_hat_slice + ckbd_nonanchor(lrp_nonanchor)
                y_hat_slices.append(y_hat_slice)

        y_hat = torch.cat(y_hat_slices, dim=1)
        return y_hat
    
    def load_state_dict(self, state_dict, strict = True):
        update_registered_buffers(
            self.gaussian_conditional,
            "gaussian_conditional",
            ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"],
            state_dict,
        )
        update_registered_buffers(
            self.entropy_bottleneck,
            "entropy_bottleneck",
            ["_quantized_cdf", "_offset", "_cdf_length"],
            state_dict,
        )  
        super().load_state_dict(state_dict)
    
    def update(self, scale_table=None, force=False):
        """_summary_
        #! 注意: 当模型训练完，在评估之前，需要执行一下这个update函数来更新熵模型中的CDF函数
        原因: 因为在模型评估的时候，会使用 rv = self.entropy_coder.encode_with_indexes 来进行真正的压缩；
        在encode_with_indexes函数中，会使用self._quantized_cdf 来作为量化后隐变量的概率分布函数
        实际上，我们在训练的时候，都是直接使用 非量化隐变量y的累计分布函数CDF 去计算 量化隐变量hat_y 的概率分布CDF； 然后得到量化后隐变量的概率值;
        在这个过程中，我们并不需要使用self._quantized_cdf
        但是我们在模型评估/测试的时候，却要使用self._quantized_cdf来进行真实的压缩，因此我们需要在测试/评估之前，将self._quantized_cdf更新到最新的正确值。
        """
        if scale_table is None:
            scale_table = get_scale_table()
        updated = self.gaussian_conditional.update_scale_table(scale_table, force=force)
        updated |= super().update(force=force)  #! 需要调用父类CompressionModel的update函数来更新他的entropy_bottle_neck
        return updated



class MLIC_our_parallel(MLIC_our):
    """
    支持非均匀切片的并行熵模型。

    核心设计:
      - 同一 step 内的 slice 共享相同的冻结前驱 (predecessors)
      - 均匀 step (同一 step 内 slice 大小相同): 走快速批处理路径, 权重共享
      - 非均匀 step (同一 step 内 slice 大小不同): 逐片处理, 每片用自己的网络

    与父类 MLIC_our 的网络维度差异:
      - channel_context[i]: in_dim = 并行前驱通道数 (只包含之前所有 step 的 slice)
      - lrp_anchor[i]:     in_dim = M + 并行前驱通道数 + slice_sizes[i]
      - lrp_nonanchor[i]:  in_dim = M + 并行前驱通道数 + slice_sizes[i]
      - entropy_parameters: 无需改变 (维度只依赖 slice_sizes[i])
    """

    def __init__(self, N=192, M=320, slice_sizes=None, context_window=5, act=nn.GELU, **kwargs):
        if slice_sizes is None:
            slice_sizes = [M // 8] * 8
        schedule = build_schedule(len(slice_sizes))

        # 先调父类 __init__ (创建串行维度的网络)
        super().__init__(N=N, M=M, slice_sizes=slice_sizes,
                         context_window=context_window, act=act, **kwargs)
        self.schedule = schedule

        # ── 计算每个 step 的并行前驱通道数 ──────────────────────────────────
        step_pred_ch = []
        for step_idx in range(len(schedule)):
            prev_ch = sum(
                slice_sizes[j]
                for s_idx in range(step_idx)
                for j in schedule[s_idx]
            )
            step_pred_ch.append(prev_ch)

        # 建立 slice → step 映射
        slice_to_step = [0] * len(slice_sizes)
        for step_idx, indices in enumerate(schedule):
            for i in indices:
                slice_to_step[i] = step_idx

        self._step_pred_ch = step_pred_ch
        self._slice_to_step = slice_to_step

        # ── 用并行维度重建 channel_context / lrp ──────────────────────────
        # 注意: entropy_parameters 维度只与 slice_sizes[i] 相关, 不依赖前驱数量, 无需重建
        cc_type = kwargs.get("channel_context") if kwargs else None
        for i in range(len(slice_sizes)):
            pred_ch = step_pred_ch[slice_to_step[i]]
            # channel_context: in_dim = 并行前驱通道数
            if pred_ch > 0:
                if cc_type == 'ChannelContext_BiWKV':
                    self.channel_context[i] = ChannelContext_BiWKV(
                        in_channel=pred_ch, out_channel=slice_sizes[i]
                    )
                else:
                    self.channel_context[i] = ChannelContext(
                        in_dim=pred_ch, out_dim=slice_sizes[i]
                    )
            else:
                self.channel_context[i] = None

            # lrp: in_dim = M + 并行前驱通道数 + 当前 slice 通道数
            self.lrp_anchor[i] = LatentResidualPrediction(
                in_dim=M + pred_ch + slice_sizes[i], out_dim=slice_sizes[i]
            )
            self.lrp_nonanchor[i] = LatentResidualPrediction(
                in_dim=M + pred_ch + slice_sizes[i], out_dim=slice_sizes[i]
            )

    def forward(self, x):
        self.update_resolutions(x.size(2), x.size(3))
        y = x

        z = self.h_a(y)
        _, z_likelihoods = self.entropy_bottleneck(z)
        z_offset = self.entropy_bottleneck._get_medians()
        z_hat = quantize_ste(z - z_offset) + z_offset
        hyper_params = self.h_s(z_hat)                      # (B, 2M, H, W)
        hyper_scales, hyper_means = hyper_params.chunk(2, 1)

        y_slices = torch.split(y, self.slice_sizes, dim=1)
        y_hat_slices = []
        y_likelihoods = []

        for step_indices in self.schedule:
            K = len(step_indices)
            base_idx = step_indices[0]
            predecessors = list(y_hat_slices)               # ← 冻结前驱

            # 判断同一 step 内的 slice 是否大小一致
            step_sizes = [self.slice_sizes[i] for i in step_indices]
            all_same_size = (K == 1) or all(s == step_sizes[0] for s in step_sizes)

            if all_same_size:
                # ═══════════════════════════════════════════════════════════
                # 快速批处理路径 (slice 大小相同, 权重共享 base_idx)
                # ═══════════════════════════════════════════════════════════

                # K 个 slice cat 到 batch 维
                y_step_batch = torch.cat([y_slices[i] for i in step_indices], dim=0)  # (K*B, ch, H, W)
                anchor_batch, nonanchor_batch = ckbd_split(y_step_batch)

                if base_idx == 0:
                    # ─── Step 0：无 channel context ───
                    params_anchor = self.entropy_parameters_anchor[base_idx](hyper_params)
                    scales_anchor, means_anchor = params_anchor.chunk(2, 1)
                    scales_anchor = ckbd_anchor(scales_anchor)
                    means_anchor = ckbd_anchor(means_anchor)

                    scales_anchor_batch = scales_anchor.repeat(K, 1, 1, 1)
                    means_anchor_batch = means_anchor.repeat(K, 1, 1, 1)
                    anchor_batch = quantize_ste(anchor_batch - means_anchor_batch) + means_anchor_batch

                    # LRP anchor
                    prefix_batch = hyper_means.repeat(K, 1, 1, 1)
                    lrp_anchor_out = self.lrp_anchor[base_idx](
                        torch.cat([prefix_batch, anchor_batch], dim=1)
                    )
                    anchor_batch = anchor_batch + ckbd_anchor(lrp_anchor_out)

                    # Non-anchor
                    local_ctx_batch = self.local_context[base_idx](anchor_batch)
                    hyper_params_batch = hyper_params.repeat(K, 1, 1, 1)
                    params_nonanchor = self.entropy_parameters_nonanchor[base_idx](
                        torch.cat([local_ctx_batch, hyper_params_batch], dim=1)
                    )
                    scales_nonanchor, means_nonanchor = params_nonanchor.chunk(2, 1)
                    scales_nonanchor = ckbd_nonanchor(scales_nonanchor)
                    means_nonanchor = ckbd_nonanchor(means_nonanchor)

                    scales_batch = ckbd_merge(scales_anchor_batch, scales_nonanchor)
                    means_batch = ckbd_merge(means_anchor_batch, means_nonanchor)
                    _, y_likelihoods_batch = self.gaussian_conditional(y_step_batch, scales_batch, means_batch)

                    nonanchor_batch = quantize_ste(nonanchor_batch - means_nonanchor) + means_nonanchor
                    y_hat_batch = anchor_batch + nonanchor_batch

                    # LRP nonanchor
                    lrp_na_out = self.lrp_nonanchor[base_idx](
                        torch.cat([prefix_batch, y_hat_batch], dim=1)
                    )
                    y_hat_batch = y_hat_batch + ckbd_nonanchor(lrp_na_out)

                else:
                    # ─── Step > 0：有 channel context ───
                    prev_cat = torch.cat(predecessors, dim=1)
                    channel_ctx = self.channel_context[base_idx](prev_cat)  # 只算一次

                    params_anchor = self.entropy_parameters_anchor[base_idx](
                        torch.cat([channel_ctx, hyper_params], dim=1)
                    )
                    scales_anchor, means_anchor = params_anchor.chunk(2, 1)
                    scales_anchor = ckbd_anchor(scales_anchor)
                    means_anchor = ckbd_anchor(means_anchor)

                    scales_anchor_batch = scales_anchor.repeat(K, 1, 1, 1)
                    means_anchor_batch = means_anchor.repeat(K, 1, 1, 1)
                    anchor_batch = quantize_ste(anchor_batch - means_anchor_batch) + means_anchor_batch

                    # LRP anchor
                    prefix = torch.cat([hyper_means] + predecessors, dim=1)
                    prefix_batch = prefix.repeat(K, 1, 1, 1)
                    lrp_anchor_out = self.lrp_anchor[base_idx](
                        torch.cat([prefix_batch, anchor_batch], dim=1)
                    )
                    anchor_batch = anchor_batch + ckbd_anchor(lrp_anchor_out)

                    # Non-anchor
                    local_ctx_batch = self.local_context[base_idx](anchor_batch)
                    channel_ctx_batch = channel_ctx.repeat(K, 1, 1, 1)
                    hyper_params_batch = hyper_params.repeat(K, 1, 1, 1)
                    params_nonanchor = self.entropy_parameters_nonanchor[base_idx](
                        torch.cat([local_ctx_batch, channel_ctx_batch, hyper_params_batch], dim=1)
                    )
                    scales_nonanchor, means_nonanchor = params_nonanchor.chunk(2, 1)
                    scales_nonanchor = ckbd_nonanchor(scales_nonanchor)
                    means_nonanchor = ckbd_nonanchor(means_nonanchor)

                    scales_batch = ckbd_merge(scales_anchor_batch, scales_nonanchor)
                    means_batch = ckbd_merge(means_anchor_batch, means_nonanchor)
                    _, y_likelihoods_batch = self.gaussian_conditional(y_step_batch, scales_batch, means_batch)

                    nonanchor_batch = quantize_ste(nonanchor_batch - means_nonanchor) + means_nonanchor
                    y_hat_batch = anchor_batch + nonanchor_batch

                    # LRP nonanchor
                    lrp_na_out = self.lrp_nonanchor[base_idx](
                        torch.cat([prefix_batch, y_hat_batch], dim=1)
                    )
                    y_hat_batch = y_hat_batch + ckbd_nonanchor(lrp_na_out)

                # 拆回 K 个 slice
                y_hat_parts = y_hat_batch.chunk(K, dim=0)
                y_likelihoods_parts = y_likelihoods_batch.chunk(K, dim=0)
                for part in y_hat_parts:
                    y_hat_slices.append(part)
                for part in y_likelihoods_parts:
                    y_likelihoods.append(part)

            else:
                # ═══════════════════════════════════════════════════════════
                # 逐片处理路径 (非均匀切片, 每片用自己的网络, 共享冻结前驱)
                # ═══════════════════════════════════════════════════════════
                for idx in step_indices:
                    y_slice = y_slices[idx]
                    slice_anchor, slice_nonanchor = ckbd_split(y_slice)

                    if len(predecessors) == 0:
                        # ─── 无 channel context (第一个 step) ───
                        params_anchor = self.entropy_parameters_anchor[idx](hyper_params)
                        scales_anchor, means_anchor = params_anchor.chunk(2, 1)
                        scales_anchor = ckbd_anchor(scales_anchor)
                        means_anchor = ckbd_anchor(means_anchor)
                        slice_anchor = quantize_ste(slice_anchor - means_anchor) + means_anchor

                        lrp_anchor = self.lrp_anchor[idx](
                            torch.cat([hyper_means] + [slice_anchor], dim=1)
                        )
                        slice_anchor = slice_anchor + ckbd_anchor(lrp_anchor)

                        local_ctx = self.local_context[idx](slice_anchor)
                        params_nonanchor = self.entropy_parameters_nonanchor[idx](
                            torch.cat([local_ctx, hyper_params], dim=1)
                        )
                        scales_nonanchor, means_nonanchor = params_nonanchor.chunk(2, 1)
                        scales_nonanchor = ckbd_nonanchor(scales_nonanchor)
                        means_nonanchor = ckbd_nonanchor(means_nonanchor)

                        scales_slice = ckbd_merge(scales_anchor, scales_nonanchor)
                        means_slice = ckbd_merge(means_anchor, means_nonanchor)
                        _, y_slice_likelihoods = self.gaussian_conditional(y_slice, scales_slice, means_slice)

                        slice_nonanchor = quantize_ste(slice_nonanchor - means_nonanchor) + means_nonanchor
                        y_hat_slice = slice_anchor + slice_nonanchor

                        lrp_nonanchor = self.lrp_nonanchor[idx](
                            torch.cat([hyper_means] + [y_hat_slice], dim=1)
                        )
                        y_hat_slice = y_hat_slice + ckbd_nonanchor(lrp_nonanchor)

                    else:
                        # ─── 有 channel context (使用冻结前驱 predecessors) ───
                        prev_cat = torch.cat(predecessors, dim=1)
                        channel_ctx = self.channel_context[idx](prev_cat)

                        params_anchor = self.entropy_parameters_anchor[idx](
                            torch.cat([channel_ctx, hyper_params], dim=1)
                        )
                        scales_anchor, means_anchor = params_anchor.chunk(2, 1)
                        scales_anchor = ckbd_anchor(scales_anchor)
                        means_anchor = ckbd_anchor(means_anchor)
                        slice_anchor = quantize_ste(slice_anchor - means_anchor) + means_anchor

                        prefix = torch.cat([hyper_means] + predecessors, dim=1)
                        lrp_anchor = self.lrp_anchor[idx](
                            torch.cat([prefix, slice_anchor], dim=1)
                        )
                        slice_anchor = slice_anchor + ckbd_anchor(lrp_anchor)

                        local_ctx = self.local_context[idx](slice_anchor)
                        params_nonanchor = self.entropy_parameters_nonanchor[idx](
                            torch.cat([local_ctx, channel_ctx, hyper_params], dim=1)
                        )
                        scales_nonanchor, means_nonanchor = params_nonanchor.chunk(2, 1)
                        scales_nonanchor = ckbd_nonanchor(scales_nonanchor)
                        means_nonanchor = ckbd_nonanchor(means_nonanchor)

                        scales_slice = ckbd_merge(scales_anchor, scales_nonanchor)
                        means_slice = ckbd_merge(means_anchor, means_nonanchor)
                        _, y_slice_likelihoods = self.gaussian_conditional(y_slice, scales_slice, means_slice)

                        slice_nonanchor = quantize_ste(slice_nonanchor - means_nonanchor) + means_nonanchor
                        y_hat_slice = slice_anchor + slice_nonanchor

                        lrp_nonanchor = self.lrp_nonanchor[idx](
                            torch.cat([prefix, y_hat_slice], dim=1)
                        )
                        y_hat_slice = y_hat_slice + ckbd_nonanchor(lrp_nonanchor)

                    y_hat_slices.append(y_hat_slice)
                    y_likelihoods.append(y_slice_likelihoods)

        y_hat = torch.cat(y_hat_slices, dim=1)
        y_likelihoods = torch.cat(y_likelihoods, dim=1)
        return y_hat, y_likelihoods, z_likelihoods

    def _compress_one(self, y, hyper_params):
        hyper_scales, hyper_means = hyper_params.chunk(2, 1)
        y_slices = torch.split(y, self.slice_sizes, dim=1)
        y_hat_slices = []

        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        cdf_lengths = self.gaussian_conditional.cdf_length.reshape(-1).int().tolist()
        offsets = self.gaussian_conditional.offset.reshape(-1).int().tolist()
        encoder = BufferedRansEncoder()
        symbols_list = []
        indexes_list = []

        for step_indices in self.schedule:
            K = len(step_indices)
            base_idx = step_indices[0]
            predecessors = list(y_hat_slices)

            step_sizes = [self.slice_sizes[i] for i in step_indices]
            all_same_size = (K == 1) or all(s == step_sizes[0] for s in step_sizes)

            if all_same_size:
                # ═══ 快速批处理路径 ═══
                y_step_batch = torch.cat([y_slices[i] for i in step_indices], dim=0)
                anchor_batch, nonanchor_batch = ckbd_split(y_step_batch)

                if base_idx == 0:
                    params_anchor = self.entropy_parameters_anchor[base_idx](hyper_params)
                    scales_anchor, means_anchor = params_anchor.chunk(2, 1)
                    scales_anchor = ckbd_anchor(scales_anchor)
                    means_anchor = ckbd_anchor(means_anchor)

                    scales_anchor_batch = scales_anchor.repeat(K, 1, 1, 1)
                    means_anchor_batch = means_anchor.repeat(K, 1, 1, 1)

                    anchor_parts = anchor_batch.chunk(K, dim=0)
                    sa_parts = scales_anchor_batch.chunk(K, dim=0)
                    ma_parts = means_anchor_batch.chunk(K, dim=0)
                    anchor_hat_list = []
                    for k in range(K):
                        ah = compress_anchor(self.gaussian_conditional, anchor_parts[k], sa_parts[k], ma_parts[k], symbols_list, indexes_list)
                        anchor_hat_list.append(ah)
                    anchor_batch = torch.cat(anchor_hat_list, dim=0)

                    prefix_batch = hyper_means.repeat(K, 1, 1, 1)
                    lrp_anchor_out = self.lrp_anchor[base_idx](torch.cat([prefix_batch, anchor_batch], dim=1))
                    anchor_batch = anchor_batch + ckbd_anchor(lrp_anchor_out)

                    local_ctx_raw = self.local_context[base_idx](anchor_batch)
                    hyper_params_batch = hyper_params.repeat(K, 1, 1, 1)
                    if self.sc_concat_mode:
                        local_ctx_batch, sc_ctx_batch = local_ctx_raw
                        params_nonanchor = self.entropy_parameters_nonanchor[base_idx](
                            torch.cat([local_ctx_batch, sc_ctx_batch, hyper_params_batch], dim=1)
                        )
                    else:
                        local_ctx_batch = local_ctx_raw
                        params_nonanchor = self.entropy_parameters_nonanchor[base_idx](
                            torch.cat([local_ctx_batch, hyper_params_batch], dim=1)
                        )
                    scales_nonanchor, means_nonanchor = params_nonanchor.chunk(2, 1)
                    scales_nonanchor = ckbd_nonanchor(scales_nonanchor)
                    means_nonanchor = ckbd_nonanchor(means_nonanchor)

                    na_parts = nonanchor_batch.chunk(K, dim=0)
                    sna_parts = scales_nonanchor.chunk(K, dim=0)
                    mna_parts = means_nonanchor.chunk(K, dim=0)
                    na_hat_list = []
                    for k in range(K):
                        nah = compress_nonanchor(self.gaussian_conditional, na_parts[k], sna_parts[k], mna_parts[k], symbols_list, indexes_list)
                        na_hat_list.append(nah)
                    nonanchor_batch = torch.cat(na_hat_list, dim=0)

                    y_hat_batch = anchor_batch + nonanchor_batch
                    lrp_na_out = self.lrp_nonanchor[base_idx](torch.cat([prefix_batch, y_hat_batch], dim=1))
                    y_hat_batch = y_hat_batch + ckbd_nonanchor(lrp_na_out)

                else:
                    prev_cat = torch.cat(predecessors, dim=1)
                    channel_ctx = self.channel_context[base_idx](prev_cat)

                    params_anchor = self.entropy_parameters_anchor[base_idx](
                        torch.cat([channel_ctx, hyper_params], dim=1)
                    )
                    scales_anchor, means_anchor = params_anchor.chunk(2, 1)
                    scales_anchor = ckbd_anchor(scales_anchor)
                    means_anchor = ckbd_anchor(means_anchor)

                    scales_anchor_batch = scales_anchor.repeat(K, 1, 1, 1)
                    means_anchor_batch = means_anchor.repeat(K, 1, 1, 1)

                    anchor_parts = anchor_batch.chunk(K, dim=0)
                    sa_parts = scales_anchor_batch.chunk(K, dim=0)
                    ma_parts = means_anchor_batch.chunk(K, dim=0)
                    anchor_hat_list = []
                    for k in range(K):
                        ah = compress_anchor(self.gaussian_conditional, anchor_parts[k], sa_parts[k], ma_parts[k], symbols_list, indexes_list)
                        anchor_hat_list.append(ah)
                    anchor_batch = torch.cat(anchor_hat_list, dim=0)

                    prefix = torch.cat([hyper_means] + predecessors, dim=1)
                    prefix_batch = prefix.repeat(K, 1, 1, 1)
                    lrp_anchor_out = self.lrp_anchor[base_idx](torch.cat([prefix_batch, anchor_batch], dim=1))
                    anchor_batch = anchor_batch + ckbd_anchor(lrp_anchor_out)

                    local_ctx_batch = self.local_context[base_idx](anchor_batch)
                    channel_ctx_batch = channel_ctx.repeat(K, 1, 1, 1)
                    hyper_params_batch = hyper_params.repeat(K, 1, 1, 1)
                    params_nonanchor = self.entropy_parameters_nonanchor[base_idx](
                        torch.cat([local_ctx_batch, channel_ctx_batch, hyper_params_batch], dim=1)
                    )
                    scales_nonanchor, means_nonanchor = params_nonanchor.chunk(2, 1)
                    scales_nonanchor = ckbd_nonanchor(scales_nonanchor)
                    means_nonanchor = ckbd_nonanchor(means_nonanchor)

                    na_parts = nonanchor_batch.chunk(K, dim=0)
                    sna_parts = scales_nonanchor.chunk(K, dim=0)
                    mna_parts = means_nonanchor.chunk(K, dim=0)
                    na_hat_list = []
                    for k in range(K):
                        nah = compress_nonanchor(self.gaussian_conditional, na_parts[k], sna_parts[k], mna_parts[k], symbols_list, indexes_list)
                        na_hat_list.append(nah)
                    nonanchor_batch = torch.cat(na_hat_list, dim=0)

                    y_hat_batch = anchor_batch + nonanchor_batch
                    lrp_na_out = self.lrp_nonanchor[base_idx](torch.cat([prefix_batch, y_hat_batch], dim=1))
                    y_hat_batch = y_hat_batch + ckbd_nonanchor(lrp_na_out)

                y_hat_parts = y_hat_batch.chunk(K, dim=0)
                for part in y_hat_parts:
                    y_hat_slices.append(part)

            else:
                # ═══ 逐片处理路径 (非均匀切片) ═══
                for idx in step_indices:
                    y_slice = y_slices[idx]
                    slice_anchor, slice_nonanchor = ckbd_split(y_slice)

                    if len(predecessors) == 0:
                        params_anchor = self.entropy_parameters_anchor[idx](hyper_params)
                        scales_anchor, means_anchor = params_anchor.chunk(2, 1)
                        scales_anchor = ckbd_anchor(scales_anchor)
                        means_anchor = ckbd_anchor(means_anchor)

                        slice_anchor = compress_anchor(self.gaussian_conditional, slice_anchor, scales_anchor, means_anchor, symbols_list, indexes_list)
                        lrp_anchor = self.lrp_anchor[idx](torch.cat([hyper_means, slice_anchor], dim=1))
                        slice_anchor = slice_anchor + ckbd_anchor(lrp_anchor)

                        local_ctx = self.local_context[idx](slice_anchor)
                        params_nonanchor = self.entropy_parameters_nonanchor[idx](
                            torch.cat([local_ctx, hyper_params], dim=1)
                        )
                        scales_nonanchor, means_nonanchor = params_nonanchor.chunk(2, 1)
                        scales_nonanchor = ckbd_nonanchor(scales_nonanchor)
                        means_nonanchor = ckbd_nonanchor(means_nonanchor)

                        slice_nonanchor = compress_nonanchor(self.gaussian_conditional, slice_nonanchor, scales_nonanchor, means_nonanchor, symbols_list, indexes_list)
                        y_hat_slice = slice_anchor + slice_nonanchor
                        lrp_nonanchor = self.lrp_nonanchor[idx](torch.cat([hyper_means, y_hat_slice], dim=1))
                        y_hat_slice = y_hat_slice + ckbd_nonanchor(lrp_nonanchor)

                    else:
                        prev_cat = torch.cat(predecessors, dim=1)
                        channel_ctx = self.channel_context[idx](prev_cat)

                        params_anchor = self.entropy_parameters_anchor[idx](
                            torch.cat([channel_ctx, hyper_params], dim=1)
                        )
                        scales_anchor, means_anchor = params_anchor.chunk(2, 1)
                        scales_anchor = ckbd_anchor(scales_anchor)
                        means_anchor = ckbd_anchor(means_anchor)

                        slice_anchor = compress_anchor(self.gaussian_conditional, slice_anchor, scales_anchor, means_anchor, symbols_list, indexes_list)
                        prefix = torch.cat([hyper_means] + predecessors, dim=1)
                        lrp_anchor = self.lrp_anchor[idx](torch.cat([prefix, slice_anchor], dim=1))
                        slice_anchor = slice_anchor + ckbd_anchor(lrp_anchor)

                        local_ctx = self.local_context[idx](slice_anchor)
                        params_nonanchor = self.entropy_parameters_nonanchor[idx](
                            torch.cat([local_ctx, channel_ctx, hyper_params], dim=1)
                        )
                        scales_nonanchor, means_nonanchor = params_nonanchor.chunk(2, 1)
                        scales_nonanchor = ckbd_nonanchor(scales_nonanchor)
                        means_nonanchor = ckbd_nonanchor(means_nonanchor)

                        slice_nonanchor = compress_nonanchor(self.gaussian_conditional, slice_nonanchor, scales_nonanchor, means_nonanchor, symbols_list, indexes_list)
                        y_hat_slice = slice_anchor + slice_nonanchor
                        lrp_nonanchor = self.lrp_nonanchor[idx](torch.cat([prefix, y_hat_slice], dim=1))
                        y_hat_slice = y_hat_slice + ckbd_nonanchor(lrp_nonanchor)

                    y_hat_slices.append(y_hat_slice)

        encoder.encode_with_indexes(symbols_list, indexes_list, cdf, cdf_lengths, offsets)
        return encoder.flush()

    def _decompress_one(self, strings, hyper_params):
        hyper_scales, hyper_means = hyper_params.chunk(2, 1)
        y_hat_slices = []

        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        cdf_lengths = self.gaussian_conditional.cdf_length.reshape(-1).int().tolist()
        offsets = self.gaussian_conditional.offset.reshape(-1).int().tolist()
        decoder = RansDecoder()
        decoder.set_stream(strings)

        for step_indices in self.schedule:
            K = len(step_indices)
            base_idx = step_indices[0]
            predecessors = list(y_hat_slices)

            step_sizes = [self.slice_sizes[i] for i in step_indices]
            all_same_size = (K == 1) or all(s == step_sizes[0] for s in step_sizes)

            if all_same_size:
                # ═══ 快速批处理路径 ═══
                if base_idx == 0:
                    params_anchor = self.entropy_parameters_anchor[base_idx](hyper_params)
                    scales_anchor, means_anchor = params_anchor.chunk(2, 1)
                    scales_anchor = ckbd_anchor(scales_anchor)
                    means_anchor = ckbd_anchor(means_anchor)

                    anchor_hat_list = []
                    for k in range(K):
                        ah = decompress_anchor(self.gaussian_conditional, scales_anchor, means_anchor, decoder, cdf, cdf_lengths, offsets)
                        anchor_hat_list.append(ah)
                    anchor_batch = torch.cat(anchor_hat_list, dim=0)

                    prefix_batch = hyper_means.repeat(K, 1, 1, 1)
                    lrp_anchor_out = self.lrp_anchor[base_idx](torch.cat([prefix_batch, anchor_batch], dim=1))
                    anchor_batch = anchor_batch + ckbd_anchor(lrp_anchor_out)

                    local_ctx_batch = self.local_context[base_idx](anchor_batch)
                    hyper_params_batch = hyper_params.repeat(K, 1, 1, 1)
                    params_nonanchor = self.entropy_parameters_nonanchor[base_idx](
                        torch.cat([local_ctx_batch, hyper_params_batch], dim=1)
                    )
                    scales_nonanchor, means_nonanchor = params_nonanchor.chunk(2, 1)
                    scales_nonanchor = ckbd_nonanchor(scales_nonanchor)
                    means_nonanchor = ckbd_nonanchor(means_nonanchor)

                    sna_parts = scales_nonanchor.chunk(K, dim=0)
                    mna_parts = means_nonanchor.chunk(K, dim=0)
                    na_hat_list = []
                    for k in range(K):
                        nah = decompress_nonanchor(self.gaussian_conditional, sna_parts[k], mna_parts[k], decoder, cdf, cdf_lengths, offsets)
                        na_hat_list.append(nah)
                    nonanchor_batch = torch.cat(na_hat_list, dim=0)

                    y_hat_batch = anchor_batch + nonanchor_batch
                    lrp_na_out = self.lrp_nonanchor[base_idx](torch.cat([prefix_batch, y_hat_batch], dim=1))
                    y_hat_batch = y_hat_batch + ckbd_nonanchor(lrp_na_out)

                else:
                    prev_cat = torch.cat(predecessors, dim=1)
                    channel_ctx = self.channel_context[base_idx](prev_cat)

                    params_anchor = self.entropy_parameters_anchor[base_idx](
                        torch.cat([channel_ctx, hyper_params], dim=1)
                    )
                    scales_anchor, means_anchor = params_anchor.chunk(2, 1)
                    scales_anchor = ckbd_anchor(scales_anchor)
                    means_anchor = ckbd_anchor(means_anchor)

                    anchor_hat_list = []
                    for k in range(K):
                        ah = decompress_anchor(self.gaussian_conditional, scales_anchor, means_anchor, decoder, cdf, cdf_lengths, offsets)
                        anchor_hat_list.append(ah)
                    anchor_batch = torch.cat(anchor_hat_list, dim=0)

                    prefix = torch.cat([hyper_means] + predecessors, dim=1)
                    prefix_batch = prefix.repeat(K, 1, 1, 1)
                    lrp_anchor_out = self.lrp_anchor[base_idx](torch.cat([prefix_batch, anchor_batch], dim=1))
                    anchor_batch = anchor_batch + ckbd_anchor(lrp_anchor_out)

                    local_ctx_batch = self.local_context[base_idx](anchor_batch)
                    channel_ctx_batch = channel_ctx.repeat(K, 1, 1, 1)
                    hyper_params_batch = hyper_params.repeat(K, 1, 1, 1)
                    params_nonanchor = self.entropy_parameters_nonanchor[base_idx](
                        torch.cat([local_ctx_batch, channel_ctx_batch, hyper_params_batch], dim=1)
                    )
                    scales_nonanchor, means_nonanchor = params_nonanchor.chunk(2, 1)
                    scales_nonanchor = ckbd_nonanchor(scales_nonanchor)
                    means_nonanchor = ckbd_nonanchor(means_nonanchor)

                    sna_parts = scales_nonanchor.chunk(K, dim=0)
                    mna_parts = means_nonanchor.chunk(K, dim=0)
                    na_hat_list = []
                    for k in range(K):
                        nah = decompress_nonanchor(self.gaussian_conditional, sna_parts[k], mna_parts[k], decoder, cdf, cdf_lengths, offsets)
                        na_hat_list.append(nah)
                    nonanchor_batch = torch.cat(na_hat_list, dim=0)

                    y_hat_batch = anchor_batch + nonanchor_batch
                    lrp_na_out = self.lrp_nonanchor[base_idx](torch.cat([prefix_batch, y_hat_batch], dim=1))
                    y_hat_batch = y_hat_batch + ckbd_nonanchor(lrp_na_out)

                y_hat_parts = y_hat_batch.chunk(K, dim=0)
                for part in y_hat_parts:
                    y_hat_slices.append(part)

            else:
                # ═══ 逐片处理路径 (非均匀切片) ═══
                for idx in step_indices:
                    if len(predecessors) == 0:
                        params_anchor = self.entropy_parameters_anchor[idx](hyper_params)
                        scales_anchor, means_anchor = params_anchor.chunk(2, 1)
                        scales_anchor = ckbd_anchor(scales_anchor)
                        means_anchor = ckbd_anchor(means_anchor)

                        slice_anchor = decompress_anchor(self.gaussian_conditional, scales_anchor, means_anchor, decoder, cdf, cdf_lengths, offsets)
                        lrp_anchor = self.lrp_anchor[idx](torch.cat([hyper_means, slice_anchor], dim=1))
                        slice_anchor = slice_anchor + ckbd_anchor(lrp_anchor)

                        local_ctx = self.local_context[idx](slice_anchor)
                        params_nonanchor = self.entropy_parameters_nonanchor[idx](
                            torch.cat([local_ctx, hyper_params], dim=1)
                        )
                        scales_nonanchor, means_nonanchor = params_nonanchor.chunk(2, 1)
                        scales_nonanchor = ckbd_nonanchor(scales_nonanchor)
                        means_nonanchor = ckbd_nonanchor(means_nonanchor)

                        slice_nonanchor = decompress_nonanchor(self.gaussian_conditional, scales_nonanchor, means_nonanchor, decoder, cdf, cdf_lengths, offsets)
                        y_hat_slice = slice_anchor + slice_nonanchor
                        lrp_nonanchor = self.lrp_nonanchor[idx](torch.cat([hyper_means, y_hat_slice], dim=1))
                        y_hat_slice = y_hat_slice + ckbd_nonanchor(lrp_nonanchor)

                    else:
                        prev_cat = torch.cat(predecessors, dim=1)
                        channel_ctx = self.channel_context[idx](prev_cat)

                        params_anchor = self.entropy_parameters_anchor[idx](
                            torch.cat([channel_ctx, hyper_params], dim=1)
                        )
                        scales_anchor, means_anchor = params_anchor.chunk(2, 1)
                        scales_anchor = ckbd_anchor(scales_anchor)
                        means_anchor = ckbd_anchor(means_anchor)

                        slice_anchor = decompress_anchor(self.gaussian_conditional, scales_anchor, means_anchor, decoder, cdf, cdf_lengths, offsets)
                        prefix = torch.cat([hyper_means] + predecessors, dim=1)
                        lrp_anchor = self.lrp_anchor[idx](torch.cat([prefix, slice_anchor], dim=1))
                        slice_anchor = slice_anchor + ckbd_anchor(lrp_anchor)

                        local_ctx = self.local_context[idx](slice_anchor)
                        params_nonanchor = self.entropy_parameters_nonanchor[idx](
                            torch.cat([local_ctx, channel_ctx, hyper_params], dim=1)
                        )
                        scales_nonanchor, means_nonanchor = params_nonanchor.chunk(2, 1)
                        scales_nonanchor = ckbd_nonanchor(scales_nonanchor)
                        means_nonanchor = ckbd_nonanchor(means_nonanchor)

                        slice_nonanchor = decompress_nonanchor(self.gaussian_conditional, scales_nonanchor, means_nonanchor, decoder, cdf, cdf_lengths, offsets)
                        y_hat_slice = slice_anchor + slice_nonanchor
                        lrp_nonanchor = self.lrp_nonanchor[idx](torch.cat([prefix, y_hat_slice], dim=1))
                        y_hat_slice = y_hat_slice + ckbd_nonanchor(lrp_nonanchor)

                    y_hat_slices.append(y_hat_slice)

        return torch.cat(y_hat_slices, dim=1)

