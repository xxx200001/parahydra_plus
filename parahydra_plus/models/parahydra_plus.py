import torch
#import __init__
from torch import nn
from compressai.models.utils import update_registered_buffers
from compressai.entropy_models import GaussianConditional
from compressai.models import CompressionModel, get_scale_table
from compressai.ops import quantize_ste
from compressai.layers import GDN

import torch.nn.functional as F
import time
from torch.autograd import Variable
from math import exp
from compressai.ans import BufferedRansEncoder, RansDecoder
from parahydra_plus.lib.ckbd import compress_anchor, compress_nonanchor, decompress_anchor, decompress_nonanchor
from parahydra_plus.models.entropy_model import AutoRegressEntropy_model,Hyperprior, CheckMaskedConv2d
from parahydra_plus.lib.transform.analysis import AnalysisTransform
from parahydra_plus.lib.transform.synthesis import Para_SynthesisTransform
from parahydra_plus.models.MLIC_our import MLIC_our
from parahydra_plus.models.MLIC_our import  MLIC_our_parallel
import biwkv4  

class ParaHydra_plus(nn.Module):
    def __init__(self, N = 192, M = 192, num_camera = 2, entropy_model = 'AR', skff_type = "identity", slice_sizes = None,**kwargs):
        super().__init__()
        self.num_camera = num_camera
        self.encoder = AnalysisTransform(N=N,M=M)
        self.M = M
        self.N = N
        self.decoder = Para_SynthesisTransform(N=N, M=M, num_camera = num_camera, skff_type=skff_type)

        if(entropy_model == 'AR'):
            self.entropy_model = AutoRegressEntropy_model(N=N, M=M ,num_camera=self.num_camera)
        elif (entropy_model == 'MLIC'):
            self.entropy_model = MLIC_our(N=N, M=M, slice_sizes=slice_sizes, **kwargs)
        elif (entropy_model == 'MLIC_parallel'):
            self.entropy_model = MLIC_our_parallel(N=N, M=M, slice_sizes=slice_sizes, **kwargs)
        else:
            self.entropy_model = AutoRegressEntropy_model(N=N, M=M ,num_camera=self.num_camera)

    def set_debug_context(self, enabled, epoch=None, batch_idx=None):
        """传递 debug 上下文到 entropy_model。"""
        if hasattr(self.entropy_model, 'set_debug_context'):
            self.entropy_model.set_debug_context(enabled, epoch, batch_idx)

    def forward(self, x):
        """_summary_

        输入: 
        x是一个长度为 self.num_camera 的 list; x[i] 是一个维度为(batch_size, C,H,W)的张量，表示第i个视点的这个小批量图像

        """

        x = torch.cat(x, dim=0) #* 按照第一维进行拼接
        #* x 的维度为: (batch_size*num_camera, C,H,W)
        
        y = self.encoder(x)
        y_ste,y_likelihoods,z_likelihoods = self.entropy_model(y)

        x_hat = self.decoder(y_ste)
        
        x_hat_list = x_hat.chunk(self.num_camera, 0)
        z_likelihoods_list = z_likelihoods.chunk(self.num_camera, 0)
        y_likelihoods_list = y_likelihoods.chunk(self.num_camera, 0)
        likelihoods = [{"y": y_likelihood, "z": z_likelihood} for y_likelihood, z_likelihood in zip(y_likelihoods_list, z_likelihoods_list)]

        return {
            "x_hat": x_hat_list,
            "likelihoods": likelihoods,
        }

    def aux_loss(self):
        """Return a list of the auxiliary entropy bottleneck over module(s)."""
        aux_loss_list = []
        for m in self.modules():
            if isinstance(m, CompressionModel):
                aux_loss_list.append(m.aux_loss())
        return aux_loss_list

    def fix_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.entropy_model.fix_encoder()

    def load_encoder(self, current_state_dict, checkpoint):
        encoder_dict = {k.replace("g_a", "encoder"): v for k, v in checkpoint.items() if "g_a" in k}
        entropy_dict = self.entropy_model.load_encoder(current_state_dict, checkpoint)
        current_state_dict.update(encoder_dict)
        current_state_dict.update(entropy_dict["hyperprior_dict"])
        current_state_dict.update(entropy_dict["context_prediction_dict"])
        current_state_dict.update(entropy_dict["entropy_parameters_dict"])
        current_state_dict.update(entropy_dict["gaussian_conditional_dict"])
        return current_state_dict

    def load_state_dict(self, state_dict):
        
        entropy_prefix = "entropy_model."
        entropy_state_dict = {
            k[len(entropy_prefix):]: v
            for k, v in state_dict.items()
            if k.startswith(entropy_prefix)
        }
        # 2. 给 entropy_model 加载子字典
        self.entropy_model.load_state_dict(entropy_state_dict)
        
        super().load_state_dict(state_dict)      #* 加载模型的所有参数，包括所有子模块的参数
        #! 注意，这两行加载参数一个都不能漏，漏了就是错误！

    def update(self, scale_table=None, force=False):
        updated = self.entropy_model.update(scale_table, force)
        
        return updated
    
    
    def compress(self,x):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.time()        
        x = torch.cat(x, dim=0) 
        #* x 的维度为 （num_camera*B, 3, H, W）
        #self.entropy_model.update_resolutions(x.size(2) // 16, x.size(3) // 16)
        y = self.encoder(x) #* 使用编码器对输入图像 x 进行编码，得到隐特征y
        #* y 的维度为 （num_camera*B, M, H/16, W/16）
        entropy_out = self.entropy_model.compress(y)
        y_strings = entropy_out["strings"][0]
        z_strings = entropy_out["strings"][1]
        z_hat_shape = entropy_out["shape"]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end_time = time.time()

        cost_time = end_time - start_time   #* 计算编码所花费的总时间，以s为单位

        return {"strings": [y_strings, z_strings], "shape": z_hat_shape, "cost_time": cost_time}
    
    def decompress(self, out_dict):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.time()
        entropy_out = self.entropy_model.decompress(out_dict)
        y_hat = torch.cat(entropy_out["x_hat_list"], dim=0)  # 拼接回 (num_camera, M, H/16, W/16)
        x_hat = self.decoder(y_hat)
        x_hat_list = x_hat.chunk(self.num_camera, 0)
        #* x_hat_list 是一个长度为num_camera的列表，列表中每一个元素为(B,C,H,W)的重建图像x_hat
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end_time = time.time()

        cost_time = end_time - start_time   #* 计算解码所花费的总时间，以s为单位
        
        return {
            "x_hat_list": x_hat_list,
            "cost_time": cost_time
        }
    
