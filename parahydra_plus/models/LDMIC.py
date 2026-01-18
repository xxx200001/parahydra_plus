import torch
import math
#import __init__
from torch import nn
from compressai.models.utils import update_registered_buffers, conv, deconv
from compressai.entropy_models import GaussianConditional
from compressai.models import CompressionModel, get_scale_table
from compressai.ops import quantize_ste
from compressai.layers import GDN

import torch.nn.functional as F
import time
from .entropy_model import Hyperprior, CheckMaskedConv2d
from torch.autograd import Variable
from math import exp
from compressai.ans import BufferedRansEncoder, RansDecoder
from parahydra_plus.lib.ckbd import compress_anchor, compress_nonanchor, decompress_anchor, decompress_nonanchor
from parahydra_plus.lib.feature_fusion import JointContextTransfer
from parahydra_plus.models.entropy_model import AutoRegressEntropy_model


class LDMIC(nn.Module):
    def __init__(self, N = 128, M = 192, num_camera = 2, decode_atten=JointContextTransfer):
        super().__init__()
        self.num_camera = num_camera
        self.encoder = nn.Sequential(
            conv(3, N, kernel_size=5, stride=2),
            GDN(N),
            conv(N, N, kernel_size=5, stride=2),
            GDN(N),
            conv(N, N, kernel_size=5, stride=2),
            GDN(N),
            conv(N, M, kernel_size=5, stride=2)
        )
        self.M = M
        self.atten_3 = decode_atten(M , num_camera=num_camera)
        self.decoder_1 = nn.Sequential(
            deconv(M, N, kernel_size=5, stride=2),
            GDN(N, inverse=True),
            deconv(N, N, kernel_size=5, stride=2),
            GDN(N, inverse=True),)
        self.atten_4 = decode_atten(N, num_camera=num_camera)
        self.decoder_2 = nn.Sequential(
            deconv(N, N, kernel_size=5, stride=2),
            GDN(N, inverse=True),
            deconv(N, 3, kernel_size=5, stride=2)
        )
        self.entropy_model = AutoRegressEntropy_model(N=N, M=M ,num_camera=self.num_camera)

    def forward(self, x):
        """_summary_

        输入: 
        x是一个长度为 self.num_camera 的 list; x[i] 是一个维度为(batch_size, C,H,W)的张量，表示第i个视点的这个小批量图像

        """

        x = torch.cat(x, dim=0) #* 按照第一维进行拼接
        #* x 的维度为: (batch_size*num_camera, C,H,W)
        y = self.encoder(x)
        y_ste,y_likelihoods,z_likelihoods = self.entropy_model(y)

        y_ste = self.decoder_1(self.atten_3(y_ste))
        x_hat = self.decoder_2(self.atten_4(y_ste))
        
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

    def load_state_dict(self, state_dict, strict = True):
        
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
        torch.cuda.synchronize()
        start_time = time.time()        
        x = torch.cat(x, dim=0) 
        #* x 的维度为 （num_camera*B, 3, H, W）
        y = self.encoder(x) #* 使用编码器对输入图像 x 进行编码，得到隐特征y
        #* y 的维度为 （num_camera*B, M, H/16, W/16）
        y_strings, z_strings, z_hat = self.entropy_model.compress(y)
        torch.cuda.synchronize()
        end_time = time.time()

        cost_time = end_time - start_time   #* 计算编码所花费的总时间，以s为单位        
        return {"strings": [y_strings, z_strings], "shape": z_hat.size()[-2:], "cost_time": cost_time} 
  
    
    def decompress(self, out_dict):
        torch.cuda.synchronize()
        start_time = time.time()         
        y_hat = self.entropy_model.decompress(out_dict)

        y_hat = self.atten_3(y_hat)

        y_hat = self.atten_4(self.decoder_1(y_hat))
      
        x_hat = self.decoder_2(y_hat).clamp_(0, 1)
 
        x_hat_list = x_hat.chunk(self.num_camera, 0) 
        #* x_hat_list 是一个长度为num_camera的列表，列表中每一个元素为(B,C,H,W)的重建图像x_hat
        torch.cuda.synchronize()
        end_time = time.time()

        cost_time = end_time - start_time   #* 计算解码所花费的总时间，以s为单位        
        return {
            "x_hat_list": x_hat_list,
            "cost_time": cost_time
        }
    
    
            

class LDMIC_checkboard(nn.Module):
    def __init__(self, N = 128, M = 192, decode_atten=JointContextTransfer, num_camera = 3):
        super().__init__()
        self.encoder = nn.Sequential(
            conv(3, N, kernel_size=5, stride=2),
            GDN(N),
            conv(N, N, kernel_size=5, stride=2),
            GDN(N),
            conv(N, N, kernel_size=5, stride=2),
            GDN(N),
            conv(N, M, kernel_size=5, stride=2)
        )
        self.num_camera = num_camera
        self.atten_3 = decode_atten(M,num_camera = num_camera)
        self.decoder_1 = nn.Sequential(
            deconv(M, N, kernel_size=5, stride=2),
            GDN(N, inverse=True),
            deconv(N, N, kernel_size=5, stride=2),
            GDN(N, inverse=True),)
        self.atten_4 = decode_atten(N,num_camera = num_camera)
        self.decoder_2 = nn.Sequential(
            deconv(N, N, kernel_size=5, stride=2),
            GDN(N, inverse=True),
            deconv(N, 3, kernel_size=5, stride=2)
        )
        
        self.hyperprior = Hyperprior(in_planes=M, mid_planes=N, out_planes=M*2)
        self.context_prediction = CheckMaskedConv2d(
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
        self.M = M

        self.training_ctx_params_anchor = torch.zeros([8*7, M * 2, 16, 16]).cuda()

    def forward(self, x):
        num_camera = len(x)
        x = torch.cat(x, dim=0)
        y = self.encoder(x)

        y_ste, y_likelihoods, z_likelihoods = self.forward_entropy(y)
        y_ste = self.decoder_1(self.atten_3(y_ste))
        x_hat = self.decoder_2(self.atten_4(y_ste))
        
        x_hat_list = x_hat.chunk(num_camera, 0)
        z_likelihoods_list = z_likelihoods.chunk(num_camera, 0)
        y_likelihoods_list = y_likelihoods.chunk(num_camera, 0)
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


    def forward_entropy(self, y):
        params, z_likelihoods = self.hyperprior(y)

        batch_size, _, y_height, y_width = y.size()
        # compress anchor
        ctx_params_anchor = torch.zeros([batch_size, self.M * 2, y_height, y_width]).to(y.device)
        gaussian_params_anchor = self.entropy_parameters(
            torch.cat([ctx_params_anchor, params], dim=1)
        )
        scales_anchor, means_anchor = gaussian_params_anchor.chunk(2, 1)

        y_hat = self.gaussian_conditional.quantize(
            y, "noise" if self.training else "dequantize"
        )
        anchor = self.get_anchor(y_hat)
        ctx_params_non_anchor = self.context_prediction(anchor)
        gaussian_params_non_anchor = self.entropy_parameters(
            torch.cat([ctx_params_non_anchor, params], dim=1)
        )
        scales_non_anchor, means_non_anchor = gaussian_params_non_anchor.chunk(2, 1)
        scales_hat, means_hat = self.merge(scales_anchor, means_anchor, 
            scales_non_anchor, means_non_anchor)
        _, y_likelihoods = self.gaussian_conditional(y, scales=scales_hat, means=means_hat)
        y_ste = quantize_ste(y-means_hat)+means_hat

        return y_ste, y_likelihoods, z_likelihoods
    def compress_entropy(self,y):


        symbols_list = []
        indexes_list = []
        y_strings = []
        params, z_hat , z_strings= self.hyperprior.compress(y)
        batch_size, _, y_height, y_width = y.size()
        # compress anchor
        for i in range(batch_size):
            cdf = self.gaussian_conditional.quantized_cdf.tolist()
            cdf_lengths = self.gaussian_conditional.cdf_length.reshape(-1).int().tolist()
            offsets = self.gaussian_conditional.offset.reshape(-1).int().tolist()
            encoder = BufferedRansEncoder()
            symbols_list = []
            indexes_list = []

            y_i = y[i:i+1]
            params_i = params[i:i+1]

            ctx_anchor = torch.zeros([1, self.M * 2, y_height, y_width], device=y.device)
            gaussian_anchor = self.entropy_parameters(torch.cat([ctx_anchor, params_i], dim=1))
            scales_anchor, means_anchor = gaussian_anchor.chunk(2, 1)
            anchor = compress_anchor(self.gaussian_conditional, y_i, scales_anchor, means_anchor, symbols_list, indexes_list)

            ctx_nonanchor = self.context_prediction(anchor)
            gaussian_nonanchor = self.entropy_parameters(torch.cat([ctx_nonanchor, params_i], dim=1))
            scales_nonanchor, means_nonanchor = gaussian_nonanchor.chunk(2, 1)
            nonanchor = compress_nonanchor(self.gaussian_conditional, y_i, scales_nonanchor, means_nonanchor, symbols_list, indexes_list)

            encoder.encode_with_indexes(symbols_list, indexes_list, cdf, cdf_lengths, offsets)
            y_string = encoder.flush()
            y_strings.append(y_string)

        return y_strings, z_strings, z_hat
    
    def decompress_entropy(self, out):
        
        y_strings , z_strings = out["strings"]
        shape = out["shape"]

        params, z_hat = self.hyperprior.decompress(z_strings, shape)

        batch_size = z_hat.size(0)
        y_height = z_hat.size(2) * 4
        y_width = z_hat.size(3) * 4
        y_hat = []
        for i in range(batch_size):
            cdf = self.gaussian_conditional.quantized_cdf.tolist()
            cdf_lengths = self.gaussian_conditional.cdf_length.reshape(-1).int().tolist()
            offsets = self.gaussian_conditional.offset.reshape(-1).int().tolist()
            decoder = RansDecoder()
            decoder.set_stream(y_strings[i])
            params_i = params[i:i+1]

        # compress anchor
            ctx_anchor = torch.zeros([1, self.M * 2, y_height, y_width], device=z_hat.device)
            gaussian_anchor = self.entropy_parameters(torch.cat([ctx_anchor, params_i], dim=1))
            scales_anchor, means_anchor = gaussian_anchor.chunk(2, 1)
            anchor = decompress_anchor(self.gaussian_conditional,scales_anchor, means_anchor, decoder, cdf, cdf_lengths, offsets)
            ctx_params_non_anchor = self.context_prediction(anchor)
            gaussian_params_non_anchor = self.entropy_parameters(
                torch.cat([ctx_params_non_anchor, params_i], dim=1)
            )
            scales_non_anchor, means_non_anchor = gaussian_params_non_anchor.chunk(2, 1)
            nonanchor = decompress_nonanchor(self.gaussian_conditional,scales_non_anchor, means_non_anchor, decoder, cdf, cdf_lengths, offsets)
            y_hat.append(anchor + nonanchor)
            


        return y_hat


    def merge(self, scales_anchor, means_anchor, scales_non_anchor, means_non_anchor, mask_type="A"):
        scales_hat = scales_anchor.clone()
        means_hat = means_anchor.clone()
        if mask_type == "A":
            scales_hat[:, :, 0::2, 0::2] = scales_non_anchor[:, :, 0::2, 0::2]
            scales_hat[:, :, 1::2, 1::2] = scales_non_anchor[:, :, 1::2, 1::2]
            means_hat[:, :, 0::2, 0::2] = means_non_anchor[:, :, 0::2, 0::2]
            means_hat[:, :, 1::2, 1::2] = means_non_anchor[:, :, 1::2, 1::2]
        else:
            scales_hat[:, :, 0::2, 1::2] = scales_non_anchor[:, :, 0::2, 1::2]
            scales_hat[:, :, 1::2, 0::2] = scales_non_anchor[:, :, 1::2, 0::2]
            means_hat[:, :, 0::2, 1::2] = means_non_anchor[:, :, 0::2, 1::2]
            means_hat[:, :, 1::2, 0::2] = means_non_anchor[:, :, 1::2, 0::2]
        return scales_hat, means_hat

    def get_anchor(self, y_hat, mask_type="A"):
        y_anchor = y_hat.clone()
        if mask_type == "A":
            y_anchor[:, :, 0::2, 0::2] = 0
            y_anchor[:, :, 1::2, 1::2] = 0
        else:
            y_anchor[:, :, 0::2, 1::2] = 0
            y_anchor[:, :, 1::2, 0::2] = 0
        return y_anchor

    def load_state_dict(self, state_dict):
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
        super().load_state_dict(state_dict)

    def update(self, scale_table=None, force=False):
        if scale_table is None:
            scale_table = get_scale_table()
        updated = self.gaussian_conditional.update_scale_table(scale_table, force=force)
        updated |= self.hyperprior.entropy_bottleneck.update(force=force)
        return updated
    def compress(self, x):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.time()  
        x = torch.cat(x, dim=0)
        y = self.encoder(x)

        y_strings, z_strings, z_hat = self.compress_entropy(y)
        torch.cuda.synchronize()
        end_time = time.time()

        cost_time = end_time - start_time
        return {"strings": [y_strings, z_strings], "shape": z_hat.size()[-2:], "cost_time": cost_time}
    def decompress(self, out):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.time()
        num_camera = self.num_camera
        y_ste = self.decompress_entropy(out)
        y_ste = torch.cat(y_ste, dim=0)
        y_ste = self.decoder_1(self.atten_3(y_ste))
        y_ste = self.atten_4(y_ste)
        x_hat = self.decoder_2(y_ste)
        x_hat_list = x_hat.chunk(num_camera, 0)
        torch.cuda.synchronize()
        end_time = time.time()
        cost_time = end_time - start_time
        return {
            "x_hat_list": x_hat_list,
            "cost_time": cost_time
        }


def gaussian(window_size, sigma):
    gauss = torch.Tensor(
        [exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
    return gauss/gauss.sum()

def create_window(window_size, sigma, channel):
    _1D_window = gaussian(window_size, sigma).unsqueeze(1)
    _2D_window = _1D_window.mm(
        _1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(
        channel, 1, window_size, window_size).contiguous())
    return window

class MS_SSIM(nn.Module):
    def __init__(self, size_average=True, max_val=255, device_id=0):
        super(MS_SSIM, self).__init__()
        self.size_average = size_average
        self.channel = 3
        self.max_val = max_val
        self.device_id = device_id

    def _ssim(self, img1, img2):

        _, c, w, h = img1.size()
        window_size = min(w, h, 11)
        sigma = 1.5 * window_size / 11

        window = create_window(window_size, sigma, self.channel)
        if self.device_id != None:
            window = window.cuda(self.device_id)

        mu1 = F.conv2d(img1, window, padding=window_size //
                       2, groups=self.channel)
        mu2 = F.conv2d(img2, window, padding=window_size //
                       2, groups=self.channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1*mu2

        sigma1_sq = F.conv2d(
            img1*img1, window, padding=window_size//2, groups=self.channel) - mu1_sq
        sigma2_sq = F.conv2d(
            img2*img2, window, padding=window_size//2, groups=self.channel) - mu2_sq
        sigma12 = F.conv2d(img1*img2, window, padding=window_size //
                           2, groups=self.channel) - mu1_mu2

        C1 = (0.01*self.max_val)**2
        C2 = (0.03*self.max_val)**2
        V1 = 2.0 * sigma12 + C2
        V2 = sigma1_sq + sigma2_sq + C2
        ssim_map = ((2*mu1_mu2 + C1)*V1)/((mu1_sq + mu2_sq + C1)*V2)
        mcs_map = V1 / V2
        if self.size_average:
            return ssim_map.mean(), mcs_map.mean()

    def ms_ssim(self, img1, img2, levels=5):

        weight = Variable(torch.Tensor([0.0448, 0.2856, 0.3001, 0.2363, 0.1333]))
        msssim=Variable(torch.Tensor(levels,))
        mcs=Variable(torch.Tensor(levels,))
        # if self.device_id != None:
        #     weight = weight.cuda(self.device_id)
        #     weight = msssim.cuda(self.device_id)
        #     weight = mcs.cuda(self.device_id)
        #     print(weight.device)

        for i in range(levels):
            ssim_map, mcs_map=self._ssim(img1, img2)
            msssim[i]=ssim_map
            mcs[i]=mcs_map
            filtered_im1=F.avg_pool2d(img1, kernel_size=2, stride=2)
            filtered_im2=F.avg_pool2d(img2, kernel_size=2, stride=2)
            img1=filtered_im1
            img2=filtered_im2

        value=(torch.prod(mcs[0:levels-1]**weight[0:levels-1]) *
                                    (msssim[levels-1]**weight[levels-1]))
        return value


    def forward(self, img1, img2, levels=5):
        return self.ms_ssim(img1, img2, levels)



