import torch.nn as nn
import torch
from functools import reduce
import time
import math
from math import exp
from torch.autograd import Variable
import torch.nn.functional as F






class Multi_MSE_Loss(nn.Module):
    """Custom rate distortion loss with a Lagrangian parameter.
    整体介绍
    Multi_MSE_Loss 继承自 nn.Module，用于计算多视角图像压缩任务的损失函数。它结合了：

    MSE（均方误差）损失：衡量压缩后图像 x_hat 和原始图像 target 之间的重建误差。
    BPP（比特率）损失：衡量图像编码的压缩率，计算每像素比特率（bits per pixel, bpp）。
    PSNR（峰值信噪比）：衡量图像质量的对数指标（dB）。
    整体损失函数：使用拉格朗日乘子 lmbda 控制 MSE 与 BPP 之间的平衡。
    
    参数分析
    参数名	类型	作用
    device	torch.device	指定计算设备（CPU/GPU），用于 self.mse 损失计算
    output	dict	模型输出，包含 x_hat（重建图像）和 likelihoods（编码概率分布）
    target	list[Tensor]	目标图像（多个视角），列表长度为 num_camera，每个 target[i] 形状为 (N, C, H, W)
    lmbda	float	控制 MSE 与 BPP 损失的平衡参数
    返回值
    forward 方法返回一个字典 out，包含：
    {
        "bpp_loss": 平均比特率损失,
        "mse_loss": 加权均方误差损失,
        "psnr": 平均 PSNR,
        "loss":  总损失 (bpp_loss + mse_loss),
        "bpp0", "bpp1", ... : 各视角比特率损失,
        "mse0", "mse1", ... : 各视角 MSE,
        "psnr0", "psnr1", ... : 各视角 PSNR,
    }
    bpp_loss 计算所有视角的比特率均值。
    mse_loss 计算所有视角的加权 MSE 均值（乘以 lmbda）。
    psnr 计算所有视角的 PSNR 均值。
    loss 是最终损失，loss = mse_loss + bpp_loss。    
    
    
    
    
    """
    def __init__(self, device):
        super().__init__()
        self.mse = nn.MSELoss().to(device)  #* self.mse 定义为 nn.MSELoss()，用于计算均方误差（Mean Squared Error）。
        # .to(device) 确保计算在指定设备上进行（如 GPU）。
        #self.num_camera = num_camera
        #self.lmbda = lmbda

    def forward(self, output, target, lmbda):
        """_summary_
        output 和 target 形状相同，都是一个长度为 args.num_camera 的 list; output[i] 是一个维度为(batch_size, C,H,W)的张量，表示第i个视点的这个小批量图像
        output 表示 神经网络的输出
        target 表示 ground truth, 图像真实值
        lmbda 表示 率失真的trade-off参数
        """
        #target1, target2 = target[0], target[1]
        num_camera = len(target)    #* num_camera：视角数，即 target 列表的长度。
        N, _, H, W = target[0].size()  #*  N：batch_size，批量大小。H, W：图像的高度和宽度。
        out = {}    #* 初始化存储字典， out 是一个字典，用于存储统计量
        num_pixels = N * H * W  #* num_pixels = N * H * W 计算 每批次图像的总像素数，用于归一化比特率。

        out["bpp_loss"] = 0
        out["mse_loss"] = 0
        out["psnr"] = torch.tensor(0.0, device=target[0].device)

        # 计算误差
        for i in range(num_camera):
            #* 遍历所有视点
            #* 假设当前为第i个视点
            out['bpp'+str(i)] = sum(
                (torch.log(likelihoods.clamp_min(1e-5)).sum() / (-math.log(2) * num_pixels))
                for likelihoods in output['likelihoods'][i].values())
            out['bpp'+str(i)] = torch.clamp(out['bpp'+str(i)], max=32.0)  # 每视点 bpp 上限保护
            #* out['bpp'+str(i)]  统计第i个视点的比特率损失
            #* output['likelihoods'][i] = {'y_likelihoods': y_likelihoods, 'z_likelihoods': z_likelihoods}
            #* torch.log(likelihoods) 用于统计 码率， .sum()进行求和
            #* 除以 -math.log(2) * num_pixels，将其转换为 比特率 bpp（每像素比特）
            out["mse"+str(i)] = self.mse(output['x_hat'][i], target[i])
            out["bpp_loss"] += out['bpp'+str(i)]/num_camera
            out['mse_loss'] += lmbda * out["mse"+str(i)] /num_camera
            if out["mse"+str(i)] > 0:
                out["psnr"+str(i)] = 10 * (torch.log10(1 / out["mse"+str(i)])).mean()            
            else:
                out["psnr"+str(i)] = torch.tensor(0.0, device=target[0].device)
            out["psnr"] += out["psnr"+str(i)]/num_camera
        
        out['loss'] = out['mse_loss'] + out['bpp_loss'] #* 总损失等于两部分损失之和
        out['rd_loss'] = out['mse_loss'] + out['bpp_loss']
        return out

class Multi_MS_SSIM_Loss(nn.Module):
    """Custom rate distortion loss with a Lagrangian parameter."""
    def __init__(self, device, size_average=True, max_val=1):
        super().__init__()
        self.ms_ssim = MS_SSIM(device,size_average, max_val).to(device)
        #self.num_camera = num_camera
        #self.lmbda = lmbda

    def forward(self, output, target, lmbda):
        #target1, target2 = target[0], target[1]
        num_camera = len(target)
        N, _, H, W = target[0].size()
        out = {}
        num_pixels = N * H * W

        out["bpp_loss"] = 0
        out["ms_ssim_loss"] = 0
        out["ms_db"] = 0

        # 计算误差
        for i in range(num_camera):
            out['bpp'+str(i)] = sum(
                (torch.log(likelihoods.clamp_min(1e-5)).sum() / (-math.log(2) * num_pixels))
                for likelihoods in output['likelihoods'][i].values())
            out['bpp'+str(i)] = torch.clamp(out['bpp'+str(i)], max=32.0)  # 每视点 bpp 上限保护
            out["ms_ssim"+str(i)] = 1 - self.ms_ssim(output['x_hat'][i], target[i])
            out["bpp_loss"] += out['bpp'+str(i)]/num_camera
            out['ms_ssim_loss'] += out["ms_ssim"+str(i)] /num_camera
            if out["ms_ssim"+str(i)] > 0:
                out["ms_db"+str(i)] = 10 * (torch.log10(1 / out["ms_ssim"+str(i)])).mean()
            else:
                out["ms_db"+str(i)] = torch.tensor(0.0, device=out["ms_ssim"+str(i)].device)
            out["ms_db"] += out["ms_db"+str(i)]/num_camera
        
        out['loss'] = lmbda * out['ms_ssim_loss'] + out['bpp_loss']
        out['rd_loss'] = out['ms_ssim_loss'] + out['bpp_loss']
        return out

class MSE_Loss(nn.Module):
    """Custom rate distortion loss with a Lagrangian parameter."""
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        #self.lmbda = lmbda

    def forward(self, output, target, lmbda):
        target1, target2 = target[0], target[1]
        N, _, H, W = target1.size()
        out = {}
        num_pixels = N * H * W

        # 计算误差
        out['bpp0'] = sum(
            (torch.log(likelihoods.clamp_min(1e-9)).sum() / (-math.log(2) * num_pixels))
            for likelihoods in output['likelihoods'][0].values())
        out['bpp1'] = sum(
            (torch.log(likelihoods.clamp_min(1e-9)).sum() / (-math.log(2) * num_pixels))
            for likelihoods in output['likelihoods'][1].values())        
        out["bpp_loss"] = (out['bpp0'] + out['bpp1'])/2
        out["mse0"] = self.mse(output['x_hat'][0], target1)
        out["mse1"] = self.mse(output['x_hat'][1], target2)
        
        if isinstance(lmbda, list):
            out['mse_loss'] = (lmbda[0] * out["mse0"] + lmbda[1] * out["mse1"])/2 
        else:
            out['mse_loss'] = lmbda * (out["mse0"] + out["mse1"])/2        #end to end
        out['loss'] = out['mse_loss'] + out['bpp_loss']

        return out

class MS_SSIM_Loss(nn.Module):
    def __init__(self, device, size_average=True, max_val=1):
        super().__init__()
        self.ms_ssim = MS_SSIM(size_average, max_val).to(device)
        #self.lmbda = lmbda

    def forward(self, output, target, lmbda):
        target1, target2 = target[0], target[1]
        N, _, H, W = target1.size()
        out = {}
        num_pixels = N * H * W

        # 计算误差
        out['bpp0'] = sum(
            (torch.log(likelihoods.clamp_min(1e-9)).sum() / (-math.log(2) * num_pixels))
            for likelihoods in output['likelihoods'][0].values())
        out['bpp1'] = sum(
            (torch.log(likelihoods.clamp_min(1e-9)).sum() / (-math.log(2) * num_pixels))
            for likelihoods in output['likelihoods'][1].values())        
        out["bpp_loss"] = (out['bpp0'] + out['bpp1'])/2

        out["ms_ssim0"] = 1 - self.ms_ssim(output['x_hat'][0], target1)
        out["ms_ssim1"] = 1- self.ms_ssim(output['x_hat'][1], target2)
 
        out['ms_ssim_loss'] = (out["ms_ssim0"] + out["ms_ssim1"])/2        #end to end
        out['loss'] = lmbda * out['ms_ssim_loss'] + out['bpp_loss']
        return out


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
    def __init__(self, device,size_average=True, max_val=255):
        super(MS_SSIM, self).__init__()
        self.size_average = size_average
        self.channel = 3
        self.max_val = max_val
        self.device = device

    def _ssim(self, img1, img2):

        _, c, w, h = img1.size()
        window_size = min(w, h, 11)
        sigma = 1.5 * window_size / 11

        window = create_window(window_size, sigma, self.channel)
        if self.device != None:
            window = window.to(self.device)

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

