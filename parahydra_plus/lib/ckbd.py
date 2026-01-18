import torch
import torch.nn as nn
from compressai.entropy_models import EntropyModel


def ckbd_split(y):
    """
    
    输入: y :(B,C,H,W)
    
    返回值: 
    anchor: (B,C,H,W); 其中anchor在y的所有锚点位置取值与y相同；在所有非锚点位置取值为0.
    non_anchor: (B,C,H,W); 其中non_anchor在y的所有非锚点位置取值与y相同；在所有锚点位置取值为0.
    
    
    Split y to anchor and non-anchor
    anchor :
        0 1 0 1 0
        1 0 1 0 1
        0 1 0 1 0
        1 0 1 0 1
        0 1 0 1 0
    non-anchor:
        1 0 1 0 1
        0 1 0 1 0
        1 0 1 0 1
        0 1 0 1 0
        1 0 1 0 1
    """
    anchor = ckbd_anchor(y)
    nonanchor = ckbd_nonanchor(y)
    return anchor, nonanchor

def ckbd_merge(anchor, nonanchor):
    # out = torch.zeros_like(anchor).to(anchor.device)
    # out[:, :, 0::2, 0::2] = non_anchor[:, :, 0::2, 0::2]
    # out[:, :, 1::2, 1::2] = non_anchor[:, :, 1::2, 1::2]
    # out[:, :, 0::2, 1::2] = anchor[:, :, 0::2, 1::2]
    # out[:, :, 1::2, 0::2] = anchor[:, :, 1::2, 0::2]

    return anchor + nonanchor

def ckbd_anchor(y):
    """_summary_
    注意: 0::2 实际上是Python的切片语法的省略形式，相当于 0:末尾:2, 也就是从0开始，以2为步长，一直走到末尾。
    
    输入: y :(B,C,H,W)
    
    返回值: anchor: (B,C,H,W); 其中anchor在y的所有锚点位置取值与y相同；在所有非锚点位置取值为0.
    
    """
    anchor = torch.zeros_like(y).to(y.device)   #* 构造一个与y形状完全相同的全零张量
    anchor[:, :, 0::2, 1::2] = y[:, :, 0::2, 1::2]  #* 让偶数行，奇数列 的位置(锚点位置) 取值与y相同
    anchor[:, :, 1::2, 0::2] = y[:, :, 1::2, 0::2]  #* 让奇数行，偶数列 的位置(锚点位置) 取值与y相同
    return anchor

def ckbd_nonanchor(y):
    """_summary_

    输入: y :(B,C,H,W)
    
    返回值: non_anchor: (B,C,H,W); 其中non_anchor在y的所有非锚点位置取值与y相同；在所有锚点位置取值为0.
    """
    nonanchor = torch.zeros_like(y).to(y.device)    #* 构造一个与y形状完全相同的全零张量
    nonanchor[:, :, 0::2, 0::2] = y[:, :, 0::2, 0::2]   #* 让偶数行，偶数列 的位置(非锚点位置) 取值与y相同
    nonanchor[:, :, 1::2, 1::2] = y[:, :, 1::2, 1::2]   #* 让奇数行，奇数列 的位置(非锚点位置) 取值与y相同
    return nonanchor

def ckbd_anchor_sequeeze(y):
    B, C, H, W = y.shape
    anchor = torch.zeros([B, C, H, W // 2]).to(y.device)
    anchor[:, :, 0::2, :] = y[:, :, 0::2, 1::2]
    anchor[:, :, 1::2, :] = y[:, :, 1::2, 0::2]
    return anchor

def ckbd_nonanchor_sequeeze(y):
    B, C, H, W = y.shape
    nonanchor = torch.zeros([B, C, H, W // 2]).to(y.device)
    nonanchor[:, :, 0::2, :] = y[:, :, 0::2, 0::2]
    nonanchor[:, :, 1::2, :] = y[:, :, 1::2, 1::2]
    return nonanchor

def ckbd_anchor_unsequeeze(anchor):
    B, C, H, W = anchor.shape
    y_anchor = torch.zeros([B, C, H, W * 2]).to(anchor.device)
    y_anchor[:, :, 0::2, 1::2] = anchor[:, :, 0::2, :]
    y_anchor[:, :, 1::2, 0::2] = anchor[:, :, 1::2, :]
    return y_anchor

def ckbd_nonanchor_unsequeeze(nonanchor):
    B, C, H, W = nonanchor.shape
    y_nonanchor = torch.zeros([B, C, H, W * 2]).to(nonanchor.device)
    y_nonanchor[:, :, 0::2, 0::2] = nonanchor[:, :, 0::2, :]
    y_nonanchor[:, :, 1::2, 1::2] = nonanchor[:, :, 1::2, :]
    return y_nonanchor


def ckbd_split_3D(y):
    """
    Split y to anchor and non-anchor
    anchor :
        0 1 0 1 0
        1 0 1 0 1
        0 1 0 1 0
        1 0 1 0 1
        0 1 0 1 0
    non-anchor:
        1 0 1 0 1
        0 1 0 1 0
        1 0 1 0 1
        0 1 0 1 0
        1 0 1 0 1
    """
    anchor = ckbd_anchor_3D(y)
    nonanchor = ckbd_nonanchor_3D(y)
    return anchor, nonanchor

def ckbd_anchor_3D(y):
    anchor = torch.zeros_like(y).to(y.device)
    anchor[:, :, :, 0::2, 1::2] = y[:, :, :, 0::2, 1::2]
    anchor[:, :, :, 1::2, 0::2] = y[:, :, :, 1::2, 0::2]
    return anchor

def ckbd_nonanchor_3D(y):
    nonanchor = torch.zeros_like(y).to(y.device)
    nonanchor[:, :, :, 0::2, 0::2] = y[:, :, :, 0::2, 0::2]
    nonanchor[:, :, :, 1::2, 1::2] = y[:, :, :, 1::2, 1::2]
    return nonanchor


def compress_anchor(gaussian_conditional:EntropyModel, anchor, scales_anchor, means_anchor, symbols_list, indexes_list):
    # squeeze anchor to avoid non-anchor symbols
    """_summary_
    对输入的anchor进行量化，其中均值为 means_anchor, 方差为scale_anchor
    Args:
        anchor: （B, C, H, W）
        scales_anchor: （B, C, H, W）
        means_anchor: （B, C, H, W）

    Returns:
        anchor_hat 的维度为 （B, C, H, W） 表示经过量化后得到的 anchor 部分
    """
    anchor_squeeze = ckbd_anchor_sequeeze(anchor)   #* anchor_squeeze: （B, C, H, W//2）
    scales_anchor_squeeze = ckbd_anchor_sequeeze(scales_anchor) #* scales_anchor_squeeze: （B, C, H, W//2）
    means_anchor_squeeze = ckbd_anchor_sequeeze(means_anchor)   #* means_anchor_squeeze: （B, C, H, W//2）
    indexes = gaussian_conditional.build_indexes(scales_anchor_squeeze) #* indexes: （B, C, H, W//2）
    anchor_hat = gaussian_conditional.quantize(anchor_squeeze, "symbols", means_anchor_squeeze) 
    #* anchor_hat: （B, C, H, W//2） 表示 输入的anchor
    symbols_list.extend(anchor_hat.reshape(-1).tolist())   
    #* 将anchor_hat 变成一个 长度为(B * C * H * (W//2)) 的列表； 将这个列表追加到 symbols_list 中
    indexes_list.extend(indexes.reshape(-1).tolist())
    anchor_hat = ckbd_anchor_unsequeeze(anchor_hat + means_anchor_squeeze)
    #* anchor_hat 的维度为 （B, C, H, W） 表示经过量化后得到的 anchor 部分
    return anchor_hat

def compress_nonanchor(gaussian_conditional:EntropyModel, nonanchor, scales_nonanchor, means_nonanchor, symbols_list, indexes_list):
    nonanchor_squeeze = ckbd_nonanchor_sequeeze(nonanchor)
    scales_nonanchor_squeeze = ckbd_nonanchor_sequeeze(scales_nonanchor)
    means_nonanchor_squeeze = ckbd_nonanchor_sequeeze(means_nonanchor)
    indexes = gaussian_conditional.build_indexes(scales_nonanchor_squeeze)
    nonanchor_hat = gaussian_conditional.quantize(nonanchor_squeeze, "symbols", means_nonanchor_squeeze)
    symbols_list.extend(nonanchor_hat.reshape(-1).tolist())
    indexes_list.extend(indexes.reshape(-1).tolist())
    nonanchor_hat = ckbd_nonanchor_unsequeeze(nonanchor_hat + means_nonanchor_squeeze)
    return nonanchor_hat

def decompress_anchor(gaussian_conditional:EntropyModel, scales_anchor, means_anchor, decoder, cdf, cdf_lengths, offsets):
    scales_anchor_squeeze = ckbd_anchor_sequeeze(scales_anchor)
    means_anchor_squeeze = ckbd_anchor_sequeeze(means_anchor)
    indexes = gaussian_conditional.build_indexes(scales_anchor_squeeze)
    anchor_hat = decoder.decode_stream(indexes.reshape(-1).tolist(), cdf, cdf_lengths, offsets)
    anchor_hat = torch.Tensor(anchor_hat).reshape(scales_anchor_squeeze.shape).to(scales_anchor.device) + means_anchor_squeeze
    anchor_hat = ckbd_anchor_unsequeeze(anchor_hat)
    return anchor_hat

def decompress_nonanchor(gaussian_conditional:EntropyModel, scales_nonanchor, means_nonanchor, decoder, cdf, cdf_lengths, offsets):
    scales_nonanchor_squeeze = ckbd_nonanchor_sequeeze(scales_nonanchor)
    means_nonanchor_squeeze = ckbd_nonanchor_sequeeze(means_nonanchor)
    indexes = gaussian_conditional.build_indexes(scales_nonanchor_squeeze)
    nonanchor_hat = decoder.decode_stream(indexes.reshape(-1).tolist(), cdf, cdf_lengths, offsets)
    nonanchor_hat = torch.Tensor(nonanchor_hat).reshape(scales_nonanchor_squeeze.shape).to(scales_nonanchor.device) + means_nonanchor_squeeze
    nonanchor_hat = ckbd_nonanchor_unsequeeze(nonanchor_hat)
    return nonanchor_hat
