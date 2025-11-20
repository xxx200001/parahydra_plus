import torch
import math
#import __init__
from torch import nn
from lib.utils import *
from compressai.layers import ResidualBlock, GDN, MaskedConv2d, conv3x3




class HorizontalParallax(nn.Module): 
    """_summary_
    ### 整体介绍 `MultipParallax` 类的功能

    
    """
    def __init__(self, bq , bs , skff, bn, para_factor = 10, state = 'train'):
        """_summary_
        1. __init__ 方法的整体功能


       2. __init__ 方法的参数
       channels	输入特征图的通道数
        nb	用于 group 计算的分组数， nb 控制 groups=nb，用于组卷积（Grouped Convolution），减少计算量，并保留局部特征。
       
       
       分组卷积介绍：
       self.bq = nn.Conv2d(nb * channels, channels, 1, 1, 0, groups=nb, bias=True) 
       这行代码定义了一个 2D 卷积层 (nn.Conv2d)，其主要计算公式如下：𝑌=𝑊∗𝑋+𝑏
        其中：𝑋是输入特征图，维度为 (batch_size, in_channels, height, width)。 𝑊是卷积核权重，维度为 (out_channels,{in_channels}/{groups}, kernel_size, kernel_size)。
        ∗表示卷积操作。𝑏是偏置项（若 bias=True）。𝑌是输出特征图。
        由于 groups=nb，X 被划分为 nb 组，每组的 输入通道数为 nb * channels / nb = channels，独立执行 1×1 卷积；每组  channels 个通道映射到 channels/nb 个通道（输出通道）。
        最后再将 这 nb 组(每组 channels/nb 个通道) 拼起来，得到 channels 个通道，作为整个输出

        """
        super(HorizontalParallax, self).__init__()
        self.bq = bq
        self.bs = bs
        self.bn = bn
        self.softmax = nn.Softmax(-1)
        self.skff = skff
        self.para_factor = para_factor
        #self.bn = nn.BatchNorm2d( nb* channels)
        self.state = state
        if(state == 'debug'):
            self.V = []
            self.score = None
            self.M = None

        

    def __call__(self, x_left, x_right):
        """_summary_
        接受4个输入参数：
        x_left和x_right，分别表示左视图和右视图的特征。其维度均为( batch_size, in_nc, H, W); 其中H，W为输入特征的高度和宽度
        cat_left, cat_right : ( batch_size, in_nc * nb, H, W)
        返回值: out_left和out_right是左右视图的跨视图交互特征，维度分别为( batch_size, in_nc, H, W)

        中间变量：
        Q和K是左右视图的融合特征，其维度分别为(batch_size, channels, h, w)

        score是跨视图相关性矩阵，经批量矩阵乘法生成，其维度为(batch_size*h , w, w)。

        M_right_to_left和M_left_to_right是左右视图的视差注意力图，维度为(batch_size*h, w, w)。

        M_right_to_left_relaxed和M_left_to_right_relaxed是M_Relax函数处理后的视差注意力图，维度与M_right_to_left和M_left_to_right相同。

        V_left和V_right是计算左右视图的视差注意力权重图的中间量，维度分别为(batch_size, 1, h, w)
        V_left_tanh和V_right_tanh是V_left和V_right经tanh激活函数处理，作为左右视图的视差注意力权重图，维度与V_left和V_right相同。
        x_leftT和x_rightT是左右视图的非对称特征，维度分别为(batch_size, channels, h, w)

        out_left和out_right是左右视图的跨视图交互特征，维度分别为(batch_size, channels, h, w)
        """
        
        #* x_left： ( batch_size, in_nc, H, W)
        b, c0, h0, w0 = x_left.shape        
        Q = self.bq(self.skff(self.bn(x_left)).contiguous())
        #Q = self.skff(self.bn(x_left))  
        #* Q： ( batch_size, in_nc, H, W)
        #* f1 = self.bn(cat_left)：对 car_left 进行 批归一化。维度不变，仍为: ( batch_size, in_nc * nb, H, W)
        #* f2 = self.skff(f1) , f2的维度为: ( batch_size, in_nc*nb, H, W)
        #* Q = self.bq(f2), Q: ( batch_size, in_nc, H, W)
        b, c, h, w = Q.shape
        Q = Q - torch.mean(Q, 3).unsqueeze(3).repeat(1, 1, 1, w)
        #* torch.mean(Q, 3) 计算 Q 在 w 维度上的均值。 Q - mean(Q)：减去均值，使 Q 在 w 维度均值为 0。
        #* Q的维度为: ( batch_size, in_nc, H, W)
        #K = self.bs(self.skff(self.bn(cat_right)))
        K = self.bs(self.skff(self.bn(x_right)).contiguous())
        #K = self.skff(self.bn(x_right))
        K = K - torch.mean(K, 3).unsqueeze(3).repeat(1, 1, 1, w)    #* K - mean(K)：减去均值，使 K 在 w 维度均值为 0。
        #* K的维度为: ( batch_size, in_nc, H, W)
        score = torch.bmm(Q.permute(0, 2, 3, 1).contiguous().view(-1, w, c).contiguous(),  # (B*H) * Wl * C
                          K.permute(0, 2, 1, 3).contiguous().view(-1, c, w).contiguous())  # (B*H) * C * Wr
        #* 变换维度：
        # Q.permute(0, 2, 3, 1): (B, C, H, W) → (B, H, W, C)
        # .view(-1, w, c): (B*H, W, C)
        # K.permute(0, 2, 1, 3): (B, C, H, W) → (B, H, C, W)
        # .view(-1, c, w): (B*H, C, W)
        # *计算注意力分数 score：Q × K^T：相当于计算每个像素在 w 维度上的相似度。 
        #* score 的维度： (B*H, W, W)
        M_right_to_left = self.softmax(score)  # (B*H) * W * W    #* Softmax(-1) 作用于 第三个 维度，使得第三个维度的数据之和为1
        #* M_right_to_left 维度：(B*H, W, W)，  
        M_left_to_right = self.softmax(score.permute(0, 2, 1).contiguous())  # (B*H) * W * W #* Softmax(-1) 作用于 第三个 维度，使得第三个维度的数据之和为1
        #* M_left_to_right 维度：(B*H, W, W)， 
        # M_right_to_left_relaxed = M_Relax(M_right_to_left, num_pixels=2)    #* M_Relax 通过 上下填充扩展注意力范围，增强对相邻像素的感知能力。
        # M_right_to_left_relaxed  维度：(B*H, W, W)，
        #* 计算 左右视图的自一致性矩阵 V_left
        V_left = torch.bmm(M_right_to_left.contiguous().view(-1, w).unsqueeze(1).contiguous(),   #* (B*H, W, W) → (B*H * W, W) → (B*H*W, 1, W) unsqueeze(1): 在 dim=1 添加一个维度，转换为 (B*H*W, 1, W)。
                    M_left_to_right.permute(0, 2, 1).contiguous().view(-1, w).unsqueeze(2).contiguous()   #* (B*H, W, W) → (B*H, W, W) → (B*H*W, W, 1)
                    ).contiguous().view(b, 1, h, w).contiguous()  # (B*H*W) *1 * 1, 
        
        
        # V_left = torch.bmm(M_right_to_left_relaxed.contiguous().view(-1, w).unsqueeze(1).contiguous(),   #* (B*H, W, W) → (B*H * W, W) → (B*H*W, 1, W) unsqueeze(1): 在 dim=1 添加一个维度，转换为 (B*H*W, 1, W)。
        #                    M_left_to_right.permute(0, 2, 1).contiguous().view(-1, w).unsqueeze(2).contiguous()   #* (B*H, W, W) → (B*H, W, W) → (B*H*W, W, 1)
        #                    ).contiguous().view(b, 1, h, w).contiguous()  # (B*H*W) *1 * 1, #*detach() 防止梯度回传
        V_left =torch.tanh( self.para_factor * V_left)

        #* torch.bmm((B*H*W, 1, W),(B*H*W, W, 1)) 得到 (B*H*W, 1, 1)
        #* 变形为: V_left: (B, 1,H, W)
        #* 计算 M_right_to_left_relaxed @ M_left_to_right，衡量 从左到右再回到左的映射一致性。
        #* 如果 M 是 严格的互逆映射，则结果接近 1；否则，表示 匹配的不确定性。
        #* V_left 衡量 从 x_left 经过 M_right_to_left 映射到 x_right，然后再回到 x_left 的一致性。 其值接近 1 代表匹配稳定可靠，远离 1 代表匹配不确定性较高。
        #* contiguous() 是 PyTorch 张量（Tensor） 的一个方法，它用于 保证张量在内存中的存储是连续的（Contiguous Memory）。
 
        #* #* 变形为: V_right: (B, 1,H, W)
        #* V_right 衡量 从 x_right 经过 M_left_to_right 映射到 x_left，然后再回到 x_right 的一致性。 其值接近 1 代表匹配稳定可靠，远离 1 代表匹配不确定性较高。
        
        #* 使用tanh 处理 V_left 和 V_right 接近 1 时，放大权重，表明匹配稳定。远离 1 时，抑制其影响，防止错误匹配影响结果。

        x_leftT = torch.bmm(M_right_to_left, x_right.permute(0, 2, 3, 1).contiguous().view(-1, w0, c0).contiguous()
                            ).contiguous().view(b, h0, w0, c0).contiguous().permute(0, 3, 1, 2).contiguous()  # B, C0, H0, W0
        #* #* M_right_to_left 维度：(B*H, W, W)， x_right.permute(0, 2, 3, 1).contiguous().view(-1, w0, c0) 维度:  (batch_size * H,W,C)。
        #* torch.bmm 计算结果: (B*H, W, C ), 经过view(b, h0, w0, c0) 变形为: (B, H, W, C), 经过permute 变形为: (B, C, H, W)
        #* x_leftT 的维度为: (B, C, H, W)
        #* x_leftT 表示 我用 右视图来预测左视图的结果

        
        return  V_left, x_leftT 
    def simulated_forward(self, x_left, x_right):
        """_summary_
        接受4个输入参数：
        x_left和x_right，分别表示左视图和右视图的特征。其维度均为( batch_size, in_nc, H, W); 其中H，W为输入特征的高度和宽度
        cat_left, cat_right : ( batch_size, in_nc * nb, H, W)
        返回值: out_left和out_right是左右视图的跨视图交互特征，维度分别为( batch_size, in_nc, H, W)

        中间变量：
        Q和K是左右视图的融合特征，其维度分别为(batch_size, channels, h, w)

        score是跨视图相关性矩阵，经批量矩阵乘法生成，其维度为(batch_size*h , w, w)。

        M_right_to_left和M_left_to_right是左右视图的视差注意力图，维度为(batch_size*h, w, w)。

        M_right_to_left_relaxed和M_left_to_right_relaxed是M_Relax函数处理后的视差注意力图，维度与M_right_to_left和M_left_to_right相同。

        V_left和V_right是计算左右视图的视差注意力权重图的中间量，维度分别为(batch_size, 1, h, w)
        V_left_tanh和V_right_tanh是V_left和V_right经tanh激活函数处理，作为左右视图的视差注意力权重图，维度与V_left和V_right相同。
        x_leftT和x_rightT是左右视图的非对称特征，维度分别为(batch_size, channels, h, w)

        out_left和out_right是左右视图的跨视图交互特征，维度分别为(batch_size, channels, h, w)
        """
        
        #* x_left： ( batch_size, in_nc, H, W)
        b, c0, h0, w0 = x_left.shape        
        Q = self.bq(self.skff(x_left).contiguous())
        #Q = self.skff(self.bn(x_left))  
        #* Q： ( batch_size, in_nc, H, W)
        #* f1 = self.bn(cat_left)：对 car_left 进行 批归一化。维度不变，仍为: ( batch_size, in_nc * nb, H, W)
        #* f2 = self.skff(f1) , f2的维度为: ( batch_size, in_nc*nb, H, W)
        #* Q = self.bq(f2), Q: ( batch_size, in_nc, H, W)
        b, c, h, w = Q.shape
        Q = Q - torch.mean(Q, 3).unsqueeze(3).repeat(1, 1, 1, w)
        #* torch.mean(Q, 3) 计算 Q 在 w 维度上的均值。 Q - mean(Q)：减去均值，使 Q 在 w 维度均值为 0。
        #* Q的维度为: ( batch_size, in_nc, H, W)
        #K = self.bs(self.skff(self.bn(cat_right)))
        K = self.bs(self.skff(x_right).contiguous())
        #K = self.skff(self.bn(x_right))
        K = K - torch.mean(K, 3).unsqueeze(3).repeat(1, 1, 1, w)    #* K - mean(K)：减去均值，使 K 在 w 维度均值为 0。
        #* K的维度为: ( batch_size, in_nc, H, W)
        score = torch.bmm(Q.permute(0, 2, 3, 1).contiguous().view(-1, w, c).contiguous(),  # (B*H) * Wl * C
                          K.permute(0, 2, 1, 3).contiguous().view(-1, c, w).contiguous())  # (B*H) * C * Wr
        self.score = (score)
        #* 变换维度：
        # Q.permute(0, 2, 3, 1): (B, C, H, W) → (B, H, W, C)
        # .view(-1, w, c): (B*H, W, C)
        # K.permute(0, 2, 1, 3): (B, C, H, W) → (B, H, C, W)
        # .view(-1, c, w): (B*H, C, W)
        # *计算注意力分数 score：Q × K^T：相当于计算每个像素在 w 维度上的相似度。 
        #* score 的维度： (B*H, W, W)
        M_right_to_left = self.softmax(score)  # (B*H) * W * W    #* Softmax(-1) 作用于 第三个 维度，使得第三个维度的数据之和为1
        self.M = M_right_to_left
        #* M_right_to_left 维度：(B*H, W, W)，  
        M_left_to_right = self.softmax(score.permute(0, 2, 1).contiguous())  # (B*H) * W * W #* Softmax(-1) 作用于 第三个 维度，使得第三个维度的数据之和为1
        
        #* M_left_to_right 维度：(B*H, W, W)， 
        # M_right_to_left_relaxed = M_Relax(M_right_to_left, num_pixels=2)    #* M_Relax 通过 上下填充扩展注意力范围，增强对相邻像素的感知能力。
        #* M_right_to_left_relaxed  维度：(B*H, W, W)，
        #* 计算 左右视图的自一致性矩阵 V_left
        V_left = torch.bmm(M_right_to_left.contiguous().view(-1, w).unsqueeze(1).contiguous(),   #* (B*H, W, W) → (B*H * W, W) → (B*H*W, 1, W) unsqueeze(1): 在 dim=1 添加一个维度，转换为 (B*H*W, 1, W)。
                           M_left_to_right.permute(0, 2, 1).contiguous().view(-1, w).unsqueeze(2).contiguous()   #* (B*H, W, W) → (B*H, W, W) → (B*H*W, W, 1)
                           ).contiguous().view(b, 1, h, w).contiguous()  # (B*H*W) *1 * 1, #*detach() 防止梯度回传
        V_left =torch.tanh( self.para_factor * V_left)
        # V_left = torch.bmm(M_right_to_left_relaxed.contiguous().view(-1, w).unsqueeze(1),   #* (B*H, W, W) → (B*H * W, W) → (B*H*W, 1, W) unsqueeze(1): 在 dim=1 添加一个维度，转换为 (B*H*W, 1, W)。
        #             M_left_to_right.permute(0, 2, 1).contiguous().view(-1, w).unsqueeze(2)   #* (B*H, W, W) → (B*H, W, W) → (B*H*W, W, 1)
        #             ).detach().contiguous().view(b, 1, h, w)  # (B*H*W) *1 * 1, #*detach() 防止梯度回传
        self.V.append(V_left)
        #* torch.bmm((B*H*W, 1, W),(B*H*W, W, 1)) 得到 (B*H*W, 1, 1)
        #* 变形为: V_left: (B, 1,H, W)
        #* 计算 M_right_to_left_relaxed @ M_left_to_right，衡量 从左到右再回到左的映射一致性。
        #* 如果 M 是 严格的互逆映射，则结果接近 1；否则，表示 匹配的不确定性。
        #* V_left 衡量 从 x_left 经过 M_right_to_left 映射到 x_right，然后再回到 x_left 的一致性。 其值接近 1 代表匹配稳定可靠，远离 1 代表匹配不确定性较高。
        #* contiguous() 是 PyTorch 张量（Tensor） 的一个方法，它用于 保证张量在内存中的存储是连续的（Contiguous Memory）。
        # M_left_to_right_relaxed = M_Relax(M_left_to_right, num_pixels=2)
        # V_right = torch.bmm(M_left_to_right_relaxed.contiguous().view(-1, w).unsqueeze(1).contiguous(),  # (B*H*Wl) * 1 * Wr
        #                     M_right_to_left.permute(0, 2, 1).contiguous().view(-1, w).unsqueeze(2).contiguous()
        #                     ).contiguous().view(b, 1, h, w).contiguous()  # (B*H*Wr) * Wl * 1
        # V_right = torch.bmm(M_left_to_right_relaxed.contiguous().view(-1, w).unsqueeze(1),  # (B*H*Wl) * 1 * Wr
        #                     M_right_to_left.permute(0, 2, 1).contiguous().view(-1, w).unsqueeze(2)
        #                     ).detach().contiguous().view(b, 1, h, w)  # (B*H*Wr) * Wl * 1        
        #* #* 变形为: V_right: (B, 1,H, W)
        #* V_right 衡量 从 x_right 经过 M_left_to_right 映射到 x_left，然后再回到 x_right 的一致性。 其值接近 1 代表匹配稳定可靠，远离 1 代表匹配不确定性较高。
        
        #* 使用tanh 处理 V_left 和 V_right 接近 1 时，放大权重，表明匹配稳定。远离 1 时，抑制其影响，防止错误匹配影响结果。
        #V_left_tanh = torch.tanh(5 * V_left)    #*  V_left_tanh (B, 1,H, W)
        #V_right_tanh = torch.tanh(5 * V_right)  #*  V_right_tanh (B, 1,H, W)
        x_leftT = torch.bmm(M_right_to_left, x_right.permute(0, 2, 3, 1).contiguous().view(-1, w0, c0).contiguous()
                            ).contiguous().view(b, h0, w0, c0).contiguous().permute(0, 3, 1, 2).contiguous()  # B, C0, H0, W0
        #* #* M_right_to_left 维度：(B*H, W, W)， x_right.permute(0, 2, 3, 1).contiguous().view(-1, w0, c0) 维度:  (batch_size * H,W,C)。
        #* torch.bmm 计算结果: (B*H, W, C ), 经过view(b, h0, w0, c0) 变形为: (B, H, W, C), 经过permute 变形为: (B, C, H, W)
        #* x_leftT 的维度为: (B, C, H, W)
        #* x_leftT 表示 我用 右视图来预测左视图的结果
        # x_rightT = torch.bmm(M_left_to_right, x_left.permute(0, 2, 3, 1).contiguous().view(-1, w0, c0).contiguous()
        #                      ).contiguous().view(b, h0, w0, c0).contiguous().permute(0, 3, 1, 2).contiguous()  # B, C0, H0, W0
        #* x_rightT 的维度为: (B, C, H, W)
        #* x_rightT 表示 我用 左视图来预测右视图的结果
        #hor_left = x_left * (1 - V_left_tanh.repeat(1, c0, 1, 1)) + x_leftT * V_left_tanh.repeat(1, c0, 1, 1)
        #*  V_left_tanh.repeat(1, c0, 1, 1) 表示   V_left_tanh 在通道维度重复channels次；
        #* V_left_tanh.repeat(1, c0, 1, 1) 的维度为: (B, c0,H, wl); x_left 的维度为: (B, c0,H, wl);  x_leftT 的维度为: (B, c0,H, wl);
        #* 最终的超分辨左图 out_left 维度为:  (B, c0,H, wl)
        #hor_right = x_right * (1 - V_right_tanh.repeat(1, c0, 1, 1)) + x_rightT * V_right_tanh.repeat(1, c0, 1, 1)
        #*  V_right_tanh.repeat(1, c0, 1, 1) 表示   V_right_tanh 在通道维度重复channels次；
        #* V_right_tanh.repeat(1, c0, 1, 1) 的维度为: (B, c0,H, wl); x_right 的维度为: (B, c0,H, wl);  x_rightT 的维度为: (B, c0,H, wl);
        #* 最终的超分辨右图 out_right 维度为:  (B, c0,H, wl)
        
        return  V_left, x_leftT # , V_right,  x_rightT
    
    def get_V(self):
        tmp_V = [a.clone() for a in self.V]
        self.V = []
        #self.score = None
        return tmp_V, self.M
    
class VerticalParallax(nn.Module): 
    """_summary_

    """
    def __init__(self, bq , bs, skff , bn, para_factor = 10, state = 'train'):

        super(VerticalParallax, self).__init__()
        self.bq = bq
        self.bs = bs
        self.bn = bn
        self.softmax = nn.Softmax(-1)
        self.skff = skff
        self.para_factor = para_factor
        #self.bn = nn.BatchNorm2d( nb* channels)
        self.state = state
        if(state == 'debug'):
            self.V = []
            self.score = None
            self.M = None
            
    #def __call__(self, x_left, x_right):
    def __call__(self, x_left, x_right):
        """_summary_
        接受4个输入参数：
        x_left和x_right，分别表示左视图和右视图的特征。其维度均为(batch_size,  channels, h, w)。
        catfea_left和catfea_right，分别表示左视图和右视图的拼接后特征。其维度均为(batch_size, nb * channels, h, w)。

        返回值: out_left和out_right是左右视图的跨视图交互特征，维度分别为(batch_size, channels, h, w)

        中间变量：
        Q和K是左右视图的融合特征，其维度分别为(batch_size, channels, h, w)

        score是跨视图相关性矩阵，经批量矩阵乘法生成，其维度为(batch_size*h , w, w)。

        M_right_to_left和M_left_to_right是左右视图的视差注意力图，维度为(batch_size*h, w, w)。

        M_right_to_left_relaxed和M_left_to_right_relaxed是M_Relax函数处理后的视差注意力图，维度与M_right_to_left和M_left_to_right相同。

        V_left和V_right是计算左右视图的视差注意力权重图的中间量，维度分别为(batch_size, 1, h, w)
        V_left_tanh和V_right_tanh是V_left和V_right经tanh激活函数处理，作为左右视图的视差注意力权重图，维度与V_left和V_right相同。
        x_leftT和x_rightT是左右视图的非对称特征，维度分别为(batch_size, channels, h, w)

        out_left和out_right是左右视图的跨视图交互特征，维度分别为(batch_size, channels, h, w)
        """
        b, c0, h0, w0 = x_left.shape        
        Q = self.bq(self.skff(self.bn(x_left)).contiguous())          #* Q的维度为: (batch_size,  channels, h, w)
        b, c, h, w = Q.shape
        Q = Q - torch.mean(Q, 2).unsqueeze(2).repeat(1, 1, h, 1)
        K = self.bs(self.skff(self.bn(x_right)).contiguous())
        K = K - torch.mean(K, 2).unsqueeze(2).repeat(1, 1, h, 1)    #* K的维度为: (batch_size,  channels, h, w)   
        score = torch.bmm(Q.permute(0, 3, 2, 1).contiguous().view(-1, h, c).contiguous(),  # (B*W) * H * C
                          K.permute(0, 3, 1, 2).contiguous().view(-1, c, h).contiguous())  # (B*W) * C * H  
        #* score 的维度： (B*W, H, H)
        M_right_to_left = self.softmax(score)  # (B*W) * H * H    #* Softmax(-1) 作用于 第三个 维度，使得第三个维度的数据之和为1
        M_left_to_right = self.softmax(score.permute(0, 2, 1).contiguous())  # (B*W) * H * H #* Softmax(-1) 作用于 第三个 维度，使得第三个维度的数据之和为1
        # M_right_to_left_relaxed = M_Relax(M_right_to_left, num_pixels=2)    #* M_Relax 通过 上下填充扩展注意力范围，增强对相邻像素的感知能力。
        #* M_right_to_left_relaxed  维度：(B*W, H, H)，
        #* 计算 左右视图的自一致性矩阵 V_left
        V_left = torch.bmm(M_right_to_left.contiguous().view(-1, h).unsqueeze(1).contiguous(),   #* (B*W, H, H)  → (B*W*H, 1, H) unsqueeze(1): 在 dim=1 添加一个维度，转换为 (B*W*H, 1, Wr)。
                    M_left_to_right.permute(0, 2, 1).contiguous().view(-1, h).unsqueeze(2).contiguous()   #* (B*W, H, H) → (B*W, H,H) → (B*W*H, H, 1)
                    ).contiguous().view(b, 1, h, w).contiguous()  # (B*H*Wr) * Wl * 1,  
         
        # V_left = torch.bmm(M_right_to_left_relaxed.contiguous().view(-1, h).unsqueeze(1).contiguous(),   #* (B*W, H, H)  → (B*W*H, 1, H) unsqueeze(1): 在 dim=1 添加一个维度，转换为 (B*W*H, 1, Wr)。
        #                    M_left_to_right.permute(0, 2, 1).contiguous().view(-1, h).unsqueeze(2).contiguous()   #* (B*W, H, H) → (B*W, H,H) → (B*W*H, H, 1)
        #                    ).contiguous().view(b, 1, h, w).contiguous()  # (B*H*Wr) * Wl * 1,     
        V_left =torch.tanh( self.para_factor * V_left)
        #* V_left 维度：     (batch_size,  1, h, w)

        #*  变形为: V_right: (B, 1,h, w)

        x_leftT = torch.bmm(M_right_to_left, x_right.permute(0, 3, 2, 1).contiguous().view(-1, h0, c0)
                            ).contiguous().view(b, w0, h0, c0).permute(0, 3, 2, 1).contiguous()  # B, C0, H0, W0
        #* #* M_right_to_left 维度：(B*W, H, H)， x_right.permute(0, 3, 2, 1).contiguous().view(-1, h0, c0) 维度:  (batch_size * w,h, channels)。
        #* torch.bmm 计算结果: (B*W, H, channels ), 经过view(b, w0, h0, c0) 变形为: (B, W, H, channels ), 经过permute 变形为: (B, channels, H, Wl)
        #* x_leftT 的维度为: (B, channels, H, Wl)
        #* x_leftT 表示 我用 右视图来预测左视图的结果
     
        return  V_left, x_leftT 
    def simulated_forward(self, x_left, x_right):
        """_summary_
        接受4个输入参数：
        x_left和x_right，分别表示左视图和右视图的特征。其维度均为(batch_size,  channels, h, w)。
        catfea_left和catfea_right，分别表示左视图和右视图的拼接后特征。其维度均为(batch_size, nb * channels, h, w)。

        返回值: out_left和out_right是左右视图的跨视图交互特征，维度分别为(batch_size, channels, h, w)

        中间变量：
        Q和K是左右视图的融合特征，其维度分别为(batch_size, channels, h, w)

        score是跨视图相关性矩阵，经批量矩阵乘法生成，其维度为(batch_size*h , w, w)。

        M_right_to_left和M_left_to_right是左右视图的视差注意力图，维度为(batch_size*h, w, w)。

        M_right_to_left_relaxed和M_left_to_right_relaxed是M_Relax函数处理后的视差注意力图，维度与M_right_to_left和M_left_to_right相同。

        V_left和V_right是计算左右视图的视差注意力权重图的中间量，维度分别为(batch_size, 1, h, w)
        V_left_tanh和V_right_tanh是V_left和V_right经tanh激活函数处理，作为左右视图的视差注意力权重图，维度与V_left和V_right相同。
        x_leftT和x_rightT是左右视图的非对称特征，维度分别为(batch_size, channels, h, w)

        out_left和out_right是左右视图的跨视图交互特征，维度分别为(batch_size, channels, h, w)
        """
        b, c0, h0, w0 = x_left.shape        
        Q = self.bq(self.skff(x_left).contiguous())          #* Q的维度为: (batch_size,  channels, h, w)
        b, c, h, w = Q.shape
        Q = Q - torch.mean(Q, 2).unsqueeze(2).repeat(1, 1, h, 1)
        K = self.bs(self.skff(x_right).contiguous())
        K = K - torch.mean(K, 2).unsqueeze(2).repeat(1, 1, h, 1)    #* K的维度为: (batch_size,  channels, h, w)   
        score = torch.bmm(Q.permute(0, 3, 2, 1).contiguous().view(-1, h, c).contiguous(),  # (B*W) * H * C
                          K.permute(0, 3, 1, 2).contiguous().view(-1, c, h).contiguous())  # (B*W) * C * H  
        self.score = score
        #* score 的维度： (B*W, H, H)
        M_right_to_left = self.softmax(score)  # (B*W) * H * H    #* Softmax(-1) 作用于 第三个 维度，使得第三个维度的数据之和为1
        self.M =M_right_to_left
        M_left_to_right = self.softmax(score.permute(0, 2, 1).contiguous())  # (B*W) * H * H #* Softmax(-1) 作用于 第三个 维度，使得第三个维度的数据之和为1
        
        #M_right_to_left_relaxed = M_Relax(M_right_to_left, num_pixels=2)    #* M_Relax 通过 上下填充扩展注意力范围，增强对相邻像素的感知能力。
        #* M_right_to_left_relaxed  维度：(B*W, H, H)，
        #* 计算 左右视图的自一致性矩阵 V_left
        V_left = torch.bmm(M_right_to_left.contiguous().view(-1, h).unsqueeze(1).contiguous(),   #* (B*W, H, H)  → (B*W*H, 1, H) unsqueeze(1): 在 dim=1 添加一个维度，转换为 (B*W*H, 1, Wr)。
                           M_left_to_right.permute(0, 2, 1).contiguous().view(-1, h).unsqueeze(2).contiguous()   #* (B*W, H, H) → (B*W, H,H) → (B*W*H, H, 1)
                           ).contiguous().view(b, 1, h, w).contiguous()  # (B*H*Wr) * Wl * 1, #*detach() 防止梯度回传      
        V_left =torch.tanh( self.para_factor * V_left)
        self.V.append(V_left)
        #* V_left 维度：     (batch_size,  1, h, w)
        # M_left_to_right_relaxed = M_Relax(M_left_to_right, num_pixels=2)
        # V_right = torch.bmm(M_left_to_right_relaxed.contiguous().view(-1, h).unsqueeze(1).contiguous(),  # (B*H*Wl) * 1 * Wr
        #                     M_right_to_left.permute(0, 2, 1).contiguous().view(-1, h).unsqueeze(2).contiguous()
        #                     ).detach().contiguous().view(b, 1, h, w).contiguous()  # (B*H*Wr) * Wl * 1
        #*  变形为: V_right: (B, 1,h, w)
        #V_left_tanh = torch.tanh(5 * V_left)    #*  V_left_tanh (B, 1,H, wl)
        #V_right_tanh = torch.tanh(5 * V_right)  #*  V_right_tanh (B, 1,H, wr)
        x_leftT = torch.bmm(M_right_to_left, x_right.permute(0, 3, 2, 1).contiguous().view(-1, h0, c0)
                            ).contiguous().view(b, w0, h0, c0).permute(0, 3, 2, 1).contiguous()  # B, C0, H0, W0
        #* #* M_right_to_left 维度：(B*W, H, H)， x_right.permute(0, 3, 2, 1).contiguous().view(-1, h0, c0) 维度:  (batch_size * w,h, channels)。
        #* torch.bmm 计算结果: (B*W, H, channels ), 经过view(b, w0, h0, c0) 变形为: (B, W, H, channels ), 经过permute 变形为: (B, channels, H, Wl)
        #* x_leftT 的维度为: (B, channels, H, Wl)
        #* x_leftT 表示 我用 右视图来预测左视图的结果
        # x_rightT = torch.bmm(M_left_to_right, x_left.permute(0, 3, 2, 1).contiguous().view(-1, h0, c0).contiguous()
        #                      ).contiguous().view(b, w0, h0, c0).permute(0, 3, 2, 1).contiguous()  # B, C0, H0, W0
        #* x_rightT 的维度为: (B, channels, H, Wr)
        #* x_rightT 表示 我用 左视图来预测右视图的结果
        # ver_left = x_left * (1 - V_left_tanh.repeat(1, c0, 1, 1)) + x_leftT * V_left_tanh.repeat(1, c0, 1, 1)
        #*  V_left_tanh.repeat(1, c0, 1, 1) 表示   V_left_tanh 在通道维度重复channels次；
        #* V_left_tanh.repeat(1, c0, 1, 1) 的维度为: (B, c0,H, wl); x_left 的维度为: (B, c0,H, wl);  x_leftT 的维度为: (B, c0,H, wl);
        #* 最终的超分辨左图 out_left 维度为:  (B, c0,H, wl)
        #ver_right = x_right * (1 - V_right_tanh.repeat(1, c0, 1, 1)) + x_rightT * V_right_tanh.repeat(1, c0, 1, 1)        
        return  V_left, x_leftT #, V_right,  x_rightT
    def get_V(self):
        tmp_V = [a.clone() for a in self.V]
        self.V = []
        #self.score = None
        return tmp_V, self.M

    
    
class MultiParallax(nn.Module): 
    """_summary_
    ### 整体介绍 `MultipParallax` 类的功能

    `MultipParallax` 类完成了选择性视差注意力模块，其主要功能是通过动态调整感受野和全局视差匹配，计算左右视图特征之间的注意力权重，来实现跨视图的特征交互
    """
    def __init__(self, channels, num_parahead =5,
                 num_conv = 4, ratio = 16, d_min = 32, para_factor = 10, state = 'train'):

        super(MultiParallax, self).__init__()

        # self.bq_hor = nn.Conv2d( num_parahead * channels, channels, 1, 1, 0, groups=channels, bias=True)
        # self.bq_ver = nn.Conv2d( num_parahead * channels, channels, 1, 1, 0, groups=channels, bias=True)
        # self.bs_hor = nn.Conv2d( num_parahead * channels, channels, 1, 1, 0, groups=channels, bias=True)
        # self.bs_ver = nn.Conv2d( num_parahead * channels, channels, 1, 1, 0, groups=channels, bias=True)
        self.skff_hor = SKConv(channels, channels , stride = 1, num_conv = num_conv, ratio = ratio, d_min = d_min, groups = 1)
        self.skff_ver = SKConv(channels, channels , stride = 1, num_conv = num_conv, ratio = ratio, d_min = d_min, groups = 1)
        self.bq_hor = nn.Identity()
        self.bq_ver = nn.Identity()
        self.bs_hor = nn.Identity()
        self.bs_ver = nn.Identity()
        self.bn_hor = nn.BatchNorm2d(channels)
        self.bn_ver = nn.BatchNorm2d(channels)
        
        self.horizontalparallax = HorizontalParallax(bq = self.bq_hor, bs = self.bs_hor,  skff = self.skff_hor, para_factor = para_factor, bn = self.bn_hor, state = state)
        self.verticalparallax = VerticalParallax(bq = self.bq_ver, bs = self.bs_ver,  skff = self.skff_ver, para_factor = para_factor, bn = self.bn_ver, state = state)

    
    def __call__(self, x_left, x_right):
        
        #* x_left : ( batch_size, in_nc, H, W), x_right: ( batch_size, in_nc, H, W)
        #* cat_left : ( batch_size, in_nc * nb, H, W), cat_right: ( batch_size, in_nc * nb, H, W)

        V_left_hor, x_leftT_hor =self.horizontalparallax(x_left=x_left, x_right= x_right)
        #* #* x_leftT_hor 是对左视图的预测，来自于右视图的信息; x_rightT_hor 是对右视图的预测，来自于左视图的信息; 

        V_left_ver,  x_leftT_hor_ver =self.verticalparallax(x_left=x_left, x_right= x_leftT_hor)  
           

        V_left = V_left_hor * V_left_ver 

        return V_left, x_leftT_hor_ver
    
    def simulated_forward(self, x_left, x_right):
        V_left_hor, x_leftT_hor =self.horizontalparallax.simulated_forward(x_left=x_left, x_right= x_right)
        V_left_ver,  x_leftT_hor_ver =self.verticalparallax.simulated_forward(x_left=x_left, x_right= x_leftT_hor)  
        V_left = V_left_hor * V_left_ver 
        return V_left, x_leftT_hor_ver  
    
    def get_V(self):
        V_hor, M_hor = self.horizontalparallax.get_V()
        V_ver, M_ver  = self.verticalparallax.get_V()
        return V_hor, V_ver, M_hor, M_ver