import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_
#from einops import rearrange
from lib.layers import MLP, build_position_index
from lib.layers import conv, deconv
from lib.ckbd import *
from lib.parallax import * 
from lib.utils import *
from compressai.layers import ResidualBlock




class Parallax_ChannelContext(nn.Module):
    """_summary_
    Parallax_ChannelContext类实现了基于视差注意力的通道空间上下文模块,用来提取y_<i的上下文信息
    """
    def __init__(self, in_dim,
                 scale_factor = 24,  para_factor = 10, num_RDB = 4 , growth_rate = 4, num_conv_RDB = 4,
                 num_conv_SK = 4 , ratio = 16, d_min = 32, CA_ratio = 16
                 ) -> None:
        """_summary_
        1. __init__ 方法的整体功能
        __init__ 方法是Parallax_ChannelContext类的初始化构造函数，用于初始化Parallax_ChannelContext类的层结构。
        self.slice_ch：输入特征图的通道数，即切片的通道数
        self.scale_factor：用于缩放V的权重
        self.deep_feature：一个RDG类，用于提取深层特征
        self.refine：一个RDG类，用于对融合特征进行细化
        self.parallax_module：一个MultiParallax类，用于生成视差特征
        self.fusion：一个顺序层容器，包含三个卷积层，用于将输入特征映射为输出特征，每两个卷积层之间有GELU激活函数
       2. __init__ 方法的参数
        in_dim：输入特征图的通道数，即切片的通道数
        scale_factor：用于缩放V的权重
        num_RDB：RDB的数量
        growth_rate：RDB的增长率
        num_conv_RDB：RDB中的卷积层数
        num_conv_SK：SK中的卷积层数
        ratio：SK中用于计算中间层通道数的比例
        d_min：SK中中间层通道数的最小值
        """
        super().__init__()
        self.slice_ch = in_dim
        self.scale_factor = scale_factor
        self.deep_feature = RDG(in_dim = in_dim, out_dim = in_dim, num_conv = num_conv_RDB, growth_rate =  growth_rate, num_RDB = num_RDB)
        # self.refine = RDG(in_dim = 2 * in_dim, out_dim = in_dim, num_conv = num_conv_RDB, growth_rate =  growth_rate, num_RDB = num_RDB)


        self.parallax_module  = MultiParallax(channels= in_dim,  num_conv = num_conv_SK, ratio = ratio , d_min = d_min , para_factor = para_factor)

        self.fusion = nn.Sequential(
            CALayer(in_dim * 2,CA_ratio = CA_ratio),
            nn.Conv2d(in_dim * 2, in_dim, kernel_size=1, stride=1, padding=0, bias=True)
        )

        self.aft_process = nn.Sequential(
            nn.Conv2d(in_dim, 2*in_dim, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(2*in_dim, 2*in_dim, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(2*in_dim, in_dim, kernel_size=3, stride=1, padding=1)
        )



    def forward(self, x):
        """_summary_
        整体功能：forward方法实现了通道空间上下文模块的前向传播过程
        传入参数：x，通道参数，维度为(B, C * K, H, W)，表示y_<i的所有特征
        返回值：compact，通道参数，维度为(B, C , H, W)，表示y_<i的上下文信息
        
        
        核心思路: 
        输入参数 x，维度为(B, C * K, H, W)，表示y_<i的所有特征
        就表示我想用前面K个切片，来预测当前K+1号切片；
        假设： 距离当前K+1号切片最近的K号切片与K+1的相关性最强；
        那么我们就用 K号切片作为“基准/当前视图”， 前面的K-1 个切片作为“辅助视图”；
        将前面K-1个切片的信息融合到当前第K个切片中；
        并作为未来第K+1个切片的通道上下文信息

        """
        B, C_tot , H, W = x.shape #* C_tot = C*K
        K = C_tot // self.slice_ch
        C = self.slice_ch

        channel_feature = None
        if(K==1):
            
            channel_feature = x
            
        else:

            identity_list = torch.chunk(x, chunks=K, dim=1)
            #* identity_list 是一个长度为 K 的列表，其中每一个元素为 [B, C , H, W] 的 张量
            tmp_x = torch.cat(identity_list , dim=0)
            #* tmp_x 是一个维度为 [B*K, C , H, W] 的 张量
            rb_x= self.deep_feature(tmp_x)
            #* rb_x: (B* K, C , H, W); 
            rb_x_list = torch.chunk(rb_x, chunks=K, dim=0)
            #* rb_x_list 是长度为 K 的列表，每个元素的形状为 ( B, C, H, W)      
            
            rb = rb_x_list[K-1]
            #* 对于当前视图 rb， 维度为：( B, C, H, W); 
            # other_rb_list = [r for i, r in enumerate(rb_x_list) if i!=K-1]   
            #* other_rb： 是长度为 K-1 的列表，每个元素的形状为 ( B, C, H, W)
            V_list=[]
            
            ParaMap_list = []
            for idxx, oth_rb in enumerate(rb_x_list):  #* 遍历，循环一共执行K-1 次
                if(idxx == K-1):
                    continue
                v_left_hor, hor_leftT   = self.parallax_module(x_left= rb , x_right=oth_rb)
                #* v_left_hor: ( B, 1, H, W)
                #* hor_leftT: ( B, C, H, W)
                
                V_list.append(v_left_hor)
                ParaMap_list.append(hor_leftT)
     

            #* V_list 为一个长度为K-1的列表，列表中每一个元素为:  ( B, 1, H, W)
            #* ParaMap_list 为一个长度为K-1的列表，列表中每一个元素为:  ( B, C, H, W)
            V_list = torch.cat(V_list,dim=1)    #* V_list 为 ( B, k-1  , H, W)
            V_list = V_list * self.scale_factor
            V_list = nn.functional.softmax(V_list,dim=1).permute(1,0,2,3).contiguous()        
            #* V_list 为 (  K-1  ,B, H, W)
            aggeregate_rb = torch.zeros_like(ParaMap_list[0])
            #* aggeregate_rb 维度为( B, C, H, W)，内容为全0
            for idxx, ParaMap in enumerate(ParaMap_list):
                #* ParaMap : ( B, C, H, W)
                #* V_list [idxx].unsqueeze(1) ： (B,1, H, W);
                #* tmp_V:  (B,C, H, W);
                tmp_V =  V_list [idxx].unsqueeze(1).repeat(1, C, 1, 1)
                aggeregate_rb = aggeregate_rb + tmp_V * ParaMap 
            #* aggeregate_rb 维度为( B, C, H, W)
            # A_other_slice_to_current = self.fusion(torch.cat([rb, aggeregate_rb], dim=1))     
            #* A_other_slice_to_current 维度为( batch_size, in_nc, H, W),
            #* A_other_slice_to_current 意义为将其他视图的信息融合到当前视图得到的融合特征  
            compact = identity_list[K-1] + self.fusion(torch.cat([rb, aggeregate_rb], dim=1))
            #* compact [B, C , H, W]
            channel_feature = compact

        channel_feature = self.aft_process(channel_feature)
        
        return channel_feature

class Parallax_ChannelContext_new(nn.Module):
    """_summary_
    Parallax_ChannelContext类实现了基于视差注意力的通道空间上下文模块,用来提取y_<i的上下文信息
    """
    def __init__(self, in_dim,
                 scale_factor = 24,  para_factor = 10, num_RDB = 4 , growth_rate = 4, num_conv_RDB = 4,
                 num_conv_SK = 4 , ratio = 16, d_min = 32, CA_ratio = 16
                 ) -> None:
        """_summary_
        1. __init__ 方法的整体功能
        __init__ 方法是Parallax_ChannelContext类的初始化构造函数，用于初始化Parallax_ChannelContext类的层结构。
        self.slice_ch：输入特征图的通道数，即切片的通道数
        self.scale_factor：用于缩放V的权重
        self.deep_feature：一个RDG类，用于提取深层特征
        self.refine：一个RDG类，用于对融合特征进行细化
        self.parallax_module：一个MultiParallax类，用于生成视差特征
        self.fusion：一个顺序层容器，包含三个卷积层，用于将输入特征映射为输出特征，每两个卷积层之间有GELU激活函数
       2. __init__ 方法的参数
        in_dim：输入特征图的通道数，即切片的通道数
        scale_factor：用于缩放V的权重
        num_RDB：RDB的数量
        growth_rate：RDB的增长率
        num_conv_RDB：RDB中的卷积层数
        num_conv_SK：SK中的卷积层数
        ratio：SK中用于计算中间层通道数的比例
        d_min：SK中中间层通道数的最小值
        """
        super().__init__()
        self.slice_ch = in_dim
        self.scale_factor = scale_factor
        self.deep_feature = RDG(in_dim = in_dim, out_dim = in_dim, num_conv = num_conv_RDB, growth_rate =  growth_rate, num_RDB = num_RDB)
        # self.refine = RDG(in_dim = 2 * in_dim, out_dim = in_dim, num_conv = num_conv_RDB, growth_rate =  growth_rate, num_RDB = num_RDB)


        self.parallax_module  = MultiParallax(channels= in_dim,  num_conv = num_conv_SK, ratio = ratio , d_min = d_min , para_factor = para_factor)

        self.fusion = nn.Sequential(
            CALayer(in_dim * 2,CA_ratio = CA_ratio),
            nn.Conv2d(in_dim * 2, in_dim, kernel_size=1, stride=1, padding=0, bias=True)
        )

        self.aft_process = nn.Sequential(
            nn.Conv2d(in_dim, 192, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(192, 128, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(128, in_dim, kernel_size=3, stride=1, padding=1)
        )

    def forward(self, x):
        """_summary_
        整体功能：forward方法实现了通道空间上下文模块的前向传播过程
        传入参数：x，通道参数，维度为(B, C * K, H, W)，表示y_<i的所有特征
        返回值：compact，通道参数，维度为(B, C , H, W)，表示y_<i的上下文信息
        
        
        核心思路: 
        输入参数 x，维度为(B, C * K, H, W)，表示y_<i的所有特征
        就表示我想用前面K个切片，来预测当前K+1号切片；
        假设： 距离当前K+1号切片最近的K号切片与K+1的相关性最强；
        那么我们就用 K号切片作为“基准/当前视图”， 前面的K-1 个切片作为“辅助视图”；
        将前面K-1个切片的信息融合到当前第K个切片中；
        并作为未来第K+1个切片的通道上下文信息

        """
        B, C_tot , H, W = x.shape #* C_tot = C*K
        K = C_tot // self.slice_ch
        C = self.slice_ch

        channel_feature = None
        if(K==1):
            
            channel_feature = x
            
        else:

            identity_list = torch.chunk(x, chunks=K, dim=1)
            #* identity_list 是一个长度为 K 的列表，其中每一个元素为 [B, C , H, W] 的 张量
            tmp_x = torch.cat(identity_list , dim=0)
            #* tmp_x 是一个维度为 [B*K, C , H, W] 的 张量
            rb_x= self.deep_feature(tmp_x)
            #* rb_x: (B* K, C , H, W); 
            rb_x_list = torch.chunk(rb_x, chunks=K, dim=0)
            #* rb_x_list 是长度为 K 的列表，每个元素的形状为 ( B, C, H, W)      
            
            rb = rb_x_list[K-1]
            #* 对于当前视图 rb， 维度为：( B, C, H, W); 
            # other_rb_list = [r for i, r in enumerate(rb_x_list) if i!=K-1]   
            #* other_rb： 是长度为 K-1 的列表，每个元素的形状为 ( B, C, H, W)
            V_list=[]
            
            ParaMap_list = []
            for idxx, oth_rb in enumerate(rb_x_list):  #* 遍历，循环一共执行K-1 次
                if(idxx == K-1):
                    continue
                v_left_hor, hor_leftT   = self.parallax_module(x_left= rb , x_right=oth_rb)
                #* v_left_hor: ( B, 1, H, W)
                #* hor_leftT: ( B, C, H, W)
                
                V_list.append(v_left_hor)
                ParaMap_list.append(hor_leftT)
     

            #* V_list 为一个长度为K-1的列表，列表中每一个元素为:  ( B, 1, H, W)
            #* ParaMap_list 为一个长度为K-1的列表，列表中每一个元素为:  ( B, C, H, W)
            V_list = torch.cat(V_list,dim=1)    #* V_list 为 ( B, k-1  , H, W)
            V_list = V_list * self.scale_factor
            V_list = nn.functional.softmax(V_list,dim=1).permute(1,0,2,3).contiguous()        
            #* V_list 为 (  K-1  ,B, H, W)
            aggeregate_rb = torch.zeros_like(ParaMap_list[0])
            #* aggeregate_rb 维度为( B, C, H, W)，内容为全0
            for idxx, ParaMap in enumerate(ParaMap_list):
                #* ParaMap : ( B, C, H, W)
                #* V_list [idxx].unsqueeze(1) ： (B,1, H, W);
                #* tmp_V:  (B,C, H, W);
                tmp_V =  V_list [idxx].unsqueeze(1).repeat(1, C, 1, 1)
                aggeregate_rb = aggeregate_rb + tmp_V * ParaMap 
            #* aggeregate_rb 维度为( B, C, H, W)
            # A_other_slice_to_current = self.fusion(torch.cat([rb, aggeregate_rb], dim=1))     
            #* A_other_slice_to_current 维度为( batch_size, in_nc, H, W),
            #* A_other_slice_to_current 意义为将其他视图的信息融合到当前视图得到的融合特征  
            compact = identity_list[K-1] + self.fusion(torch.cat([rb, aggeregate_rb], dim=1))
            #* compact [B, C , H, W]
            channel_feature = compact

        channel_feature = self.aft_process(channel_feature)
        
        return channel_feature


class ChannelContext(nn.Module):
    """_summary_
    ChannelContext类实现了通道空间上下文模块g_ch,用来提取y_<i的上下文信息
    """
    def __init__(self, in_dim, out_dim) -> None:
        """_summary_
        1. __init__ 方法的整体功能
        __init__ 方法是ChannelContext类的初始化构造函数，用于初始化ChannelContext类的层结构。
        self.fusion：一个顺序层容器，包含三个卷积层，用于将输入特征映射为输出特征，每两个卷积层之间有GELU激活函数
       2. __init__ 方法的参数
        in_dim：输入特征图的通道数
        out_dim：输出特征图的通道数的1/4 
        """
        super().__init__()
        self.fushion = nn.Sequential(
            nn.Conv2d(in_dim, 192, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(192, 128, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(128, out_dim, kernel_size=3, stride=1, padding=1)
        )

    def forward(self, channel_params):
        """_summary_
        整体功能：forward方法实现了通道空间上下文模块的前向传播过程
        传入参数：channel_params，通道参数，维度为(B, C * K, H, W)，表示y_<i的所有特征
        返回值：channel_params，通道参数，维度为(B, C, H, W)，表示y_<i的上下文信息
        Args:
            channel_params(Tensor): [B, C * K, H, W]
        return:
            channel_params(Tensor): [B, C , H, W]
        """
        channel_params = self.fushion(channel_params)
        #第一层卷积将输入特征通道数映射维192，第二层卷积将输入特征通道数映射为128，第三层卷积将输入特征通道数映射为out_dim 
        #最后输出的channel_params的维度为(B, out_dim , H, W)

        return channel_params

