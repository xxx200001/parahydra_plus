import torch
import math
#import __init__
from torch import nn
from parahydra_plus.lib.layers.res_blk import ResidualBlock
import torch.nn.functional as F





        
class EfficientAttention(nn.Module):
    def __init__(self, key_in_channels, query_in_channels, key_channels=32, head_count=8, value_channels=64):
        super().__init__()
        self.in_channels = query_in_channels
        self.key_channels = key_channels
        self.head_count = head_count
        self.value_channels = value_channels

        self.keys = nn.Conv2d(key_in_channels, key_channels, 1)
        self.queries = nn.Conv2d(query_in_channels, key_channels, 1)
        self.values = nn.Conv2d(key_in_channels, value_channels, 1)
        self.reprojection = nn.Conv2d(value_channels, query_in_channels, 1)
      
    def forward(self, target, input):
        """_summary_
        整体介绍
        EfficientAttention 类中的 forward 函数实现了一个多头注意力机制的计算。它通过对目标（target）和输入（input）进行一系列卷积操作，计算得到注意力（attention）的输出。

        注意力机制旨在计算“加权的输入信息”，在这里我们通过对 input 和 target 进行一系列卷积变换后，分别计算 key、query 和 value，然后通过加权的方式得到最终的 attention 输出。

        函数参数
        target：形状为 (n, c, h, w)，表示目标输入（可能是图像的某一部分或特定特征图），这里 n 是批次大小，c 是通道数，h 和 w 是图像的高度和宽度。

        input：形状为 (n, c, h, w)，表示输入特征图，通常是图像或特征图的不同部分。

        返回值
        attention：形状为 (n, c, h, w)，表示计算得到的注意力图，通过卷积操作得到的加权输入特征。
        """
        n, _, h, w = input.size()
        # input.size() 返回四维张量的维度 (n, c, h, w)，其中：
        # n 是批次大小（batch size），
        # c 是通道数，
        # h 和 w 分别是高度和宽度。
        keys = self.keys(input).reshape((n, self.key_channels, h * w))  #* keys 的维度: (n, key_channels, h * w); 
        queries = self.queries(target).reshape(n, self.key_channels, h * w)  #* queries 的维度: (n, key_channels, h * w); 
        values = self.values(input).reshape((n, self.value_channels, h * w))    #* values 的维度: (n, value_channels, h * w); 
        #* self.keys(input)，self.queries(target) 和 self.values(input) 分别通过卷积得到形状为 (n, key_channels, h, w)、(n, key_channels, h, w) 和 (n, value_channels, h, w) 的张量。
        #* 然后，通过 reshape 将它们展平为形状为 (n, key_channels, h * w)、(n, key_channels, h * w) 和 (n, value_channels, h * w) 的张量。
        
        head_key_channels = self.key_channels // self.head_count    #* head_key_channels 表示每个注意力头的 key  的通道数。
        head_value_channels = self.value_channels // self.head_count    #* head_value_channels 表示每个注意力头的  value 的通道数。
        
        attended_values = []
        for i in range(self.head_count):
            #* 对每个头，分割 keys、queries 和 values，并对其进行 softmax 归一化。
            key = F.softmax(keys[:, i * head_key_channels: (i + 1) * head_key_channels,:], dim=2)   #* key的维度: (n, head_key_channels, h * w)
            query = F.softmax(queries[:, i * head_key_channels: (i + 1) * head_key_channels,:], dim=1)  #* query的维度: (n, head_key_channels, h * w)
            value = values[:, i * head_value_channels: (i + 1) * head_value_channels, :]    #* value的维度: (n, head_value_channels, h * w)
            context = key @ value.transpose(1, 2).contiguous()   #* context = key @ value.transpose(1, 2)：计算 key 和 value 的点积，得到上下文信息。
            #* 对于批量矩阵乘法 A @ B，如果 A 的维度是 (n, a, m)，B 的维度是 (n, m, b)，则结果的维度是 (n, a, b)。
            #* context的维度为: (n, head_key_channels, head_value_channels)
            attended_value = (context.transpose(1, 2).contiguous() @ query).reshape(n, head_value_channels, h, w)
            #* (context.transpose(1, 2) @ query)：将上下文与 query 点积，得到最终的注意力值, 维度为(n, head_value_channels, hw)
            #* attended_value 维度: (n, head_value_channels, h,w)
            attended_values.append(attended_value)

        aggregated_values = torch.cat(attended_values, dim=1)   #* 将所有头的输出在通道维度（dim=1）上拼接。
        #* aggregated_values 维度为: (n, self.value_channels, h,w)
        reprojected_value = self.reprojection(aggregated_values)    #* reprojected_value 维度: (n, query_in_channels, h,w)
        attention = reprojected_value #+ input_

        return attention

    def parallel_forward(self, target, input):
        n, _, h, w = input.size()
        keys = self.keys(input).reshape((n, self.key_channels, h * w))
        queries = self.queries(target).reshape(n, self.key_channels, h * w)
        values = self.values(input).reshape((n, self.value_channels, h * w))
        
        keys = keys.permute(0, 2, 1).contiguous().reshape(n, h*w, self.head_count, -1).permute(0, 2, 3, 1).contiguous().reshape(n*self.head_count, -1, h*w)
        queries = queries.permute(0, 2, 1).contiguous().reshape(n, h*w, self.head_count, -1).permute(0, 2, 3, 1).contiguous().reshape(n*self.head_count, -1, h*w)
        values = values.permute(0, 2, 1).contiguous().reshape(n, h*w, self.head_count, -1).permute(0, 2, 3, 1).contiguous().reshape(n*self.head_count, -1, h*w)

        key = F.softmax(keys, dim=2)
        queries = F.softmax(queries, dim=1)
        context = key @ values.transpose(1, 2).contiguous()
        aggregated_values = (context.transpose(1, 2).contiguous() @ queries).reshape(n, -1, h, w)
        reprojected_value = self.reprojection(aggregated_values)
        attention = reprojected_value #+ target
        return attention

class JointContextTransfer(nn.Module):
    """_summary_
    `Multi_JointContextTransfer` 类是一个用于多视图的联合上下文传递模块（JCT模块）。
    它的主要功能是通过多视图之间的信息交互，增强每个视图的特征表示。
    具体来说，它通过残差块（Residual Block）提取特征，使用自适应平均池化和注意力机制（Efficient Attention）聚合多视图信息，并通过残差块进一步精炼特征。
    """
    def __init__(self, channels, num_camera):
        super().__init__()
        self.num_camera = num_camera
        self.rb = nn.Sequential(
            ResidualBlock(channels, channels),
            ResidualBlock(channels, channels),
        )
        self.aggeregate_module = nn.Sequential(
            nn.AdaptiveAvgPool3d((1, None, None)),
        )
        #* 这个层会对输入的3D张量在第一个维度上进行自适应平均池化，将其缩减为长度为1的维度。(1, None, None) 表示输出的第一个维度大小为1，而其他两个维度（高度和宽度）保持不变（None 表示保持原尺寸）。
        self.attn = EfficientAttention(key_in_channels=channels, query_in_channels=channels, key_channels=channels//8, 
            head_count=2, value_channels=channels//4)

        self.refine = nn.Sequential(
            ResidualBlock(channels*2, channels),
            ResidualBlock(channels, channels))

    def forward(self, x):
        """_summary_
        功能：
        多视图的联合上下文传递模块(JCT模块)的forward函数，
        
        参数：
        1. **x (Tensor)**: 输入的特征张量，形状为 `(batch_size * num_camera, channels, height, width)`。其中：
        - `batch_size` 是批量大小。
        - `num_camera` 是视点数目。
        - `channels` 是特征通道数。
        - `height` 和 `width` 是特征图的高度和宽度。

        2. **num_camera (int)**: 视点数目，表示输入特征 `x` 中包含的视图数量。
        
        返回值：
        `forward` 函数返回一个张量，形状与输入 `x` 相同，即 `(batch_size * num_camera, channels, height, width)`。
        该张量是经过多视图联合上下文传递模块处理后的特征。
        
        ### 高度概括 `forward` 函数的整体执行逻辑

        1. 将输入特征 `x` 按视点数目 `num_camera` 切分为多个视图。
        2. 使用残差块提取每个视图的特征。
        3. 对于每个视图，聚合其他视图的特征，并通过注意力机制计算当前视图与其他视图的交互信息。
        4. 将交互信息与当前视图的特征结合，并通过残差块进一步精炼。
        5. 将所有视图的精炼特征拼接在一起，返回最终结果。
        
        """        
        identity_list = x.chunk(self.num_camera, 0)  #* 将输入特征 x 按视点数目 num_camera 切分为多个视图，存储在 identity_list 中。
        #* identity_list 是一个 长度为 num_camera 的列表，identity_list [i] 为一个维度为: (batch_size , channels, height, width) 的张量
        rb_x = self.rb(x)   #* 使用残差块 self.rb 提取特征，得到 rb_x
        rb_x_list = rb_x.chunk(self.num_camera, 0)   #* 将 rb_x 按视点数目 num_camera 切分为多个视图，存储在 rb_x_list 中
        #* identity_list 和 rb_x_list 是长度为 num_camera 的列表，每个元素的形状为 (batch_size, channels, height, width)
        compact_list = []   #* 用于存储每个视图的精炼特征。
        for idx, rb in enumerate(rb_x_list):    #* 遍历rb_x_list列表中的每一个精炼视图rb
            #* 对于每个视图 rb，执行以下操作：
            other_rb = [r.unsqueeze(2) for i, r in enumerate(rb_x_list) if i!=idx]
            other_rb = torch.cat(other_rb, dim=2)   #* 提取其他视图的特征，并将其拼接在一起，形成 other_rb。
            #* other_rb: 形状为 (batch_size, channels, num_camera - 1, height, width)
            aggeregate_rb = self.aggeregate_module(other_rb).squeeze(2) #* 使用自适应平均池化模块 self.aggeregate_module 聚合其他视图的特征，得到 aggeregate_rb
            #* aggeregate_rb: 形状为 (batch_size, channels, height, width)
            A_other_camera_to_current = self.attn(rb, aggeregate_rb)    #* 使用交叉注意力机制 self.attn 计算当前视图 rb 与聚合特征 aggeregate_rb 的交互信息 A_other_camera_to_current
            #* A_other_camera_to_current: 形状为 (batch_size, channels, height, width)
            compact = identity_list[idx] + self.refine(torch.cat([A_other_camera_to_current, rb], dim=1))   
            #* 将交互信息 A_other_camera_to_current 与当前视图的特征 rb 结合，并通过残差块 self.refine 进一步精炼
            #* 将精炼后的特征与原始特征 identity_list[idx] 相加，得到最终的精炼特征 compact，并将其添加到 compact_list 中
            #* compact: 形状为 (batch_size, channels, height, width)
            compact_list.append(compact)
            del other_rb, aggeregate_rb, A_other_camera_to_current
        
        return torch.cat(compact_list, dim=0)   #* 将所有视图的精炼特征 compact_list 拼接在一起，返回最终结果
        #* 返回的张量形状为 (batch_size * num_camera, channels, height, width)

class PMIFM(nn.Module):
    """_summary_
    
    """
    def __init__(self,num_camera, 
                ):
        """_summary_
        参数含义：

        参数	作用	默认值
        num_camera	相机数目	
        scale_factor V的缩放因子 24
        in_nc	输入通道数	3
        num_RDB	进行RDB的数量	4
        growth_rate	RDB中的增长率	4
        num_conv_RDB RDB中的卷积层数量	4
        num_conv_SK	SK中的卷积层数量	4
        ratio	SK中用于计算中间层通道数的比例	16
        d_min	SK中中间层通道数的最小值	32
        """
        super(PMIFM, self).__init__()
        self.num_camera = num_camera
        self.deep_feature = RDG(in_dim = in_nc, out_dim = in_nc, num_conv = num_conv_RDB, growth_rate =  growth_rate, num_RDB = num_RDB)


        if (parallax_module == 'Multi'):
            self.parallax_module = MultiParallax(channels= in_nc, num_conv = num_conv_SK, ratio = SK_ratio , d_min = SK_dmin, para_factor = para_factor, state = state)
            print('Using MultiParallax module in PMIFM')
        elif (parallax_module == 'Ver_only'):
            skff_ver = SKConv(in_nc, in_nc , stride = 1, num_conv = num_conv_SK, ratio = SK_ratio, d_min = SK_dmin, groups = 1)
            bq_ver = nn.Identity()
            bs_ver = nn.Identity()
            bn_ver = nn.BatchNorm2d(in_nc)
        
            self.parallax_module = VerticalParallax(bq = bq_ver, bs = bs_ver,  skff = skff_ver, para_factor = para_factor, bn = bn_ver, state = state)
            print('Using VerticalParallax module in PMIFM')
        elif (parallax_module == 'Hor_only'):
            skff_hor = SKConv(in_nc, in_nc , stride = 1, num_conv = num_conv_SK, ratio = SK_ratio, d_min = SK_dmin, groups = 1)
            bq_hor = nn.Identity()
            bs_hor = nn.Identity()
            bn_hor = nn.BatchNorm2d(in_nc)
        
            self.parallax_module = HorizontalParallax(bq = bq_hor, bs = bs_hor,  skff = skff_hor, para_factor = para_factor, bn = bn_hor, state = state)
            print('Using HorizontalParallax module in PMIFM')
        else:
            self.parallax_module = MultiParallax(channels= in_nc, num_conv = num_conv_SK, ratio = SK_ratio , d_min = SK_dmin, para_factor = para_factor, state = state)
            print('Using MultiParallax module in PMIFM')

        
        self.fusion = nn.Sequential(
            CALayer(in_nc * 2,CA_ratio = CA_ratio),
            nn.Conv2d(in_nc * 2, in_nc, kernel_size=1, stride=1, padding=0, bias=True)
        )

        self.scale_factor = scale_factor
        # if(self.state == 'debug'):
        #     self.score = [[None for _ in range(num_camera)] for _ in range(num_camera)] #* self.score[i][j] 的 维度为: (B*H, W, W)
        #     self.M = [[None for _ in range(num_camera)] for _ in range(num_camera)] #* self.M[i][j] 的 维度为: (B*H, W, W)
        #     self.V = [[None for _ in range(num_camera)] for _ in range(num_camera)] #* self.V[i][j] 的 维度为: (B, 1, H, W)
        #     self.V_list = [[None for _ in range(num_camera)] for _ in range(num_camera)]  #* self.V[i][j] 的 维度为: ( B,  H, W)
        # self.use_refine = use_refine    
    
        
    def forward(self, x):
        """_summary_
        整体功能：
        
        
        输入参数：
        x:   (num_camera * batch_size, in_nc, H, W); 其中H,W为输入特征的大小
        
        返回值:
        compact_list: (num_camera * batch_size, in_nc, H, W); 其中H,W为输入特征的大小，表示当前视图与辅助视图融合后的特征
        V_all_sum: 一个标量，表示所有辅助视图的对对于当前视图V的均值

        
        """

        
        identity_list = x.chunk(self.num_camera, 0)  #* 将输入特征 x 按视点数目 num_camera 切分为多个视图，存储在 identity_list 中。
        #* identity_list   为一个长度为self.num_camera的列表，每个元素为: (batch_size, in_nc, H, W)
        rb_x= self.deep_feature(x)
        #* rb_x: (num_camera * batch_size, in_nc, H, W); 
        rb_list = rb_x.chunk(self.num_camera, 0 )
        #*  rb_list 为一个长度为self.num_camera的列表，每个元素为: (batch_size, in_nc, H, W)
        b,c,h,w = identity_list[0].shape    #* c=in_nc
        compact_list = []   #* 用于存储每个视图的精炼特征。


        for idx, rb_cur in enumerate(rb_list):    #* 遍历rb_x_list列表中的每一残差后视图rb
            #* 对于每个当前视图 rb_cur， 维度为：( batch_size, in_nc, H, W)
            
            V_list=[]
            # PM_list=[]
            ParaMap_list = []

            for idxx, rb_oth in enumerate(rb_list):  #* 遍历，循环一共执行num_camera-1 次
                if(idxx == idx):

                    continue
                #* rb_oth: ( batch_size, in_nc, H, W)
                v_left_hor, hor_leftT   = self.parallax_module(x_left = rb_cur , x_right = rb_oth)
                #* v_left_hor: ( batch_size, 1, H, W)，
                #* hor_leftT: ( batch_size, in_nc, H, W) 
                #* hor_leftT右视图来预测左视图的值


                #将当前视图与辅助视图rb_oth的相似度均值加入到V_current_sum中
                V_list.append(v_left_hor)

                ParaMap_list.append(hor_leftT)

                
            
            
            #* V_list 为一个长度为num_camera-1的列表，列表中每一个元素为:  ( batch_size, 1, H, W)
            #* ParaMap_list 为一个长度为num_camera-1的列表，列表中每一个元素为:  ( batch_size, in_nc, H, W)
            V_list = torch.cat(V_list,dim=1).contiguous()    #* V_list 为 ( batch, num_camera-1  , H, W)


            V_list = V_list * self.scale_factor

            V_list = nn.functional.softmax(V_list,dim=1).permute(1,0,2,3).contiguous()
            #* V_list 为 (  num_camera-1  ,batch, H, W)
            #ParaMap_list = torch.cat(ParaMap_list,dim=0) #* ParaMap_list 为 (num_camera-1 * batch, channels , height, width)
            aggeregate_rb = torch.zeros_like(ParaMap_list[0])#* aggeregate_rb 维度为( batch_size, in_nc, H, W)，内容为全0
            for idxx, ParaMap in enumerate(ParaMap_list):
                #* ParaMap : ( batch_size, in_nc, H, W)
                #* V_list [idxx].unsqueeze(1) ： (batch,1, H, W);
                #* tmp_V:  (batch,in_nc, H, W);
                tmp_V =  V_list [idxx].unsqueeze(1).repeat(1, c, 1, 1)
                aggeregate_rb = aggeregate_rb + tmp_V * ParaMap


            #* aggeregate_rb 维度为( batch_size, in_nc, H, W)
            # A_other_camera_to_current = self.fusion(torch.cat([rb_cur, aggeregate_rb], dim=1).contiguous() )
            #* A_other_camera_to_current 维度为( batch_size, in_nc, H, W),
            #* A_other_camera_to_current 意义为将其他视图的信息融合到当前视图得到的融合特征
            #A_other_camera_to_current = self.attn(rb, aggeregate_rb)
            compact = identity_list[idx] + self.fusion(torch.cat([rb_cur, aggeregate_rb], dim=1).contiguous() )
            compact_list.append(compact)
        
            #del V_list
        compact_list = torch.cat(compact_list,dim=0)

        return compact_list