import torch
import math
#import __init__
from torch import nn
from parahydra_plus.lib.layers.res_blk import ResidualBlock
import torch.nn.functional as F
from parahydra_plus.lib.parallax import MultiParallax




        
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

    def __init__(
        self,
        in_nc: int,
        num_camera: int,
        scale_factor: float = 24.0,
        para_factor: float = 10.0,
        state: str = "train",
        skff_type: str = "identity",  # 新增：SKFF类型选择
        cross_attn = False,
        **kwargs,
    ):
        super().__init__()
        self.num_camera = num_camera
        self.scale_factor = scale_factor
        self.channels = in_nc
        self.cross_attn = cross_attn
        self.deep_feature = nn.Sequential(
            ResidualBlock(in_nc, in_nc),
            ResidualBlock(in_nc, in_nc),
        )

        self.parallax_module = MultiParallax(
            channels=in_nc,
            para_factor=para_factor,
            state=state,
            skff_type=skff_type
        )
        if self.cross_attn :
            self.attn = EfficientAttention(key_in_channels=self.channels, query_in_channels=self.channels, key_channels=self.channels//8, 
                head_count=2, value_channels=self.channels//4)     #* 交叉注意力   
        self.fusion = nn.Sequential(
            ResidualBlock(in_nc*2, in_nc),
            ResidualBlock(in_nc, in_nc),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dim() == 4, f"Expected 4D tensor, got {x.dim()}D"
        views = x.chunk(self.num_camera, dim=0)
        identity_views = views

        rb_x = self.deep_feature(x)
        rb_views = rb_x.chunk(self.num_camera, dim=0)

        out_views = []
        for i, rb_cur in enumerate(rb_views):
            V_list = []
            aligned_list = []
            for j, rb_oth in enumerate(rb_views):
                if j == i:
                    continue
                V_ij, aligned_ij = self.parallax_module(x_left=rb_cur, x_right=rb_oth)
                V_list.append(V_ij)      
                aligned_list.append(aligned_ij)  

            if len(aligned_list) == 0:
                out_views.append(identity_views[i])
                continue

            V = torch.cat(V_list, dim=1) * self.scale_factor  
            weights = F.softmax(V, dim=1)  

        
            agg = torch.zeros_like(aligned_list[0])
            for k, aligned in enumerate(aligned_list):
                w = weights[:, k : k + 1, :, :] 
                agg = agg + aligned * w
            if self.cross_attn :
                agg = self.attn(rb_cur, agg)
            fused = identity_views[i] + self.fusion(torch.cat([rb_cur, agg], dim=1).contiguous())
            out_views.append(fused)

        return torch.cat(out_views, dim=0)
