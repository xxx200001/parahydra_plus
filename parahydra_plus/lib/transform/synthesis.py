import torch
import torch.nn as nn
import torch.nn.functional as F
from compressai.layers import subpel_conv3x3, AttentionBlock
from lib.layers.conv import conv1x1, conv3x3, conv, deconv
from lib.layers.res_blk import *
from lib.feature_fusion import *

class HyperSynthesis(nn.Module):
    """
    Local Reference
    """
    def __init__(self, M=192, N=192) -> None:
        super().__init__()
        self.M = M
        self.N = N

        self.increase = nn.Sequential(
            conv3x3(N, M),
            nn.GELU(),
            subpel_conv3x3(M, M, 2),
            nn.GELU(),
            conv3x3(M, M * 3 // 2),
            nn.GELU(),
            subpel_conv3x3(M * 3 // 2, M * 3 // 2, 2),
            nn.GELU(),
            conv3x3(M * 3 // 2, M * 2),
        )

    def forward(self, x):
        x = self.increase(x)

        return x


class SynthesisTransformOld(nn.Module):
    def __init__(self, N, M):
        super().__init__()
        self.synthesis_transform = nn.Sequential(
            ResidualBlock(M, N),
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            subpel_conv3x3(N, 3, 2),
        )

    def forward(self, x):
        x = self.synthesis_transform(x)

        return x


class SynthesisTransform(nn.Module):
    def __init__(self, N, M):
        super().__init__()
        self.synthesis_transform = nn.Sequential(
            ResidualBlock(M, M),
            ResidualBlockUpsample(M, N, 2),
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            subpel_conv3x3(N, 3, 2),
        )

    def forward(self, x):
        x = self.synthesis_transform(x)

        return x


class Para_SynthesisTransform(nn.Module):
    def __init__(self, N, M , num_camera , scale_factor = 24, para_factor = 10,
                 num_RDB = 4 , growth_rate = 4, num_conv_RDB = 4,
                 num_conv_SK = 4 , SK_ratio = 16, SK_dmin = 32, CA_ratio = 16,
                 state = 'train',PMIFM_refine = True,parallax_module = 'Multi',
                 **kwargs ):
        super().__init__()
        self.feature_fusion1 = PMIFM( in_nc = M, num_camera = num_camera,scale_factor = scale_factor,  para_factor = para_factor,
                              num_RDB = num_RDB, num_conv_RDB = num_conv_RDB, growth_rate = growth_rate ,
                              num_conv_SK = num_conv_SK, SK_ratio = SK_ratio, SK_dmin = SK_dmin, CA_ratio = CA_ratio,
                              state = state,use_refine = PMIFM_refine,parallax_module= parallax_module)
        self.synthesis_transform1 = nn.Sequential(
            ResidualBlock(M, M),
            ResidualBlockUpsample(M, N, 2),
            ResidualBlock(N, N),

        )
        self.feature_fusion2 = PMIFM( in_nc = N, num_camera = num_camera,scale_factor = scale_factor,  para_factor = para_factor,
                              num_RDB = num_RDB, num_conv_RDB = num_conv_RDB, growth_rate = growth_rate ,
                              num_conv_SK = num_conv_SK, SK_ratio = SK_ratio, SK_dmin = SK_dmin, CA_ratio = CA_ratio,
                              state = state, use_refine = PMIFM_refine,parallax_module= parallax_module)        
        self.synthesis_transform2 = nn.Sequential(
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            subpel_conv3x3(N, 3, 2),
        )
        

    def forward(self, x):
        x  = self.feature_fusion1(x)
        x = self.synthesis_transform1(x)
        x = self.feature_fusion2(x)
        x = self.synthesis_transform2(x)
        return x

    def stimulate_forward(self, x):
        x = self.feature_fusion1.stimulate_forward(x)
        x = self.synthesis_transform1(x)
        x = self.feature_fusion2.stimulate_forward(x)
        x = self.synthesis_transform2(x)
        return x




class JCT_SynthesisTransform(nn.Module):
    def __init__(self, N, M , num_camera , scale_factor = 24, para_factor = 10,
                 num_RDB = 4 , growth_rate = 4, num_conv_RDB = 4,
                 num_conv_SK = 4 , SK_ratio = 16, SK_dmin = 32,
                 state = 'train',
                 **kwargs ):
        super().__init__()
        self.feature_fusion1 = Multi_JointContextTransfer(M , num_camera=num_camera)
        self.synthesis_transform1 = nn.Sequential(
            ResidualBlock(M, M),
            ResidualBlockUpsample(M, N, 2),
            ResidualBlock(N, N),

        )
        self.feature_fusion2 = Multi_JointContextTransfer(N , num_camera=num_camera)
        self.synthesis_transform2 = nn.Sequential(
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            subpel_conv3x3(N, 3, 2),
        )
        

    def forward(self, x):
        x = self.feature_fusion1(x)
        x = self.synthesis_transform1(x)
        x = self.feature_fusion2(x)
        x = self.synthesis_transform2(x)
        return x

    def stimulate_forward(self, x):
        x = self.feature_fusion1.stimulate_forward(x)
        x = self.synthesis_transform1(x)
        x = self.feature_fusion2.stimulate_forward(x)
        x = self.synthesis_transform2(x)
        return x



class SynthesisTransform_vanilla_attention(nn.Module):
    def __init__(self, N, M , num_camera , scale_factor = 24, para_factor = 10,
                 num_RDB = 4 , growth_rate = 4, num_conv_RDB = 4,
                 num_conv_SK = 4 , SK_ratio = 16, SK_dmin = 32, CA_ratio = 16,
                 state = 'train',PMIFM_refine = True, use_RDG = False,
                 **kwargs ):
        super().__init__()
        self.feature_fusion1 = JointContextTransfer_vanilla_attention( in_nc = M, num_camera = num_camera,scale_factor = scale_factor,  para_factor = para_factor,
                              num_RDB = num_RDB, num_conv_RDB = num_conv_RDB, growth_rate = growth_rate ,
                              num_conv_SK = num_conv_SK, SK_ratio = SK_ratio, SK_dmin = SK_dmin, CA_ratio = CA_ratio,
                              state = state,use_refine = PMIFM_refine, use_RDG = use_RDG)
        self.synthesis_transform1 = nn.Sequential(
            ResidualBlock(M, M),
            ResidualBlockUpsample(M, N, 2),
            ResidualBlock(N, N),

        )
        self.feature_fusion2 = JointContextTransfer_vanilla_attention( in_nc = M, num_camera = num_camera,scale_factor = scale_factor,  para_factor = para_factor,
                              num_RDB = num_RDB, num_conv_RDB = num_conv_RDB, growth_rate = growth_rate ,
                              num_conv_SK = num_conv_SK, SK_ratio = SK_ratio, SK_dmin = SK_dmin, CA_ratio = CA_ratio,
                              state = state,use_refine = PMIFM_refine, use_RDG = use_RDG)
        self.synthesis_transform2 = nn.Sequential(
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            subpel_conv3x3(N, 3, 2),
        )
        

    def forward(self, x):
        x = self.feature_fusion1(x)
        x = self.synthesis_transform1(x)
        x = self.feature_fusion2(x)
        x = self.synthesis_transform2(x)
        return x

    def stimulate_forward(self, x):
        x = self.feature_fusion1.stimulate_forward(x)
        x = self.synthesis_transform1(x)
        x = self.feature_fusion2.stimulate_forward(x)
        x = self.synthesis_transform2(x)
        return x



class SynthesisTransform_vanilla_attention_big(nn.Module):
    def __init__(self, N, M , num_camera , scale_factor = 24, para_factor = 10,
                 num_RDB = 4 , growth_rate = 4, num_conv_RDB = 4,
                 num_conv_SK = 4 , SK_ratio = 16, SK_dmin = 32, CA_ratio = 16,
                 state = 'train',PMIFM_refine = True, use_RDG = False,
                 **kwargs ):
        super().__init__()
        self.feature_fusion1 = JointContextTransfer_vanilla_attention_big( in_nc = M, num_camera = num_camera,scale_factor = scale_factor,  para_factor = para_factor,
                              num_RDB = num_RDB, num_conv_RDB = num_conv_RDB, growth_rate = growth_rate ,
                              num_conv_SK = num_conv_SK, SK_ratio = SK_ratio, SK_dmin = SK_dmin, CA_ratio = CA_ratio,
                              state = state,use_refine = PMIFM_refine, use_RDG = use_RDG)
        self.synthesis_transform1 = nn.Sequential(
            ResidualBlock(M, M),
            ResidualBlockUpsample(M, N, 2),
            ResidualBlock(N, N),

        )
        self.feature_fusion2 = JointContextTransfer_vanilla_attention_big( in_nc = M, num_camera = num_camera,scale_factor = scale_factor,  para_factor = para_factor,
                              num_RDB = num_RDB, num_conv_RDB = num_conv_RDB, growth_rate = growth_rate ,
                              num_conv_SK = num_conv_SK, SK_ratio = SK_ratio, SK_dmin = SK_dmin, CA_ratio = CA_ratio,
                              state = state,use_refine = PMIFM_refine, use_RDG = use_RDG)
        self.synthesis_transform2 = nn.Sequential(
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            subpel_conv3x3(N, 3, 2),
        )
        

    def forward(self, x):
        x = self.feature_fusion1(x)
        x = self.synthesis_transform1(x)
        x = self.feature_fusion2(x)
        x = self.synthesis_transform2(x)
        return x

    def stimulate_forward(self, x):
        x = self.feature_fusion1.stimulate_forward(x)
        x = self.synthesis_transform1(x)
        x = self.feature_fusion2.stimulate_forward(x)
        x = self.synthesis_transform2(x)
        return x
 
# class SynthesisTransform_axial_attention_1(nn.Module):
#     def __init__(self, N, M , num_camera , scale_factor = 24, para_factor = 10,
#                  num_RDB = 4 , growth_rate = 4, num_conv_RDB = 4,
#                  num_conv_SK = 4 , SK_ratio = 16, SK_dmin = 32, CA_ratio = 16,
#                  state = 'train',PMIFM_refine = True,
#                  **kwargs ):
#         super().__init__()
#         self.feature_fusion1 = JointContextTransfer_axial_attention_1( in_nc = M, num_camera = num_camera,scale_factor = scale_factor,  para_factor = para_factor,
#                               num_RDB = num_RDB, num_conv_RDB = num_conv_RDB, growth_rate = growth_rate ,
#                               num_conv_SK = num_conv_SK, SK_ratio = SK_ratio, SK_dmin = SK_dmin, CA_ratio = CA_ratio,
#                               state = state,use_refine = PMIFM_refine)
#         self.synthesis_transform1 = nn.Sequential(
#             ResidualBlock(M, M),
#             ResidualBlockUpsample(M, N, 2),
#             ResidualBlock(N, N),

#         )
#         self.feature_fusion2 = JointContextTransfer_axial_attention_1( in_nc = M, num_camera = num_camera,scale_factor = scale_factor,  para_factor = para_factor,
#                               num_RDB = num_RDB, num_conv_RDB = num_conv_RDB, growth_rate = growth_rate ,
#                               num_conv_SK = num_conv_SK, SK_ratio = SK_ratio, SK_dmin = SK_dmin, CA_ratio = CA_ratio,
#                               state = state,use_refine = PMIFM_refine)
#         self.synthesis_transform2 = nn.Sequential(
#             ResidualBlockUpsample(N, N, 2),
#             ResidualBlock(N, N),
#             ResidualBlockUpsample(N, N, 2),
#             ResidualBlock(N, N),
#             subpel_conv3x3(N, 3, 2),
#         )
        

#     def forward(self, x):
#         x = self.feature_fusion1(x)
#         x = self.synthesis_transform1(x)
#         x = self.feature_fusion2(x)
#         x = self.synthesis_transform2(x)
#         return x


class SynthesisTransform_axial_attention_2(nn.Module):
    def __init__(self, N, M , num_camera , scale_factor = 24, para_factor = 10,
                 num_RDB = 4 , growth_rate = 4, num_conv_RDB = 4,
                 num_conv_SK = 4 , SK_ratio = 16, SK_dmin = 32, CA_ratio = 16,
                 state = 'train',PMIFM_refine = True,
                 **kwargs ):
        super().__init__()
        self.feature_fusion1 = JointContextTransfer_axial_attention_2( in_nc = M, num_camera = num_camera,scale_factor = scale_factor,  para_factor = para_factor,
                              num_RDB = num_RDB, num_conv_RDB = num_conv_RDB, growth_rate = growth_rate ,
                              num_conv_SK = num_conv_SK, SK_ratio = SK_ratio, SK_dmin = SK_dmin, CA_ratio = CA_ratio,
                              state = state,use_refine = PMIFM_refine)
        self.synthesis_transform1 = nn.Sequential(
            ResidualBlock(M, M),
            ResidualBlockUpsample(M, N, 2),
            ResidualBlock(N, N),

        )
        self.feature_fusion2 = JointContextTransfer_axial_attention_2( in_nc = M, num_camera = num_camera,scale_factor = scale_factor,  para_factor = para_factor,
                              num_RDB = num_RDB, num_conv_RDB = num_conv_RDB, growth_rate = growth_rate ,
                              num_conv_SK = num_conv_SK, SK_ratio = SK_ratio, SK_dmin = SK_dmin, CA_ratio = CA_ratio,
                              state = state,use_refine = PMIFM_refine)
        self.synthesis_transform2 = nn.Sequential(
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            subpel_conv3x3(N, 3, 2),
        )
        

    def forward(self, x):
        x = self.feature_fusion1(x)
        x = self.synthesis_transform1(x)
        x = self.feature_fusion2(x)
        x = self.synthesis_transform2(x)
        return x
