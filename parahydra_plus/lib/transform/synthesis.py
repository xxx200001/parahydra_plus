import torch
import torch.nn as nn
import torch.nn.functional as F
from compressai.layers import subpel_conv3x3, AttentionBlock
from parahydra_plus.lib.layers.conv import conv1x1, conv3x3, conv, deconv
from parahydra_plus.lib.feature_fusion import JointContextTransfer
from compressai.layers import GDN





# class SynthesisTransform(nn.Module):
#     def __init__(self, N, M):
#         super().__init__()
#         self.synthesis_transform = nn.Sequential(
#             ResidualBlock(M, M),
#             ResidualBlockUpsample(M, N, 2),
#             ResidualBlock(N, N),
#             ResidualBlockUpsample(N, N, 2),
#             ResidualBlock(N, N),
#             ResidualBlockUpsample(N, N, 2),
#             ResidualBlock(N, N),
#             subpel_conv3x3(N, 3, 2),
#         )

#     def forward(self, x):
#         x = self.synthesis_transform(x)

#         return x


# class Para_SynthesisTransform(nn.Module):
#     def __init__(self, N, M , num_camera , scale_factor = 24, para_factor = 10,
#                  num_RDB = 4 , growth_rate = 4, num_conv_RDB = 4,
#                  num_conv_SK = 4 , SK_ratio = 16, SK_dmin = 32, CA_ratio = 16,
#                  state = 'train',PMIFM_refine = True,parallax_module = 'Multi',
#                  **kwargs ):
#         super().__init__()
#         self.feature_fusion1 = PMIFM( in_nc = M, num_camera = num_camera,scale_factor = scale_factor,  para_factor = para_factor,
#                               num_RDB = num_RDB, num_conv_RDB = num_conv_RDB, growth_rate = growth_rate ,
#                               num_conv_SK = num_conv_SK, SK_ratio = SK_ratio, SK_dmin = SK_dmin, CA_ratio = CA_ratio,
#                               state = state,use_refine = PMIFM_refine,parallax_module= parallax_module)
#         self.synthesis_transform1 = nn.Sequential(
#             ResidualBlock(M, M),
#             ResidualBlockUpsample(M, N, 2),
#             ResidualBlock(N, N),

#         )
#         self.feature_fusion2 = PMIFM( in_nc = N, num_camera = num_camera,scale_factor = scale_factor,  para_factor = para_factor,
#                               num_RDB = num_RDB, num_conv_RDB = num_conv_RDB, growth_rate = growth_rate ,
#                               num_conv_SK = num_conv_SK, SK_ratio = SK_ratio, SK_dmin = SK_dmin, CA_ratio = CA_ratio,
#                               state = state, use_refine = PMIFM_refine,parallax_module= parallax_module)        
#         self.synthesis_transform2 = nn.Sequential(
#             ResidualBlockUpsample(N, N, 2),
#             ResidualBlock(N, N),
#             ResidualBlockUpsample(N, N, 2),
#             ResidualBlock(N, N),
#             subpel_conv3x3(N, 3, 2),
#         )
        

#     def forward(self, x):
#         x  = self.feature_fusion1(x)
#         x = self.synthesis_transform1(x)
#         x = self.feature_fusion2(x)
#         x = self.synthesis_transform2(x)
#         return x

#     def stimulate_forward(self, x):
#         x = self.feature_fusion1.stimulate_forward(x)
#         x = self.synthesis_transform1(x)
#         x = self.feature_fusion2.stimulate_forward(x)
#         x = self.synthesis_transform2(x)
#         return x




class JCT_SynthesisTransform(nn.Module):
    def __init__(self, N, M , num_camera ,
                 **kwargs ):
        super().__init__()


        self.feature_fusion1 = JointContextTransfer(M , num_camera=num_camera)
        self.synthesis_transform1 = nn.Sequential(
            deconv(M, N, kernel_size=5, stride=2),
            GDN(N, inverse=True),
            deconv(N, N, kernel_size=5, stride=2),
            GDN(N, inverse=True),)
        self.feature_fusion2 = JointContextTransfer(N, num_camera=num_camera)
        self.synthesis_transform2 = nn.Sequential(
            deconv(N, N, kernel_size=5, stride=2),
            GDN(N, inverse=True),
            deconv(N, 3, kernel_size=5, stride=2)
        )        

    def forward(self, x):
        x = self.feature_fusion1(x)
        x = self.synthesis_transform1(x)
        x = self.feature_fusion2(x)
        x = self.synthesis_transform2(x)
        return x

class Para_SynthesisTransform(nn.Module):
    def __init__(self, N, M , num_camera , 
                 **kwargs ):
        super().__init__()
        self.feature_fusion1 = PMIFM( in_nc = M, num_camera = num_camera,scale_factor = scale_factor,  para_factor = para_factor,
                              num_RDB = num_RDB, num_conv_RDB = num_conv_RDB, growth_rate = growth_rate ,
                              num_conv_SK = num_conv_SK, SK_ratio = SK_ratio, SK_dmin = SK_dmin, CA_ratio = CA_ratio,
                              state = state,use_refine = PMIFM_refine,parallax_module= parallax_module)
        self.synthesis_transform1 = nn.Sequential(
            deconv(M, N, kernel_size=5, stride=2),
            GDN(N, inverse=True),
            deconv(N, N, kernel_size=5, stride=2),
            GDN(N, inverse=True),)
        self.feature_fusion2 = PMIFM( in_nc = N, num_camera = num_camera,scale_factor = scale_factor,  para_factor = para_factor,
                              num_RDB = num_RDB, num_conv_RDB = num_conv_RDB, growth_rate = growth_rate ,
                              num_conv_SK = num_conv_SK, SK_ratio = SK_ratio, SK_dmin = SK_dmin, CA_ratio = CA_ratio,
                              state = state, use_refine = PMIFM_refine,parallax_module= parallax_module)        
        self.synthesis_transform2 = nn.Sequential(
            deconv(N, N, kernel_size=5, stride=2),
            GDN(N, inverse=True),
            deconv(N, 3, kernel_size=5, stride=2)
        )    
        

    def forward(self, x):
        x  = self.feature_fusion1(x)
        x = self.synthesis_transform1(x)
        x = self.feature_fusion2(x)
        x = self.synthesis_transform2(x)
        return x



