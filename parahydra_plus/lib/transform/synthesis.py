import torch
import torch.nn as nn
from compressai.layers import GDN
from parahydra_plus.lib.layers.conv import deconv
from parahydra_plus.lib.feature_fusion import JointContextTransfer, PMIFM


class JCT_SynthesisTransform(nn.Module):
    def __init__(self, N: int, M: int, num_camera: int, **kwargs):
        super().__init__()

        self.feature_fusion1 = JointContextTransfer(M, num_camera=num_camera)
        self.synthesis_transform1 = nn.Sequential(
            deconv(M, N, kernel_size=5, stride=2),
            GDN(N, inverse=True),
            deconv(N, N, kernel_size=5, stride=2),
            GDN(N, inverse=True),
        )

        self.feature_fusion2 = JointContextTransfer(N, num_camera=num_camera)
        self.synthesis_transform2 = nn.Sequential(
            deconv(N, N, kernel_size=5, stride=2),
            GDN(N, inverse=True),
            deconv(N, 3, kernel_size=5, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.feature_fusion1(x)
        x = self.synthesis_transform1(x)
        x = self.feature_fusion2(x)
        x = self.synthesis_transform2(x)
        return x


class Para_SynthesisTransform(nn.Module):
    def __init__(
        self,
        N: int,
        M: int,
        num_camera: int,
        scale_factor: float = 24.0,
        para_factor: float = 10.0,
        state: str = "train",
        skff_type: str = "identity",
        cross_attn = False,
        **kwargs,
    ):
        super().__init__()
        self.cross_attn = cross_attn
        self.feature_fusion1 = PMIFM(
            in_nc=M,
            num_camera=num_camera,
            scale_factor=scale_factor,
            para_factor=para_factor,
            state=state,
            skff_type=skff_type,
            cross_attn=self.cross_attn,
        )
        self.synthesis_transform1 = nn.Sequential(
            deconv(M, N, kernel_size=5, stride=2),
            GDN(N, inverse=True),
            deconv(N, N, kernel_size=5, stride=2),
            GDN(N, inverse=True),
        )

        self.feature_fusion2 = PMIFM(
            in_nc=N,
            num_camera=num_camera,
            scale_factor=scale_factor,
            para_factor=para_factor,
            state=state,
            skff_type=skff_type,
            cross_attn=self.cross_attn,
        )
        self.synthesis_transform2 = nn.Sequential(
            deconv(N, N, kernel_size=5, stride=2),
            GDN(N, inverse=True),
            deconv(N, 3, kernel_size=5, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.feature_fusion1(x)
        x = self.synthesis_transform1(x)
        x = self.feature_fusion2(x)
        x = self.synthesis_transform2(x)
        return x
