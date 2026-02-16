import torch
import torch.nn as nn
from parahydra_plus.lib.layers.gdn import GDN
from parahydra_plus.lib.layers.conv import deconv, conv3x3,subpel_conv3x3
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
        **kwargs,
    ):
        super().__init__()
        self.feature_fusion1 = PMIFM(
            in_nc=M,
            num_camera=num_camera,
            scale_factor=scale_factor,
            para_factor=para_factor,
            state=state,
            skff_type=skff_type,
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
