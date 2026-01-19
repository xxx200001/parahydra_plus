import torch
import torch.nn as nn
import torch.nn.functional as F
from lib.layers.conv import conv1x1, conv3x3, conv, deconv
from compressai.layers import GDN

class AnalysisTransform(nn.Module):
    def __init__(self, N, M):
        super().__init__()
        self.analysis_transform = nn.Sequential(
            conv(3, N, kernel_size=5, stride=2),
            GDN(N),
            conv(N, N, kernel_size=5, stride=2),
            GDN(N),
            conv(N, N, kernel_size=5, stride=2),
            GDN(N),
            conv(N, M, kernel_size=5, stride=2)
        )

    def forward(self, x):
        x = self.analysis_transform(x)

        return x




