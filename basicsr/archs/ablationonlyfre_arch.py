import torch.nn as nn
import torch.nn.functional as F
import torch
from torch.nn.utils import weight_norm
from basicsr.utils.registry import ARCH_REGISTRY
from pytorch_wavelets import DWTForward

def unpixel_shuffle(x, r=1):
    """Inverse of PixelShuffle operation."""
    b, c, h, w = x.shape
    return x.view(b, c, h//r, r, w//r, r).permute(0,1,3,5,2,4).reshape(b,-1,h//r,w//r)

def conv(in_channels, out_channels, kernel_size, bias=False, stride=1):
    """Convenience convolution wrapper."""
    return nn.Conv2d(
        in_channels, out_channels, kernel_size,
        padding=(kernel_size//2), bias=bias, stride=stride
    )

class PureSpectralUnit(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.dwt = DWTForward(J=1, wave='haar', mode='zero')
        self.fft_conv = nn.Sequential(
            weight_norm(nn.Conv2d(in_channels, out_channels, 1)),
            nn.LeakyReLU(0.05, inplace=True)
        )

    def forward(self, x):
        ll, _ = self.dwt(x)
        ll = F.interpolate(ll, scale_factor=2, mode='bilinear')
        return self.fft_conv(ll)

@ARCH_REGISTRY.register()
class onlyfre(nn.Module):
    def __init__(self):
        super(onlyfre, self).__init__()
        self.scale = 2

        # 输入通道适配 (3ch -> 12ch)
        self.preprocess = nn.Sequential(
            nn.Identity(),  # 占位，实际在forward中处理unpixel_shuffle
            conv(3 * (self.scale**2), 48, 3),
            nn.LeakyReLU(0.05)
        )

        # 频域处理主干
        self.backbone = nn.Sequential(
            *[nn.Sequential(
                PureSpectralUnit(48, 48),
                nn.LeakyReLU(0.05)
            ) for _ in range(4)]
        )

        # 输出重建层
        self.recon = nn.Sequential(
            conv(48, 3 * (self.scale**2), 3),
            nn.PixelShuffle(self.scale)  # 12ch -> 3ch
        )

    def forward(self, x):
        # 输入尺寸记录
        b, c, h, w = x.shape

        # 预处理 (空间转深度)
        x_unshuffle = unpixel_shuffle(x, r=self.scale)
        x = self.preprocess[1:](x_unshuffle)  # 跳过第一个Identity层

        # 特征提取
        x = self.backbone(x)

        # 重建输出
        x = self.recon(x)

        # 恢复原始尺寸
        return x[:, :, :h, :w]  # 裁剪到原始输入尺寸