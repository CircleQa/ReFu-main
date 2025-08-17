import torch.nn as nn
import torch.nn.functional as F
import torch
from torch.nn.utils import weight_norm
from basicsr.utils.registry import ARCH_REGISTRY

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

class PureFFTUnit(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # 输入通道数加倍以处理复数(实部+虚部)
        self.fft_conv = nn.Sequential(
            weight_norm(nn.Conv2d(in_channels*2, out_channels*2, 1)),  # 处理复数
            nn.LeakyReLU(0.05, inplace=True)
        )

    def forward(self, x):
        # 获取原始尺寸
        _, _, h, w = x.shape

        # 直接进行FFT变换
        ffted = torch.fft.rfft2(x, norm='ortho')

        # 分离实部和虚部
        real = ffted.real
        imag = ffted.imag

        # 合并实部和虚部作为卷积输入
        combined = torch.cat([real, imag], dim=1)

        # 在频域进行特征提取
        combined = self.fft_conv(combined)

        # 将结果拆分为实部和虚部
        real_out, imag_out = torch.chunk(combined, 2, dim=1)

        # 重构复数数据
        complex_out = torch.complex(real_out, imag_out)

        # 逆FFT变换回空间域
        return torch.fft.irfft2(complex_out, s=(h, w), norm='ortho')

@ARCH_REGISTRY.register()
class onlyfreFFT(nn.Module):
    def __init__(self):
        super(onlyfreFFT, self).__init__()
        self.scale = 2

        # 输入通道适配 (3ch -> 12ch)
        self.preprocess = nn.Sequential(
            conv(3 * (self.scale**2), 48, 3),
            nn.LeakyReLU(0.05)
        )

        # 频域处理主干 (纯FFT处理)
        self.backbone = nn.Sequential(
            *[nn.Sequential(
                PureFFTUnit(48, 48),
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
        x = self.preprocess(x_unshuffle)

        # 特征提取 (纯FFT处理)
        x = self.backbone(x)

        # 重建输出
        x = self.recon(x)

        # 恢复原始尺寸
        return x[:, :, :h, :w]