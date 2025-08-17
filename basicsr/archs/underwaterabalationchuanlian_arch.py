import torch.nn as nn
import torch.nn.functional as F
import torch
from torch.nn.utils import weight_norm
from basicsr.utils.registry import ARCH_REGISTRY
from pytorch_wavelets import DWTForward

def unpixel_shuffle(feature, r: int = 1):
    b, c, h, w = feature.shape
    out_channel = c * (r ** 2)
    out_h = h // r
    out_w = w // r
    feature_view = feature.contiguous().view(b, c, out_h, r, out_w, r)
    return feature_view.permute(0, 1, 3, 5, 2, 4).contiguous().view(b, out_channel, out_h, out_w)

def conv(in_channels, out_channels, kernel_size, bias=False, stride=1):
    return nn.Conv2d(in_channels, out_channels, kernel_size, padding=(kernel_size//2), bias=bias, stride=stride)

# 简化的空间残差块
class SpatialResBlock(nn.Module):
    def __init__(self, feats):
        super().__init__()
        self.conv = nn.Sequential(
            weight_norm(conv(feats, feats, 3)),
            nn.LeakyReLU(0.05),
            weight_norm(conv(feats, feats, 3))
        )

    def forward(self, x):
        return x + self.conv(x)

# 频域处理模块
class FrequencyDomainProcessor(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.dwt = DWTForward(J=1, wave='haar')
        self.conv_low = weight_norm(conv(n_feat*4, n_feat, 1))  # 低频通道处理
        self.conv_high = weight_norm(conv(n_feat*3, n_feat, 1))  # 高频通道处理
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear')  # 新增上采样层

        self.size_align = nn.Sequential(
            nn.ReflectionPad2d((0, 1, 0, 1)),  # 处理奇数尺寸
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        )
        self.fft_amp_conv = nn.Sequential(
            weight_norm(conv(n_feat, n_feat, 1)),
            nn.LeakyReLU(0.05),
            weight_norm(conv(n_feat, n_feat, 1))
            )

        self.fft_phase_conv = nn.Sequential(
            weight_norm(conv(n_feat, n_feat, 1)),
            nn.LeakyReLU(0.05),
            weight_norm(conv(n_feat, n_feat, 1))
            )


    def fft_process(self, x):
        # FFT变换
        fft = torch.fft.rfft2(x, norm='ortho')
        amp = torch.abs(fft)
        phase = torch.angle(fft)

        # 振幅和相位分别处理
        amp_feat = self.fft_amp_conv(amp)
        phase_feat = self.fft_phase_conv(phase)

        # 合并特征
        real = amp_feat * torch.cos(phase_feat)
        imag = amp_feat * torch.sin(phase_feat)
        return torch.fft.irfft2(torch.complex(real, imag), s=x.shape[-2:], norm='ortho')

    def forward(self, x):
        orig_h, orig_w = x.shape[2], x.shape[3]
        # DWT分解
        ll, hlh = self.dwt(x)
        hl, lh, hh = hlh[0].chunk(3, 2)

        # 低频处理
        #ll_up = self.upsample(ll)  # 上采样到原尺寸 [32, 160, 160]
        #low_feat = self.conv_low(torch.cat([ll_up]*4, dim=1))  # 通道数匹配
        ll_up = self.size_align(ll)
        low_feat = self.fft_process(ll_up)
        # 高频处理
        hl = hl.squeeze(2)
        lh = lh.squeeze(2)
        hh = hh.squeeze(2)
        high_cat = torch.cat([hl, lh, hh], 1)  # 3个高频分量
        #high_feat = self.conv_high(high_cat)
        high_feat = self.size_align(high_cat.mean(dim=1, keepdim=True).repeat(1,32,1,1))
        #high_feat_up = self.upsample(high_feat)    # 关键修复：上采样到原尺寸 [32, 160, 160]
        low_feat = low_feat[..., :orig_h, :orig_w]
        high_feat = high_feat[..., :orig_h, :orig_w]
        return low_feat + high_feat

@ARCH_REGISTRY.register()
class SerialProcessingNet(nn.Module):
    def __init__(self, num_blocks=4):
        super().__init__()
        # 浅层特征提取
        self.shallow_feature = nn.Sequential(
            conv(12, 32, 3),
            nn.LeakyReLU(0.05)
        )

        # 空间域处理分支
        self.spatial_processor = nn.Sequential(
            *[SpatialResBlock(32) for _ in range(num_blocks)]
        )

        # 频域处理分支
        self.frequency_processor = FrequencyDomainProcessor(32)

        # 重建层
        self.recon = conv(32, 12, 3)

    def forward(self, x):
        # 预处理
        x = unpixel_shuffle(x, 2)
        x = self.shallow_feature(x)

        # 空间域处理
        spatial_feat = self.spatial_processor(x)

        # 频域处理
        freq_feat = self.frequency_processor(spatial_feat)

        # 残差连接
        out = spatial_feat + freq_feat

        # 重建
        out = self.recon(out)
        return F.pixel_shuffle(out, 2)