import torch.nn as nn
import torch.nn.functional as F
import torch
from torch.nn.utils import weight_norm
from basicsr.utils.registry import ARCH_REGISTRY

def conv(in_channels, out_channels, kernel_size, bias=False, stride=1, groups=1):
    return nn.Conv2d(
        in_channels, out_channels, kernel_size,
        padding=(kernel_size // 2), bias=bias, stride=stride, groups=groups)

class SpectralTransform(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_high = conv(in_channels, out_channels, 3, bias=True)

    def forward(self, x):
        # 简化实现
        return self.conv_high(x), self.conv_high(x)

class FFCBlock(nn.Module):
    """通道数一致的FFC模块"""
    def __init__(self, in_channels):
        super(FFCBlock, self).__init__()
        self.in_channels = in_channels

        # 空间分支处理
        self.conv_s = nn.Sequential(
            weight_norm(conv(in_channels, in_channels, 3, bias=True)),
            nn.LeakyReLU(0.05, inplace=True),
            weight_norm(conv(in_channels, in_channels, 3, bias=True))
        )

        # 频域分支处理
        self.conv_f = SpectralTransform(in_channels, in_channels)

        # 低通滤波器
        self.lowpass = conv(in_channels, in_channels, 3, groups=in_channels, bias=False)

        # 初始化低通滤波器权重
        self.reset_parameters()

    def reset_parameters(self):
        # 初始化低通滤波器权重
        if hasattr(self.lowpass, 'weight'):
            with torch.no_grad():
                weight = torch.full((self.in_channels, 1, 3, 3), 1/9)
                if self.lowpass.weight.is_cuda:
                    weight = weight.cuda()
                self.lowpass.weight.copy_(weight)
                self.lowpass.weight.requires_grad = False

    def forward(self, x):
        # 处理空间分支
        out_xs = self.conv_s(x)

        # 提取空间低频分量
        out_xslow = self.lowpass(out_xs)
        out_xshigh = out_xs - out_xslow

        # 处理频域分支
        out_xfhigh, _ = self.conv_f(x)

        # 返回所有分量
        return out_xshigh, out_xslow, out_xfhigh

class FFCProcessor(nn.Module):
    """处理FFCBlock输出的三个分量 - 简化版"""
    def __init__(self, in_channels):
        super(FFCProcessor, self).__init__()
        # 直接处理每个分量而不合并
        self.conv_sh = conv(in_channels, in_channels, 3)
        self.conv_sl = conv(in_channels, in_channels, 3)
        self.conv_fh = conv(in_channels, in_channels, 3)
        self.act = nn.LeakyReLU(0.05, inplace=True)

    def forward(self, sh, sl, fh):
        # 分别处理每个分量
        sh_out = self.act(self.conv_sh(sh))
        sl_out = self.act(self.conv_sl(sl))
        fh_out = self.act(self.conv_fh(fh))

        return sh_out, sl_out, fh_out

class ORSNet(nn.Module):
    """通道数正确的ORSNet - 简化版"""
    def __init__(self, num_blk=2):
        super(ORSNet, self).__init__()
        # 基础通道数
        self.base_channels = 16

        # 浅层特征提取
        self.shallow_feat = conv(self.base_channels, self.base_channels, 3, bias=True)

        # FFC处理器
        self.ffc_block = FFCBlock(self.base_channels)

        # 核心处理模块 - 每个处理器处理所有三个分量
        self.processors = nn.ModuleList([
            FFCProcessor(self.base_channels) for _ in range(num_blk)
        ])

        # 输出处理
        self.tail = conv(self.base_channels, self.base_channels, 3, bias=True)

    def forward(self, x):
        # 确保在同一个设备
        if not hasattr(self, 'device_initialized'):
            self.to(x.device)
            self.device_initialized = True

        # 提取浅层特征
        x = self.shallow_feat(x)

        # 处理分量
        sh, sl, fh = self.ffc_block(x)

        # 通过多个处理器
        for processor in self.processors:
            sh, sl, fh = processor(sh, sl, fh)

        # 只需要返回一个分量（简化）
        return sh

@ARCH_REGISTRY.register()
class AblationWithoutFusion(nn.Module):
    def __init__(self):
        super(AblationWithoutFusion, self).__init__()
        # 基础通道数
        self.base_channels = 16

        # 浅层特征提取
        self.shallow_feature = conv(12, self.base_channels, 3, stride=1)

        # ORSNet处理
        self.orsnet = ORSNet()

        # 重建
        self.recon = conv(self.base_channels, 12, 3, stride=1)

        # 像素重排因子
        self.unshuffle_factor = 2

    def forward(self, real_A_full):
        # 预处理 - 像素重排
        x = F.pixel_unshuffle(real_A_full, self.unshuffle_factor)

        # 浅层特征提取
        features = self.shallow_feature(x)

        # ORSNet处理
        processed = self.orsnet(features)

        # 重建
        recon = self.recon(processed)

        # 后处理 - 像素重组
        output = F.pixel_shuffle(recon, self.unshuffle_factor)

        return output

    def to(self, device=None, dtype=None, non_blocking=False):
        # 确保所有模块移动到正确设备
        super().to(device=device, dtype=dtype, non_blocking=non_blocking)

        # 确保权重在正确设备上
        for module in [self.shallow_feature, self.orsnet, self.recon]:
            if module is not None:
                module.to(device=device, dtype=dtype, non_blocking=non_blocking)

        return self