import torch.nn as nn
import torch.nn.functional as F
import torch
import numpy as np
from torch.nn.utils import weight_norm, spectral_norm
from basicsr.utils.registry import ARCH_REGISTRY
import pytorch_wavelets as tw
from pytorch_wavelets import DWTForward

def unpixel_shuffle(feature, r: int = 1):
    b, c, h, w = feature.shape
    out_channel = c * (r ** 2)
    out_h = h // r
    if w % 2 != 0:
        feature = F.interpolate(feature, size=(h, w + 1))
        w = w + 1
    out_w = w // r
    feature_view = feature.contiguous().view(b, c, out_h, r, out_w, r)
    feature_prime = (
        feature_view.permute(0, 1, 3, 5, 2, 4)
        .contiguous()
        .view(b, out_channel, out_h, out_w))
    return feature_prime

def preprocess_tensor(tensor, multiple=4):
    _, _, height, width = tensor.size()
    add_height = (multiple - height % multiple) % multiple
    add_width = (multiple - width % multiple) % multiple

    if add_height > 0:
        extra_rows = tensor[:, :, -1:, :].repeat(1, 1, add_height, 1)
        tensor = torch.cat([tensor, extra_rows], dim=2)
    if add_width > 0:
        extra_cols = tensor[:, :, :, -1:].repeat(1, 1, 1, add_width)
        tensor = torch.cat([tensor, extra_cols], dim=3)

    return tensor, (add_height, add_width)

def postprocess_tensor(tensor, added_pixels):
    add_height, add_width = added_pixels
    if add_height > 0 or add_width > 0:
        tensor = tensor[:, :, :-add_height if add_height > 0 else None, :-add_width if add_width > 0 else None]
    return tensor

def conv(in_channels, out_channels, kernel_size, bias=False, stride=1):
    return nn.Conv2d(
        in_channels, out_channels, kernel_size,
        padding=(kernel_size // 2), bias=bias, stride=stride)

class DualDWTUnit(nn.Module):
    def __init__(self, in_channels):
        super(DualDWTUnit, self).__init__()
        self.dwt = DWTForward(J=1, wave='haar', mode='zero')

        # 低频处理 - 保持与输入相同的通道数
        self.fuse_low = weight_norm(nn.Conv2d(in_channels, in_channels, 1))

        # 高频处理 - 保持与输入相同的通道数
        self.fuse_high = nn.Sequential(
            weight_norm(nn.Conv2d(in_channels, in_channels, 1)),
            nn.LeakyReLU(0.05, inplace=False)
        )

    def forward(self, x):
        # DWT分解
        try:
            ll, h = self.dwt(x)

            # 低频处理
            ll = F.interpolate(ll, scale_factor=2, mode='bilinear', align_corners=False)
            ll_processed = self.fuse_low(ll)

            # 高频处理
            if h and len(h) > 0 and h[0] is not None and h[0].shape[1] > 0:
                # 高频分量形状: [B, C, 3, H, W]
                hl = h[0][:, :, 0].squeeze(2)  # [B, C, H, W]
                lh = h[0][:, :, 1].squeeze(2)
                hh = h[0][:, :, 2].squeeze(2)

                # 简单融合
                fused_high = (hl + lh + hh) / 3.0
                final_high = self.fuse_high(fused_high)
            else:
                final_high = torch.zeros_like(ll_processed)

            return ll_processed, final_high
        except:
            # 简化处理 - 直接返回相同的特征
            return x, x

class SpectralTransform(nn.Module):
    def __init__(self, in_channels):
        super(SpectralTransform, self).__init__()
        # 输入通道调整
        self.conv1 = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels, in_channels, 1)),
            nn.LeakyReLU(0.05, inplace=False)
        )

        # DWT处理单元 - 简化处理
        self.dwt_unit = DualDWTUnit(in_channels)

    def forward(self, x):
        x = self.conv1(x)

        # 获取DWT处理后的双分量
        low, high = self.dwt_unit(x)

        return low, high

class ResidualBlock(nn.Module):
    def __init__(self, feats):
        super(ResidualBlock, self).__init__()
        self.c1 = weight_norm(nn.Conv2d(feats, feats//2, 3, 1, padding=1, bias=False))
        self.c2 = weight_norm(nn.Conv2d(feats//2, feats//2, 3, 1, padding=1, bias=False))
        self.c3 = weight_norm(nn.Conv2d(feats//2, feats, 3, 1, padding=1, bias=False))

        self.act = nn.LeakyReLU(0.05, inplace=False)

    def forward(self, input):
        residual = input
        out = self.act(self.c1(input))
        out = self.act(self.c2(out))
        out = self.act(self.c3(out))
        return out + residual

class FFC(nn.Module):
    def __init__(self, in_channels):
        super(FFC, self).__init__()
        self.in_channels = in_channels
        self.convs2s = ResidualBlock(in_channels)
        self.convs2f = SpectralTransform(in_channels)

        # 高频融合模块 - 修复通道数问题
        self.high_fusion_gate = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels*2, in_channels, 1)),  # 输入为 in_channels*2
            nn.Sigmoid()
        )

        # 低频直接连接
        self.conv_low = spectral_norm(conv(in_channels, in_channels, 1))

    def forward(self, x):
        x_s, x_f = x

        # 空域处理 - 只提取高频成分
        out_xs = self.convs2s(x_s)

        # 频域处理 - 只提取高频成分
        _, out_xfhigh = self.convs2f(x_f)

        # 尺寸对齐
        if out_xfhigh.shape[2:] != out_xs.shape[2:]:
            out_xfhigh = F.interpolate(out_xfhigh, out_xs.shape[2:], mode='bilinear')

        # 高频融合 - 只融合双域的高频成分
        # 连接双域高频 - 每个都应该是 in_channels 通道
        high_concat = torch.cat([out_xs, out_xfhigh], dim=1)

        # 生成融合门控
        fusion_gate = self.high_fusion_gate(high_concat)

        # 门控融合
        fused_high = fusion_gate * out_xs + (1 - fusion_gate) * out_xfhigh

        # 低频直接连接 - 不进行融合
        fused_low = self.conv_low(out_xs) if self.conv_low is not None else out_xs

        return fused_low, fused_high

class FFCResnetBlock(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.ffc = FFC(n_feat)

    def forward(self, x):
        id_s, id_f = x
        x_s, x_f = self.ffc(x)
        return x_s, x_f

class OriginalResolutionBlock(nn.Module):
    def __init__(self, n_feat):
        super(OriginalResolutionBlock, self).__init__()
        self.body = FFCResnetBlock(n_feat)

        # 简化的尾部处理
        self.tail_s = spectral_norm(conv(n_feat, n_feat, 1))
        self.tail_f = spectral_norm(conv(n_feat, n_feat, 1))

    def forward(self, x):
        res_s, res_f = self.body(x)
        return self.tail_s(res_s), self.tail_f(res_f)

class ORSNet(nn.Module):
    def __init__(self, n_feat):
        super(ORSNet, self).__init__()
        self.orb = OriginalResolutionBlock(n_feat)

        # 高频输出增强
        self.enhance_high = spectral_norm(conv(n_feat, n_feat, 3))

    def forward(self, x):
        # 处理两个分支
        s, f = self.orb((x, x))

        # 只对高频进行处理
        f = self.enhance_high(f)

        # 连接空域和高频特征
        return torch.cat([s, f], dim=1)

class Trans_fre_low(nn.Module):
    def __init__(self):
        super(Trans_fre_low, self).__init__()
        # 特征提取 - 保持通道数一致
        self.shallow_feat = nn.Sequential(
            spectral_norm(conv(16, 32, 3)),
            nn.LeakyReLU(0.05, inplace=False),
            spectral_norm(conv(32, 32, 3))
        )

        # 高频处理分支
        self.orsnet = ORSNet(32)

        # 合并输出 - 输入是64通道 (32+32)，输出16通道
        self.tail = spectral_norm(conv(64, 16, 3))

    def forward(self, x):
        x_fre = self.shallow_feat(x)
        x_fre = self.orsnet(x_fre)
        return self.tail(x_fre)

@ARCH_REGISTRY.register()
class fusionablation_onlyhigh(nn.Module):
    def __init__(self):
        super(fusionablation_onlyhigh, self).__init__()
        # 输入12通道，输出16通道
        self.shallow_feature = spectral_norm(conv(12, 16, 1))
        self.act = nn.LeakyReLU(0.05, inplace=False)
        self.trans_low = Trans_fre_low()
        # 输入16通道，输出12通道
        self.recon = spectral_norm(conv(16, 12, 3))
        self.sigmoid = nn.Sigmoid()

        # 初始化权重
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu', a=0.05)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, real_A_full):
        # 预处理
        real_A_full, add_pixel = preprocess_tensor(real_A_full)

        # 解像素混洗: 3通道 -> 12通道
        real_A_full = unpixel_shuffle(real_A_full, 2)

        # 浅层特征
        real_A_full = self.act(self.shallow_feature(real_A_full))

        # 特征处理 - 主要关注高频融合
        processed = self.trans_low(real_A_full)

        # 重建
        output = self.act(self.recon(processed))

        # 像素混洗: 12通道 -> 3通道
        output = F.pixel_shuffle(output, 2)

        # 后处理
        output = postprocess_tensor(output, add_pixel)

        # 限制输出范围
        return self.sigmoid(output)