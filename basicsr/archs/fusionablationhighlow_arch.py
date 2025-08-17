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

# 修改conv函数增加padding参数支持
def conv(in_channels, out_channels, kernel_size, bias=False, stride=1, padding=None):
    padding = kernel_size // 2 if padding is None else padding
    return nn.Conv2d(
        in_channels, out_channels, kernel_size,
        padding=padding, bias=bias, stride=stride)

class DualDWTUnit(nn.Module):
    def __init__(self, in_channels):
        super(DualDWTUnit, self).__init__()
        self.dwt = DWTForward(J=1, wave='haar', mode='zero')

        # 低频处理
        self.fuse_low = weight_norm(conv(in_channels, in_channels, 1))

        # 高频处理
        self.fuse_high = nn.Sequential(
            weight_norm(conv(in_channels, in_channels, 1)),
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
                # 高频回退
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
            spectral_norm(conv(in_channels, in_channels, 1)),
            nn.LeakyReLU(0.05, inplace=False)
        )

        # DWT处理单元
        self.dwt_unit = DualDWTUnit(in_channels)

    def forward(self, x):
        x = self.conv1(x)
        low, high = self.dwt_unit(x)
        return low, high

class ResidualBlock(nn.Module):
    def __init__(self, feats):
        super(ResidualBlock, self).__init__()
        self.c1 = weight_norm(conv(feats, feats//2, 3, padding=1))
        self.c2 = weight_norm(conv(feats//2, feats//2, 3, padding=1))
        self.c3 = weight_norm(conv(feats//2, feats, 3, padding=1))

        self.act = nn.LeakyReLU(0.05, inplace=False)

    def forward(self, input):
        residual = input
        out = self.act(self.c1(input))
        out = self.act(self.c2(out))
        out = self.act(self.c3(out))
        return out + residual

class CrossFFC(nn.Module):
    """交叉融合模块：频域高频+空域低频 & 频域低频+空域高频"""
    def __init__(self, in_channels):
        super(CrossFFC, self).__init__()
        self.in_channels = in_channels

        # 空域特征处理
        self.spatial_block = ResidualBlock(in_channels)

        # 频域特征处理
        self.spectral_block = SpectralTransform(in_channels)

        # 交叉融合门控机制
        # 1. 频域高频 + 空域低频
        self.gate_high_freq_spatial_low = nn.Sequential(
            spectral_norm(conv(in_channels*2, in_channels, 1)),
            nn.Sigmoid()
        )

        # 2. 频域低频 + 空域高频
        self.gate_low_freq_spatial_high = nn.Sequential(
            spectral_norm(conv(in_channels*2, in_channels, 1)),
            nn.Sigmoid()
        )

        # 特征增强层
        self.enhance_high = spectral_norm(conv(in_channels, in_channels, 3, padding=1))
        self.enhance_low = spectral_norm(conv(in_channels, in_channels, 3, padding=1))

    def forward(self, x):
        x_s, x_f = x

        # 空域特征处理
        spatial_out = self.spatial_block(x_s)

        # 提取空域高频和低频特征
        spatial_low, spatial_high = self.spectral_block(spatial_out)

        # 频域特征处理
        freq_low, freq_high = self.spectral_block(x_f)

        # 确保所有特征图尺寸相同 - 使用第一个输入特征作为参考尺寸
        ref_height, ref_width = x_s.size(2), x_s.size(3)

        # 调整所有特征图到参考尺寸
        def resize_to_ref(tensor):
            if tensor.size(2) != ref_height or tensor.size(3) != ref_width:
                return F.interpolate(tensor, size=(ref_height, ref_width),
                                    mode='bilinear', align_corners=False)
            return tensor

        spatial_low = resize_to_ref(spatial_low)
        spatial_high = resize_to_ref(spatial_high)
        freq_low = resize_to_ref(freq_low)
        freq_high = resize_to_ref(freq_high)

        # 交叉融合1：频域高频 + 空域低频
        fused_high_freq_spatial_low = torch.cat([freq_high, spatial_low], dim=1)
        gate_high_freq_spatial_low = self.gate_high_freq_spatial_low(fused_high_freq_spatial_low)
        high_freq_output = gate_high_freq_spatial_low * freq_high + (1 - gate_high_freq_spatial_low) * spatial_low
        high_freq_output = self.enhance_high(high_freq_output)

        # 交叉融合2：频域低频 + 空域高频
        fused_low_freq_spatial_high = torch.cat([freq_low, spatial_high], dim=1)
        gate_low_freq_spatial_high = self.gate_low_freq_spatial_high(fused_low_freq_spatial_high)
        low_freq_output = gate_low_freq_spatial_high * freq_low + (1 - gate_low_freq_spatial_high) * spatial_high
        low_freq_output = self.enhance_low(low_freq_output)

        # 返回交叉融合后的特征
        return low_freq_output, high_freq_output

class FFCResnetBlock(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.ffc = CrossFFC(n_feat)  # 使用交叉融合FFC

    def forward(self, x):
        id_s, id_f = x
        x_s, x_f = self.ffc(x)
        return x_s, x_f

class OriginalResolutionBlock(nn.Module):
    def __init__(self, n_feat):
        super(OriginalResolutionBlock, self).__init__()
        self.body = FFCResnetBlock(n_feat)

        # 后处理层
        self.tail_s = spectral_norm(conv(n_feat, n_feat, 1))
        self.tail_f = spectral_norm(conv(n_feat, n_feat, 1))

    def forward(self, x):
        res_s, res_f = self.body(x)
        return self.tail_s(res_s), self.tail_f(res_f)

class ORSNet(nn.Module):
    def __init__(self, n_feat):
        super(ORSNet, self).__init__()
        self.orb = OriginalResolutionBlock(n_feat)

        # 双分支增强
        self.enhance_high = spectral_norm(conv(n_feat, n_feat, 3, padding=1))
        self.enhance_low = spectral_norm(conv(n_feat, n_feat, 3, padding=1))

    def forward(self, x):
        # 处理两个分支
        s, f = self.orb((x, x))

        # 确保两个分支尺寸相同
        if s.size(2) != f.size(2) or s.size(3) != f.size(3):
            ref_height, ref_width = x.size(2), x.size(3)
            s = F.interpolate(s, size=(ref_height, ref_width), mode='bilinear', align_corners=False)
            f = F.interpolate(f, size=(ref_height, ref_width), mode='bilinear', align_corners=False)

        # 双分支增强
        s = self.enhance_low(s)
        f = self.enhance_high(f)

        # 连接空域和频域特征
        return torch.cat([s, f], dim=1)

class Trans_fre_low(nn.Module):
    def __init__(self):
        super(Trans_fre_low, self).__init__()
        # 特征提取
        self.shallow_feat = nn.Sequential(
            spectral_norm(conv(16, 32, 3, padding=1)),
            nn.LeakyReLU(0.05, inplace=False),
            spectral_norm(conv(32, 32, 3, padding=1))
        )

        # 交叉融合处理分支
        self.orsnet = ORSNet(32)

        # 合并输出
        self.tail = spectral_norm(conv(64, 16, 3, padding=1))

    def forward(self, x):
        ref_height, ref_width = x.size(2), x.size(3)

        x_fre = self.shallow_feat(x)
        x_fre = self.orsnet(x_fre)
        x_fre = self.tail(x_fre)

        # 确保输出尺寸与输入一致
        if x_fre.size(2) != ref_height or x_fre.size(3) != ref_width:
            x_fre = F.interpolate(x_fre, size=(ref_height, ref_width),
                                 mode='bilinear', align_corners=False)

        return x_fre

@ARCH_REGISTRY.register()
class fusionablation_cross_freq(nn.Module):  # 交叉融合实验
    def __init__(self):
        super(fusionablation_cross_freq, self).__init__()
        # 输入12通道，输出16通道
        self.shallow_feature = spectral_norm(conv(12, 16, 1))
        self.act = nn.LeakyReLU(0.05, inplace=False)
        self.trans_low = Trans_fre_low()
        # 输入16通道，输出12通道
        self.recon = spectral_norm(conv(16, 12, 3, padding=1))
        self.sigmoid = nn.Sigmoid()

        # 初始化权重
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu', a=0.05)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, real_A_full):
        # 保存原始尺寸以供恢复
        original_height, original_width = real_A_full.size(2), real_A_full.size(3)

        # 预处理
        real_A_full, add_pixel = preprocess_tensor(real_A_full)

        # 解像素混洗: 3通道 -> 12通道
        real_A_full = unpixel_shuffle(real_A_full, 2)

        # 浅层特征
        real_A_full = self.act(self.shallow_feature(real_A_full))

        # 交叉融合处理
        processed = self.trans_low(real_A_full)

        # 重建
        output = self.act(self.recon(processed))

        # 像素混洗: 12通道 -> 3通道
        output = F.pixel_shuffle(output, 2)

        # 后处理
        output = postprocess_tensor(output, add_pixel)

        # 确保输出尺寸与原始输入一致
        if output.size(2) != original_height or output.size(3) != original_width:
            output = F.interpolate(output, size=(original_height, original_width),
                                  mode='bilinear', align_corners=False)

        # 限制输出范围
        return self.sigmoid(output)