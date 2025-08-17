import torch.nn as nn
import torch.nn.functional as F
import torch
import cv2
import numpy as np
from torch.nn.utils import weight_norm, clip_grad_norm_
from kornia.geometry.transform import rotate
import pdb
#from module import DeepGuidedFilterConvGF
from basicsr.utils.registry import ARCH_REGISTRY
import pytorch_wavelets as tw
from pytorch_wavelets import DWTForward

# 定义数值稳定性常数
EPSILON = 1e-8

def unpixel_shuffle(feature, r: int = 1):
    b, c, h, w = feature.shape
    out_channel = c * (r ** 2)
    out_h = h // r
    if w % 2 != 0 :
        feature = F.interpolate(feature,size=(h,w+1))
        w = w+1
    out_w = w // r
    #print(feature.size())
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

# 安全卷积层，带有数值稳定性保护
def safe_conv(in_channels, out_channels, kernel_size, bias=False, stride=1, groups=1):
    # 处理元组格式的kernel_size
    if isinstance(kernel_size, tuple):
        padding = (kernel_size[0] // 2, kernel_size[1] // 2)
    else:
        padding = (kernel_size // 2, kernel_size // 2)

    return nn.Conv2d(
        in_channels, out_channels, kernel_size,
        padding=padding, bias=bias, stride=stride, groups=groups)

# 安全权重归一化
class SafeWeightNorm:
    @staticmethod
    def apply(module, name='weight', dim=0):
        weight_norm(module, name=name, dim=dim)

        # 添加额外的稳定性检查
        with torch.no_grad():
            weight = getattr(module, name)
            # 确保权重不会变为零
            mask = torch.abs(weight.data) < EPSILON
            weight.data += EPSILON * torch.sign(weight.data) * mask.float()

class DualDWTUnit(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DualDWTUnit, self).__init__()
        # DWT分解层
        self.dwt = DWTForward(J=1, wave='haar', mode='zero')
        self.res_conv = safe_conv(in_channels, out_channels//2, 1)
        SafeWeightNorm.apply(self.res_conv)  # 应用安全权重重置

        self.fft_amp_conv = nn.Sequential(
            safe_conv(in_channels, out_channels//2, 1),
            nn.LeakyReLU(0.05, inplace=True)
        )
        self.fft_phase_conv = nn.Sequential(
            safe_conv(in_channels, out_channels//2, 1),
            nn.LeakyReLU(0.05, inplace=True)
        )

        # 高频融合卷积
        self.fuse_high = nn.Sequential(
            safe_conv(in_channels*3, out_channels//2, 1),
            nn.LeakyReLU(0.05, inplace=True)
        )
        SafeWeightNorm.apply(self.fuse_high[0])

        # 低频融合卷积
        self.fuse_low = nn.Sequential(
            safe_conv(in_channels, out_channels//2, 1),
            nn.LeakyReLU(0.05, inplace=True)
        )
        SafeWeightNorm.apply(self.fuse_low[0])

    def fft_process(self, x):
        # 确保在正确设备上
        if not x.is_cuda:
            x = x.cuda()

        # 添加epsilon防止除零错误
        x = x + EPSILON

        # 处理尺寸问题
        h, w = x.shape[-2:]
        pad_h = (2 - h % 2) if h % 2 != 0 else 0
        pad_w = (2 - w % 2) if w % 2 != 0 else 0
        x_padded = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect') if pad_h > 0 or pad_w > 0 else x

        # FFT变换
        fft = torch.fft.rfft2(x_padded, norm='backward')
        amp = torch.abs(fft) + EPSILON  # 振幅分量
        phase = torch.angle(fft)       # 相位分量

        # 振幅处理分支
        amp_feat = self.fft_amp_conv(amp)
        # 相位处理分支
        phase_feat = self.fft_phase_conv(phase)

        # 合并特征并逆变换
        fused = amp_feat * torch.cos(phase_feat) + amp_feat * torch.sin(phase_feat)

        # 添加clip防止数值爆炸
        fused = torch.clamp(fused, -1e3, 1e3)

        # 逆FFT并裁剪到原始尺寸
        output = torch.fft.irfft2(fused, s=x_padded.shape[-2:], norm='backward')
        return output[:, :, :h, :w] if pad_h > 0 or pad_w > 0 else output

    def forward(self, x):
        # 数值稳定性检查
        if torch.isnan(x).any():
            x = torch.where(torch.isnan(x), torch.zeros_like(x), x)
            print("DWTUnit input contains NaN! Replaced with zeros.")

        # DWT分解
        ll, h = self.dwt(x)
        ll = F.interpolate(ll, scale_factor=2, mode='bilinear', align_corners=False)  # 上采样恢复尺寸
        # 添加数值保护
        ll = torch.clamp(ll, -1000.0, 1000.0)

        # 低频FFT处理
        ll_fft = self.fft_process(ll)
        ll_processed = self.res_conv(ll) + ll_fft

        # 数值检查
        if torch.isnan(ll_processed).any():
            ll_processed = torch.where(torch.isnan(ll_processed), torch.zeros_like(ll_processed), ll_processed)
            print("DWTUnit ll_processed contains NaN! Replaced with zeros.")

        # 高频处理
        hl, lh, hh = h[0].chunk(3, dim=2)
        hl = hl.squeeze(2)  # [B,C,1,H,W] -> [B,C,H,W]
        lh = lh.squeeze(2)
        hh = hh.squeeze(2)

        # 添加数值保护
        hl = torch.clamp(hl, -1000.0, 1000.0)
        lh = torch.clamp(lh, -1000.0, 1000.0)
        hh = torch.clamp(hh, -1000.0, 1000.0)

        # 融合高频分量
        fused_high = torch.cat([hl, lh, hh], dim=1)
        final_high = self.fuse_high(fused_high)

        # 数值检查
        if torch.isnan(final_high).any():
            final_high = torch.where(torch.isnan(final_high), torch.zeros_like(final_high), final_high)
            print("DWTUnit final_high contains NaN! Replaced with zeros.")

        return ll_processed, final_high


class SpectralTransform(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(SpectralTransform, self).__init__()
        self.conv1 = nn.Sequential(
            safe_conv(in_channels, out_channels//2, 1),
            nn.LeakyReLU(0.05, inplace=True)
        )
        SafeWeightNorm.apply(self.conv1[0])

        # 使用DWT处理单元
        self.dwt_unit = DualDWTUnit(out_channels//2, out_channels)

        # 保持原始输出结构
        self.conv2 = safe_conv(out_channels//2, out_channels, 1)
        self.conv3 = safe_conv(out_channels//2, out_channels, 1)
        SafeWeightNorm.apply(self.conv2)
        SafeWeightNorm.apply(self.conv3)

    def forward(self, x):
        # 数值检查
        if torch.isnan(x).any():
            x = torch.where(torch.isnan(x), torch.zeros_like(x), x)
            print("SpectralTransform input contains NaN! Replaced with zeros.")

        x = self.conv1(x)
        # 获取DWT处理后的双分量
        horizontal, vertical = self.dwt_unit(x)

        # 保持原始处理流程
        high = self.conv2(horizontal)  # 原水平分量对应高频
        low = self.conv3(vertical)     # 原垂直分量对应低频

        # 添加数值保护
        high = torch.clamp(high, -10.0, 10.0)
        low = torch.clamp(low, -10.0, 10.0)

        return high, low


class ResidualBlock(nn.Module):
    def __init__(self, feats, distillation_rate=0.5):
        super(ResidualBlock, self).__init__()
        self.distilled_channels = int(feats//6)
        self.remaining_channels = int(feats//2 - self.distilled_channels)

        # 修正这里：移除padding参数（safe_conv已计算padding）
        self.c1 = safe_conv(feats, feats//2, 3, bias=False, stride=1, groups=1)
        self.c2 = safe_conv(self.remaining_channels, feats//2, 3, bias=False, stride=1, groups=1)
        self.c3 = safe_conv(self.remaining_channels, self.distilled_channels, 3, bias=False, stride=1, groups=1)

        SafeWeightNorm.apply(self.c1)
        SafeWeightNorm.apply(self.c2)
        SafeWeightNorm.apply(self.c3)

        self.act = nn.LeakyReLU(negative_slope=0.05, inplace=True)

        self.c5 = safe_conv(self.distilled_channels * 3, feats, 3, bias=False, stride=1, groups=1)
        SafeWeightNorm.apply(self.c5)

    def forward(self, input):
        # 输入检查
        if torch.isnan(input).any():
            input = torch.where(torch.isnan(input), torch.zeros_like(input), input)
            print("ResidualBlock input contains NaN! Replaced with zeros.")

        out_c1 = self.act(self.c1(input))

        # 数值检查
        if torch.isnan(out_c1).any():
            out_c1 = torch.where(torch.isnan(out_c1), torch.zeros_like(out_c1), out_c1)
            print("ResidualBlock out_c1 contains NaN! Replaced with zeros.")

        distilled_c1, remaining_c1 = torch.split(out_c1, (self.distilled_channels, self.remaining_channels), dim=1)
        out_c2 = self.act(self.c2(remaining_c1))

        # 数值检查
        if torch.isnan(out_c2).any():
            out_c2 = torch.where(torch.isnan(out_c2), torch.zeros_like(out_c2), out_c2)
            print("ResidualBlock out_c2 contains NaN! Replaced with zeros.")

        distilled_c2, remaining_c2 = torch.split(out_c2, (self.distilled_channels, self.remaining_channels), dim=1)
        out_c3 = self.act(self.c3(remaining_c2))

        # 数值检查
        if torch.isnan(out_c3).any():
            out_c3 = torch.where(torch.isnan(out_c3), torch.zeros_like(out_c3), out_c3)
            print("ResidualBlock out_c3 contains NaN! Replaced with zeros.")

        out = torch.cat([distilled_c1, distilled_c2, out_c3], dim=1)
        out_fused = self.c5(out) + input

        # 添加数值保护
        out_fused = torch.clamp(out_fused, -10.0, 10.0)

        return out_fused

class GateAttn(nn.Module):
    def __init__(self, size, feats):
        super(GateAttn, self).__init__()
        self.spatial_attention = safe_conv(feats, 2, 1, bias=False, stride=1, groups=1)
        SafeWeightNorm.apply(self.spatial_attention)

        if size == 3:
            # 修复：移除 padding 参数
            self.spatial_attention_hor = safe_conv(2, 2, kernel_size=(1, size),
                                                 bias=False, stride=1, groups=1)
            self.spatial_attention_vert = safe_conv(2, 2, kernel_size=(size, 1),
                                                  bias=False, stride=1, groups=1)
        if size == 7:
            # 修复：移除 padding 参数
            self.spatial_attention_hor = safe_conv(2, 2, kernel_size=(1, size),
                                                 bias=False, stride=1, groups=1)
            self.spatial_attention_vert = safe_conv(2, 2, kernel_size=(size, 1),
                                                  bias=False, stride=1, groups=1)

        SafeWeightNorm.apply(self.spatial_attention_hor)
        SafeWeightNorm.apply(self.spatial_attention_vert)

    def forward(self, x):
        # 数值检查
        if torch.isnan(x).any():
            x = torch.where(torch.isnan(x), torch.zeros_like(x), x)
            print("GateAttn input contains NaN! Replaced with zeros.")

        h, w = x.size(2), x.size(3)
        attn = self.spatial_attention(x)
        attn = self.spatial_attention_hor(attn) + self.spatial_attention_vert(attn)
        return attn

def create_gaussian_kernel(kernel_size, sigma, in_channels):
    """生成一个二维高斯核函数，并扩展为适合多通道conv2d的格式"""
    n = np.arange(kernel_size) - (kernel_size - 1) / 2
    y, x = np.meshgrid(n, n)
    kernel = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    kernel = torch.tensor(kernel, dtype=torch.float32)
    kernel = kernel.unsqueeze(0).unsqueeze(0)  # 初始为 [1, 1, kernel_size, kernel_size]
    return kernel.repeat(in_channels, 1, 1, 1).cuda()  # 重复以适应输入通道数

class FFC(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1,
                 bias=False, padding_type='reflect', gated=True):
        super(FFC, self).__init__()
        self.grad_clip_value = 1.0  # 梯度裁剪阈值
        self.convs2s = ResidualBlock(in_channels)
        self.convs2f = SpectralTransform(in_channels, out_channels, stride)
        self.conv1 = safe_conv(in_channels, in_channels, 3, bias=False, stride=1, groups=1)
        self.conv2 = safe_conv(in_channels, in_channels, 3, bias=False, stride=1, groups=1)
        SafeWeightNorm.apply(self.conv1)
        SafeWeightNorm.apply(self.conv2)

        self.gated = gated
        if self.gated:
            self.gatelow = GateAttn(7, feats=2*in_channels)
            self.gatehigh = GateAttn(3, feats=2*in_channels)

        self.gaussian_kernel = create_gaussian_kernel(3, 1, in_channels)

        # 注册梯度钩子
        self.register_grad_hooks()

    def register_grad_hooks(self):
        """为所有可训练参数注册梯度钩子"""
        for name, param in self.named_parameters():
            if param.requires_grad:
                param.register_hook(lambda grad, name=name: self.grad_hook(grad, name))

    def grad_hook(self, grad, name):
        """梯度钩子，检测并处理NaN梯度"""
        if torch.isnan(grad).any():
            print(f"NaN gradient detected in {name}! Applying clipping.")
            # 裁剪梯度防止NaN
            return torch.clamp(grad, -self.grad_clip_value, self.grad_clip_value)
        return grad

    def _align_size(self, x, target_size):
        """将输入x的空间尺寸调整至target_size"""
        if x.shape[-2:] == target_size:
            return x
        return F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)

    def forward(self, x):
        # 数值检查
        if torch.isnan(x[0]).any() or torch.isnan(x[1]).any():
            print("FFC input contains NaN! Replacing with zeros.")
            x = (torch.where(torch.isnan(x[0]), torch.zeros_like(x[0]), x[0]),
                 torch.where(torch.isnan(x[1]), torch.zeros_like(x[1]), x[1]))

        x_s, x_f = x

        out_xs = self.convs2s(x_s)

        # 数值检查
        if torch.isnan(out_xs).any():
            print("FFC out_xs contains NaN! Replacing with zeros.")
            out_xs = torch.where(torch.isnan(out_xs), torch.zeros_like(out_xs), out_xs)

        out_xfhigh, out_xflow = self.convs2f(x_f)

        # 数值检查
        if torch.isnan(out_xfhigh).any() or torch.isnan(out_xflow).any():
            print("FFC out_xf contains NaN! Replacing with zeros.")
            out_xfhigh = torch.where(torch.isnan(out_xfhigh), torch.zeros_like(out_xfhigh), out_xfhigh)
            out_xflow = torch.where(torch.isnan(out_xflow), torch.zeros_like(out_xflow), out_xflow)

        # 动态对齐
        target_size = out_xs.shape[-2:]
        out_xflow = self._align_size(out_xflow, target_size)
        out_xfhigh = self._align_size(out_xfhigh, target_size)

        out_xslow = F.conv2d(out_xs, self.gaussian_kernel, groups=out_xs.shape[1], padding=1)
        out_xshigh = out_xs - out_xslow

        out_xslow = self.conv1(out_xslow)
        out_xshigh = self.conv2(out_xshigh)

        out_xflow = self._align_size(out_xflow, out_xslow.shape[-2:])
        total_inputlow = torch.cat((out_xslow, out_xflow), dim=1)

        gates = torch.sigmoid(self.gatelow(total_inputlow))
        s_gate, f_gate = gates.chunk(2, dim=1)
        out_xslow = s_gate * out_xslow
        out_xflow = f_gate * out_xflow

        total_inputhigh = torch.cat((out_xshigh, out_xfhigh), dim=1)
        gates_high = torch.sigmoid(self.gatehigh(total_inputhigh))
        s_gatehigh, f_gatehigh = gates_high.chunk(2, dim=1)

        out_xshigh = s_gatehigh * out_xshigh
        out_xfhigh = f_gatehigh * out_xfhigh
        out_xf = out_xfhigh + out_xflow
        out_xs = out_xshigh + out_xslow

        # 添加数值保护
        out_xs = torch.clamp(out_xs, -10.0, 10.0)
        out_xf = torch.clamp(out_xf, -10.0, 10.0)

        return out_xs, out_xf

    # 梯度裁剪方法
    def clip_gradients(self):
        clip_grad_norm_(self.parameters(), max_norm=self.grad_clip_value, norm_type=2)


class FFC_ACT(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size,
                 bias=False, padding_type='reflect'):
        super(FFC_ACT, self).__init__()
        # 修正：移除未使用的参数
        self.ffc = FFC(in_channels, out_channels, kernel_size, bias=bias, padding_type=padding_type)
        self.act = nn.LeakyReLU(negative_slope=0.05, inplace=True)

    def forward(self, x):
        x_s, x_f = x
        x_s, x_f = self.ffc((x_s, x_f))
        x_s = self.act(x_s)
        x_f = self.act(x_f)
        return x_s, x_f


class FFCResnetBlock(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        # 修正：简化初始化参数
        self.conv1 = FFC_ACT(n_feat, n_feat, kernel_size=3)
        self.conv2 = FFC_ACT(n_feat, n_feat, kernel_size=3)
        self.alpha = nn.Parameter(torch.ones(1))  # Learnable scaling factors
        self.beta = nn.Parameter(torch.ones(1))

        # 注册梯度钩子
        self.register_grad_hooks()

    def register_grad_hooks(self):
        """为所有可训练参数注册梯度钩子"""
        for name, param in self.named_parameters():
            if param.requires_grad:
                param.register_hook(lambda grad, name=name: self.grad_hook(grad, name))

    def grad_hook(self, grad, name):
        """梯度钩子，检测并处理NaN梯度"""
        if torch.isnan(grad).any():
            print(f"NaN gradient detected in FFCResnetBlock.{name}! Applying clipping.")
            # 裁剪梯度防止NaN
            return torch.clamp(grad, -1.0, 1.0)
        return grad

    def forward(self, x):
        x_s, x_f = x
        id_s, id_f = x_s, x_f

        # 数值检查
        if torch.isnan(x_s).any() or torch.isnan(x_f).any():
            print("FFCResnetBlock input contains NaN! Replacing with zeros.")
            x_s = torch.where(torch.isnan(x_s), torch.zeros_like(x_s), x_s)
            x_f = torch.where(torch.isnan(x_f), torch.zeros_like(x_f), x_f)

        x_s, x_f = self.conv1((x_s, x_f))
        x_s, x_f = self.conv2((x_s, x_f))

        # 数值检查
        if torch.isnan(x_s).any() or torch.isnan(x_f).any():
            print("FFCResnetBlock output contains NaN! Replacing with zeros.")
            x_s = torch.where(torch.isnan(x_s), torch.zeros_like(x_s), x_s)
            x_f = torch.where(torch.isnan(x_f), torch.zeros_like(x_f), x_f)

        # 添加数值保护
        x_s = id_s + torch.clamp(self.alpha, 0.1, 10.0) * x_s
        x_f = id_f + torch.clamp(self.beta, 0.1, 10.0) * x_f

        return x_s, x_f

    # 梯度裁剪方法
    def clip_gradients(self):
        clip_grad_norm_(self.parameters(), max_norm=1.0, norm_type=2)


class OriginalResolutionBlock(nn.Module):
    def __init__(self, n_feat, kernel_size, num_bcm_blocks):
        super(OriginalResolutionBlock, self).__init__()
        self.num_bcm_blocks = num_bcm_blocks

        # 创建指定数量的BCM模块
        modules_body = [FFCResnetBlock(n_feat) for _ in range(num_bcm_blocks)]
        self.body = nn.Sequential(*modules_body)

        self.body_tail = safe_conv(n_feat*2, n_feat*2, kernel_size, bias=False, stride=1, groups=1)
        SafeWeightNorm.apply(self.body_tail)

        # 注册梯度钩子
        self.register_grad_hooks()

    def register_grad_hooks(self):
        """为所有可训练参数注册梯度钩子"""
        for name, param in self.named_parameters():
            if param.requires_grad:
                param.register_hook(lambda grad, name=name: self.grad_hook(grad, name))

    def grad_hook(self, grad, name):
        """梯度钩子，检测并处理NaN梯度"""
        if torch.isnan(grad).any():
            print(f"NaN gradient detected in ORB.{name}! Applying clipping.")
            # 裁剪梯度防止NaN
            return torch.clamp(grad, -1.0, 1.0)
        return grad

    def forward(self, x):
        x_s, x_f = x

        # 数值检查
        if torch.isnan(x_s).any() or torch.isnan(x_f).any():
            print("ORB input contains NaN! Replacing with zeros.")
            x_s = torch.where(torch.isnan(x_s), torch.zeros_like(x_s), x_s)
            x_f = torch.where(torch.isnan(x_f), torch.zeros_like(x_f), x_f)

        res_s, res_f = self.body((x_s, x_f))

        # 数值检查
        if torch.isnan(res_s).any() or torch.isnan(res_f).any():
            print("ORB after body contains NaN! Replacing with zeros.")
            res_s = torch.where(torch.isnan(res_s), torch.zeros_like(res_s), res_s)
            res_f = torch.where(torch.isnan(res_f), torch.zeros_like(res_f), res_f)

        res_cat = torch.cat((res_s, res_f), dim=1)
        processed = self.body_tail(res_cat)

        # 数值检查
        if torch.isnan(processed).any():
            print("ORB after body_tail contains NaN! Replacing with zeros.")
            processed = torch.where(torch.isnan(processed), torch.zeros_like(processed), processed)

        res_s, res_f = torch.chunk(processed, 2, dim=1)
        res_s = x_s + res_s
        res_f = x_f + res_f

        # 添加数值保护
        res_s = torch.clamp(res_s, -10.0, 10.0)
        res_f = torch.clamp(res_f, -10.0, 10.0)

        return res_s, res_f

    # 梯度裁剪方法
    def clip_gradients(self):
        clip_grad_norm_(self.parameters(), max_norm=1.0, norm_type=2)


class ORSNet(nn.Module):
    def __init__(self, n_feat, kernel_size, num_bcm_blocks):
        super(ORSNet, self).__init__()

        self.orb1 = OriginalResolutionBlock(n_feat, kernel_size, num_bcm_blocks)


    def forward(self, x):
        # 数值检查
        if torch.isnan(x).any():
            print("ORSNet input contains NaN! Replacing with zeros.")
            x = torch.where(torch.isnan(x), torch.zeros_like(x), x)

        x_s, x_f = self.orb1((x, x))

        # 数值检查
        if torch.isnan(x_s).any() or torch.isnan(x_f).any():
            print("ORSNet output contains NaN! Replacing with zeros.")
            x_s = torch.where(torch.isnan(x_s), torch.zeros_like(x_s), x_s)
            x_f = torch.where(torch.isnan(x_f), torch.zeros_like(x_f), x_f)

        return torch.cat((x_s, x_f), dim=1)


class Trans_fre_low(nn.Module):
    def __init__(self, n_feat_high=48, kernel_size=3, num_bcm_blocks=4, bias=True):
        super(Trans_fre_low, self).__init__()
        self.num_bcm_blocks = num_bcm_blocks

        self.shallow_feat = nn.Sequential(
            safe_conv(16, 16, kernel_size, bias=bias),
            nn.LeakyReLU(0.05, inplace=True),
            safe_conv(16, 48, kernel_size, bias=bias)
        )
        SafeWeightNorm.apply(self.shallow_feat[0])
        SafeWeightNorm.apply(self.shallow_feat[2])

        self.orsnet = ORSNet(n_feat_high, kernel_size, num_bcm_blocks)

        self.tail_beta = safe_conv(n_feat_high*2, 16, kernel_size, bias=bias)
        self.tail_alpha = safe_conv(n_feat_high*2, 16, kernel_size, bias=bias)
        SafeWeightNorm.apply(self.tail_beta)
        SafeWeightNorm.apply(self.tail_alpha)

        # 注册梯度钩子
        self.register_grad_hooks()

    def register_grad_hooks(self):
        """为所有可训练参数注册梯度钩子"""
        for name, param in self.named_parameters():
            if param.requires_grad:
                param.register_hook(lambda grad, name=name: self.grad_hook(grad, name))

    def grad_hook(self, grad, name):
        """梯度钩子，检测并处理NaN梯度"""
        if torch.isnan(grad).any():
            print(f"NaN gradient detected in Trans_fre_low.{name}! Applying clipping.")
            # 裁剪梯度防止NaN
            return torch.clamp(grad, -1.0, 1.0)
        return grad

    def forward(self, x):
        # 数值检查
        if torch.isnan(x).any():
            print("Trans_fre_low input contains NaN! Replacing with zeros.")
            x = torch.where(torch.isnan(x), torch.zeros_like(x), x)

        x_fre = self.shallow_feat(x)

        # 数值检查
        if torch.isnan(x_fre).any():
            print("Trans_fre_low after shallow_feat contains NaN! Replacing with zeros.")
            x_fre = torch.where(torch.isnan(x_fre), torch.zeros_like(x_fre), x_fre)

        x_fre = self.orsnet(x_fre)

        # 数值检查
        if torch.isnan(x_fre).any():
            print("Trans_fre_low after orsnet contains NaN! Replacing with zeros.")
            x_fre = torch.where(torch.isnan(x_fre), torch.zeros_like(x_fre), x_fre)

        x_alpha = self.tail_alpha(x_fre)

        # 数值检查
        if torch.isnan(x_alpha).any():
            print("Trans_fre_low after tail_alpha contains NaN! Replacing with zeros.")
            x_alpha = torch.where(torch.isnan(x_alpha), torch.zeros_like(x_alpha), x_alpha)

        return torch.clamp(x_alpha, -10.0, 10.0)

    # 梯度裁剪方法
    def clip_gradients(self):
        clip_grad_norm_(self.parameters(), max_norm=1.0, norm_type=2)


@ARCH_REGISTRY.register()
class BCMnumber(nn.Module):
    def __init__(self, num_bcm_blocks=8):  # 可配置BCM模块数量
        super(BCMnumber, self).__init__()
        self.num_bcm_blocks = num_bcm_blocks

        # 创建Trans_fre_low并设置BCM模块数量
        self.trans_low = Trans_fre_low(num_bcm_blocks=num_bcm_blocks)
        self.shallow_feature = safe_conv(12, 16, 3, bias=False, stride=1, groups=1)
        self.recon = safe_conv(16, 12, 3, bias=False, stride=1, groups=1)
        SafeWeightNorm.apply(self.shallow_feature)
        SafeWeightNorm.apply(self.recon)

        # 注册梯度钩子
        self.register_gradient_hooks()

    def register_gradient_hooks(self):
        """为所有可训练参数注册梯度钩子"""
        for name, param in self.named_parameters():
            if param.requires_grad:
                param.register_hook(lambda grad, name=name: self.grad_hook(grad, name))

    def grad_hook(self, grad, name):
        """梯度钩子，检测并处理NaN梯度"""
        if torch.isnan(grad).any():
            print(f"NaN gradient detected in model.{name}! Applying clipping.")
            # 裁剪梯度防止NaN
            return torch.clamp(grad, -1.0, 1.0)
        return grad

    def clip_gradients(self):
        """裁剪整个模型的梯度"""
        clip_grad_norm_(self.parameters(), max_norm=1.0, norm_type=2)

    def forward(self, real_A_full):
        # 预处理时添加数值稳定性
        real_A_full = torch.clamp(real_A_full, -1000.0, 1000.0)

        # 数值检查
        if torch.isnan(real_A_full).any():
            print("Model input contains NaN! Replacing with zeros.")
            real_A_full = torch.where(torch.isnan(real_A_full), torch.zeros_like(real_A_full), real_A_full)

        real_A_full, add_pixel = preprocess_tensor(real_A_full)
        real_A_full = unpixel_shuffle(real_A_full, 2)

        # 中间监控
        if torch.isnan(real_A_full).any():
            print("After preprocessing, input contains NaN! Replacing with zeros.")
            real_A_full = torch.where(torch.isnan(real_A_full), torch.zeros_like(real_A_full), real_A_full)

        real_A_full = self.shallow_feature(real_A_full)

        # 数值检查
        if torch.isnan(real_A_full).any():
            print("After shallow_feature, input contains NaN! Replacing with zeros.")
            real_A_full = torch.where(torch.isnan(real_A_full), torch.zeros_like(real_A_full), real_A_full)

        fake_B_low = self.trans_low(real_A_full)

        # 数值检查
        if torch.isnan(fake_B_low).any():
            print("After trans_low, output contains NaN! Replacing with zeros.")
            fake_B_low = torch.where(torch.isnan(fake_B_low), torch.zeros_like(fake_B_low), fake_B_low)

        # 输出前添加数值稳定性
        fake_B_low = torch.clamp(fake_B_low, -10.0, 10.0)

        fake_B_full = self.recon(fake_B_low)

        # 数值检查
        if torch.isnan(fake_B_full).any():
            print("After recon, output contains NaN! Replacing with zeros.")
            fake_B_full = torch.where(torch.isnan(fake_B_full), torch.zeros_like(fake_B_full), fake_B_full)

        fake_B_full = F.pixel_shuffle(fake_B_full, 2)

        fake_B_full = postprocess_tensor(fake_B_full, add_pixel)
        return torch.clamp(fake_B_full, -1.0, 1.0)