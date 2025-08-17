import torch.nn as nn
import torch.nn.functional as F
import torch
import cv2
import numpy as np
from torch.nn.utils import weight_norm
from kornia.geometry.transform import rotate
import pdb
#from module import DeepGuidedFilterConvGF
from basicsr.utils.registry import ARCH_REGISTRY
import pytorch_wavelets as tw
from pytorch_wavelets import DWTForward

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
def conv(in_channels, out_channels, kernel_size, bias=False, stride=1):
    return nn.Conv2d(
        in_channels, out_channels, kernel_size,
        padding=(kernel_size // 2), bias=bias, stride=stride)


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

class OriginalResolutionBlock(nn.Module):
    def __init__(self, n_feat, kernel_size, num_blk):
        super(OriginalResolutionBlock, self).__init__()
        modules_body = [FFCResnetBlock(n_feat) for _ in range(num_blk)]
        self.body = nn.Sequential(*modules_body)
        self.body_tail = conv(n_feat*2, n_feat*2, kernel_size)

    def forward(self, x):
        x_s,x_f = x
        res_s,res_f = self.body((x_s, x_f))
        res_s,res_f = torch.chunk(self.body_tail(torch.cat((res_s,res_f),dim=1)),2,dim=1)
        res_s = x_s + res_s
        res_f = x_f + res_f
        return res_s, res_f

class FFC(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=1,
                 dilation=1, bias=False, padding_type='reflect'):
        super(FFC, self).__init__()

        # 移除了GateAttn相关参数
        self.convs2s = ResidualBlock(in_channels)
        self.convs2f = SpectralTransform(in_channels, out_channels, stride)

        # 调整卷积层通道数以适应直接拼接
        self.conv1 = conv(in_channels*2, in_channels, 3, 1)  # 输入通道加倍
        self.conv2 = conv(in_channels*2, in_channels, 3, 1)

        # 高斯滤波器保持不变
        self.gaussian_kernel = create_gaussian_kernel(3, 1, in_channels)

    def _align_size(self, x, target_size):
        """尺寸对齐函数保持不变"""
        if x.shape[-2:] == target_size:
            return x
        return F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)

    def forward(self, x):
        x_s, x_f = x

        # 保持原有特征提取流程
        out_xs = self.convs2s(x_s)
        out_xfhigh, out_xflow = self.convs2f(x_f)

        # 调整特征图尺寸
        target_size = out_xs.shape[-2:]
        out_xflow = self._align_size(out_xflow, target_size)
        out_xfhigh = self._align_size(out_xfhigh, target_size)

        # 低频处理（移除门控）
        out_xslow = F.conv2d(out_xs, self.gaussian_kernel, groups=out_xs.shape[1], padding=1)
        fused_low = torch.cat([out_xslow, out_xflow], dim=1)  # 通道拼接
        out_xslow = self.conv1(fused_low)

        # 高频处理（移除门控）
        out_xshigh = out_xs - out_xslow
        fused_high = torch.cat([out_xshigh, out_xfhigh], dim=1)  # 通道拼接
        out_xshigh = self.conv2(fused_high)

        # 直接相加融合
        out_xs = out_xshigh + out_xslow
        out_xf = out_xfhigh + out_xflow

        return out_xs, out_xf

# 修改相关模块保持一致性
class FFC_ACT(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=1,
                 dilation=1, bias=False, activation_layer=nn.ReLU, padding_type='reflect'):
        super(FFC_ACT, self).__init__()
        self.ffc = FFC(in_channels, out_channels, kernel_size, stride, padding, dilation,
                       bias, padding_type=padding_type)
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
        self.conv1 = FFC_ACT(n_feat, n_feat, kernel_size=3, padding=1)
        self.conv2 = FFC_ACT(n_feat, n_feat, kernel_size=3, padding=1)
        # 保持原有的残差连接参数
        self.alpha = nn.Parameter(torch.ones(1))
        self.beta = nn.Parameter(torch.ones(1))

    def forward(self, x):
        x_s, x_f = x
        id_s, id_f = x_s, x_f
        x_s, x_f = self.conv1((x_s, x_f))
        x_s, x_f = self.conv2((x_s, x_f))
        x_s = id_s + self.alpha * x_s
        x_f = id_f + self.beta * x_f
        return x_s, x_f

# 其他模块保持不变
class ORSNet(nn.Module):
    def __init__(self, n_feat, kernel_size, num_blk):
        super(ORSNet, self).__init__()
        self.orb1 = OriginalResolutionBlock(n_feat, kernel_size, num_blk)

    def forward(self, x):
        x_s, x_f = self.orb1((x, x))
        return torch.cat((x_s, x_f), dim=1)

class Trans_fre_low(nn.Module):
    def __init__(self, n_feat_high=48, n_feat_low=32, scale_feats=8, num_blk=4, kernel_size=3, bias=True):
        super(Trans_fre_low, self).__init__()
        self.shallow_feat = nn.Sequential(conv(16, 16, kernel_size, bias=bias),nn.LeakyReLU(0.05,inplace=True),conv(16,48,kernel_size,bias))
        self.orsnet = ORSNet(n_feat_high, kernel_size, num_blk)
        self.tail_beta = conv(n_feat_high*2, 16, kernel_size, bias=bias)
        self.tail_alpha = conv(n_feat_high*2, 16, kernel_size, bias=bias)

    def forward(self, x):
        #out = x + self.model(x)
        #out = torch.tanh(out)
        x_fre = self.shallow_feat(x)
        x_fre = self.orsnet(x_fre)

        x_alpha = self.tail_alpha(x_fre)
        #x_beta = self.tail_beta(x_fre)
        #x_alpha = F.pixel_shuffle(x_alpha, 4)
        #x_beta = F.pixel_shuffle(x_beta, 4)
        #x_fre = x * x_alpha + x_beta
        x_fre = x_alpha
        return x_fre

@ARCH_REGISTRY.register()
class abalation_nofusion(nn.Module):
    def __init__(self, nrb_low=5, nrb_high=3, num_high=3):
        super(abalation_nofusion, self).__init__()
        self.trans_low = Trans_fre_low().cuda()
        self.shallow_feature = conv(12, 16, 3, 1)
        self.recon = conv(16, 12, 3, 1)

    def forward(self, real_A_full):
        real_A_full, add_pixel = preprocess_tensor(real_A_full)
        real_A_full = unpixel_shuffle(real_A_full, 2)
        real_A_full = self.shallow_feature(real_A_full)
        fake_B_low = self.trans_low(real_A_full)
        fake_B_full = self.recon(fake_B_low)
        fake_B_full = F.pixel_shuffle(fake_B_full, 2)
        fake_B_full = postprocess_tensor(fake_B_full, add_pixel)
        return fake_B_full