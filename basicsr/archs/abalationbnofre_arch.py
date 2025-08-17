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
from torch.nn.utils import weight_norm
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
'''
class DualFourierUnit(nn.Module):
    def __init__(self, in_channels, out_channels, groups=1, spectral_pos_encoding=False, use_se=False, se_kwargs=None, ffc3d=False, fft_norm='backward'):
        super(DualFourierUnit, self).__init__()
        self.groups = groups
        # 对幅度和相位分别定义卷积层
        self.conv_layer_mag_ver = weight_norm(torch.nn.Conv2d(in_channels=in_channels//2,  # 幅度双倍通道
                                          out_channels=out_channels//2, kernel_size=1, stride=1, padding=0, groups=self.groups, bias=False))
        self.conv_layer_mag_hor = weight_norm(torch.nn.Conv2d(in_channels=in_channels//2,  # 幅度双倍通道
                                          out_channels=out_channels//2, kernel_size=1, stride=1, padding=0, groups=self.groups, bias=False))
        self.conv_layer_phase_ver = weight_norm(torch.nn.Conv2d(in_channels=in_channels//2,  # 相位双倍通道
                                          out_channels=out_channels//2, kernel_size=1, stride=1, padding=0, groups=self.groups, bias=False))
        self.conv_layer_phase_hor = weight_norm(torch.nn.Conv2d(in_channels=in_channels//2,  # 相位双倍通道
                                          out_channels=out_channels//2, kernel_size=1, stride=1, padding=0, groups=self.groups, bias=False))
        self.conv_layer_mag_ver1 = weight_norm(torch.nn.Conv2d(in_channels=in_channels//2,  # 幅度双倍通道
                                          out_channels=out_channels//2, kernel_size=1, stride=1, padding=0, groups=self.groups, bias=False))
        self.conv_layer_mag_hor1 = weight_norm(torch.nn.Conv2d(in_channels=in_channels//2,  # 幅度双倍通道
                                          out_channels=out_channels//2, kernel_size=1, stride=1, padding=0, groups=self.groups, bias=False))
        #self.conv_layer_phase_ver1 = weight_norm(torch.nn.Conv2d(in_channels=in_channels//2,  # 相位双倍通道
       #                                   out_channels=out_channels//2, kernel_size=1, stride=1, padding=0, groups=self.groups, bias=False))
       # self.conv_layer_phase_hor1 = weight_norm(torch.nn.Conv2d(in_channels=in_channels//2,  # 相位双倍通道
      #                                    out_channels=out_channels//2, kernel_size=1, stride=1, padding=0, groups=self.groups, bias=False))
        self.relu_mag_ver = torch.nn.LeakyReLU(negative_slope=0.05, inplace=True)
        self.relu_mag_hor = torch.nn.LeakyReLU(negative_slope=0.05, inplace=True)
        self.relu_phase_ver = torch.nn.LeakyReLU(negative_slope=0.05, inplace=True)
        self.relu_phase_hor = torch.nn.LeakyReLU(negative_slope=0.05, inplace=True)
        self.spectral_pos_encoding = spectral_pos_encoding
        self.fft_norm = fft_norm

    def forward(self, x):
        batch, c, height, width = x.shape

        horizontal_x, vertical_x = torch.chunk(x, 2, dim=1)

        # 对水平和垂直分量进行傅里叶变换
        horizontal_ffted = torch.fft.rfft(horizontal_x, dim=(-1), norm=self.fft_norm)
        vertical_ffted = torch.fft.rfft(vertical_x, dim=(-2), norm=self.fft_norm)

        # 计算幅度和相位
        horizontal_mag = torch.abs(horizontal_ffted)
        eps = 1e-8
        #horizontal_mag = torch.sqrt(horizontal_ffted.real ** 2 + horizontal_ffted.imag ** 2 + eps)
        horizontal_phase_ori = torch.angle(horizontal_ffted)
        vertical_mag = torch.abs(vertical_ffted)
        #vertical_mag = torch.sqrt(vertical_ffted.real ** 2 + vertical_ffted.imag ** 2 + eps)
        vertical_phase_ori = torch.angle(vertical_ffted)

        # 对幅度和相位进行卷积处理
        horizontal_mag = self.conv_layer_mag_hor(horizontal_mag)
        horizontal_mag = self.relu_mag_hor(horizontal_mag)
       # horizontal_mag = self.conv_layer_mag_hor1(horizontal_mag)
        vertical_mag = self.conv_layer_mag_ver(vertical_mag)
        vertical_mag = self.relu_mag_ver(vertical_mag)
       # vertical_mag = self.conv_layer_mag_ver1(vertical_mag)

        #horizontal_phase = self.conv_layer_phase_hor(horizontal_phase_ori)
        #horizontal_phase = self.relu_phase_hor(horizontal_phase)
      #  horizontal_phase = self.conv_layer_phase_hor1(horizontal_phase)
        #vertical_phase = self.conv_layer_phase_ver(vertical_phase_ori)
        #vertical_phase = self.relu_phase_ver(vertical_phase)
      #  vertical_phase = self.conv_layer_phase_ver1(vertical_phase)

        # 重建复数分量
        #horizontal_phase = horizontal_phase + horizontal_phase_ori
        #vertical_phase = vertical_phase + vertical_phase_ori

        horizontal_ffted = torch.polar(horizontal_mag, horizontal_phase_ori)
        vertical_ffted = torch.polar(vertical_mag, vertical_phase_ori)

        # 进行傅里叶逆变换
        horizontal_output = torch.fft.irfft(horizontal_ffted, n=width, dim=(-1), norm=self.fft_norm)
        vertical_output = torch.fft.irfft(vertical_ffted, n=height, dim=(-2), norm=self.fft_norm)

        return torch.cat([horizontal_output, vertical_output], dim=1)
'''
class DualFourierUnit(nn.Module):
    def __init__(self, in_channels, out_channels, groups=1, spectral_pos_encoding=False, use_se=False, se_kwargs=None, ffc3d=False, fft_norm='backward'):
        super(DualFourierUnit, self).__init__()
        self.groups = groups
        # 对幅度和相位分别定义卷积层
        self.split_freq = nn.Parameter(torch.tensor(10.0)).cuda()  # 初始值设为10
        self.conv_layer_mag_ver = weight_norm(torch.nn.Conv2d(in_channels=in_channels,  # 幅度双倍通道
                                          out_channels=out_channels, kernel_size=1, stride=1, padding=0, groups=self.groups, bias=False))
        self.conv_layer_mag_hor = weight_norm(torch.nn.Conv2d(in_channels=in_channels,  # 幅度双倍通道
                                          out_channels=out_channels, kernel_size=1, stride=1, padding=0, groups=self.groups, bias=False))


        #self.conv_layer_phase_ver1 = weight_norm(torch.nn.Conv2d(in_channels=in_channels//2,  # 相位双倍通道
       #                                   out_channels=out_channels//2, kernel_size=1, stride=1, padding=0, groups=self.groups, bias=False))
       # self.conv_layer_phase_hor1 = weight_norm(torch.nn.Conv2d(in_channels=in_channels//2,  # 相位双倍通道
      #                                    out_channels=out_channels//2, kernel_size=1, stride=1, padding=0, groups=self.groups, bias=False))
        self.relu = torch.nn.LeakyReLU(negative_slope=0.05, inplace=True)

        self.spectral_pos_encoding = spectral_pos_encoding
        self.fft_norm = fft_norm

    def forward(self, x):
        batch, c, height, width = x.shape
        ffted = torch.fft.rfft2(x,norm=self.fft_norm)
        #print(ffted.size())

        # 计算频率
        freqs_h = torch.fft.fftfreq(height, d=1/height)  # 高度上的频率
        freqs_w = torch.fft.rfftfreq(width, d=1/width)   # 宽度上的频率
        freqs = torch.sqrt(freqs_h[:, None]**2 + freqs_w[None, :]**2)  # 二维频率数组
        freqs = freqs.cuda()

        # 应用动态 split_freq
        split_freq_clamped = torch.clamp(self.split_freq, 0, min(height, width) / 2)
        split_freq_clamped = split_freq_clamped.cuda()
        mask = freqs > split_freq_clamped
        mask = mask.cuda()
        #print(mask.size())
        # 分离高低频
        high_freqs = ffted * mask
        low_freqs = ffted * (~mask)
        #print(high_freqs.size())
        #print(low_freqs.size())

        #horizontal_x, vertical_x = torch.chunk(x, 2, dim=1)

        # 对水平和垂直分量进行傅里叶变换
        #horizontal_ffted = torch.fft.rfft(horizontal_x, dim=(-1), norm=self.fft_norm)
        #vertical_ffted = torch.fft.rfft(vertical_x, dim=(-2), norm=self.fft_norm)

        # 计算幅度和相位
        horizontal_mag = torch.abs(high_freqs)
        eps = 1e-8
        #horizontal_mag = torch.sqrt(horizontal_ffted.real ** 2 + horizontal_ffted.imag ** 2 + eps)
        horizontal_phase_ori = torch.angle(high_freqs)

        vertical_mag = torch.abs(low_freqs)
        #vertical_mag = torch.sqrt(vertical_ffted.real ** 2 + vertical_ffted.imag ** 2 + eps)
        vertical_phase_ori = torch.angle(low_freqs)

        # 对幅度和相位进行卷积处理
        horizontal_mag = self.conv_layer_mag_hor(horizontal_mag)
        horizontal_mag = self.relu(horizontal_mag)
       # horizontal_mag = self.conv_layer_mag_hor1(horizontal_mag)
        vertical_mag = self.conv_layer_mag_ver(vertical_mag)
        vertical_mag = self.relu(vertical_mag)


        horizontal_ffted = torch.polar(horizontal_mag, horizontal_phase_ori)
        vertical_ffted = torch.polar(vertical_mag, vertical_phase_ori)

        # 进行傅里叶逆变换
        horizontal_output = torch.fft.irfft2(horizontal_ffted,  s=(height, width), norm=self.fft_norm)
        vertical_output = torch.fft.irfft2(vertical_ffted,  s=(height, width), norm=self.fft_norm)
        #print(horizontal_output.size())
        #print(vertical_output.size())

        return horizontal_output,vertical_output
'''
class DualFourierUnit(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DualFourierUnit, self).__init__()
        self.split_freq = nn.Parameter(torch.tensor(10.0))  # 初始值设为10
        self.conv_high = nn.Conv2d(in_channels // 2, out_channels // 2, kernel_size=1, bias=False)
        self.conv_low = nn.Conv2d(in_channels // 2, out_channels // 2, kernel_size=1, bias=False)

    def forward(self, x):
        batch, channels, height, width = x.shape

        # FFT
        ffted = torch.fft.rfft2(x)

        # 计算频率
        freqs = torch.fft.fftfreq(height, d=1/height)[:height // 2 + 1]
        freqs = freqs[:, None] + torch.fft.fftfreq(width, d=1/width)

        # 应用动态 split_freq
        split_freq_clamped = torch.clamp(self.split_freq, 0, min(height, width) / 2)
        mask = freqs > split_freq_clamped

        # 分离高低频
        high_freqs = ffted * mask
        low_freqs = ffted * (~mask)

        # 处理并重建
        high_processed = self.conv_high(torch.fft.irfft2(high_freqs, s=(height, width)))
        low_processed = self.conv_low(torch.fft.irfft2(low_freqs, s=(height, width)))

        return high_processed + low_processed
'''

class SpectralTransform(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        # bn_layer not used
        super(SpectralTransform, self).__init__()
        self.stride = stride
        self.conv1 = nn.Sequential(
            weight_norm(nn.Conv2d(in_channels, out_channels //
                      2, kernel_size=1, groups=1, bias=False)),
            nn.LeakyReLU(negative_slope=0.05, inplace=True))
        self.fu = DualFourierUnit(
            out_channels // 2, out_channels // 2)
        self.conv2 = weight_norm(torch.nn.Conv2d(
            out_channels // 2, out_channels, kernel_size=1, groups=1, bias=False))
        self.conv3 = weight_norm(torch.nn.Conv2d(
            out_channels // 2, out_channels, kernel_size=1, groups=1, bias=False))

    def forward(self, x):
        x = self.conv1(x)
        high,low = self.fu(x)
        high = self.conv2(high)
        low = self.conv3(low)
        return high,low


class ResidualBlock(nn.Module):
    def __init__(self, feats, distillation_rate=0.5):
        super(ResidualBlock, self).__init__()
        self.distilled_channels = int(feats//6)
        self.remaining_channels = int(feats//2 - self.distilled_channels)
        self.c1 = weight_norm(nn.Conv2d(feats, feats//2, 3, 1, padding=1, groups=1, bias=False))
        self.c2 = weight_norm(nn.Conv2d(self.remaining_channels, feats//2, 3, 1, padding=1, groups=1, bias=False))
        self.c3 = weight_norm(nn.Conv2d(self.remaining_channels, self.distilled_channels, 3, 1, padding=1, groups=1, bias=False))
        self.act = nn.LeakyReLU(negative_slope=0.05, inplace=True)
        self.c5 = weight_norm(nn.Conv2d(self.distilled_channels * 3, feats, 3, 1, padding=1, groups=1, bias=False))

    def forward(self, input):
        out_c1 = self.act(self.c1(input))
        #print(out_c1.size())
        distilled_c1, remaining_c1 = torch.split(out_c1, (self.distilled_channels, self.remaining_channels), dim=1)
        out_c2 = self.act(self.c2(remaining_c1))
        distilled_c2, remaining_c2 = torch.split(out_c2, (self.distilled_channels, self.remaining_channels), dim=1)
        out_c3 = self.act(self.c3(remaining_c2))
        out = torch.cat([distilled_c1, distilled_c2, out_c3], dim=1)
        out_fused = self.c5(out) + input
        return out_fused

'''
class ResidualBlock(nn.Module):
    def __init__(self, in_channels):
        super(ResidualBlock, self).__init__()

        mid_channels = in_channels // 2
        self.dilation_rates = [3, 5, 7]

        self.conv1 = weight_norm(nn.Conv2d(in_channels, mid_channels, kernel_size=3,padding=1, bias=False))
        #self.bn1 = nn.BatchNorm2d(mid_channels)

        # 定义不同扩张率的空洞卷积
        self.dilated_convs = nn.ModuleList([
            nn.Sequential(
                weight_norm(nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False)),
                #nn.BatchNorm2d(mid_channels),
                nn.LeakyReLU(negative_slope=0.05, inplace=True)
            ) for dilation in self.dilation_rates
        ])

        self.conv2 = weight_norm(nn.Conv2d(mid_channels * len(self.dilation_rates), in_channels,3,1,padding=1,groups=1,bias=False))
        #self.bn2 = nn.BatchNorm2d(in_channels)
        self.relu = nn.LeakyReLU(negative_slope=0.05, inplace=True)

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        #out = self.bn1(out)
        out = self.relu(out)

        # 并行处理不同扩张率的空洞卷积
        dilated_outs = [dilated_conv(out) for dilated_conv in self.dilated_convs]

        # 将不同扩张率的结果合并
        out = torch.cat(dilated_outs, dim=1)

        out = self.conv2(out)
        #out = self.bn2(out)

        out += residual
        #out = self.relu(out)

        return out
'''

class GateAttn(nn.Module):
    def __init__(self,size, feats):
        super(GateAttn, self).__init__()
        self.spatial_attention = nn.Conv2d(feats, 2, 1, 1, padding=0, groups=1, bias=False)
        if size == 3:
            self.spatial_attention_hor = nn.Conv2d(2, 2, kernel_size=(1,size), stride=1, padding=(0,1), groups=1, bias=False)
            self.spatial_attention_vert = nn.Conv2d(2, 2, kernel_size=(size,1), stride=1, padding=(1,0), groups=1, bias=False)
        if size == 7:
            self.spatial_attention_hor = nn.Conv2d(2, 2, kernel_size=(1,size), stride=1, padding=(0,3), groups=1, bias=False)
            self.spatial_attention_vert = nn.Conv2d(2, 2, kernel_size=(size,1), stride=1, padding=(3,0), groups=1, bias=False)

    def forward(self, x):
        h,w = x.size(2),x.size(3)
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

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=1,
                 dilation=1, bias=False, padding_type='reflect', gated=True):
        super(FFC, self).__init__()

        self.convs2s = ResidualBlock(in_channels)
       # self.convs2s = SpectralTransform(in_channels, out_channels, stride)
        #self.convs2f = SpectralTransform(in_channels, out_channels, stride)
        self.convs2f = ResidualBlock(in_channels)
        self.conv1 = conv(in_channels,in_channels,3,1)
        self.conv2 = conv(in_channels,in_channels,3,1)
        self.conv3 = conv(in_channels,in_channels,3,1)
        self.conv4 = conv(in_channels,in_channels,3,1)
        #self.convs2f = ResidualBlock(in_channels)
        #self.convf2s = ResidualBlock(feats =in_channels)
        #self.convf2f = SpectralTransform(in_channels, out_channels, stride)
        self.gated = gated
        #print(in_channels)
        if self.gated:
            self.gatelow = GateAttn(7,feats = 2*in_channels)
            self.gatehigh = GateAttn(3,feats = 2*in_channels)

        #self.gaussian_kernel = create_gaussian_kernel(5, 1,in_channels)
        self.gaussian_kernel = create_gaussian_kernel(3, 1,in_channels)
        #self.convlow = F.conv2d(out_xs, self.gaussian_kernel, groups= ,padding=5//2)
       # self.dwt = tw.DWTForward(J=1, wave='haar', mode='zero')
       # self.dwt_inverse = tw.DWTInverse(wave='haar', mode='zero')

    def forward(self, x):
        x_s, x_f = x
        #if self.gated:

        out_xs = self.convs2s(x_s)
        #print(x_f.size())
        out_xf = self.convs2f(x_f)
        #out_xfhigh_halfsize = F.pixel_shuffle(out_xfhigh,2)
       # out_xflow_halfsize = unpixel_shuffle(out_xflow,2)
       # out_xfhigh_halfsize = unpixel_shuffle(out_xfhigh,2)
        #print(out_xs.size())

        out_xslow = F.conv2d(out_xs, self.gaussian_kernel, groups=out_xs.shape[1] ,padding=1)
        out_xshigh = out_xs - out_xslow

        out_xslow = self.conv1(out_xslow)
        out_xshigh = self.conv2(out_xshigh)

        out_xflow = F.conv2d(out_xf, self.gaussian_kernel, groups=out_xf.shape[1] ,padding=1)
        out_xfhigh = out_xf - out_xflow

        out_xslow = self.conv3(out_xslow)
        out_xshigh = self.conv4(out_xshigh)


        #out_xslow, out_xshigh = self.dwt(out_xs)
        #print(out_xslow.size())
        #print(out_xshigh[0].shape)
        #LL = out_xslow  # 低频部分
       # HL, LH, HH = out_xshigh[0][:,:,0,:,:], out_xshigh[0][:,:,1,:,:], out_xshigh[0][:,:,2,:,:]  # 高频部分

       # HL = HL.squeeze(2)
      #  LH = LH.squeeze(2)
       # HH = HH.squeeze(2)
        #print(HL.size())
        #print(LH.size())
        #print(HH.size())

        #print(A[0])
        #print(A[1])
       # HL = out_xshigh[1]
       # HH = out_xshigh[2]
        #xs_high_freqs = torch.cat([HL, LH, HH], dim=1)
        #xs_high_freqs_half = F.pixel_shuffle(xs_high_freqs)
        #print(out_xslow.size())
        #print(out_xflow_halfsize.size())
        total_inputlow = torch.cat((out_xslow,out_xflow), dim=1)
        #print(total_inputlow.size())

        gates = torch.sigmoid(self.gatelow(total_inputlow))
        s_gate, f_gate = gates.chunk(2, dim=1)
        out_xslow = s_gate*out_xslow
        #out_xflow_halfsize = f_gate*out_xflow_halfsize
       # out_xflow = F.pixel_shuffle(out_xflow_halfsize,2)
        out_xflow = f_gate * out_xflow
        #print(xs_high_freqs.size())
        #print(out_xfhigh_halfsize.size())
        total_inputhigh = torch.cat((out_xshigh,out_xfhigh), dim=1)
        gates_high = torch.sigmoid(self.gatehigh(total_inputhigh))
        s_gatehigh, f_gatehigh = gates_high.chunk(2,dim=1)
        #xs_high_freqs = s_gatehigh*xs_high_freqs
        out_xshigh = s_gatehigh * out_xshigh
        #out_xfhigh_halfsize = f_gatehigh*out_xfhigh_halfsize
        #out_xfhigh = F.pixel_shuffle(out_xfhigh_halfsize,2)
        out_xfhigh = f_gatehigh * out_xfhigh
        out_xf = out_xfhigh+out_xflow
      #  LH,HL,HH =torch.chunk(xs_high_freqs, 3, dim=1)
       # LH = LH.unsqueeze(2)
       # HL = HL.unsqueeze(2)
       # HH = HH.unsqueeze(2)

        ##Yh_reconstructed = torch.cat((LH,HL,HH),dim=2)
        #print(Yh_reconstructed.size())
        #out_xs  = self.dwt_inverse((out_xslow,[Yh_reconstructed]))
        out_xs =out_xshigh+out_xslow

        #else:
            #f2s_gate, s2f_gate  = 1, 1

        #out_xs = self.convs2s(x_s) + self.convf2s(x_f) * f2s_gate
        #out_xf = self.convs2f(x_s) * s2f_gate + self.convf2f(x_f)
        return out_xs, out_xf



class FFC_ACT(nn.Module):
    def __init__(self, in_channels, out_channels,
                 kernel_size, stride=1, padding=1, dilation=1, bias=False, activation_layer=nn.ReLU,
                 padding_type='reflect'):
        super(FFC_ACT, self).__init__()
        self.ffc = FFC(in_channels, out_channels, kernel_size, stride, padding, dilation,
                       bias, padding_type=padding_type)
        self.act = nn.LeakyReLU(negative_slope=0.05, inplace=True)

    def forward(self,  x ):
        x_s, x_f = x
        x_s, x_f = self.ffc((x_s, x_f))
        x_s = self.act(x_s)
        x_f = self.act(x_f)
        return x_s, x_f


class FFCResnetBlock(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.conv1 = FFC_ACT(n_feat, n_feat, kernel_size=3, padding=1, dilation=1,
                                activation_layer=nn.LeakyReLU,
                                padding_type='reflect')
        self.conv2 = FFC_ACT(n_feat, n_feat, kernel_size=3, padding=1, dilation=1,
                                activation_layer=nn.LeakyReLU,
                                padding_type='reflect')
    def forward(self, x):
        x_s, x_f = x
        id_s, id_f = x_s, x_f
        x_s, x_f = self.conv1((x_s, x_f))
        x_s, x_f = self.conv2((x_s, x_f))
        x_s, x_f = id_s + x_s, id_f + x_f
        return x_s, x_f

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

class ORSNet(nn.Module):
    def __init__(self, n_feat, kernel_size, num_blk):
        super(ORSNet, self).__init__()

        self.orb1 = OriginalResolutionBlock(n_feat, kernel_size, num_blk)
        #self.orb2 = OriginalResolutionBlock(n_feat, kernel_size, num_blk)
        #self.orb3 = OriginalResolutionBlock(n_feat, kernel_size, num_blk)

    def forward(self, x):
        x_s,x_f = self.orb1((x,x))
        #x_s,x_f  = self.orb2((x_s,x_f))
        #x_s,x_f  = self.orb3((x_s,x_f))
        return torch.cat((x_s,x_f),dim=1)

class Trans_fre_low(nn.Module):
    def __init__(self, n_feat_high=48, n_feat_low=32, scale_feats=8, num_blk=2, kernel_size=3, bias=True):
        super(Trans_fre_low, self).__init__()
        self.shallow_feat = nn.Sequential(conv(16, 16, kernel_size, bias=bias),nn.LeakyReLU(0.2,inplace=True),conv(16,48,kernel_size,bias))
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
class abalationnofre(nn.Module):
    def __init__(self, nrb_low=5, nrb_high=3, num_high=3):
        super(abalationnofre, self).__init__()

        #self.lap_pyramid = Lap_Pyramid_Conv(num_high)
        trans_low = Trans_fre_low()
        #trans_high = Trans_high()
        self.trans_low = trans_low.cuda()
        #self.trans_high = trans_high.cuda()
        self.shallow_feature = conv(12,16,3,1)
        self.recon = conv(16,12,3,1)

        #self.a = torch.nn.Parameter(torch.tensor([1.0]))
        #self.b = torch.nn.Parameter(torch.tensor([1.0]))
        #self.c = torch.nn.Parameter(torch.tensor([1.0]))

    def forward(self, real_A_full):
        real_A_full,add_pixel = preprocess_tensor(real_A_full)
        real_A_full = unpixel_shuffle(real_A_full,2)
        real_A_full = self.shallow_feature(real_A_full)

        #pyr_A = self.lap_pyramid.pyramid_decom(img=real_A_full)
        fake_B_low = self.trans_low(real_A_full)
        #real_A_up = nn.functional.interpolate(pyr_A[-1], size=(pyr_A[-2].shape[2], pyr_A[-2].shape[3]))
        #fake_B_up = nn.functional.interpolate(fake_B_low, size=(pyr_A[-2].shape[2], pyr_A[-2].shape[3]))
       # fake_B_up = F.pixel_shuffle(fake_B_low, 2) #(c,4,h,w)
        #high_with_low = torch.cat([pyr_A[-2], fake_B_up], 1)#(c,20,h,w)
       # pyr_A_trans = self.trans_high(high_with_low, pyr_A, fake_B_low)
       # fake_B_full = self.lap_pyramid.pyramid_recons(pyr_A_trans,self.a,self.b,self.c)
        fake_B_full = self.recon(fake_B_low)
        fake_B_full = F.pixel_shuffle(fake_B_full,2)

        fake_B_full = postprocess_tensor(fake_B_full,add_pixel)

        return fake_B_full
if __name__ == '__main__':
    import os
    import torch
    from torchinfo import summary

    device = 'cuda'
    os.environ['CUDA_VISIBLE_DEVICES'] = '2'

    height, width = 240, 320

    x1 = torch.randn((1, 3, height, width)).to(device)
    model = abalation().to(device)

    # 计算模型参数数量
    params = sum(p.numel() for p in model.parameters())
    results = dict()
    results[f"runtime"] = []
    model.eval()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    with torch.no_grad():
        for _ in range(10):
            x_hdr = model(x1)
        for _ in range(100):
            start.record()
            x_hdr = model(x1)
            end.record()
            torch.cuda.synchronize()
            results[f"runtime"].append(start.elapsed_time(end))

    print(x1.shape)
    print("{:.3f}s".format(sum(results[f"runtime"]) / len(results[f"runtime"]) / 1000.))
    results["memory"] = torch.cuda.max_memory_allocated(torch.cuda.current_device()) / 1024**3
    print("Max Memory:{:.3f}[G]".format(results["memory"]))
    print(x_hdr.size())
    print("Height:{}->{}\nWidth:{}->{}\nParameters:{:.3f}M".format(height, x_hdr.shape[2], width, x_hdr.shape[3], params / (1024)**2))

    # 重新定义模型并计算FLOPs
    model = abalation().to(device)
    model_summary = summary(model, input_size=(1, 3, 240, 320))

    # 打印FLOPs
    flops = model_summary.total_mult_adds / 1e9  # 将 FLOPs 转换为 GFLOPs
    print(f"FLOPs: {flops:.3f} GFLOPs")
