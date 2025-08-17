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
import pytorch_wavelets as ptwt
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


class Lap_Pyramid_Conv(nn.Module):
    def __init__(self, num_high=3):
        super(Lap_Pyramid_Conv, self).__init__()

        self.num_high = num_high
        self.kernel = self.gauss_kernel()

    def gauss_kernel(self, device=torch.device('cuda'), channels=16):
        #kernel = torch.tensor([[1., 4., 6., 4., 1],
        #                       [4., 16., 24., 16., 4.],
         #                      [6., 24., 36., 24., 6.],
          #                     [4., 16., 24., 16., 4.],
            #                   [1., 4., 6., 4., 1.]])
        #kernel /= 256.
        '''
        kernel = torch.tensor([[[[1.96519161e-05, 2.39409349e-04, 1.07295826e-03, 1.76900911e-03,
  1.07295826e-03, 2.39409349e-04, 1.96519161e-05],
 [2.39409349e-04, 2.91660295e-03, 1.30713076e-02, 2.15509428e-02,
  1.30713076e-02, 2.91660295e-03, 2.39409349e-04],
 [1.07295826e-03, 1.30713076e-02, 5.85815363e-02, 9.65846250e-02,
  5.85815363e-02, 1.30713076e-02, 1.07295826e-03],
 [1.76900911e-03, 2.15509428e-02, 9.65846250e-02, 1.59241126e-01,
  9.65846250e-02, 2.15509428e-02, 1.76900911e-03],
 [1.07295826e-03, 1.30713076e-02, 5.85815363e-02, 9.65846250e-02,
  5.85815363e-02, 1.30713076e-02, 1.07295826e-03],
 [2.39409349e-04, 2.91660295e-03, 1.30713076e-02, 2.15509428e-02,
  1.30713076e-02, 2.91660295e-03, 2.39409349e-04],
 [1.96519161e-05, 2.39409349e-04, 1.07295826e-03, 1.76900911e-03,
  1.07295826e-03, 2.39409349e-04, 1.96519161e-05]]
]])
        '''
        kernel = torch.tensor([[[[0.10186806, 0.11543164, 0.10186806],
 [0.11543164, 0.13080118, 0.11543164],
 [0.10186806, 0.11543164, 0.10186806]]]])
        kernel = kernel.repeat(channels, 1, 1, 1)
        kernel = kernel.to(device)
        return kernel

    def downsample(self, x):
        return x[:, :, ::2, ::2]

    def upsample(self, x):
        cc = torch.cat([x, torch.zeros(x.shape[0], x.shape[1], x.shape[2], x.shape[3], device=x.device)], dim=3)
        cc = cc.view(x.shape[0], x.shape[1], x.shape[2] * 2, x.shape[3])
        cc = cc.permute(0, 1, 3, 2)
        cc = torch.cat([cc, torch.zeros(x.shape[0], x.shape[1], x.shape[3], x.shape[2] * 2, device=x.device)], dim=3)
        cc = cc.view(x.shape[0], x.shape[1], x.shape[3] * 2, x.shape[2] * 2)
        x_up = cc.permute(0, 1, 3, 2)
        return self.conv_gauss(x_up, 4 * self.kernel)

    def conv_gauss(self, img, kernel):
        #img = torch.nn.functional.pad(img, (2, 2, 2, 2), mode='reflect')
        img = torch.nn.functional.pad(img, (1, 1, 1, 1), mode='reflect')
        out = torch.nn.functional.conv2d(img, kernel, groups=img.shape[1])
        return out

    def pyramid_decom(self, img):
        current = img
        pyr = []
        for _ in range(self.num_high):
            filtered = self.conv_gauss(current, self.kernel)
            down = self.downsample(filtered)
            up = self.upsample(down)
            if up.shape[2] != current.shape[2] or up.shape[3] != current.shape[3]:
                up = nn.functional.interpolate(up, size=(current.shape[2], current.shape[3]))
            diff = current - up
            pyr.append(diff)
            current = down
        pyr.append(current)
        return pyr

    def pyramid_recons(self, pyr,a,b,c):
        image = pyr[-1]


        #up = self.upsample(image)
        up = self.upsample(image)
        #image = a * up + pyr[2]
        image =  up + pyr[2]
        #up = self.upsample(image)
        up = self.upsample(image)
        #image = b*up + pyr[1]
        image = up + pyr[1]
        #up = self.upsample(image)
        up = self.upsample(image)
        #image = c*up + pyr[0]
        image = up + pyr[0]
        return image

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

        horizontal_phase = self.conv_layer_phase_hor(horizontal_phase_ori)
        horizontal_phase = self.relu_phase_hor(horizontal_phase)
      #  horizontal_phase = self.conv_layer_phase_hor1(horizontal_phase)
        vertical_phase = self.conv_layer_phase_ver(vertical_phase_ori)
        vertical_phase = self.relu_phase_ver(vertical_phase)
      #  vertical_phase = self.conv_layer_phase_ver1(vertical_phase)

        # 重建复数分量
        #horizontal_phase = horizontal_phase + horizontal_phase_ori
        #vertical_phase = vertical_phase + vertical_phase_ori

        horizontal_ffted = torch.polar(horizontal_mag, horizontal_phase)
        vertical_ffted = torch.polar(vertical_mag, vertical_phase)

        # 进行傅里叶逆变换
        horizontal_output = torch.fft.irfft(horizontal_ffted, n=width, dim=(-1), norm=self.fft_norm)
        vertical_output = torch.fft.irfft(vertical_ffted, n=height, dim=(-2), norm=self.fft_norm)

        return torch.cat([horizontal_output, vertical_output], dim=1)




class SpectralTransform(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        # bn_layer not used
        super(SpectralTransform, self).__init__()
        self.stride = stride
        self.dwt = ptwt.DWTForward(J=1, wave='haar', mode='reflect')
        self.conv1 = nn.Sequential(
            weight_norm(nn.Conv2d(in_channels, out_channels //
                      2, kernel_size=1, groups=1, bias=False)),
            nn.LeakyReLU(negative_slope=0.05, inplace=True))
        self.fu = DualFourierUnit(
            out_channels // 2, out_channels // 2)
        self.conv2 = weight_norm(torch.nn.Conv2d(
            out_channels // 2, out_channels, kernel_size=1, groups=1, bias=False))

    def forward(self, x):
        x = self.conv1(x)
        output = self.fu(x)
        output = self.conv2(x + output)
        return output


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
    def __init__(self, feats):
        super(GateAttn, self).__init__()
        self.spatial_attention = nn.Conv2d(feats*2, 2, 1, 1, padding=0, groups=1, bias=False)
        self.spatial_attention_hor = nn.Conv2d(2, 2, kernel_size=(1,5), stride=1, padding=(0,2), groups=1, bias=False)
        self.spatial_attention_vert = nn.Conv2d(2, 2, kernel_size=(5,1), stride=1, padding=(2,0), groups=1, bias=False)

    def forward(self, x):
        h,w = x.size(2),x.size(3)
        attn = self.spatial_attention(x)
        attn = self.spatial_attention_hor(attn) + self.spatial_attention_vert(attn)
        return attn



class FFC(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=1,
                 dilation=1, bias=False, padding_type='reflect', gated=True):
        super(FFC, self).__init__()

        self.convs2s = ResidualBlock(in_channels)
        self.convs2f = SpectralTransform(in_channels, out_channels, stride)
        self.convs2s_high = ResidualBlock(in_channels*3)
        self.convs2f_high = SpectralTransform(in_channels*3, out_channels*3, stride)
        #self.convf2s = ResidualBlock(feats =in_channels)
        #self.convf2f = SpectralTransform(in_channels, out_channels, stride)
        self.gated = gated
        if self.gated:
            self.gate = GateAttn(feats = in_channels)
            self.gate_high = GateAttn(feats = in_channels*3)
        self.dwt = ptwt.DWTForward(J=1, wave='haar', mode='symmetric')
        self.idwt = ptwt.DWTInverse(wave='haar', mode='symmetric')

    def forward(self, x):
        x_s, x_f = x
        #if self.gated:
        #self.dwt = ptwt.DWTForward(J=1, wave='haar', mode='symmetric')
        #self.idwt = ptwt.DWTInverse(wave='haar', mode='symmetric')
        coeffs_s = self.dwt(x_s)
        ll_s, lh_s,hl_s,hh_s = coeffs_s[0], coeffs_s[1],coeffs_s[2],coeffs_s[3]
        high_s = torch.cat((lh_s,hl_s,hh_s),dim=1)


        #coeffs_f = self.dwt(x)
        #ll, high_freqs = coeffs[0], coeffs[1:]

        out_lls = self.convs2s(ll_s)
        out_llf = self.convs2f(ll_s)
        out_highs = self.convs2s_high(high_s)
        out_highf = self.convs2f_high(high_s)
        total_inputll = torch.cat((out_lls,out_llf), dim=1)
        gates = torch.sigmoid(self.gate(total_inputll))
        s_gate, f_gate = gates.chunk(2, dim=1)
        out_lls = s_gate*out_lls
        out_llf = f_gate*out_llf

        total_inputhigh = torch.cat((out_highs,out_highf), dim=1)
        gates = torch.sigmoid(self.gate_high(total_inputhigh))
        s_gatehigh, f_gatehigh = gates.chunk(2, dim=1)
        out_highs = s_gatehigh*out_highs
        out_highf = f_gatehigh*out_highf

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
        #self.conv2 = FFC_ACT(n_feat, n_feat, kernel_size=3, padding=1, dilation=1,
                               # activation_layer=nn.LeakyReLU,
                               # padding_type='reflect')
    def forward(self, x):
        x_s, x_f = x
        id_s, id_f = x_s, x_f
        x_s, x_f = self.conv1((x_s, x_f))
        #x_s, x_f = self.conv2((x_s, x_f))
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
    def __init__(self, n_feat_high=48, n_feat_low=32, scale_feats=8, num_blk=1, kernel_size=3, bias=True):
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
        x_beta = self.tail_beta(x_fre)
        #x_alpha = F.pixel_shuffle(x_alpha, 4)
        #x_beta = F.pixel_shuffle(x_beta, 4)
        x_fre = x * x_alpha + x_beta
        return x_fre
class Trans_high(nn.Module):
    def __init__(self, n_feat_high=48, n_feat_low=32, scale_feats=8, num_blk=2, kernel_size=3, bias=True):
        super(Trans_high, self).__init__()
        self.shallow_feat2 = nn.Sequential(conv(20, 24, kernel_size, bias=bias),nn.LeakyReLU(0.2,inplace=True),conv(24,48,kernel_size,bias))
        self.orsnet2 = ORSNet(n_feat_high, kernel_size, num_blk)
        self.tail_beta2 = conv(n_feat_high*2, 16, kernel_size, bias=bias)
        self.tail_alpha2 = conv(n_feat_high*2, 16, kernel_size, bias=bias)

        self.shallow_feat3 = nn.Sequential(conv(20, 24, kernel_size, bias=bias),nn.LeakyReLU(0.2,inplace=True),conv(24,48,kernel_size,bias))
        self.orsnet3 = ORSNet(n_feat_high, kernel_size, num_blk)
        self.tail_beta3 = conv(n_feat_high*2, 16, kernel_size, bias=bias)
        self.tail_alpha3 = conv(n_feat_high*2, 16, kernel_size, bias=bias)

        self.shallow_feat4 = nn.Sequential(conv(20, 24, kernel_size, bias=bias),nn.LeakyReLU(0.2,inplace=True),conv(24,48,kernel_size,bias))
        self.orsnet4 = ORSNet(n_feat_high, kernel_size, num_blk)
        self.tail_beta4 = conv(n_feat_high*2, 16, kernel_size, bias=bias)
        self.tail_alpha4 = conv(n_feat_high*2, 16, kernel_size, bias=bias)




    def forward(self, x, pyr_original, fake_low):

        pyr_result = []
        x_fre2 = self.shallow_feat2(x)
        x_fre2 = self.orsnet2(x_fre2)

        x_alpha2 = self.tail_alpha2(x_fre2)
        x_beta2 = self.tail_beta2(x_fre2)
        #x_alpha = F.pixel_shuffle(x_alpha, 4)
        #x_beta = F.pixel_shuffle(x_beta, 4)
        x_fre2 = pyr_original[2] * x_alpha2 + x_beta2
        #result_sec = result_sec + pyr_original[2]
       # result_sec = torch.clamp(result_sec,0,1)
        #x_fre2_up = nn.functional.interpolate(x_fre2, size=(pyr_original[1].shape[2], pyr_original[1].shape[3]))
        x_fre2_up = F.pixel_shuffle(x_fre2, 2) #(c,4,h,w)

        x_3 = torch.cat([pyr_original[1],x_fre2_up],dim=1) #64tongdao
        #print(feature_sec.size())
        #print(feature_sec_up.size())
        #print(high.size())
        x_fre3 = self.shallow_feat3(x_3)
        x_fre3 = self.orsnet3(x_fre3)

        x_alpha3 = self.tail_alpha3(x_fre3)
        x_beta3 = self.tail_beta3(x_fre3)
        #x_alpha = F.pixel_shuffle(x_alpha, 4)
        #x_beta = F.pixel_shuffle(x_beta, 4)
        x_fre3 = pyr_original[1] * x_alpha3 + x_beta3

        #x_fre3_up = nn.functional.interpolate(x_fre3, size=(pyr_original[0].shape[2], pyr_original[0].shape[3]))
        x_fre3_up = F.pixel_shuffle(x_fre3, 2) #(c,4,h,w)

        #result_third = result_third + pyr_original[1]
       # result_third = torch.clamp(result_third,0,1)
        x_4 = torch.cat([pyr_original[0],x_fre3_up],dim=1)
        x_fre4 = self.shallow_feat4(x_4)
        x_fre4 = self.orsnet4(x_fre4)

        x_alpha4 = self.tail_alpha4(x_fre4)
        x_beta4 = self.tail_beta4(x_fre4)
        #x_alpha = F.pixel_shuffle(x_alpha, 4)
        #x_beta = F.pixel_shuffle(x_beta, 4)
        x_fre4 = pyr_original[0] * x_alpha4 + x_beta4







        pyr_result.append(x_fre4)
        pyr_result.append(x_fre3)
        pyr_result.append(x_fre2)

        pyr_result.append(fake_low)

        return pyr_result

#@ARCH_REGISTRY.register()
#class abalation(nn.Module):
    def __init__(self, nrb_low=5, nrb_high=3, num_high=3):
        super(abalation, self).__init__()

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
    from torchinfo import summary
    device='cuda'
    os.environ['CUDA_VISIBLE_DEVICES'] = '3'

    height, width = 480,640

    x1 = torch.randn((1, 3, height, width)).to(device)
    #x2 = torch.randn((1, 3, height, width)).to(device)
    #x3 = torch.randn((1, 1, height, width)).to(device)
    model = LPTN_iccv().to(device)

    params = sum(map(lambda x: x.numel(), model.parameters()))
    results = dict()
    results[f"runtime"] = []
    model.eval()

    # x = torch.randn((1, 3, height, width)).cuda()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    with torch.no_grad():
        for _ in range(10):
            x_hdr= model(x1)
        for _ in range(100):
            start.record()
            x_hdr = model(x1)
            end.record()
            torch.cuda.synchronize()
            results[f"runtime"].append(start.elapsed_time(end))
    print(x1.shape)

    print("{:.3f}s".format(sum(results[f"runtime"]) / len(results[f"runtime"]) / 1000.))
    results["memory"] = torch.cuda.max_memory_allocated(torch.cuda.current_device()) / 1024**3
    print("Max Memery:{:.3f}[G]".format(results["memory"]))
    print(x_hdr.size())
    print("Height:{}->{}\nWidth:{}->{}\nParameters:{:.3f}M".format(height, x_hdr.shape[2], width, x_hdr.shape[3], params /(1024)**2))

    model = LPTN_iccv().to(device)
    summary(model, input_size=(1,3, 480,640))