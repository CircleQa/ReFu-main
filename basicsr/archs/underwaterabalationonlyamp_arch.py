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

'''
class DualDWTUnit(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DualDWTUnit, self).__init__()
        # DWT分解层
        self.dwt = DWTForward(J=1, wave='haar', mode='zero')

        # 高频融合卷积（将3个子带合并）
        self.fuse_high = nn.Sequential(
            weight_norm(nn.Conv2d(in_channels*3, out_channels//2, 1)),
            nn.LeakyReLU(0.05, inplace=True)
        )

        # 低频处理分支
        self.process_low = nn.Sequential(
            weight_norm(nn.Conv2d(in_channels, out_channels//2, 1)),
            nn.LeakyReLU(0.05, inplace=True)
        )

        # 高频处理分支
        self.process_high = nn.Sequential(
            weight_norm(nn.Conv2d(out_channels//2, out_channels//2, 1)),
            nn.LeakyReLU(0.05, inplace=True)
        )

    def forward(self, x):
        # DWT分解
        ll, h = self.dwt(x)

        # 处理低频分量（保持原始水平分量处理方式）
        low_output = self.process_low(ll)

        # 处理高频分量（模拟垂直分量处理）
        hl, lh, hh = h[0].chunk(3, dim=2)
        hl = hl.squeeze(2)  # [B,C,1,H,W] -> [B,C,H,W]
        lh = lh.squeeze(2)
        hh = hh.squeeze(2)

        # 融合高频分量
        fused_high = torch.cat([hl, lh, hh], dim=1)
        high_output = self.fuse_high(fused_high)
        high_output = self.process_high(high_output)

        # 保持与原始傅里叶版本相同的双输出结构
        horizontal_output = high_output   # 模拟水平分量处理
        vertical_output = low_output    # 模拟垂直分量处理

        return horizontal_output, vertical_output
'''

class DualDWTUnit(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DualDWTUnit, self).__init__()
        # DWT分解层
        self.dwt = DWTForward(J=1, wave='haar', mode='zero')
        self.res_conv = weight_norm(nn.Conv2d(in_channels, out_channels//2, 1))
        '''
        # 低频FFT处理分支
        self.fft_amp_conv = nn.Sequential(
            weight_norm(nn.Conv2d(in_channels, out_channels//2, 1)),
            nn.LeakyReLU(0.05, inplace=True)
        )
        '''
        self.fft_phase_conv = nn.Sequential(
            weight_norm(nn.Conv2d(in_channels, out_channels//2, 1)),
            nn.LeakyReLU(0.05, inplace=True)
        )


        # self.amp_norm = nn.BatchNorm2d(out_channels//2)
        self.phase_norm = nn.BatchNorm2d(out_channels//2)
        nn.init.kaiming_normal_(self.fft_phase_conv[0].weight, mode='fan_out', nonlinearity='leaky_relu')
        # 高频融合卷积
        self.fuse_high = nn.Sequential(
            weight_norm(nn.Conv2d(in_channels*3, out_channels//2, 1)),
            nn.LeakyReLU(0.05, inplace=True)
        )
        # 低频融合卷积
        self.fuse_low = nn.Sequential(
            weight_norm(nn.Conv2d(in_channels, out_channels//2, 1)),
            nn.LeakyReLU(0.05, inplace=True)
        )
    def fft_process(self, x):
        if not x.is_cuda:
            x = x.cuda()
        x = x.to(torch.float32)

        # 检查并调整尺寸为偶数
        h, w = x.shape[-2:]
        pad_h = (2 - h % 2) if h % 2 != 0 else 0
        pad_w = (2 - w % 2) if w % 2 != 0 else 0
        x_padded = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
        # FFT变换
        fft = torch.fft.rfft2(x, norm='backward')
        # amp = torch.abs(fft) + 1e-8          # 振幅分量
        amp = torch.abs(fft).detach() + 1e-8
        phase = torch.angle(fft)
        # phase = torch.angle(fft).detach()      # 相位分量

        # 振幅处理分支
        # amp_feat = self.amp_norm(self.fft_amp_conv(amp))
        # 相位处理分支
        phase_feat = self.phase_norm(self.fft_phase_conv(phase))

        # 合并特征并逆变换
        #fused = amp_feat * torch.cos(phase_feat) + amp_feat * torch.sin(phase_feat)
        #return torch.fft.irfft2(fused, s=x.shape[-2:], norm='backward')

        # real = amp_feat * torch.cos(phase)
        # imag = amp_feat * torch.sin(phase)
        # fused = torch.complex(real, imag)

        real = amp * torch.cos(phase_feat)
        imag = amp * torch.sin(phase_feat)
        fused = torch.complex(real, imag)
        return torch.fft.irfft2(fused, s=x.shape[-2:], norm='backward')

    def forward(self, x):
        if not x.is_cuda:
            x = x.cuda()
        # DWT分解
        ll, h = self.dwt(x)
        ll = F.interpolate(ll, scale_factor=2, mode='bilinear', align_corners=False)  # 上采样恢复尺寸
        ll = ll.to(torch.float32)
        # 低频FFT处理
        ll_fft = self.fft_process(ll)
        ll_processed = self.res_conv(ll) + ll_fft
        # 高频处理
        hl, lh, hh = h[0].chunk(3, dim=2)
        hl = hl.squeeze(2)  # [B,C,1,H,W] -> [B,C,H,W]
        lh = lh.squeeze(2)
        hh = hh.squeeze(2)

        # 融合高频分量
        fused_high = torch.cat([hl, lh, hh], dim=1)
        final_high = self.fuse_high(fused_high)

        return ll_processed, final_high  # 保持输出结构不变



class SpectralTransform(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(SpectralTransform, self).__init__()
        self.conv1 = nn.Sequential(
            weight_norm(nn.Conv2d(in_channels, out_channels//2, 1)),
            nn.LeakyReLU(0.05, inplace=True)
        )
        # 使用DWT处理单元
        self.dwt_unit = DualDWTUnit(out_channels//2, out_channels)

        # 保持原始输出结构
        self.conv2 = weight_norm(nn.Conv2d(out_channels//2, out_channels, 1))
        self.conv3 = weight_norm(nn.Conv2d(out_channels//2, out_channels, 1))

    def forward(self, x):
        x = self.conv1(x)
        # 获取DWT处理后的双分量
        horizontal, vertical = self.dwt_unit(x)

        # 保持原始处理流程
        high = self.conv2(horizontal)  # 原水平分量对应高频
        low = self.conv3(vertical)     # 原垂直分量对应低频

        return high, low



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
        self.convs2f = SpectralTransform(in_channels, out_channels, stride)

        self.conv1 = conv(in_channels,in_channels,3,1)
        self.conv2 = conv(in_channels,in_channels,3,1)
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


    def _align_size(self, x, target_size):
        """将输入x的空间尺寸调整至target_size"""
        if x.shape[-2:] == target_size:
            return x
        return F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)


    def forward(self, x):
        x_s, x_f = x
        #if self.gated:

        out_xs = self.convs2s(x_s)
        #print(x_f.size())
        out_xfhigh,out_xflow = self.convs2f(x_f)
        #动态对齐
        target_size = out_xs.shape[-2:]

        #out_xflow = F.interpolate(out_xflow, scale_factor=2, mode='bilinear', align_corners=False)
        #out_xfhigh = F.interpolate(out_xfhigh, scale_factor=2, mode='bilinear', align_corners=False)
        out_xflow = self._align_size(out_xflow, target_size)
        out_xfhigh = self._align_size(out_xfhigh, target_size)
        out_xslow = F.conv2d(out_xs, self.gaussian_kernel, groups=out_xs.shape[1] ,padding=1)
        out_xshigh = out_xs - out_xslow

        out_xslow = self.conv1(out_xslow)
        out_xshigh = self.conv2(out_xshigh)


        out_xflow = self._align_size(out_xflow, out_xslow.shape[-2:])
        total_inputlow = torch.cat((out_xslow,out_xflow), dim=1)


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

        out_xshigh = s_gatehigh * out_xshigh

        out_xfhigh = f_gatehigh * out_xfhigh
        out_xf = out_xfhigh+out_xflow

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
    def __init__(self, n_feat_high=48, n_feat_low=32, scale_feats=8, num_blk=4, kernel_size=3, bias=True):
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
class abalation_onlyamp(nn.Module):
    def __init__(self, nrb_low=5, nrb_high=3, num_high=3):
        super(abalation_onlyamp, self).__init__()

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
    from torchinfo import summary
    import os
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.environ['CUDA_VISIBLE_DEVICES'] = '2'

    height, width = 224, 224
    x1 = torch.randn((1, 3, height, width)).to(device)
    model = abalation().to(device)

    # 计算模型参数数量
    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params / 1e6:.3f}M")

    # 使用 torchinfo 计算模型的详细信息，包括 FLOPs 和 MACs
    model_summary = summary(model, input_size=(1, 3, height, width), col_names=["input_size", "output_size", "num_params", "mult_adds"])

    # 打印模型摘要信息
    print(model_summary)

    # 打印 FLOPs 和 MACs
    flops = model_summary.total_mult_adds / 1e9  # 将 FLOPs 转换为 GFLOPs
    macs = model_summary.total_mult_adds  # MACs
    print(f"FLOPs: {flops:.3f} GFLOPs")
    print(f"MACs: {macs / 1e6:.3f} M")  # 将 MACs 转换为百万（M）级别

    # 模型推理时间和内存使用
    results = {"runtime": []}
    model.eval()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    with torch.no_grad():
        for _ in range(10):
            x_hdr = model(x1)  # 预热
        for _ in range(100):
            start.record()
            x_hdr = model(x1)
            end.record()
            torch.cuda.synchronize()
            results["runtime"].append(start.elapsed_time(end))

    avg_runtime = sum(results["runtime"]) / len(results["runtime"]) / 1000.0  # 平均推理时间（秒）
    max_memory = torch.cuda.max_memory_allocated(device) / 1024**3  # 最大显存使用（GB）

    print(f"Average Runtime: {avg_runtime:.3f}s")
    print(f"Max Memory: {max_memory:.3f} GB")
    print(f"Output Size: {x_hdr.size()}")
    print(f"Height: {height} -> {x_hdr.shape[2]}, Width: {width} -> {x_hdr.shape[3]}")