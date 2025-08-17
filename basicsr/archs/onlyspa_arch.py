import torch.nn as nn
import torch.nn.functional as F
import torch
from torch.nn.utils import weight_norm
from basicsr.utils.registry import ARCH_REGISTRY

def unpixel_shuffle(feature, r: int = 1):
    b, c, h, w = feature.shape
    out_channel = c * (r ** 2)
    out_h = h // r
    if w % 2 != 0 :
        feature = F.interpolate(feature,size=(h,w+1))
        w = w+1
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
        distilled_c1, remaining_c1 = torch.split(out_c1, (self.distilled_channels, self.remaining_channels), dim=1)
        out_c2 = self.act(self.c2(remaining_c1))
        distilled_c2, remaining_c2 = torch.split(out_c2, (self.distilled_channels, self.remaining_channels), dim=1)
        out_c3 = self.act(self.c3(remaining_c2))
        out = torch.cat([distilled_c1, distilled_c2, out_c3], dim=1)
        out_fused = self.c5(out) + input
        return out_fused

class SpatialOnlyBlock(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.res_block = ResidualBlock(n_feat)
        self.conv = conv(n_feat, n_feat, 3)

    def forward(self, x):
        x = self.res_block(x)
        return self.conv(x) + x

class SpatialNetwork(nn.Module):
    def __init__(self, n_feat, num_blk=4):
        super(SpatialNetwork, self).__init__()
        modules_body = [SpatialOnlyBlock(n_feat) for _ in range(num_blk)]
        self.body = nn.Sequential(*modules_body)

    def forward(self, x):
        return self.body(x)

class TransSpatialOnly(nn.Module):
    def __init__(self, in_channels=16, n_feat=48, num_blk=4, kernel_size=3, bias=True):
        super(TransSpatialOnly, self).__init__()
        self.shallow_conv = nn.Sequential(
            conv(in_channels, n_feat//4, kernel_size, bias=bias),
            nn.LeakyReLU(0.05, inplace=True),
            conv(n_feat//4, n_feat, kernel_size, bias=bias)
        )
        self.spatial_net = SpatialNetwork(n_feat, num_blk)
        self.tail = conv(n_feat, in_channels, kernel_size, bias=bias)

    def forward(self, x):
        x = self.shallow_conv(x)
        x = self.spatial_net(x)
        return self.tail(x)

@ARCH_REGISTRY.register()
class AblationSpatialOnly(nn.Module):
    def __init__(self):
        super(AblationSpatialOnly, self).__init__()
        self.shallow_feature = conv(12, 16, 3, stride=1)
        self.trans_net = TransSpatialOnly()
        self.recon = conv(16, 12, 3, stride=1)

    def forward(self, real_A_full):
        real_A_full, add_pixel = preprocess_tensor(real_A_full)
        real_A_full = unpixel_shuffle(real_A_full, 2)
        feat = self.shallow_feature(real_A_full)
        feat = self.trans_net(feat)
        fake_B_full = self.recon(feat)
        fake_B_full = F.pixel_shuffle(fake_B_full, 2)
        return postprocess_tensor(fake_B_full, add_pixel)