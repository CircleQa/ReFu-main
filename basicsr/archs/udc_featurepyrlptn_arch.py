import torch.nn as nn
import torch.nn.functional as F
import torch
import cv2
import numpy as np
#from module import DeepGuidedFilterConvGF
from basicsr.utils.registry import ARCH_REGISTRY

from torch.nn.utils import weight_norm
#from GuidedFilter_PyTorch.guided_filter_pytorch.guided_filter import FastGuidedFilter,GuidedFilter,ConvGuidedFilter
#from module import DeepGuidedFilter,DeepGuidedFilterConvGF
#from network_swinir import *
#import sparseconvnet as scn
def conv(in_channels, out_channels, kernel_size, bias=False, stride=1):
    return nn.Conv2d(
        in_channels, out_channels, kernel_size,
        padding=(kernel_size // 2), bias=bias, stride=stride)
def color_affine(rgb, trans_mat):
    c, h, w = rgb.shape
    rgb = rgb.permute(1, 2, 0)
    rgb_vec = torch.reshape(rgb, [-1, c, 1])
    trans_mat = trans_mat.permute(1, 2, 0)
    trans_mat = torch.reshape(trans_mat, [-1, c, c])
    restored = torch.bmm(trans_mat, rgb_vec)
    restored = restored.squeeze()
    restored = torch.reshape(restored, [h, w, c])
    restored = restored.permute(2, 0, 1)
    return restored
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
class ShareSepConv(nn.Module):
    "Gated Context Aggregation Network for Image Dehazing and Deraining, WACV, 2019"
    def __init__(self, kernel_size):
        super(ShareSepConv, self).__init__()
        assert kernel_size % 2 == 1, "kernel size should be odd"
        self.padding = (kernel_size - 1) // 2
        weight_tensor = torch.zeros(1, 1, kernel_size, kernel_size)
        weight_tensor[0, 0, (kernel_size - 1) // 2, (kernel_size - 1) // 2] = 1 # center = 1
        self.weight = nn.Parameter(weight_tensor)
        self.kernel_size = kernel_size

    def forward(self, x):
        inc = x.size(1)
        expand_weight = self.weight.expand(
            inc, 1, self.kernel_size, self.kernel_size
        ).contiguous()
        return F.conv2d(x, expand_weight, None, 1, self.padding, 1, inc)
class SmoothDilatedResidualBlock(nn.Module):
    def __init__(self, feats):
        super().__init__()
        self.pre_conv1 = ShareSepConv(1)
        self.pre_conv2 = ShareSepConv(3)
        self.pre_conv4 = ShareSepConv(7)
        self.pre_conv8 = ShareSepConv(15)

        self.conv1 = weight_norm(nn.Conv2d(feats, feats // 2, 3, 1, padding=1, dilation=1, bias=False,))
        self.conv2 = weight_norm(nn.Conv2d(feats, feats // 2, 3, 1, padding=2, dilation=2, groups=1, bias=False))
        self.conv4 = weight_norm(nn.Conv2d(feats, feats // 2, 3, 1, padding=4, dilation=4, groups=1, bias=False))
        self.conv8 = weight_norm(nn.Conv2d(feats, feats // 2, 3, 1, padding=8, dilation=8, groups=1, bias=False))
        self.conv = nn.Conv2d(feats * 2, feats, 3, 1, padding=1, bias=False)

    def forward(self, x):
        y1 = F.leaky_relu(self.conv1(self.pre_conv1(x)), 0.2)
        y2 = F.leaky_relu(self.conv2(self.pre_conv2(x)), 0.2)
        y4 = F.leaky_relu(self.conv4(self.pre_conv4(x)), 0.2)
        y8 = F.leaky_relu(self.conv8(self.pre_conv8(x)), 0.2)
        y = torch.cat((y1, y2, y4, y8), dim=1)
        y = self.conv(y) + x
        y = F.leaky_relu(y, 0.2)
        return y

class DownSample(nn.Module):
    def __init__(self, in_channels, s_factor):
        super(DownSample, self).__init__()
        self.down = nn.Sequential(nn.Upsample(scale_factor=0.5, mode='bilinear', align_corners=False),
                                  nn.Conv2d(in_channels, in_channels + s_factor, 1, stride=1, padding=0, bias=False))
    def forward(self, x):
        x = self.down(x)
        return x

class SkipUpSample(nn.Module):
    def __init__(self, in_channels, s_factor):
        super(SkipUpSample, self).__init__()
        self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                                nn.Conv2d(in_channels + s_factor, in_channels, 1, stride=1, padding=0, bias=False))
    def forward(self, x, y):
        x = self.up(x)
        #print(x.size())
        #print(y.size())
        #if x.shape[2] != y.shape[2] or x.shape[3] != y.shape[3]:
        #    y = nn.functional.interpolate(y,size=(x.shape[2],x.shape[3]))
        x = x + y
        return x


class Encoder(nn.Module):
    def __init__(self, n_feat, scale_unetfeats):
        super(Encoder, self).__init__()
        self.encoder_level1 = [SmoothDilatedResidualBlock(n_feat) for _ in range(2)]
        self.encoder_level2 = [SmoothDilatedResidualBlock(n_feat + scale_unetfeats) for _ in range(2)]
        self.encoder_level3 = [SmoothDilatedResidualBlock(n_feat + (scale_unetfeats * 2)) for _ in range(2)]

        self.encoder_level1 = nn.Sequential(*self.encoder_level1)
        self.encoder_level2 = nn.Sequential(*self.encoder_level2)
        self.encoder_level3 = nn.Sequential(*self.encoder_level3)

        self.down12 = DownSample(n_feat, scale_unetfeats)
        self.down23 = DownSample(n_feat + scale_unetfeats, scale_unetfeats)

    def forward(self, x):
        enc1 = self.encoder_level1(x)
        x = self.down12(enc1)
        enc2 = self.encoder_level2(x)
        x = self.down23(enc2)
        enc3 = self.encoder_level3(x)
        return [enc1, enc2, enc3]


class Decoder(nn.Module):
    def __init__(self, n_feat, scale_feats):
        super(Decoder, self).__init__()

        self.decoder_level1 = [SmoothDilatedResidualBlock(n_feat) for _ in range(2)]
        self.decoder_level2 = [SmoothDilatedResidualBlock(n_feat + scale_feats) for _ in range(2)]
        self.decoder_level3 = [SmoothDilatedResidualBlock(n_feat + (scale_feats * 2)) for _ in range(2)]

        self.decoder_level1 = nn.Sequential(*self.decoder_level1)
        self.decoder_level2 = nn.Sequential(*self.decoder_level2)
        self.decoder_level3 = nn.Sequential(*self.decoder_level3)

        self.skip_attn1 = SmoothDilatedResidualBlock(n_feat)
        self.skip_attn2 = SmoothDilatedResidualBlock(n_feat + scale_feats)

        self.up21 = SkipUpSample(n_feat, scale_feats)
        self.up32 = SkipUpSample(n_feat + scale_feats, scale_feats)

    def forward(self, outs):
        enc1, enc2, enc3 = outs
        dec3 = self.decoder_level3(enc3)
        x = self.up32(dec3, self.skip_attn2(enc2))
        dec2 = self.decoder_level2(x)
        x = self.up21(dec2, self.skip_attn1(enc1))
        dec1 = self.decoder_level1(x)
        return dec1

class DownSample_pyr(nn.Module):
    def __init__(self, in_channels):
        super(DownSample_pyr, self).__init__()
        self.down = nn.Sequential(nn.Upsample(scale_factor=0.5, mode='bilinear', align_corners=False),
                                  nn.Conv2d(in_channels, in_channels, 1, stride=1, padding=0, bias=False))

    def forward(self, x):
        x = self.down(x)
        return x

class UpSample_pyr(nn.Module):
    def __init__(self, in_channels):
        super(UpSample_pyr, self).__init__()
        self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                                nn.Conv2d(in_channels, in_channels, 1, stride=1, padding=0, bias=False))

    def forward(self, x):
        x = self.up(x)
        return x

class Lap_Pyramid_Conv(nn.Module):
    def __init__(self, sigma,num_high=3,channels=3):
        super(Lap_Pyramid_Conv, self).__init__()
        self.channels = channels
        #self.kernel_size = kernel_size
        #self.sigma = nn.Parameter(torch.ones(1,channels,1,1)).to(device=torch.device('cuda'))
        #self.sigma = sigma
        self.num_high = num_high
        #self.kernel = self.generate_gaussian_kernel(self.sigma)
        self.kernel = self.gauss_kernel()
       # self.down1 = DownSample_pyr(12)
       # self.down2 = DownSample_pyr(12)
       # self.down3 = DownSample_pyr(12)
       # self.up1 = UpSample_pyr(12)
       # self.up2 = UpSample_pyr(12)
       # self.up3 = UpSample_pyr(12)

        self.recon_up1 = UpSample_pyr(16)
        self.recon_up2 = UpSample_pyr(16)
        self.recon_up3 = UpSample_pyr(16)
        #self.low_kernel = self.gauss_low_kernel()
        #self.recon_upsample = DeepGuidedFilterConvGF()

    def gauss_kernel(self, device=torch.device('cuda'), channels=16):
        #kernel = torch.tensor([[1., 4., 6., 4., 1],
        #                       [4., 16., 24., 16., 4.],
         #                      [6., 24., 36., 24., 6.],
           #                    [4., 16., 24., 16., 4.],
            #                   [1., 4., 6., 4., 1.]])
        #kernel /= 256.
        #kernel = torch.tensor([[6.96247819e-08, 2.80886418e-05, 2.07548550e-04, 2.80886418e-05, 6.96247819e-08],
 #[2.80886418e-05, 1.13317669e-02, 8.37310610e-02, 1.13317669e-02, 2.80886418e-05],
 #[2.07548550e-04, 8.37310610e-02, 6.18693507e-01, 8.37310610e-02, 2.07548550e-04],
 #[2.80886418e-05, 1.13317669e-02, 8.37310610e-02, 1.13317669e-02, 2.80886418e-05],
 #[6.96247819e-08, 2.80886418e-05, 2.07548550e-04, 2.80886418e-05, 6.96247819e-08]])
        kernel = torch.tensor([[[[0.10186806, 0.11543164, 0.10186806],
 [0.11543164, 0.13080118, 0.11543164],
 [0.10186806, 0.11543164, 0.10186806]]]])
        print(kernel.size())
        kernel = kernel.repeat(channels, 1, 1, 1)
        kernel = kernel.to(device)
        #print(kernel.size())
        return kernel


    def downsample(self, x):
           x = F.interpolate(x, scale_factor=0.5, mode='bicubic', align_corners=True)
           x = torch.clamp(x,0,1)
           return x
    #def recon_up(self,x,y):
    #    y = F.interpolate(y,scale_factor=0.5,mode='bilinear',align_corners=True)
    #    x_hr = F.interpolate(x,scale_factor=2,mode='bilinear',align_corners=True)
    #    up = self.recon_upsample(x,y,x_hr)
        #return up
    '''
    def upsample(self, x):
        cc = torch.cat([x, torch.zeros(x.shape[0], x.shape[1], x.shape[2], x.shape[3], device=x.device)], dim=3)
        cc = cc.view(x.shape[0], x.shape[1], x.shape[2] * 2, x.shape[3])
        cc = cc.permute(0, 1, 3, 2)
        cc = torch.cat([cc, torch.zeros(x.shape[0], x.shape[1], x.shape[3], x.shape[2] * 2, device=x.device)], dim=3)
        cc = cc.view(x.shape[0], x.shape[1], x.shape[3] * 2, x.shape[2] * 2)
        x_up = cc.permute(0, 1, 3, 2)
        return self.conv_gauss(x_up, 4 * self.kernel)
    '''
    def upsample(self, x):
        x = F.interpolate(x, scale_factor=2, mode='bicubic', align_corners=True)
        x = torch.clamp(x,0,1)
        return x

    def conv_gauss(self, img,kernel):
        #self.kernel = self.generate_gaussian_kernel(self.sigma)
        img = torch.nn.functional.pad(img, (1, 1, 1, 1), mode='reflect')
        #img = torch.nn.functional.pad(img, (3, 3, 3, 3), mode='reflect')
        #print(img.size())
        #print(kernel.size())
        out = torch.nn.functional.conv2d(img, kernel,groups=img.shape[1])
        #print(out.size())
        return out

    def pyramid_decom(self, img):
    #def forward(self, img):
        current = img
        pyr = []
        #self.kernel = self.generate_gaussian_kernel(self.sigma)

        for _ in range(self.num_high):
            filtered = self.conv_gauss(current,self.kernel)
            down = self.downsample(filtered)
            up = self.upsample(down)
            if up.shape[2] != current.shape[2] or up.shape[3] != current.shape[3]:
                up = nn.functional.interpolate(up, size=(current.shape[2], current.shape[3]))
            diff = current - up
            pyr.append(diff)
            current = down

        #current = self.conv_low_gauss(current,self.low_kernel)
       # filtered = self.conv_gauss(current,self.kernel)
        #print(filtered.size())
     #   down = self.down1(filtered)
      #  up = self.up1(down)

      #  diff = current - up
      ##  current = down

    #    filtered = self.conv_gauss(current,self.kernel)
    #    down = self.down2(filtered)
     #   up = self.up2(down)

    #    diff = current - up
      #  pyr.append(diff)
       # current = down

       # filtered = self.conv_gauss(current,self.kernel)
       # down = self.down3(filtered)
     #   up = self.up3(down)

      #  diff = current - up
     #   pyr.append(diff)
      #  current = down



        pyr.append(current)
        return pyr
    #def recon_upsample(self,x):
    def pyramid_recons(self, pyr,a,b,c):
        image = pyr[-1]

        #num_layers = 4
        #weights = [i / num_layers for i in range(1, num_layers)]
        #print(weights)

        #for i in range(2,-1,-1):
            #print(i)
            #up = self.upsample(image)
            #weighted_level = pyr[i] * weights[i]
            #image = up + weighted_level
        #up = self.upsample(image)
        up = self.recon_up1(image)
        image = a * up + pyr[2]
        #up = self.upsample(image)
        up = self.recon_up2(image)
        image = b*up + pyr[1]
        #up = self.upsample(image)
        up = self.recon_up3(image)
        image = c*up + pyr[0]



        #for level in reversed(pyr[:-1]):
           # up = self.upsample(image)
            #print(level)
            #print(level.size())
            #up = self.recon_up(image,level)
           # if up.shape[2] != level.shape[2] or up.shape[3] != level.shape[3]:
            #    up = nn.functional.interpolate(up, size=(level.shape[2], level.shape[3]))
           # image = up + level
        return image

class ResidualBlock(nn.Module):
    def __init__(self, in_features):
        super(ResidualBlock, self).__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_features, in_features, 3, padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(in_features, in_features, 3, padding=1),

        )

    def forward(self, x):
        return x + self.block(x)

class Trans_low(nn.Module):
    def __init__(self, num_residual_blocks):
        super(Trans_low, self).__init__()

        model_1 = [nn.Conv2d(16, 32, 3, padding=1),
            nn.InstanceNorm2d(32),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True)]

        for _ in range(num_residual_blocks):
            #model_1 += [ResidualBlock(64)]
            model_1 += [SmoothDilatedResidualBlock(64)]

        model = []
        model += [nn.Conv2d(64, 32, 3, padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(32, 32, 3, padding=1)]
            #nn.LeakyReLU()]

        self.model_1 = nn.Sequential(*model_1)
        self.model = nn.Sequential(*model)
    def forward(self, x):
        #out = x + self.model(x)
        #out = torch.tanh(out)
        feature = self.model_1(x)
        out = self.model(feature)
        out = F.leaky_relu(out)
        weight1 = out[:,0:16,:,:]
        weight2 = out[:,16:32,:,:]
        out = weight1 * x + weight2
        return out,feature
#class spconv(nn.Module):
#    def
class Trans_high(nn.Module):
    def __init__(self, num_residual_blocks, num_high=3):
        super(Trans_high, self).__init__()

        self.num_high = num_high

        model_sec = [nn.Conv2d(20, 64, 3, padding=1),#由9改为6
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(64, 128, 3, padding=1),#由9改为6
            nn.LeakyReLU(negative_slope=0.2, inplace=True)]

        for _ in range(num_residual_blocks):
            #model_sec += [ResidualBlock(128)]
            model_sec += [SmoothDilatedResidualBlock(128)]
        model_sec_2 = []
        model_sec_2 += [nn.Conv2d(128,64, 3, padding=1),
                         nn.LeakyReLU(negative_slope=0.2, inplace=True),
                         nn.Conv2d(64,32, 3, padding=1),
                  ]

        self.model_sec = nn.Sequential(*model_sec)
        self.model_sec_2 = nn.Sequential(*model_sec_2)


        model_third =[nn.Conv2d(20, 64, 3, padding=1),#由9改为6
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(64, 128, 3, padding=1),#由9改为6
            nn.LeakyReLU(negative_slope=0.2, inplace=True)]

        for _ in range(num_residual_blocks):
            #model_third += [ResidualBlock(128)]
            model_third += [SmoothDilatedResidualBlock(128)]
        model_third_2 = []
        model_third_2 += [nn.Conv2d(128,64, 3, padding=1),
                         nn.LeakyReLU(negative_slope=0.2, inplace=True),
                         nn.Conv2d(64,32, 3, padding=1),]

        self.model_third = nn.Sequential(*model_third)
        self.model_third_2 = nn.Sequential(*model_third_2)

        model_fourth = [nn.Conv2d(20, 64, 3, padding=1),#由9改为6
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(64, 128, 3, padding=1),#由9改为6
            nn.LeakyReLU(negative_slope=0.2, inplace=True)
            ]

        for _ in range(num_residual_blocks):
            #model_fourth += [ResidualBlock(128)]
            model_fourth += [SmoothDilatedResidualBlock(128)]
        #model_fourth_2 = []
        model_fourth += [
                         nn.Conv2d(128,64, 3, padding=1),
                         nn.LeakyReLU(negative_slope=0.2, inplace=True),
                         nn.Conv2d(64,32, 3, padding=1),]


        self.model_fourth = nn.Sequential(*model_fourth)
        #self.model_fourth_2 = nn.Sequential(*model_fourth_2)
        '''
        for i in range(self.num_high):
            trans_mask_block = nn.Sequential(
                nn.Conv2d(6, 16, 1),
                nn.LeakyReLU(),
                nn.Conv2d(16, 3, 1)
                )
            setattr(self, 'trans_mask_block_{}'.format(str(i)), trans_mask_block)
        '''
        #self.up = DeepGuidedFilterConvGF()
    def forward(self, x, pyr_original, fake_low):

        pyr_result = []
        feature_sec = self.model_sec(x)
        weight_sec = self.model_sec_2(feature_sec)
        weight_sec_1 = weight_sec[:,0:16,:,:]
        weight_sec_2 = weight_sec[:,16:32,:,:]
        result_sec = weight_sec_1 * pyr_original[2] + weight_sec_2
        #result_sec = result_sec + pyr_original[2]
       # result_sec = torch.clamp(result_sec,0,1)

        feature_sec_up = F.pixel_shuffle(result_sec,2)
        if feature_sec_up.shape[2] != pyr_original[-3].shape[2] or feature_sec_up.shape[3] != pyr_original[-3].shape[3]:
                feature_sec_up = nn.functional.interpolate(feature_sec_up, size=(pyr_original[-3].shape[2], pyr_original[-3].shape[3]))
        high = torch.cat([pyr_original[1],feature_sec_up],dim=1) #64tongdao
        #print(feature_sec.size())
        #print(feature_sec_up.size())
        #print(high.size())
        feature_third = self.model_third(high)
        weight_third = self.model_third_2(feature_third)
        weight_third_1 = weight_third[:,0:16,:,:]
        weight_third_2 = weight_third[:,16:32,:,:]
        result_third = weight_third_1 * pyr_original[1] + weight_third_2
        #result_third = result_third + pyr_original[1]
       # result_third = torch.clamp(result_third,0,1)



        feature_third_up = F.pixel_shuffle(result_third,2)
        if feature_third_up.shape[2] != pyr_original[-4].shape[2] or feature_third_up.shape[3] != pyr_original[-4].shape[3]:
                feature_third_up = nn.functional.interpolate(feature_third_up, size=(pyr_original[-4].shape[2], pyr_original[-4].shape[3]))
        original = torch.cat([pyr_original[0],feature_third_up],dim=1)
        weight_fourth = self.model_fourth(original)
        weight_fourth_1 = weight_fourth[:,0:16,:,:]
        weight_fourth_2 = weight_fourth[:,16:32,:,:]
        result_fourth = weight_fourth_1 * pyr_original[0] + weight_fourth_2
        #result_fourth = result_fourth + pyr_original[0]
       # result_fourth = torch.clamp(result_fourth,0,1)


        pyr_result.append(result_fourth)
        pyr_result.append(result_third)
        pyr_result.append(result_sec)

        pyr_result.append(fake_low)

        return pyr_result,result_sec,result_third,result_fourth


class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction_ratio, 1, bias=False),
            nn.LeakyReLU(0.2,inplace=True),
            nn.Conv2d(in_channels // reduction_ratio, in_channels, 1, bias=False)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)

class ResidualChannelAttentionBlock(nn.Module):
    def __init__(self, in_channels, reduction_ratio=4):
        super(ResidualChannelAttentionBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False)
        self.relu = nn.LeakyReLU(0.2,inplace=True)
        self.conv2 = nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False)

        self.channel_attention = ChannelAttention(in_channels, reduction_ratio)

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)

        out = self.channel_attention(out) * out
        out += residual

        return out
    
def preprocess_tensor(tensor, multiple=16):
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
@ARCH_REGISTRY.register()
class LPTN_truefeaturepyr(nn.Module):
    def __init__(self, nrb_low=5, nrb_high=3, num_high=2,n_feat_high=96, n_feat_low=32, scale_feats=8, num_blk=2, kernel_size=3, bias=True):
        super(LPTN_truefeaturepyr, self).__init__()

        #self.sigma = nn.Parameter(torch.ones(1,3,1,1)).to(device=torch.device('cuda'))


        self.lap_pyramid = Lap_Pyramid_Conv(num_high)
        trans_low = Trans_low(nrb_low)
        trans_high = Trans_high(nrb_high, num_high=num_high)
        self.trans_low = trans_low.cuda()
        self.trans_high = trans_high.cuda()
        self.shallow_feature  = conv(12,16,3,1)

        self.shallow_sub = nn.Sequential(conv(3, n_feat_low, kernel_size, bias=bias), SmoothDilatedResidualBlock(n_feat_low))
        self.encoder_sub = Encoder(n_feat_low, 8)
        self.decoder_sub = Decoder(n_feat_low, 8)
        self.tail_sub = conv(n_feat_low, 12, kernel_size, bias=bias)

        self.recon_conv = conv(16,12,3,1)
# 定义四个深度学习参数，初始值都设为1
        self.a = torch.nn.Parameter(torch.tensor([1.0]))
        self.b = torch.nn.Parameter(torch.tensor([1.0]))
        self.c = torch.nn.Parameter(torch.tensor([1.0]))
        #self.d = torch.nn.Parameter(torch.tensor([1.0]))



        #self.rcab = ResidualChannelAttentionBlock(16)


        #self.up = DeepGuidedFilterConvGF()
        #self.swin = SwinTransformerBlock()
        #self.clahe = LearnableCLAHE()
    def forward(self, real_A_full):
        #print(real_A_full.size())
        #exit()

        real_A_full_down,add_pixel = preprocess_tensor(real_A_full)
       # print(real_A_full.size())
       # print(real_A_full_down.size())
        
        x = real_A_full
        real_A_full_down_unshuffle = unpixel_shuffle(real_A_full_down,2)
        #print(real_A_full_down_unshuffle.size())
        #real_A_full_down_unshuffle_pre = preprocess_tensor(real_A_full_down_unshuffle)
        #print(real_A_full_down_unshuffle_pre.size())
        
        real_A_full_down_fea = self.shallow_feature(real_A_full_down_unshuffle)
        #real_A_full_down = self.rcab(real_A_full_down)

        #real_A_full = unpixel_shuffle(real_A_full,2)

        #real_A_full = unpixel_shuffle(real_A_full,2)
        pyr_A = self.lap_pyramid.pyramid_decom(real_A_full_down_fea)
        #print(self.sigma)

        #print(pyr_A[0].shape)
        #print(pyr_A[1].shape)
        #print(pyr_A[2].shape)
        #print(pyr_A[3].shape)
        #print(pyr_A[4].shape)
        #exit()
        #print(pyr_A[-1].size()) 2k (128,256)
        #exit()
        #latent = self.rgbnorm(pyr_A[-1])
        #latent = self.trans_low(pyr_A[-1])
        #latent = self.swb(pyr_A[-1])
        #print(latent.size())
        #print(latent.size())
        #fake_B_low = self.clahe(latent)
        fake_B_low ,low_feature= self.trans_low(pyr_A[3])# 1,3,60,80

        fea_up = F.pixel_shuffle(fake_B_low, 2)
        #fake_B_low = self.trans_low(latent)
        #fake_B_low = self.rgbnorm(latent)
        #fake_B_low = self.swb(latent)
        #fake_B_low = self.swin(latent)
        #fake_B_low = latent
        #fake_A_down = nn.functional.interpolate(pyr_A[-2],size=(pyr_A[-1].shape[2], pyr_A[-1].shape[3]))
        #B = self.up(fake_B_low,fake_A_down)
        #real_A_up = nn.functional.interpolate(pyr_A[-1], size=(pyr_A[-2].shape[2], pyr_A[-2].shape[3]))
        #print(fake_B_low.size())
        #fake_B_up = nn.functional.interpolate(fake_B_low, size=(pyr_A[-2].shape[2], pyr_A[-2].shape[3]))
        #fake_B_up = self.up(fake_B_low,pyr_A[-2])
        #fake_B_up = self.up(fake_B_low,pyr_A[-2])
        #high_with_low = torch.cat([pyr_A[-2], real_A_up, fake_B_up], 1)
        if fea_up.shape[2] != pyr_A[2].shape[2] or fea_up.shape[3] != pyr_A[2].shape[3]:
                fea_up = nn.functional.interpolate(fea_up, size=(pyr_A[2].shape[2], pyr_A[2].shape[3]))
        high_with_low = torch.cat([pyr_A[2], fea_up], 1)
        #print(high_with_low.size())
        pyr_A_trans,low_freq,mid_freq,high_freq = self.trans_high(high_with_low, pyr_A, fake_B_low)
        #pyr_A_test = []
        #pyr_A_test.append(pyr_A[-4])
        #pyr_A_test.append(pyr_A[-3])
        #pyr_A_test.append(pyr_A[-2])
        #pyr_A_test.append(fake_B_low)
        #print(pyr_A_trans[-2].shape)
        #print(pyr_A_trans[-3].shape)
        fake_B_full = self.lap_pyramid.pyramid_recons(pyr_A_trans,self.a,self.b,self.c)
        #print(self.a)

        fake_B_full = fake_B_full+real_A_full_down_fea
        fake_B_full = torch.clamp(fake_B_full,0,1)
        fake_B_full = self.recon_conv(fake_B_full)
        #fake_B_full = postprocess_tensor(fake_B_full,add_pixel)
        fake_B_full = F.pixel_shuffle(fake_B_full,2)
        fake_B_full = postprocess_tensor(fake_B_full,add_pixel)
        fake_B_full = torch.clamp(fake_B_full,0,1)
        #fake_B_full = postprocess_tensor(fake_B_full,real_A_full.size())
        #print(fake_B_full)
        #exit()
        #fake_B_full = self.lap_pyramid.pyramid_recons(pyr_A_test)
        #print(fake_B_full.size())
        #gray_img = gaussian_gray_conversion(real_A_full)
        #gray_img = torch.cat([gray_img,gray_img,gray_img],dim=1)
        #pyr_gray = self.lap_pyramid.pyramid_decom(gray_img)
        #gray_low ,gray_low_fea = self.trans_low(pyr_gray[-1])
        #gray_fea_up = F.pixel_shuffle(gray_low_fea,2)
        #latent_gray = torch.cat([pyr_gray[-2],gray_fea_up],dim=1)
        #pyr_gray_trans,gray_low_freq,gray_mid_freq,gray_high_freq = self.trans_high(latent_gray,pyr_gray,gray_low)
       # gray_out = self.lap_pyramid.pyramid_recons(pyr_gray_trans)
        #gray_out = gray_out+gray_img
        #gray_out = torch.clamp(gray_out,0,1)
        #if x.shape[2] %2 != 0:
            #x = nn.functional.interpolate(x,size=(x.shape[2]+1,x.shape[3]))
        #if x.shape[3] %2 != 0:
            #x = nn.functional.interpolate(x,size=(x.shape[2],x.shape[3]+1))
        x_pre,add_pixel_cr = preprocess_tensor(x)
        x_low = F.interpolate(x_pre, scale_factor=0.25, mode="bilinear", align_corners=True)
        #print(x_low.size())
        #if x_low.shape[2]%2 != 0:
        #    x_low = nn.functional.interpolate(x_low,size=(x_low.shape[2]+1,x_low.shape[3]))
       # if x_low.shape[3] %2 != 0:
         #   x_low = nn.functional.interpolate(x_low,size=(x_low.shape[2],x_low.shape[3]+1))
        #print(x_low.size())
        _, _, h, w = x_low.shape
        x_low = self.shallow_sub(x_low)
        x_low = self.encoder_sub(x_low)
        x_low = self.decoder_sub(x_low)
        x_low = self.tail_sub(x_low)
        x_low = F.interpolate(x_low, scale_factor=4, mode="bilinear", align_corners=True)
        x_low = postprocess_tensor(x_low,add_pixel_cr)
        gamma, delta = torch.split(x_low, 9, dim=1)
        #gamma = postprocess_tensor(gamma,add_pixel_cr)
        #delta = postprocess_tensor(delta,add_pixel_cr)
        out_final = []
        #print("____")
        #print(fake_B_full.size())
        #print(gamma.size())
       # print(add_pixel_cr)
        for i, data in enumerate(zip(fake_B_full, gamma)):
            out_final.append(color_affine(data[0], data[1]))
        out_final = torch.stack(out_final, dim=0) + delta
        #out_final = postprocess_tensor(out_final,real_A_full.size())
        #print(out_final.size())

        #out_final = nn.functional.interpolate(out_final, size=(real_A_full.shape[2], real_A_full.shape[3]))
        #return fake_B_full,low_freq,mid_freq,high_freq,gray_low_freq,gray_mid_freq,gray_high_freq
        #return fake_B_full
        return out_final,_,_,_,_

if __name__ == '__main__':
    import os
    from torchinfo import summary
    device='cuda'
    os.environ['CUDA_VISIBLE_DEVICES'] = '3'

    height, width = 1024,2048

    x1 = torch.randn((1, 3, height, width)).to(device)
    #x2 = torch.randn((1, 3, height, width)).to(device)
    #x3 = torch.randn((1, 1, height, width)).to(device)
    model = LPTN_12channel_pixel().to(device)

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

    model = LPTN_12channel_pixel().to(device)
    summary(model, input_size=(1,3, 1024, 2048))