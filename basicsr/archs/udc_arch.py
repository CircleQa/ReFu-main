import torch.nn as nn
import torch.nn.functional as F
import torch
import cv2
import numpy as np
#from module import DeepGuidedFilterConvGF
from basicsr.utils.registry import ARCH_REGISTRY
#from GuidedFilter_PyTorch.guided_filter_pytorch.guided_filter import FastGuidedFilter,GuidedFilter,ConvGuidedFilter
#from module import DeepGuidedFilter,DeepGuidedFilterConvGF
#from network_swinir import *
#import sparseconvnet as scn

class Lap_Pyramid_Bicubic(nn.Module):
    """

    """
    def __init__(self, num_high=3):
        super(Lap_Pyramid_Bicubic, self).__init__()

        self.interpolate_mode = 'bicubic'
        self.num_high = num_high

    def pyramid_decom(self, img):
        current = img
        pyr = []
        for i in range(self.num_high):
            down = nn.functional.interpolate(current, size=(current.shape[2] // 2, current.shape[3] // 2), mode=self.interpolate_mode, align_corners=True)
            up = nn.functional.interpolate(down, size=(current.shape[2], current.shape[3]), mode=self.interpolate_mode, align_corners=True)
            diff = current - up
            pyr.append(diff)
            current = down
        pyr.append(current)
        return pyr

    def pyramid_recons(self, pyr):
        image = pyr[-1]
        for level in reversed(pyr[:-1]):
            image = F.interpolate(image, size=(level.shape[2], level.shape[3]), mode=self.interpolate_mode, align_corners=True) + level
        return image

class Lap_Pyramid_Conv(nn.Module):
    def __init__(self, num_high=3):
        super(Lap_Pyramid_Conv, self).__init__()

        self.num_high = num_high
        self.kernel = self.gauss_kernel()
        #self.recon_upsample = DeepGuidedFilterConvGF()

    def gauss_kernel(self, device=torch.device('cuda'), channels=3):
        kernel = torch.tensor([[1., 4., 6., 4., 1],
                               [4., 16., 24., 16., 4.],
                               [6., 24., 36., 24., 6.],
                               [4., 16., 24., 16., 4.],
                               [1., 4., 6., 4., 1.]])
        kernel /= 256.
        kernel = kernel.repeat(channels, 1, 1, 1)
        kernel = kernel.to(device)
        return kernel

    def downsample(self, x):
        return F.interpolate(x, scale_factor=0.5, mode='bilinear', align_corners=False)
    #def recon_up(self,x,y):
    #    y = F.interpolate(y,scale_factor=0.5,mode='bilinear',align_corners=True)
    #    x_hr = F.interpolate(x,scale_factor=2,mode='bilinear',align_corners=True)
    #    up = self.recon_upsample(x,y,x_hr)
        return up
    def upsample(self, x):
        cc = torch.cat([x, torch.zeros(x.shape[0], x.shape[1], x.shape[2], x.shape[3], device=x.device)], dim=3)
        cc = cc.view(x.shape[0], x.shape[1], x.shape[2] * 2, x.shape[3])
        cc = cc.permute(0, 1, 3, 2)
        cc = torch.cat([cc, torch.zeros(x.shape[0], x.shape[1], x.shape[3], x.shape[2] * 2, device=x.device)], dim=3)
        cc = cc.view(x.shape[0], x.shape[1], x.shape[3] * 2, x.shape[2] * 2)
        x_up = cc.permute(0, 1, 3, 2)
        return self.conv_gauss(x_up, 4 * self.kernel)


    def conv_gauss(self, img, kernel):
        img = torch.nn.functional.pad(img, (2, 2, 2, 2), mode='reflect')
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

    def pyramid_recons(self, pyr):
        image = pyr[-1]
        for level in reversed(pyr[:-1]):
            up = self.upsample(image)
            #print(level)
            #print(level.size())
            #up = self.recon_up(image,level)
            if up.shape[2] != level.shape[2] or up.shape[3] != level.shape[3]:
                up = nn.functional.interpolate(up, size=(level.shape[2], level.shape[3]))
            image = up + level
        return image

class ResidualBlock(nn.Module):
    def __init__(self, in_features):
        super(ResidualBlock, self).__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_features, in_features, 3, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(in_features, in_features, 3, padding=1),

        )

    def forward(self, x):
        return x + self.block(x)

class Trans_low(nn.Module):
    def __init__(self, num_residual_blocks):
        super(Trans_low, self).__init__()

        model_1 = [nn.Conv2d(3, 16, 3, padding=1),
            nn.InstanceNorm2d(16),
            nn.LeakyReLU(),
            nn.Conv2d(16, 64, 3, padding=1),
            nn.LeakyReLU()]

        for _ in range(num_residual_blocks):
            model_1 += [ResidualBlock(64)]

        model = []
        model += [nn.Conv2d(64, 16, 3, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(16, 3, 3, padding=1)]
            #nn.LeakyReLU()]

        self.model_1 = nn.Sequential(*model_1)
        self.model = nn.Sequential(*model)
    def forward(self, x):
        #out = x + self.model(x)
        #out = torch.tanh(out)
        feature = self.model_1(x)
        out = x + self.model(feature)
        out = F.leaky_relu(out)
        return out,feature
#class spconv(nn.Module):
#    def
class Trans_high(nn.Module):
    def __init__(self, num_residual_blocks, num_high=3):
        super(Trans_high, self).__init__()

        self.num_high = num_high

        model_sec = [nn.Conv2d(19, 64, 3, padding=1),#由9改为6
            nn.LeakyReLU()]
        #model_sec = [nn.Conv2d(3, 64, 3, padding=1),#由9改为6
        #    nn.LeakyReLU()]
        for _ in range(num_residual_blocks):
            model_sec += [ResidualBlock(64)]
        model_sec_2 = []
        model_sec_2 += [nn.Conv2d(64, 3, 3, padding=1)
                  ]

        self.model_sec = nn.Sequential(*model_sec)
        self.model_sec_2 = nn.Sequential(*model_sec_2)


        model_third = [nn.Conv2d(19, 64, 3, padding=1),#由9改为6
            nn.LeakyReLU()]

        for _ in range(num_residual_blocks):
            model_third += [ResidualBlock(64)]
        model_third_2 = []
        model_third_2 += [nn.Conv2d(64, 3, 3, padding=1)
                  ]

        self.model_third = nn.Sequential(*model_third)
        self.model_third_2 = nn.Sequential(*model_third_2)

        model_fourth = [nn.Conv2d(19, 64, 3, padding=1),#由9改为6
            nn.LeakyReLU()]

        for _ in range(num_residual_blocks):
            model_fourth += [ResidualBlock(64)]
        #model_fourth_2 = []
        model_fourth += [nn.Conv2d(64, 3, 3, padding=1)
                  ]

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
        #feature_sec = self.model_sec(pyr_original[-2])
        feature_sec = self.model_sec(x)
        result_sec = self.model_sec_2(feature_sec)
        #result_sec =result_sec + pyr_original[-2]
        #result_sec = F.leaky_relu(result_sec, 0.2)

        feature_sec_up = F.pixel_shuffle(feature_sec,2)
        high = torch.cat([pyr_original[-3],feature_sec_up],dim=1)
        feature_third = self.model_third(high)
        result_third = self.model_third_2(feature_third)
        #result_third = result_third + pyr_original[-3]
        #result_third = F.leaky_relu(result_third, 0.2)

        feature_third_up = F.pixel_shuffle(feature_third,2)
        original = torch.cat([pyr_original[-4],feature_third_up],dim=1)
        result_fourth = self.model_fourth(original)
        #result_fourth = result_fourth + pyr_original[-4]
        #result_fourth = F.leaky_relu(result_fourth, 0.2)

        pyr_result.append(result_fourth)
        pyr_result.append(result_third)
        pyr_result.append(result_sec)
        '''
        for i in range(self.num_high):
            if i == 0 :
                latent = torch.cat([pyr_original[-2-i],mask],dim=1)
                self.trans_mask_block = getattr(self, 'trans_mask_block_{}'.format(str(i)))
                result_highfreq = self.trans_mask_block(latent)
                mask = result_highfreq
                setattr(self, 'result_highfreq_{}'.format(str(i)), result_highfreq)
            else:
                mask = F.pixel_shuffle(mask,2)
            #mask = self.up(mask,pyr_original[-2-i])
            #latent = nn.functional.interpolate(pyr_original[-2-i],size=(mask.shape[2],mask.shape[3]))
            #mask = self.up(mask,latent)
            #mask = nn.functional.interpolate(mask, size=(pyr_original[-2-i].shape[2], pyr_original[-2-i].shape[3]))
            #result_highfreq = torch.mul(pyr_original[-2-i], mask) + pyr_original[-2-i]
                latent = torch.cat([pyr_original[-2-i],mask],dim=1)
                self.trans_mask_block = getattr(self, 'trans_mask_block_{}'.format(str(i)))
                result_highfreq = self.trans_mask_block(latent)

            #result_highfreq = result_highfreq + latent

                mask = result_highfreq
                setattr(self, 'result_highfreq_{}'.format(str(i)), result_highfreq)

        for i in reversed(range(self.num_high)):
            result_highfreq = getattr(self, 'result_highfreq_{}'.format(str(i)))
            pyr_result.append(result_highfreq)
        '''
        '''
        mask_up = nn.functional.interpolate(mask, size=(pyr_original[-3].shape[2],pyr_original[-3].shape[3]))
        high_freq = torch.cat([pyr_original[-3],mask_up],1)
        high = self.model(high_freq)
        high_up = nn.functional.interpolate(mask, size=(pyr_original[-4].shape[2],pyr_original[-4].shape[3]))
        ori_freq = torch.cat([pyr_original[-4],high_up],1)
        enh_ = self.model(ori_freq)
        pyr_result.append(enh_)
        pyr_result.append(high)
        pyr_result.append(mask)
        '''
        pyr_result.append(fake_low)

        return pyr_result



@ARCH_REGISTRY.register()
class LPTN(nn.Module):
    def __init__(self, nrb_low=5, nrb_high=3, num_high=3):
        super(LPTN, self).__init__()

        self.lap_pyramid = Lap_Pyramid_Conv(num_high)
        trans_low = Trans_low(nrb_low)
        trans_high = Trans_high(nrb_high, num_high=num_high)
        self.trans_low = trans_low.cuda()
        self.trans_high = trans_high.cuda()
        #self.rgbnorm = RGBNormalization()
        #self.swb = SwinIR(upscale=1,img_size=(128,256),window_size=8,mlp_ratio=4)
        #self.up = DeepGuidedFilterConvGF()
        #self.swin = SwinTransformerBlock()
        #self.clahe = LearnableCLAHE()
    def forward(self, real_A_full):
        #print(real_A_full.size())
        #exit()
        pyr_A = self.lap_pyramid.pyramid_decom(img=real_A_full)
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
        fake_B_low ,low_feature= self.trans_low(pyr_A[-1])# 1,3,60,80
        latent = pyr_A[-1]
        fea_up = F.pixel_shuffle(low_feature, 2)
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
        high_with_low = torch.cat([pyr_A[-2], fea_up], 1)
        #print(high_with_low.size())
        pyr_A_trans = self.trans_high(high_with_low, pyr_A, fake_B_low)
        #pyr_A_test = []
        #pyr_A_test.append(pyr_A[-4])
        #pyr_A_test.append(pyr_A[-3])
        #pyr_A_test.append(pyr_A[-2])
        #pyr_A_test.append(fake_B_low)
        #print(pyr_A_trans[-2].shape)
        #print(pyr_A_trans[-3].shape)
        fake_B_full = self.lap_pyramid.pyramid_recons(pyr_A_trans)
        fake_B_full = fake_B_full+real_A_full
        fake_B_full = torch.clamp(fake_B_full,0,1)
        #print(fake_B_full.size())
        #print(fake_B_full)
        #exit()
        #fake_B_full = self.lap_pyramid.pyramid_recons(pyr_A_test)
        #print(fake_B_full.size())

        return fake_B_full

if __name__ == '__main__':
    import os
    from torchinfo import summary
    device='cuda'
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'

    height, width = 1024,2048

    x1 = torch.randn((1, 3, height, width)).to(device)
    #x2 = torch.randn((1, 3, height, width)).to(device)
    #x3 = torch.randn((1, 1, height, width)).to(device)
    model = LPTN().to(device)

    params = sum(map(lambda x: x.numel(), model.parameters()))
    results = dict()
    results[f"runtime"] = []
    model.eval()

    # x = torch.randn((1, 3, height, width)).cuda()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    with torch.no_grad():
        for _ in range(10):
            x_hdr,_,_= model(x1)
        for _ in range(100):
            start.record()
            x_hdr,_,_ = model(x1)
            end.record()
            torch.cuda.synchronize()
            results[f"runtime"].append(start.elapsed_time(end))
    print(x1.shape)

    print("{:.3f}s".format(sum(results[f"runtime"]) / len(results[f"runtime"]) / 1000.))
    results["memory"] = torch.cuda.max_memory_allocated(torch.cuda.current_device()) / 1024**3
    print("Max Memery:{:.3f}[G]".format(results["memory"]))
    print("Height:{}->{}\nWidth:{}->{}\nParameters:{:.3f}M".format(height, x_hdr.shape[2], width, x_hdr.shape[3], params /(1024)**2))

    model = LPTN().to(device)
    summary(model, input_size=(1,3, 1024, 2048))