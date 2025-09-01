import torch
import torch.nn as nn

from params import *
from utils import *
from torch.nn import init

from .common_blocks import *

__all__ = ['MetaModel']


class Encoder(nn.Module):

    def __init__(self, in_channels=2, out_channels=1):
        super(Encoder, self).__init__()
        self.layer1 = Conv(in_channels, in_channels, 3, 1, norm='bn')
        self.layer2 = nn.Sequential(nn.AvgPool2d(2),
                                    Conv(in_channels, 4, 3, 1))
        self.layer3 = nn.Sequential(nn.AvgPool2d(2), Conv(4,
                                                          8,
                                                          3,
                                                          1,
                                                          norm='bn'))
        self.layer4 = nn.Sequential(nn.AvgPool2d(2),
                                    Conv(8, 16, 3, 1, norm='bn'))
        self.layer5 = nn.Sequential(nn.AvgPool2d(2),
                                    Conv(16, 16, 3, 1, norm='bn'))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Linear(16, 16),
                                  nn.BatchNorm1d(16),
                                  nn.LeakyReLU(),
                                  nn.Linear(16, out_channels),
                                  nn.BatchNorm1d(out_channels))

    def forward(self, x):
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        x5 = self.layer5(x4)
        x = self.head(x5)
        x = 5 * torch.sigmoid(x)
        return x


class MetaModel(nn.Module):

    def __init__(self, in_channels=2, out_channels=1):
        super(MetaModel, self).__init__()
        self.encoder = Encoder(in_channels, out_channels)
        self.init_params()

    def valida_pixels(self, imgs):
        mask = torch.all(
            imgs > CommonParams.thresh_dark, dim=1, keepdim=True) & torch.all(
                imgs < CommonParams.thresh_saturation, dim=1, keepdim=True)
        mask = torch.repeat_interleave(mask, 3, dim=1)
        pixels = imgs[mask]
        return pixels

    def shades_of_gray(self, p: torch.Tensor,
                       imgs: torch.Tensor) -> torch.Tensor:
        b, c, h, w = imgs.shape
        imgs = imgs.reshape(b, c, -1)
        tmp = torch.ones_like(imgs, device=imgs.device,
                              dtype=imgs.dtype) * p.reshape(-1, 1, 1)
        imgs = imgs**tmp
        illum_est = imgs.mean(axis=-1)
        illum_est = illum_est**(1. / p)
        illum_est = illum_est / (illum_est[..., 1:2] + 1e-9)
        return illum_est

    def forward(self, inputs):
        features = inputs['input']
        imgs = inputs['extra_input']
        meta_params = self.encoder(features)
        pred = self.shades_of_gray(meta_params, imgs)
        return pred

    def get_meta_params(self, inputs):
        features = inputs['input']
        meta_params = self.encoder(features)
        return meta_params

    def inference(self, inputs):
        return self.forward(inputs)

    def init_params(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    init.constant_(m.bias, 0)
