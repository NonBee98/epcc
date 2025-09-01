"""
Unofficial implementation of paper
    Convolutional Color Constancy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch.nn import init
import kornia

from params import *
from utils import *

from .common_blocks import *

__all__ = ['CCC', 'ccc_loss']


def ccc_loss(probability_map: torch.Tensor, error_map: torch.Tensor):
    loss = probability_map * error_map
    loss = loss.sum()
    return loss


class Pyramid(nn.Module):

    def __init__(self, in_channels, out_channels, level, *args,
                 **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.level = level
        self.convs = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, 5, 1, 2, bias=False)
            for _ in range(level)
        ])

    def forward(self, x):
        outputs = []
        for i in range(self.level):
            b, c, h, w = x.shape
            outputs.append(self.convs[i](x))
            x = F.interpolate(x, size=(h // 2, w // 2), mode="bilinear")

        for i in range(self.level - 1, 0, -1):
            outputs[i - 1] += F.interpolate(outputs[i],
                                            size=outputs[i - 1].shape[-2:],
                                            mode='bilinear')

        return outputs[0]


class CCC(nn.Module):

    def __init__(self, in_channels=1, out_channels=1):
        super(CCC, self).__init__()
        u_coord, v_coord = get_uv_coord(CCCParams.bin_num,
                                        device='cpu',
                                        dtype=torch.float32,
                                        range=CCCParams.boundary_value * 2)
        u_coord = u_coord
        v_coord = v_coord
        uv_coords = torch.stack([u_coord, v_coord], dim=-1)
        self.rgb_map = log_uv_to_rgb_torch(uv_coords)  # h * w * 3
        self.rgb_map = self.rgb_map.reshape(-1, 3)
        if CCCParams.augmentation:
            in_channels += 3
        if CCCParams.edge_info:
            in_channels += 1
        self.model = Pyramid(in_channels, out_channels,
                             CCCParams.pyramid_level)
        self.init_params()

    def forward(self, x):
        h, w = x.shape[-2:]
        x = self.model(x)
        x = x.reshape(x.shape[0], -1)
        probability_map = F.softmax(x, dim=-1)
        probability_map = probability_map.reshape(-1, h, w)
        return probability_map

    def inference(self, x):
        self.rgb_map = self.rgb_map.to(x.device)
        probability_map = self.forward(x)
        b = probability_map.shape[0]
        probability_map = probability_map.reshape(b, -1)
        max_indexes = torch.argmax(probability_map, dim=-1)
        ret = self.rgb_map[max_indexes]
        return ret  # b * 3

    def init_params(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.xavier_normal_(m.weight)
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
