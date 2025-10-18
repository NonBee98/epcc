"""
Unofficial implementation of paper
    Color constancy from a pure color view
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init

from params import *
from utils import *

__all__ = ["PCC", "EPCC"]

loss = nn.CrossEntropyLoss(reduction="mean")


def pcc_classification_loss(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return loss(output, target)


class PCC(nn.Module):

    def __init__(self, in_feature=8, neurons=8, out_features=2, layer_num=5):
        """
        The PCC model, i.e., Simple MLP net based on 5 hidden layers, with 2 linear layer,
         i.e., the first_layer and last_layer.
        """
        super(PCC, self).__init__()
        self.first_layer = nn.Sequential(nn.Linear(in_feature, neurons), nn.ReLU())
        self.hidden_layer = nn.ModuleList(
            [nn.Linear(neurons, neurons) for _ in range(layer_num)]
        )
        self.last_layer = nn.Linear(neurons, out_features)
        self.init_params()

    def forward(self, x):
        x = x.reshape(x.shape[0], -1)
        x = self.first_layer(x)

        for layer in self.hidden_layer:
            x = F.relu(layer(x))

        out = self.last_layer(x)
        rg = out[..., 0:1]
        bg = out[..., 1:]
        ones = torch.ones_like(rg, dtype=rg.dtype, device=rg.device)
        out = torch.cat([rg, ones, bg], dim=-1)

        return out

    def inference(self, x):
        return self.forward(x)

    def init_params(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.kaiming_uniform_(m.weight)
                if m.bias is not None:
                    init.constant_(m.bias, 0)


class EPCC(nn.Module):

    def __init__(self, in_feature=16, neurons=8, out_features=2, layer_num=5):
        """
        The PCC model, i.e., Simple MLP net based on 5 hidden layers, with 2 linear layer,
         i.e., the first_layer and last_layer.
        """
        super(EPCC, self).__init__()
        self.first_layer = nn.Sequential(nn.Linear(in_feature, neurons), nn.LeakyReLU())
        self.hidden_layer = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(neurons, neurons), nn.LeakyReLU())
                for _ in range(layer_num)
            ]
        )
        self.last_layer = nn.Linear(neurons, out_features)
        self.init_params()

    def forward(self, x):
        x = x.reshape(x.shape[0], -1)
        x = self.first_layer(x)

        for layer in self.hidden_layer:
            x = layer(x)

        out = self.last_layer(x)
        rg = out[..., 0:1]
        bg = out[..., 1:]
        ones = torch.ones_like(rg, dtype=rg.dtype, device=rg.device)
        out = torch.cat([rg, ones, bg], dim=-1)

        return out

    def inference(self, x):
        return self.forward(x)

    def init_params(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.kaiming_uniform_(m.weight, a=0.01)
                if m.bias is not None:
                    init.constant_(m.bias, 0)
