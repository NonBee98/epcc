import torch
import torch.nn as nn
import torch.nn.functional as F
from .fastkan import FastKAN
from typing import *


from params import *
from utils import *

__all__ = ['KANCC']

class KANCC(FastKAN):
    def __init__(
        self,
        in_feature = 8,
        out_features=2,
        layers_hidden: List[int] = [10],
        grid_min: float = -2.,
        grid_max: float = 2.,
        num_grids: int = 8,
        use_base_update: bool = True,
        base_activation = F.silu,
        spline_weight_init_scale: float = 0.1,
    ) -> None:
        if PCCParams.edge_info:
            in_feature *= 2
        layers_hidden = [in_feature] + layers_hidden + [out_features]
        super().__init__(
            layers_hidden=layers_hidden,
            grid_min=grid_min,
            grid_max=grid_max,
            num_grids=num_grids,
            use_base_update=use_base_update,
            base_activation=base_activation,
            spline_weight_init_scale=spline_weight_init_scale,
        )

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        rg = x[..., 0:1]
        bg = x[..., 1:]
        ones = torch.ones_like(rg, dtype=rg.dtype, device=rg.device)
        out = torch.cat([rg, ones, bg], dim=-1)
        return out
    
    def inference(self, x):
        return self.forward(x)
