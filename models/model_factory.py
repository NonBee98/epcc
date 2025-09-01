from functools import partial

import torch

from dataloaders import *
from utils import *

from .ccc import *
from .custom import *
from .pcc import *
from .kancc import *
from .fc4 import *
from .meta import *
from .c4 import *
from .c5 import *


def load_model(model_name: str):
    model_name = model_name.split("#")[0]
    if model_name == 'pcc':
        model = PCC
        dataloader = PccDataset
        loss_function = angular_error_torch
    elif model_name == 'epcc':
        model = EPCC
        dataloader = EdgePCCdataset
        loss_function = angular_error_torch
    elif model_name == 'ccc':
        model = CCC
        dataloader = CCCDataset
        loss_function = ccc_loss
    elif model_name == 'ucc':
        model = UCC
        dataloader = CustomDataset
        loss_function = custom_loss
    elif model_name == 'custom_deformable':
        model = CustomDeformableModel
        dataloader = CustomDataset
        loss_function = custom_loss
    elif model_name == 'kancc':
        model = KANCC
        dataloader = PccDataset
        loss_function = angular_error_torch
    elif model_name == 'fc4':
        model = FC4
        dataloader = TorchDataset
        loss_function = angular_error_torch
    elif model_name == 'c4':
        model = C4
        dataloader = TorchDataset
        loss_function = c4_loss
    elif model_name == 'c5':
        model = C5
        dataloader = C5Dataset
        loss_function = c5_loss
    elif model_name == 'meta':
        model = MetaModel
        dataloader = MetaDataset
        loss_function = angular_error_torch
    else:
        raise (NotImplementedError(f"Model {model_name} not implemented"))

    return model, dataloader, loss_function
