import kornia
import numpy as np
import torch

from models import *
from params import *
from utils import *

model = None

__all__ = ['ucc', 'custom_deformable']


def _extract_features(img: np.ndarray) -> torch.Tensor:
    img = torch.from_numpy(img).float()

    u_coord, v_coord = get_uv_coord(CustomParams.bin_num,
                                    range=CustomParams.boundary_value * 2)
    uv_map = torch.stack([u_coord, v_coord], dim=0)
    coords_map = (uv_map + CustomParams.boundary_value) / (
        2 * CustomParams.boundary_value)

    edge_img = kornia.filters.sobel(img.permute(
        2, 0, 1).unsqueeze(0)).squeeze().permute(1, 2, 0)

    hist = compute_uv_histogram_torch(
        img,
        bin_num=CustomParams.bin_num,
        boundary_value=CustomParams.boundary_value,
        channel_first=False)
    ret = hist.unsqueeze(0)

    if CustomParams.edge_info:
        egde_hist = compute_uv_histogram_torch(
            edge_img,
            bin_num=CustomParams.bin_num,
            boundary_value=CustomParams.boundary_value,
            channel_first=False)
        egde_hist = egde_hist.unsqueeze(0)
        ret = torch.cat([ret, egde_hist], dim=0)

    if CustomParams.coords_map:
        ret = torch.cat([ret, coords_map], dim=0)
    ret = ret.unsqueeze(0)
    return ret


def ucc(img: np.ndarray, **kwargs) -> np.ndarray:
    global model
    assert "opt" in kwargs, "opt not found in kwargs"
    opt = kwargs["opt"]
    if opt.ckpt is not None:
        model_path = opt.ckpt
    else:
        model_path = os.path.join(opt.checkpoint_path, opt.model_name,
                                  'best.ckpt')
    if model is None:
        model = UCC()
        load_ckpt(model, model_path)
        model.eval()
    img_feature = _extract_features(img)
    with torch.no_grad():
        pred_color = model.inference(img_feature)
    pred_color = pred_color.squeeze().numpy()
    return pred_color


def custom_deformable(img: np.ndarray, **kwargs) -> np.ndarray:
    global model
    assert "opt" in kwargs, "opt not found in kwargs"
    opt = kwargs["opt"]
    if opt.ckpt is not None:
        model_path = opt.ckpt
    else:
        model_path = os.path.join(opt.checkpoint_path, opt.model_name,
                                  'best.ckpt')
    if model is None:
        model = CustomDeformableModel()
        load_ckpt(model, model_path)
        model.eval()
    img_feature = _extract_features(img)
    with torch.no_grad():
        pred_color = model.inference(img_feature)
    pred_color = pred_color.squeeze().numpy()
    return pred_color
