import kornia
import numpy as np
import torch

from models import *
from params import *
from utils import *

model = None

__all__ = ['ccc']


def _first_augmentation(img: torch.Tensor) -> torch.Tensor:
    """
        Parameters:
        img (torch.Tensor): Input image tensor with shape (..., C, H, W)
        """
    c = img.shape[-3]
    kernel = CCCParams.kernel.view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    soft_img = F.conv2d(img, kernel, padding=1, groups=c)
    soft_img = torch.clamp(soft_img, 0, None)
    return soft_img


def _second_augmentation(img: torch.Tensor) -> torch.Tensor:
    img = img.unsqueeze(0)
    img = img**4
    blured_img = F.avg_pool2d(img, (11, 11), stride=1, padding=11 // 2)
    blured_img = blured_img.squeeze(0)
    blured_img = blured_img**0.25
    blured_img = torch.clamp(blured_img, 0, None)
    return blured_img


def _third_augmentation(img: torch.Tensor) -> torch.Tensor:
    img = img.unsqueeze(0)
    blured_img1 = F.avg_pool2d(img**2, (3, 3), stride=1, padding=1)
    blured_img2 = F.avg_pool2d(img, (3, 3), stride=1, padding=1)**2
    blured_img = (blured_img1 - blured_img2)**0.5
    blured_img = torch.nan_to_num(blured_img, nan=0.0)
    blured_img = blured_img.squeeze(0)
    return blured_img


def _extract_features(img: np.ndarray) -> torch.Tensor:
    img = torch.from_numpy(img).float().permute(2, 0, 1)
    hist = compute_uv_histogram_torch(img,
                                      CCCParams.bin_num,
                                      CCCParams.boundary_value,
                                      channel_first=True)
    ret = torch.unsqueeze(hist, dim=0)
    if CCCParams.augmentation:
        augmented_img1 = _first_augmentation(img)
        augmented_hist1 = compute_uv_histogram_torch(
            augmented_img1,
            CCCParams.bin_num,
            CCCParams.boundary_value,
            channel_first=True).unsqueeze(0)
        augmented_img2 = _second_augmentation(img)
        augmented_hist2 = compute_uv_histogram_torch(
            augmented_img2,
            CCCParams.bin_num,
            CCCParams.boundary_value,
            channel_first=True).unsqueeze(0)
        augmented_img3 = _third_augmentation(img)
        augmented_hist3 = compute_uv_histogram_torch(
            augmented_img3,
            CCCParams.bin_num,
            CCCParams.boundary_value,
            channel_first=True).unsqueeze(0)
        ret = torch.cat(
            [ret, augmented_hist1, augmented_hist2, augmented_hist3], dim=0)
    ret = ret.unsqueeze(0)

    return ret


def ccc(img: np.ndarray, **kwargs) -> np.ndarray:
    assert "opt" in kwargs, "opt not found in kwargs"
    opt = kwargs["opt"]
    model_path = os.path.join(opt.checkpoint_path,
                              "ccc#{}".format(opt.dataset_name), 'best.ckpt')
    global model
    if model is None:
        model = CCC()
        load_ckpt(model, model_path)
        model.eval()
    img_feature = _extract_features(img)
    with torch.no_grad():
        pred_color = model.inference(img_feature)
    pred_color = pred_color.squeeze().numpy()
    return pred_color
