import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def pil_to_tensor_01(pic: Image.Image) -> torch.Tensor:
    """Convert a PIL Image to a float32 [3, H, W] tensor in [0, 1] without torch.from_numpy."""
    if not isinstance(pic, Image.Image):
        raise TypeError(f"Expected PIL.Image.Image, got {type(pic)}")
    rgb = pic.convert("RGB")
    w, h = rgb.size
    raw = rgb.tobytes()
    buf = torch.ByteStorage.from_buffer(raw)
    t = torch.ByteTensor(buf).view(h, w, 3).permute(2, 0, 1).contiguous()
    return t.to(dtype=torch.float32).div_(255.0)


def tensor_to_np(t: torch.Tensor, dtype=np.float64) -> np.ndarray:
    """Safely convert a PyTorch Tensor to a NumPy ndarray without Tensor.numpy()."""
    return np.asarray(t.detach().cpu().tolist(), dtype=dtype)


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    """Convert a [3, H, W] (or [1, 3, H, W]) float tensor in [0, 1] to a PIL RGB Image."""
    if t.dim() == 4:
        t = t[0]
    t_u8 = t.detach().cpu().clamp(0.0, 1.0).mul(255.0).add_(0.5).clamp_(0.0, 255.0).to(torch.uint8)
    c, h, w = t_u8.shape
    if c != 3:
        raise ValueError(f"Expected 3 channels, got {c}")
    hwc_bytes = bytes(t_u8.permute(1, 2, 0).contiguous().view(-1).tolist())
    return Image.frombytes("RGB", (w, h), hwc_bytes)


def low2high_gpu(img: torch.Tensor, size=(112, 112)) -> torch.Tensor:
    """Resize a [B, 3, H, W] [0, 1] tensor on GPU without PIL/NumPy round-trip."""
    if img.dim() == 3:
        img = img.unsqueeze(0)
    x = img.float().clamp(0.0, 1.0)
    if x.shape[-2:] != tuple(size):
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False, antialias=True)
    return x.clamp(0.0, 1.0)
