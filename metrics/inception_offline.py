import os
import torch
import torch.nn.functional as F

CACHED_INCEPTION_PATH = (
    "/root/.cache/dnnlib/downloads/"
    "a866f8d678872dcf6fcf60ddd09807ab_https___nvlabs-fi-cdn.nvidia.com_stylegan2-ada-pytorch_pretrained_metrics_inception-2015-12-05.pt"
)
INCEPTION_URL = "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/inception-2015-12-05.pt"


def load_offline_inception(device="cuda"):
    """Load NVIDIA TorchScript Inception-v3 strictly from local cache (with dnnlib fallback)."""
    if os.path.exists(CACHED_INCEPTION_PATH):
        model = torch.jit.load(CACHED_INCEPTION_PATH, map_location=device)
    else:
        import dnnlib
        with dnnlib.util.open_url(INCEPTION_URL) as f:
            model = torch.jit.load(f, map_location=device)
    return model.eval().to(device)


@torch.no_grad()
def extract_inception_2048(model, x_01: torch.Tensor) -> torch.Tensor:
    """
    Extract 2048-d Inception-v3 features from [B, 3, H, W] float tensor in [0, 1].
    """
    x = x_01.float().clamp(0.0, 1.0)
    if x.shape[-2:] != (299, 299):
        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False, antialias=True)
    x_u8 = (x * 255.0).clamp(0.0, 255.0).to(torch.uint8)
    feats = model(x_u8, return_features=True)
    return feats.float()
