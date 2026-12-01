import os
import sys

import torch
import torchvision.transforms.functional as TF
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.classifier import Classifier
from utils.tensor_io import pil_to_tensor_01


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    gan_list = './datasets/celeba/meta/ganset.txt'
    img_dir = './datasets/celeba/img_align_celeba'
    weights = './results/celeba_VGG16/standard/Classifier_0.8710.pth'
    out_path = './checkpoints/p_reg/celeba_VGG16_p_reg.pt'

    model = Classifier(num_classes=1000, architecture='VGG16', pretrained=False, resume_path=weights).to(device).eval()

    with open(gan_list, 'r') as f:
        names = [line.strip() for line in f if line.strip()][:5000]

    crop_size, off_h, off_w = 108, 55, 35
    all_fea = []
    batch = []
    with torch.no_grad():
        for idx, name in enumerate(names):
            p = os.path.join(img_dir, name)
            with Image.open(p) as im:
                t = pil_to_tensor_01(im)
            t = t[:, off_h:off_h + crop_size, off_w:off_w + crop_size]
            t = TF.resize(t, [64, 64], antialias=True)
            batch.append(t)
            if len(batch) == 128 or idx == len(names) - 1:
                x = torch.stack(batch, dim=0).to(device)
                fea, _ = model(x)
                all_fea.append(fea.cpu())
                batch = []

    all_fea = torch.cat(all_fea, dim=0)
    fea_mean = torch.mean(all_fea, dim=0)
    fea_logvar = torch.std(all_fea, dim=0)
    assert fea_mean.shape == (2048,) and fea_logvar.shape == (2048,)
    assert torch.isfinite(fea_mean).all() and torch.isfinite(fea_logvar).all()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save({'fea_mean': fea_mean, 'fea_logvar': fea_logvar}, out_path)
    print(f"Saved {out_path}: shape={tuple(fea_mean.shape)}, mean_norm={fea_mean.norm().item():.4f}")


if __name__ == '__main__':
    main()
