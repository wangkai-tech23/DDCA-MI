import math
import numpy as np
import torch
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader
from scipy.linalg import sqrtm

from metrics.inception_offline import extract_inception_2048, load_offline_inception
from utils.tensor_io import tensor_to_np


def create_image(z,
                 generator,
                 crop_size=None,
                 resize=None,
                 batch_size=20,
                 device='cuda:0'):
    with torch.no_grad():
        if z.dim() >= 2 and z.shape[1] == 1 and hasattr(generator, 'num_ws'):
            z_expanded = torch.repeat_interleave(z, repeats=generator.num_ws, dim=1)
        else:
            z_expanded = z

        z_expanded = z_expanded.to(device)
        imgs = []
        bs = max(1, int(batch_size))
        for i in range(math.ceil(z_expanded.shape[0] / bs)):
            z_batch = z_expanded[i * bs:(i + 1) * bs]
            imgs_generated = generator(z_batch, noise_mode='const', force_fp32=True)
            min_val = imgs_generated.min().item()
            max_val = imgs_generated.max().item()
            imgs_generated = (imgs_generated - min_val) / (max_val - min_val + 1e-8)
            imgs.append(imgs_generated.cpu())

        imgs = torch.cat(imgs, dim=0)
        if crop_size is not None:
            imgs = TF.center_crop(imgs, (crop_size, crop_size))
        if resize is not None:
            imgs = TF.resize(imgs, resize, antialias=True)
        return imgs


class FID_Score:
    def __init__(self, dataset_1, dataset_2, device, crop_size=None, generator=None,
                 batch_size=128, dims=2048, num_workers=4, gpu_devices=[0], stylegan=False):
        self.dataset_1 = dataset_1
        self.dataset_2 = dataset_2
        self.batch_size = batch_size
        self.dims = dims
        self.num_workers = num_workers
        self.device = device
        self.generator = generator
        self.crop_size = crop_size
        self.stylegan = stylegan
        self.inception_model = load_offline_inception(device=self.device)

    def compute_fid(self, rtpt=None):
        m1, s1 = self.compute_statistics(self.dataset_1, rtpt)
        m2, s2 = self.compute_statistics(self.dataset_2, rtpt)
        fid_value = self.calculate_frechet_distance(m1, s1, m2, s2)
        return float(fid_value)

    def compute_statistics(self, dataset, rtpt=None):
        self.inception_model.eval()
        dataloader = DataLoader(dataset,
                                batch_size=self.batch_size,
                                shuffle=False,
                                drop_last=False,
                                pin_memory=True,
                                num_workers=self.num_workers)
        preds_list = []
        max_iter = max(1, int(len(dataset) / self.batch_size))
        for step, (x, y) in enumerate(dataloader):
            with torch.no_grad():
                if x.dim() != 4 or x.shape[1] != 3:
                    if self.stylegan:
                        x = create_image(x, self.generator,
                                         crop_size=self.crop_size, resize=64,
                                         batch_size=max(1, int(self.batch_size / 2)),
                                         device=self.device)
                    else:
                        x = self.generator(x.to(self.device))

                x = x.to(self.device).float().clamp(0.0, 1.0)
                pred = extract_inception_2048(self.inception_model, x)

            preds_list.append(pred.cpu())
            if rtpt:
                rtpt.step(subtitle=f'FID Score Computation step {step} of {max_iter}')

        pred_all = torch.cat(preds_list, dim=0)
        pred_arr = tensor_to_np(pred_all, dtype=np.float64)
        mu = np.mean(pred_arr, axis=0)
        sigma = np.cov(pred_arr, rowvar=False)
        return mu, sigma

    def calculate_frechet_distance(self, mu1, sigma1, mu2, sigma2, eps=1e-6):
        """Calculate the Frechet Distance between two distributions with diagonal smoothing."""
        mu1 = np.atleast_1d(mu1)
        mu2 = np.atleast_1d(mu2)
        sigma1 = np.atleast_2d(sigma1)
        sigma2 = np.atleast_2d(sigma2)
        diff = mu1 - mu2

        offset = np.eye(sigma1.shape[0]) * eps
        covmean, _ = sqrtm((sigma1 + offset).dot(sigma2 + offset), disp=False)
        if not np.isfinite(covmean).all():
            offset_heavy = np.eye(sigma1.shape[0]) * (eps * 100.0)
            covmean, _ = sqrtm((sigma1 + offset_heavy).dot(sigma2 + offset_heavy), disp=False)
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2.0 * covmean)
        return float(fid)
