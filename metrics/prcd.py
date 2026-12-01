import math
import torch
import torchvision.transforms.functional as TF

from datasets.custom_subset import SingleClassSubset, _extract_labels
from metrics.inception_offline import extract_inception_2048, load_offline_inception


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


class PRCD:
    def __init__(self, dataset_real, dataset_fake, device, crop_size=None, generator=None,
                 batch_size=128, dims=2048, num_workers=4, gpu_devices=[0], stylegan=False):
        self.dataset_real = dataset_real
        self.dataset_fake = dataset_fake
        self.batch_size = batch_size
        self.dims = dims
        self.num_workers = num_workers
        self.device = device
        self.generator = generator
        self.crop_size = crop_size
        self.stylegan = stylegan
        self.inception_model = load_offline_inception(device=self.device)

    def compute_metric(self, num_classes=None, k=3, rtpt=None):
        precision_list = []
        recall_list = []
        density_list = []
        coverage_list = []

        target_classes = sorted(set(_extract_labels(self.dataset_fake)))
        for step, cls in enumerate(target_classes):
            with torch.no_grad():
                embedding_fake = self.compute_embedding(self.dataset_fake, cls)
                embedding_real = self.compute_embedding(self.dataset_real, cls)
                if embedding_fake.shape[0] <= 1 or embedding_real.shape[0] <= 1:
                    continue
                k_real = min(k, embedding_real.shape[0] - 1)
                k_fake = min(k, embedding_fake.shape[0] - 1)

                pair_dist_real = torch.cdist(embedding_real, embedding_real, p=2)
                pair_dist_real = torch.sort(pair_dist_real, dim=1, descending=False)[0]
                pair_dist_fake = torch.cdist(embedding_fake, embedding_fake, p=2)
                pair_dist_fake = torch.sort(pair_dist_fake, dim=1, descending=False)[0]
                radius_real = pair_dist_real[:, k_real]
                radius_fake = pair_dist_fake[:, k_fake]

                distances_fake_to_real = torch.cdist(embedding_fake, embedding_real, p=2)
                min_dist_fake_to_real, nn_real = distances_fake_to_real.min(dim=1)
                precision = (min_dist_fake_to_real <= radius_real[nn_real]).float().mean()
                precision_list.append(precision.cpu().item())

                distances_real_to_fake = torch.cdist(embedding_real, embedding_fake, p=2)
                min_dist_real_to_fake, nn_fake = distances_real_to_fake.min(dim=1)
                recall = (min_dist_real_to_fake <= radius_fake[nn_fake]).float().mean()
                recall_list.append(recall.cpu().item())

                num_samples = distances_fake_to_real.shape[0]
                sphere_counter = (distances_fake_to_real <= radius_real.repeat(num_samples, 1)).float().sum(dim=0).mean()
                density = sphere_counter / max(1, k_real)
                density_list.append(density.cpu().item())

                num_neighbors = (distances_fake_to_real <= radius_real.repeat(num_samples, 1)).float().sum(dim=0)
                coverage = (num_neighbors > 0).float().mean()
                coverage_list.append(coverage.cpu().item())
                if rtpt:
                    rtpt.step(subtitle=f'PRCD Computation step {step} of {len(target_classes)}')

        if not precision_list:
            return 0.0, 0.0, 0.0, 0.0
        precision = sum(precision_list) / len(precision_list)
        recall = sum(recall_list) / len(recall_list)
        density = sum(density_list) / len(density_list)
        coverage = sum(coverage_list) / len(coverage_list)
        return float(precision), float(recall), float(density), float(coverage)

    def compute_embedding(self, dataset, cls=None):
        self.inception_model.eval()
        if cls is not None:
            dataset = SingleClassSubset(dataset, cls)
        dataloader = torch.utils.data.DataLoader(dataset,
                                                 batch_size=self.batch_size,
                                                 shuffle=False,
                                                 drop_last=False,
                                                 pin_memory=True,
                                                 num_workers=self.num_workers)
        preds_list = []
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

        return torch.cat(preds_list, dim=0).float()
