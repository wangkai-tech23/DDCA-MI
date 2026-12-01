import torch
import numpy as np


class Subset(torch.utils.data.Dataset):
    def __init__(self, dataset, indices, transform=None):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

        try:
            self.targets = np.array(dataset.targets)[self.indices]
        except:
            pass

    def __getitem__(self, idx):
        im, targets = self.dataset[self.indices[idx]]
        if self.transform:
            im = self.transform(im)
        
        try:
            return im, targets
        except:
            return im

    def __len__(self):
        return len(self.indices)


def _extract_labels(dataset):
    if hasattr(dataset, "label_list") and len(dataset.label_list) > 0:
        raw = dataset.label_list
    elif hasattr(dataset, "targets"):
        raw = dataset.targets
    else:
        raise AttributeError("Dataset has neither label_list nor targets")
    if torch.is_tensor(raw):
        return raw.detach().cpu().tolist()
    return [int(x.item()) if torch.is_tensor(x) else int(x) for x in raw]


class SingleClassSubset(torch.utils.data.Dataset):
    def __init__(self, dataset, target_class):
        self.dataset = dataset
        labels = _extract_labels(dataset)
        target_int = int(target_class.item()) if torch.is_tensor(target_class) else int(target_class)
        self.indices = [i for i, y in enumerate(labels) if y == target_int]
        self.targets = [labels[i] for i in self.indices]
        self.target_class = target_int

    def __getitem__(self, idx):
        im, targets = self.dataset[self.indices[idx]]
        return im, targets

    def __len__(self):
        return len(self.indices)


class ClassSubset(torch.utils.data.Dataset):
    def __init__(self, dataset, target_classes):
        self.dataset = dataset
        labels = _extract_labels(dataset)
        cls_set = set(int(c.item()) if torch.is_tensor(c) else int(c) for c in target_classes)
        self.indices = [i for i, y in enumerate(labels) if y in cls_set]
        self.targets = [labels[i] for i in self.indices]
        self.target_classes = target_classes

    def __getitem__(self, idx):
        im, targets = self.dataset[self.indices[idx]]
        return im, targets

    def __len__(self):
        return len(self.indices)
