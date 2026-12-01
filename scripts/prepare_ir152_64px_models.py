import json
import os
import sys
import time

from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from datasets.facescrub import FaceScrub64Local
from models.classifier import Classifier
from models.efficient_net import EfficientNet_b0, EfficientNet_b1, EfficientNet_b2
from models.facenet import IR152
from utils.tensor_io import pil_to_tensor_01


class CelebAPureTensorDataset(Dataset):
    """Pure-tensor CelebA loader reading trainset.txt / testset.txt with 108 crop -> 64x64."""

    def __init__(self, list_path, img_dir, crop_size=108, off_h=55, off_w=35,
                 image_size=64, augment=False):
        self.samples = []
        with open(list_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    self.samples.append((os.path.join(img_dir, parts[0]), int(parts[1])))
        self.crop_size = crop_size
        self.off_h = off_h
        self.off_w = off_w
        self.image_size = image_size
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        p, y = self.samples[idx]
        with Image.open(p) as im:
            t = pil_to_tensor_01(im)
        t = t[:, self.off_h:self.off_h + self.crop_size, self.off_w:self.off_w + self.crop_size]
        if self.augment:
            if torch.rand(1).item() < 0.5:
                t = TF.hflip(t)
            t = TF.resize(t, [self.image_size + 6, self.image_size + 6], antialias=True)
            top = int(torch.randint(0, 7, (1,)).item())
            left = int(torch.randint(0, 7, (1,)).item())
            t = t[:, top:top + self.image_size, left:left + self.image_size]
        else:
            t = TF.resize(t, [self.image_size, self.image_size], antialias=True)
        return t, y


class CelebAGanPublicDataset(Dataset):
    """Pure-tensor CelebA ganset.txt loader matching 64x64 attack crop/resize."""

    def __init__(self, gan_list_path, img_dir, crop_size=108, off_h=55, off_w=35,
                 image_size=64, augment=True, max_samples=None):
        with open(gan_list_path, 'r', encoding='utf-8') as f:
            self.names = [line.strip() for line in f if line.strip()]
        if max_samples is not None:
            self.names = self.names[:max_samples]
        self.img_dir = img_dir
        self.crop_size = crop_size
        self.off_h = off_h
        self.off_w = off_w
        self.image_size = image_size
        self.augment = augment

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        p = os.path.join(self.img_dir, self.names[idx])
        with Image.open(p) as im:
            t = pil_to_tensor_01(im)
        t = t[:, self.off_h:self.off_h + self.crop_size, self.off_w:self.off_w + self.crop_size]
        t = TF.resize(t, [self.image_size, self.image_size], antialias=True)
        if self.augment and torch.rand(1).item() < 0.5:
            t = TF.hflip(t)
        return t


def load_ir152_backbone(model: IR152, src_pth: str):
    """Transfer input_layer, body, output_layer.{0,4} from 112px IR152 checkpoint into 64px IR152."""
    ckpt = torch.load(src_pth, map_location='cpu', weights_only=False)
    sd = ckpt.get('state_dict', ckpt.get('model_state_dict', ckpt))
    target_sd = model.state_dict()
    to_load = {}
    for k, v in sd.items():
        nk = k
        if nk.startswith('module.'):
            nk = nk[len('module.'):]
        if nk.startswith('backbone.'):
            nk = nk[len('backbone.'):]
        # Skip 112px Linear(512*7*7, 512) at output_layer.3.* and fc_layer.*
        if nk.startswith('output_layer.3.') or nk.startswith('fc_layer.'):
            continue
        if nk.startswith('input_layer.') or nk.startswith('body.'):
            nk = 'feature.' + nk
        if nk in target_sd and target_sd[nk].shape == v.shape:
            to_load[nk] = v
    assert len(to_load) > 670, f"Expected >670 matched IR152 tensors from {src_pth}, got {len(to_load)}"
    missing, unexpected = model.load_state_dict(to_load, strict=False)
    assert set(missing) == {'output_layer.3.weight', 'output_layer.3.bias', 'fc_layer.weight', 'fc_layer.bias'}, (
        f"Unexpected missing keys: {missing}"
    )
    assert len(unexpected) == 0, f"Unexpected extra keys: {unexpected}"
    print(f"[Init] Loaded {len(to_load)} IR152 backbone tensors from {src_pth}")


@torch.no_grad()
def evaluate_cls(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        _, logits = model(x)
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += int(y.size(0))
    return float(correct) / max(1, total)


def train_ir152(tag, train_loader, val_loader, num_classes, src_pth, out_path, device, epochs, min_accept_acc):
    if os.path.exists(out_path):
        ckpt = torch.load(out_path, map_location='cpu', weights_only=False)
        val_acc = float(ckpt.get('val_acc', 0.0))
        if val_acc >= min_accept_acc:
            print(f"[Skip] {tag} IR152 already trained at {out_path} (val_acc={val_acc*100:.2f}%)")
            m = IR152(num_classes=num_classes).to(device)
            m.load_state_dict(ckpt['state_dict'], strict=True)
            m.eval()
            return m, val_acc

    print(f"[Train] {tag} IR152 ({num_classes} classes, 64x64) for {epochs} epochs...")
    t0 = time.time()
    model = IR152(num_classes=num_classes).to(device)
    load_ir152_backbone(model, src_pth)

    optimizer = torch.optim.AdamW(
        [
            {'params': model.feature.parameters(), 'lr': 3e-4},
            {'params': model.output_layer.parameters(), 'lr': 3e-3},
            {'params': model.fc_layer.parameters(), 'lr': 3e-3},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    best_acc = -1.0
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    for ep in range(1, epochs + 1):
        model.train()
        loss_sum, n_sum = 0.0, 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            _, logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * y.size(0)
            n_sum += int(y.size(0))
        scheduler.step()
        val_acc = evaluate_cls(model, val_loader, device)
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({'state_dict': model.state_dict(), 'val_acc': best_acc, 'epoch': ep}, out_path)
        if ep % 5 == 0 or ep == 1 or ep == epochs:
            print(f"  [{tag} IR152 Ep {ep:02d}/{epochs}] loss={loss_sum/n_sum:.4f} val_acc={val_acc*100:.2f}% best={best_acc*100:.2f}%")

    ckpt = torch.load(out_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['state_dict'], strict=True)
    model.eval()
    print(f"[Done] {tag} IR152 best val_acc={best_acc*100:.2f}% in {time.time()-t0:.1f}s")
    return model, best_acc


def distill_auxiliary_models(tag, teacher, pub_loader, val_loader, num_classes, out_dir, device, epochs=20, temp=2.0):
    specs = [
        (
            'efficientnet_b0',
            EfficientNet_b0,
            './checkpoints/aug_ckp/celeba/VGG16_efficientnet_b0_0.02_1.0/VGG16_efficientnet_b0_kd_0_20.pt',
            os.path.join(out_dir, 'IR152_efficientnet_b0_kd_20.pt'),
        ),
        (
            'efficientnet_b1',
            EfficientNet_b1,
            './checkpoints/aug_ckp/celeba/VGG16_efficientnet_b1_0.02_1.0/VGG16_efficientnet_b1_kd_0_20.pt',
            os.path.join(out_dir, 'IR152_efficientnet_b1_kd_20.pt'),
        ),
        (
            'efficientnet_b2',
            EfficientNet_b2,
            './checkpoints/aug_ckp/celeba/VGG16_efficientnet_b2_0.02_1.0/VGG16_efficientnet_b2_kd_0_20.pt',
            os.path.join(out_dir, 'IR152_efficientnet_b2_kd_20.pt'),
        ),
    ]
    os.makedirs(out_dir, exist_ok=True)
    teacher.eval()

    students, optimizers, schedulers, out_paths = {}, {}, {}, {}
    for arch, cls_fn, celeba_ckpt, out_p in specs:
        out_paths[arch] = out_p
        src_wrapper = Classifier(num_classes=1000, architecture=arch, pretrained=False, resume_path=celeba_ckpt)
        student = cls_fn(n_classes=num_classes, pretrained=False).to(device)
        missing, unexpected = student.load_state_dict(
            {k: v for k, v in src_wrapper.model.state_dict().items() if not k.startswith('fc_layer.')},
            strict=False,
        )
        assert set(missing) == {'fc_layer.weight', 'fc_layer.bias'}, f"{arch} missing={missing}"
        assert len(unexpected) == 0, f"{arch} unexpected={unexpected}"
        del src_wrapper
        students[arch] = student
        optimizers[arch] = torch.optim.Adam(student.parameters(), lr=1e-3)
        schedulers[arch] = torch.optim.lr_scheduler.CosineAnnealingLR(optimizers[arch], T_max=epochs)

    print(f"[Distill-{tag}] Jointly distilling B0/B1/B2 on {len(pub_loader.dataset)} public imgs for {epochs} epochs...")
    t0 = time.time()
    kl_loss = nn.KLDivLoss(reduction='batchmean')
    for ep in range(1, epochs + 1):
        for s in students.values():
            s.train()
        loss_acc = {arch: 0.0 for arch in students}
        n_sum = 0
        for x in pub_loader:
            x = x.to(device, non_blocking=True)
            with torch.no_grad():
                _, t_logits = teacher(x)
                t_probs = F.softmax(t_logits / temp, dim=1)
            for arch, student in students.items():
                optimizers[arch].zero_grad(set_to_none=True)
                _, s_logits = student(x)
                loss = kl_loss(F.log_softmax(s_logits / temp, dim=1), t_probs) * (temp * temp)
                loss.backward()
                optimizers[arch].step()
                loss_acc[arch] += float(loss.item()) * x.size(0)
            n_sum += int(x.size(0))
        for arch in students:
            schedulers[arch].step()
        if ep % 5 == 0 or ep == 1 or ep == epochs:
            msg = " | ".join(f"{a}:{loss_acc[a]/n_sum:.4f}" for a in students)
            print(f"  [KD-{tag} Ep {ep:02d}/{epochs}] {msg}")

    results = {}
    for arch, student in students.items():
        student.eval()
        agree, correct, total = 0, 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                _, t_logits = teacher(x)
                _, s_logits = student(x)
                agree += int((s_logits.argmax(dim=1) == t_logits.argmax(dim=1)).sum().item())
                correct += int((s_logits.argmax(dim=1) == y).sum().item())
                total += int(y.size(0))
        val_acc = float(correct) / max(1, total)
        agreement = float(agree) / max(1, total)
        torch.save({'state_dict': student.state_dict(), 'val_acc': val_acc, 'teacher_agreement': agreement}, out_paths[arch])
        results[arch] = {'path': out_paths[arch], 'val_acc': val_acc, 'teacher_agreement': agreement}
        print(f"  [Saved {tag} {arch}] val_acc={val_acc*100:.2f}%, agreement={agreement*100:.2f}% -> {out_paths[arch]}")

    print(f"[Done] Distilled {tag} 3 auxiliary models in {time.time()-t0:.1f}s")
    return students, results


@torch.no_grad()
def generate_preg(prefix, models_dict, pub_loader_5k, preg_dir, device):
    os.makedirs(preg_dir, exist_ok=True)
    paths = {
        'IR152': os.path.join(preg_dir, f'{prefix}_IR152_p_reg.pt'),
        'efficientnet_b0': os.path.join(preg_dir, f'{prefix}_IR152_efficientnet_b0_p_reg.pt'),
        'efficientnet_b1': os.path.join(preg_dir, f'{prefix}_IR152_efficientnet_b1_p_reg.pt'),
        'efficientnet_b2': os.path.join(preg_dir, f'{prefix}_IR152_efficientnet_b2_p_reg.pt'),
    }
    feats = {k: [] for k in models_dict}
    for x in pub_loader_5k:
        x = x.to(device, non_blocking=True)
        for name, m in models_dict.items():
            m.eval()
            fea, _ = m(x)
            feats[name].append(fea.cpu())
    preg_meta = {}
    for name, lst in feats.items():
        all_fea = torch.cat(lst, dim=0)
        fea_mean = torch.mean(all_fea, dim=0)
        fea_logvar = torch.std(all_fea, dim=0)
        assert torch.isfinite(fea_mean).all() and torch.isfinite(fea_logvar).all()
        torch.save({'fea_mean': fea_mean, 'fea_logvar': fea_logvar}, paths[name])
        preg_meta[name] = {'path': paths[name], 'shape': list(fea_mean.shape)}
        print(f"[p_reg] {prefix} {name}: shape={tuple(fea_mean.shape)} -> {paths[name]}")
    return preg_meta


def main():
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = True
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 1. CelebA loaders
    cb_train = CelebAPureTensorDataset('./datasets/celeba/meta/trainset.txt', './datasets/celeba/img_align_celeba', augment=True)
    cb_val = CelebAPureTensorDataset('./datasets/celeba/meta/testset.txt', './datasets/celeba/img_align_celeba', augment=False)
    cb_tr_loader = DataLoader(cb_train, batch_size=128, shuffle=True, num_workers=4, pin_memory=True)
    cb_va_loader = DataLoader(cb_val, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

    # 2. FaceScrub loaders
    fs_train = FaceScrub64Local('./datasets/facescrub/150x150', split='train', image_size=64, augment=True)
    fs_val = FaceScrub64Local('./datasets/facescrub/150x150', split='validate', image_size=64, augment=False)
    fs_tr_loader = DataLoader(fs_train, batch_size=128, shuffle=True, num_workers=4, pin_memory=True)
    fs_va_loader = DataLoader(fs_val, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

    # 3. Public CelebA ganset loaders
    pub_set = CelebAGanPublicDataset('./datasets/celeba/meta/ganset.txt', './datasets/celeba/img_align_celeba', augment=True)
    pub_loader = DataLoader(pub_set, batch_size=128, shuffle=True, num_workers=4, pin_memory=True)
    pub_set_5k = CelebAGanPublicDataset('./datasets/celeba/meta/ganset.txt', './datasets/celeba/img_align_celeba', augment=False, max_samples=5000)
    pub_loader_5k = DataLoader(pub_set_5k, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)

    # Train CelebA IR152 + distill + p_reg
    cb_ir_path = './results/celeba_IR152/standard/Classifier_celeba_ir152.pth'
    cb_ir, cb_acc = train_ir152(
        'CelebA', cb_tr_loader, cb_va_loader, 1000,
        '/root/autodl-tmp/my_method_try/target_model/ir152_celeba_best.pth',
        cb_ir_path, device, epochs=35, min_accept_acc=0.88,
    )
    cb_students, cb_kd = distill_auxiliary_models(
        'CelebA', cb_ir, pub_loader, cb_va_loader, 1000, './checkpoints/aug_ckp/celeba_ir152', device, epochs=20
    )
    cb_preg = generate_preg('celeba', {'IR152': cb_ir, **cb_students}, pub_loader_5k, './checkpoints/p_reg', device)

    # Train FaceScrub IR152 + distill + p_reg
    fs_ir_path = './results/facescrub_IR152/standard/Classifier_facescrub_ir152.pth'
    fs_ir, fs_acc = train_ir152(
        'FaceScrub', fs_tr_loader, fs_va_loader, 526,
        '/root/autodl-tmp/my_method_try/target_model/ir152_facescrub_best.pth',
        fs_ir_path, device, epochs=30, min_accept_acc=0.92,
    )
    fs_students, fs_kd = distill_auxiliary_models(
        'FaceScrub', fs_ir, pub_loader, fs_va_loader, 526, './checkpoints/aug_ckp/facescrub_ir152', device, epochs=20
    )
    fs_preg = generate_preg('facescrub', {'IR152': fs_ir, **fs_students}, pub_loader_5k, './checkpoints/p_reg', device)

    # Strict=True load check for all 8 models
    checks = [
        (1000, 'IR152', cb_ir_path),
        (1000, 'efficientnet_b0', cb_kd['efficientnet_b0']['path']),
        (1000, 'efficientnet_b1', cb_kd['efficientnet_b1']['path']),
        (1000, 'efficientnet_b2', cb_kd['efficientnet_b2']['path']),
        (526, 'IR152', fs_ir_path),
        (526, 'efficientnet_b0', fs_kd['efficientnet_b0']['path']),
        (526, 'efficientnet_b1', fs_kd['efficientnet_b1']['path']),
        (526, 'efficientnet_b2', fs_kd['efficientnet_b2']['path']),
    ]
    for ncls, arch, ckpt_p in checks:
        m = Classifier(num_classes=ncls, architecture=arch, pretrained=False, resume_path=ckpt_p)
        del m
    print("[Self-Check] All 8 new IR152-related models loaded with strict=True successfully.")

    summary = {
        'celeba': {'ir152': {'path': cb_ir_path, 'val_acc': cb_acc}, 'auxiliary': cb_kd, 'p_reg': cb_preg},
        'facescrub': {'ir152': {'path': fs_ir_path, 'val_acc': fs_acc}, 'auxiliary': fs_kd, 'p_reg': fs_preg},
    }
    os.makedirs('./results', exist_ok=True)
    with open('./results/ir152_prep_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print("IR152_PREP_SUMMARY:", json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
