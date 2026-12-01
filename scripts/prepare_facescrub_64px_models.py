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
from models.facenet import FaceNet
from models.vgg import VGG16
from utils.tensor_io import low2high_gpu, pil_to_tensor_01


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


@torch.no_grad()
def evaluate_cls(model, loader, device, resize_112=False):
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if resize_112:
            x = low2high_gpu(x, size=(112, 112))
        _, logits = model(x)
        pred = logits.argmax(dim=1)
        correct += int((pred == y).sum().item())
        total += int(y.size(0))
    return float(correct) / max(1, total)


def train_target_vgg16(train_loader, val_loader, num_classes, out_path, device, epochs=50):
    if os.path.exists(out_path):
        ckpt = torch.load(out_path, map_location='cpu', weights_only=False)
        val_acc = float(ckpt.get('val_acc', 0.0))
        if val_acc >= 0.90:
            print(f"[Skip] VGG16 already trained at {out_path} (val_acc={val_acc:.4f})")
            m = VGG16(n_classes=num_classes, pretrained=False).to(device)
            m.load_state_dict(ckpt['state_dict'], strict=True)
            m.eval()
            return m, val_acc

    print(f"[Train] VGG16 ({num_classes} classes, 64x64) for {epochs} epochs...")
    t0 = time.time()
    model = VGG16(n_classes=num_classes, pretrained=True).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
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
        val_acc = evaluate_cls(model, val_loader, device, resize_112=False)
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({'state_dict': model.state_dict(), 'val_acc': best_acc, 'epoch': ep}, out_path)
        if ep % 10 == 0 or ep == 1 or ep == epochs:
            print(f"  [VGG16 Ep {ep:02d}/{epochs}] loss={loss_sum/n_sum:.4f} val_acc={val_acc*100:.2f}% best={best_acc*100:.2f}%")

    ckpt = torch.load(out_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['state_dict'], strict=True)
    model.eval()
    print(f"[Done] VGG16 best val_acc={best_acc*100:.2f}% in {time.time()-t0:.1f}s")
    return model, best_acc


def finetune_eval_facenet(train_loader, val_loader, num_classes, base_ckpt, out_path, device, epochs=25):
    if os.path.exists(out_path):
        ckpt = torch.load(out_path, map_location='cpu', weights_only=False)
        val_acc = float(ckpt.get('val_acc', 0.0))
        if val_acc >= 0.95:
            print(f"[Skip] FaceNet already trained at {out_path} (val_acc={val_acc:.4f})")
            m = FaceNet(num_classes=num_classes).to(device)
            m.load_state_dict(ckpt['state_dict'], strict=True)
            m.eval()
            return m, val_acc

    print(f"[Train] Fine-tuning FaceNet ({num_classes} classes, 112x112) from {base_ckpt} for {epochs} epochs...")
    t0 = time.time()
    base_wrapper = Classifier(num_classes=1000, architecture='FaceNet', pretrained=False, resume_path=base_ckpt)
    model = FaceNet(num_classes=num_classes).to(device)
    missing, unexpected = model.load_state_dict(
        {k: v for k, v in base_wrapper.model.state_dict().items() if not k.startswith('fc_layer.')},
        strict=False,
    )
    assert set(missing) == {'fc_layer.weight', 'fc_layer.bias'}, f"Unexpected missing keys: {missing}"
    assert len(unexpected) == 0, f"Unexpected extra keys: {unexpected}"
    del base_wrapper

    optimizer = torch.optim.AdamW(
        [
            {'params': model.feature.parameters(), 'lr': 2e-4},
            {'params': model.fc_layer.parameters(), 'lr': 2e-3},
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
            x = low2high_gpu(x.to(device, non_blocking=True), size=(112, 112))
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            _, logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * y.size(0)
            n_sum += int(y.size(0))
        scheduler.step()
        val_acc = evaluate_cls(model, val_loader, device, resize_112=True)
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({'state_dict': model.state_dict(), 'val_acc': best_acc, 'epoch': ep}, out_path)
        if ep % 5 == 0 or ep == 1 or ep == epochs:
            print(f"  [FaceNet Ep {ep:02d}/{epochs}] loss={loss_sum/n_sum:.4f} val_acc={val_acc*100:.2f}% best={best_acc*100:.2f}%")

    ckpt = torch.load(out_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['state_dict'], strict=True)
    model.eval()
    print(f"[Done] FaceNet best val_acc={best_acc*100:.2f}% in {time.time()-t0:.1f}s")
    return model, best_acc


def distill_auxiliary_models(teacher, pub_loader, val_loader, num_classes, out_dir, device, epochs=20, temp=2.0):
    specs = [
        (
            'efficientnet_b0',
            EfficientNet_b0,
            './checkpoints/aug_ckp/celeba/VGG16_efficientnet_b0_0.02_1.0/VGG16_efficientnet_b0_kd_0_20.pt',
            os.path.join(out_dir, 'VGG16_efficientnet_b0_kd_20.pt'),
        ),
        (
            'efficientnet_b1',
            EfficientNet_b1,
            './checkpoints/aug_ckp/celeba/VGG16_efficientnet_b1_0.02_1.0/VGG16_efficientnet_b1_kd_0_20.pt',
            os.path.join(out_dir, 'VGG16_efficientnet_b1_kd_20.pt'),
        ),
        (
            'efficientnet_b2',
            EfficientNet_b2,
            './checkpoints/aug_ckp/celeba/VGG16_efficientnet_b2_0.02_1.0/VGG16_efficientnet_b2_kd_0_20.pt',
            os.path.join(out_dir, 'VGG16_efficientnet_b2_kd_20.pt'),
        ),
    ]
    os.makedirs(out_dir, exist_ok=True)
    teacher.eval()

    students = {}
    optimizers = {}
    schedulers = {}
    out_paths = {}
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

    print(f"[Distill] Jointly distilling B0/B1/B2 on CelebA public ganset ({len(pub_loader.dataset)} imgs) for {epochs} epochs...")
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
            print(f"  [KD Ep {ep:02d}/{epochs}] {msg}")

    results = {}
    for arch, student in students.items():
        student.eval()
        # Evaluate FaceScrub val accuracy & teacher agreement
        agree, correct, total = 0, 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                _, t_logits = teacher(x)
                _, s_logits = student(x)
                t_pred = t_logits.argmax(dim=1)
                s_pred = s_logits.argmax(dim=1)
                agree += int((s_pred == t_pred).sum().item())
                correct += int((s_pred == y).sum().item())
                total += int(y.size(0))
        val_acc = float(correct) / max(1, total)
        agreement = float(agree) / max(1, total)
        torch.save({'state_dict': student.state_dict(), 'val_acc': val_acc, 'teacher_agreement': agreement}, out_paths[arch])
        results[arch] = {'path': out_paths[arch], 'val_acc': val_acc, 'teacher_agreement': agreement}
        print(f"  [Saved {arch}] val_acc={val_acc*100:.2f}%, teacher_agreement={agreement*100:.2f}% -> {out_paths[arch]}")

    print(f"[Done] Distilled all 3 auxiliary models in {time.time()-t0:.1f}s")
    return students, results


@torch.no_grad()
def generate_preg(models_dict, pub_loader_5k, preg_dir, device):
    os.makedirs(preg_dir, exist_ok=True)
    paths = {
        'VGG16': os.path.join(preg_dir, 'facescrub_VGG16_p_reg.pt'),
        'efficientnet_b0': os.path.join(preg_dir, 'facescrub_VGG16_efficientnet_b0_p_reg.pt'),
        'efficientnet_b1': os.path.join(preg_dir, 'facescrub_VGG16_efficientnet_b1_p_reg.pt'),
        'efficientnet_b2': os.path.join(preg_dir, 'facescrub_VGG16_efficientnet_b2_p_reg.pt'),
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
        preg_meta[name] = {'path': paths[name], 'shape': list(fea_mean.shape), 'mean_norm': float(fea_mean.norm().item())}
        print(f"[p_reg] {name}: shape={tuple(fea_mean.shape)} -> {paths[name]}")
    return preg_meta


def main():
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = True
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    fs_root = './datasets/facescrub/150x150'
    train_set = FaceScrub64Local(root=fs_root, split='train', image_size=64, augment=True)
    val_set = FaceScrub64Local(root=fs_root, split='validate', image_size=64, augment=False)
    num_classes = len(train_set.classes)
    print(f"[Data] FaceScrub train={len(train_set)}, validate={len(val_set)}, num_classes={num_classes}")
    assert num_classes == 526, f"Expected 526 classes, got {num_classes}"

    train_loader = DataLoader(train_set, batch_size=128, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

    vgg_path = './results/facescrub_VGG16/standard/Classifier_facescrub_vgg16.pth'
    vgg_model, vgg_acc = train_target_vgg16(train_loader, val_loader, num_classes, vgg_path, device, epochs=50)

    facenet_path = './checkpoints/eval_model/FaceNet_facescrub.tar'
    _, fn_acc = finetune_eval_facenet(
        train_loader, val_loader, num_classes,
        './checkpoints/eval_model/FaceNet_95.88.tar', facenet_path, device, epochs=25,
    )

    pub_set = CelebAGanPublicDataset(
        './datasets/celeba/meta/ganset.txt', './datasets/celeba/img_align_celeba',
        augment=True, max_samples=None,
    )
    pub_loader = DataLoader(pub_set, batch_size=128, shuffle=True, num_workers=4, pin_memory=True)
    students, kd_res = distill_auxiliary_models(
        vgg_model, pub_loader, val_loader, num_classes,
        './checkpoints/aug_ckp/facescrub', device, epochs=20, temp=2.0,
    )

    pub_set_5k = CelebAGanPublicDataset(
        './datasets/celeba/meta/ganset.txt', './datasets/celeba/img_align_celeba',
        augment=False, max_samples=5000,
    )
    pub_loader_5k = DataLoader(pub_set_5k, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
    preg_meta = generate_preg(
        {'VGG16': vgg_model, **students}, pub_loader_5k, './checkpoints/p_reg', device
    )

    # Strict=True reload self-check via Classifier wrapper
    check_specs = [
        ('VGG16', vgg_path),
        ('FaceNet', facenet_path),
        ('efficientnet_b0', kd_res['efficientnet_b0']['path']),
        ('efficientnet_b1', kd_res['efficientnet_b1']['path']),
        ('efficientnet_b2', kd_res['efficientnet_b2']['path']),
    ]
    for arch, ckpt_p in check_specs:
        m = Classifier(num_classes=num_classes, architecture=arch, pretrained=False, resume_path=ckpt_p)
        del m
    print("[Self-Check] All 5 models loaded with Classifier(..., strict=True) successfully.")

    summary = {
        'num_classes': num_classes,
        'train_samples': len(train_set),
        'val_samples': len(val_set),
        'vgg16': {'path': vgg_path, 'val_acc': vgg_acc},
        'facenet': {'path': facenet_path, 'val_acc': fn_acc},
        'auxiliary': kd_res,
        'p_reg': preg_meta,
    }
    with open('./results/facescrub_VGG16/prep_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print("PREP_SUMMARY:", json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
