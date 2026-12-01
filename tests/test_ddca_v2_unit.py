"""Offline unit tests for DDCA-A3-M4-v2.1 core mechanisms (no weights or datasets required)."""

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attacks import ddca_v2, ddca_v2_ablation
from attacks.optimize import Optimization


class _TinyConvNet(nn.Module):
    """Lightweight CNN with multiple BatchNorm2d layers for offline verification."""

    def __init__(self, num_bns=6, num_classes=10):
        super().__init__()
        self.name = "TinyConv"
        layers = [nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=False)]
        for _ in range(num_bns - 1):
            layers.extend([nn.Conv2d(16, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=False)])
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(16, num_classes)

    def forward(self, x):
        feat = self.features(x).mean(dim=(2, 3))
        logits = self.head(feat)
        return feat, logits


class _DummyOpt:
    """Minimal Optimization stub for testing ddca_aligned_gradient."""

    def __init__(self, models):
        self.targetnets = models
        self.use_poincare_loss = False
        self.identity_weight = 100.0
        self.attack_loss = "logit_loss"
        self.criterion = nn.CrossEntropyLoss()
        self.lam = 1.0

    @staticmethod
    def iden_loss(targetnets, x_in, y_in, attack_loss, criterion, lam):
        total = 0.0
        for net in targetnets:
            _, logits = net(x_in)
            total = total - logits.gather(1, y_in[:, None]).mean()
        return total / len(targetnets)


def test_per_sample_norm_isolation():
    torch.manual_seed(0)
    x = torch.randn(4, 3, 16, 16)
    x_outlier = x.clone()
    x_outlier[0] = x_outlier[0] * 15.0 + 10.0

    norm_a, _ = ddca_v2._normalize_generated_images_with_range(x, per_sample=True)
    norm_b, rng_b = ddca_v2._normalize_generated_images_with_range(x_outlier, per_sample=True)

    diff = (norm_a[1:] - norm_b[1:]).abs().max().item()
    assert diff < 1e-7, f"Outlier sample polluted peer samples: max_diff={diff}"
    assert rng_b.shape == (4, 1, 1, 1)
    assert norm_b.min().item() >= -1e-6 and norm_b.max().item() <= 1.0 + 1e-6


def test_deadzone_anchor_chain_rule():
    torch.manual_seed(1)
    x_raw = torch.randn(4, 3, 16, 16) * 1.2
    # Inject out-of-range pixels above threshold 1.5
    x_raw[0, 0, 0, 0] = 3.2
    x_raw[1, 1, 2, 2] = -2.8

    w = 0.05
    thresh = 1.5

    # Method 1: explicit autograd through normalization + explicit soft-anchor loss
    x1 = x_raw.detach().clone().requires_grad_(True)
    imgs1, img_range1 = ddca_v2._normalize_generated_images_with_range(x1, per_sample=True)
    grad_x = torch.randn_like(imgs1)
    # Note: analytic deadzone gradient corresponds to 0.5 * w * relu(|x| - thresh)^2
    anchor_loss = 0.5 * w * (x1.abs() - thresh).clamp_min(0.0).pow(2).sum()
    g_autograd = torch.autograd.grad(
        (imgs1 * grad_x).sum() + anchor_loss, x1, retain_graph=False
    )[0]

    # Method 2: single merged backward pass used in ddca_v2.gmi_ddca
    x2 = x_raw.detach().clone().requires_grad_(True)
    _, img_range2 = ddca_v2._normalize_generated_images_with_range(x2, per_sample=True)
    x_det = x2.detach()
    excess = (x_det.abs() - thresh).clamp_min(0.0)
    grad_range = (w * x_det.sign() * excess).clamp(-0.5, 0.5)
    grad_x_raw = grad_x / img_range2 + grad_range
    g_merged = torch.autograd.grad(outputs=x2, inputs=x2, grad_outputs=grad_x_raw)[0]

    err = (g_autograd - g_merged).abs().max().item()
    assert err < 1e-6, f"Chain-rule mismatch: err={err}"

    # Deadzone check: |x_raw| <= 1.5 must receive zero grad_range
    mask_in = x_det.abs() <= thresh
    assert grad_range[mask_in].abs().max().item() == 0.0


def test_antithetic_bn_perturbation_and_eval_freeze():
    torch.manual_seed(2)
    net = _TinyConvNet(num_bns=6).eval()
    bns = [m for m in net.modules() if isinstance(m, nn.BatchNorm2d)]
    orig_means = [b.running_mean.clone() for b in bns]
    orig_vars = [b.running_var.clone() for b in bns]

    with ddca_v2.AntitheticChannelPerturbation([net], depth_range=(0.35, 0.85), max_clip=0.35, depth_norm=True) as ctx:
        L = ctx.layer_counts[0]
        assert L >= 1
        assert abs(ctx.layer_scales[0] - 1.0 / math.sqrt(L)) < 1e-7

        # Verify symmetric (1 + xi, 1 - xi) mean = 1 in hook
        ctx.enabled = True
        ctx.sigma_eff = 0.25
        ctx.pair_batch_size = 2
        hook_fn = ctx._make_hook(ctx.layer_scales[0])
        dummy_act = torch.ones(4, 16, 8, 8)
        perturbed = hook_fn(bns[0], (dummy_act,), dummy_act)
        pair_mean = 0.5 * (perturbed[:2] + perturbed[2:])
        assert (pair_mean - 1.0).abs().max().item() < 1e-6

        x = torch.randn(4, 3, 16, 16)
        _ = net(x)

    for b, om, ov in zip(bns, orig_means, orig_vars):
        assert torch.equal(b.running_mean, om), "BatchNorm running_mean mutated during eval!"
        assert torch.equal(b.running_var, ov), "BatchNorm running_var mutated during eval!"


def test_ddca_aligned_gradient_variants():
    torch.manual_seed(3)
    models = [_TinyConvNet(num_bns=6).eval(), _TinyConvNet(num_bns=8).eval()]
    opt = _DummyOpt(models)
    imgs = torch.rand(4, 3, 32, 32)
    targets = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    cfg = ddca_v2._parse_ddca_config({
        "ddca_num_pairs": 2,
        "ddca_pair_group": 2,
        "ddca_huber_mult": 0.0,
        "ddca_use_mmse": False,
        "use_bf16": False,
    })
    with ddca_v2.AntitheticChannelPerturbation(models) as ctx:
        g, diag = ddca_v2.ddca_aligned_gradient(opt, ctx, imgs, targets, 0.5, cfg, collect_diag=True)
    assert g.shape == imgs.shape
    assert torch.isfinite(g).all()
    assert abs(diag["mean_wiener_w"] - 1.0) < 1e-6
    assert diag["huber_clip_rate"] == 0.0

    # Check ablation dual-domain toggles (S1 input-only and S2 model-only)
    for extra in (
        {"ddca_use_input_pert": True, "ddca_use_model_pert": False},
        {"ddca_use_input_pert": False, "ddca_use_model_pert": True},
    ):
        cfg_ab = ddca_v2_ablation._parse_ddca_config({
            "ddca_num_pairs": 2,
            "ddca_pair_group": 2,
            "ddca_huber_mult": 0.0,
            "ddca_use_mmse": False,
            "use_bf16": False,
            **extra,
        })
        with ddca_v2_ablation.AntitheticChannelPerturbation(models) as ctx_ab:
            g_ab, _ = ddca_v2_ablation.ddca_aligned_gradient(opt, ctx_ab, imgs, targets, 0.5, cfg_ab)
        assert g_ab.shape == imgs.shape and torch.isfinite(g_ab).all()


def test_install_method_bindings():
    for m in ("baseline", "paa", "taa", "ddca"):
        ddca_v2.install_method(Optimization, m)
        assert callable(Optimization.gmi_optimize)
    for m in ("baseline", "baseline_stab", "paa", "taa", "ddca"):
        ddca_v2_ablation.install_method(Optimization, m)
        assert callable(Optimization.gmi_optimize)


if __name__ == "__main__":
    tests = [
        test_per_sample_norm_isolation,
        test_deadzone_anchor_chain_rule,
        test_antithetic_bn_perturbation_and_eval_freeze,
        test_ddca_aligned_gradient_variants,
        test_install_method_bindings,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"All {len(tests)} DDCA-v2.1 offline unit tests PASSED.")
