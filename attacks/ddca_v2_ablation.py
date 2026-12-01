"""DDCA and Mega-Batch + BF16 implementations (single-pass G synthesis, zero .item() sync)."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from attacks.optimize import build_transformations
from losses.poincare import poincare_loss


def _unwrap_module(module):
    """Unwrap DataParallel wrapper if present."""
    if isinstance(module, torch.nn.DataParallel):
        return module.module
    return module


def _normalize_generated_images_with_range(images, per_sample=False):
    """Normalize generated images to [0, 1] using detached extrema and return range."""
    if per_sample:
        dims = tuple(range(1, images.ndim))
        img_min = images.amin(dim=dims, keepdim=True).detach()
        img_max = images.amax(dim=dims, keepdim=True).detach()
    else:
        img_min = images.min().detach()
        img_max = images.max().detach()
    img_range = (img_max - img_min).clamp_min(1e-8)
    return (images - img_min) / img_range, img_range


def _normalize_generated_images(images, per_sample=False):
    """Normalize generated images to [0, 1] using detached per-sample or batch extrema."""
    imgs_norm, _ = _normalize_generated_images_with_range(images, per_sample=per_sample)
    return imgs_norm


def _build_affine_grid(N, H, W, scale, angle_rad, tx, ty, flip_sign, device, dtype):
    """Build 2D affine sampling grid for batch size N."""
    cos_a = torch.cos(angle_rad)
    sin_a = torch.sin(angle_rad)
    theta = torch.zeros(N, 2, 3, device=device, dtype=dtype)
    theta[:, 0, 0] = flip_sign * scale * cos_a
    theta[:, 0, 1] = -flip_sign * scale * sin_a
    theta[:, 0, 2] = flip_sign * tx
    theta[:, 1, 0] = scale * sin_a
    theta[:, 1, 1] = scale * cos_a
    theta[:, 1, 2] = ty
    return F.affine_grid(theta, size=(N, 3, H, W), align_corners=False)


class AntitheticChannelPerturbation:
    """
    Model-domain antithetic channel perturbation with depth-normalized variance.
    Supports mega-batch inputs laid out as [G, 2, B, C, H, W].flatten(0, 2):
    each of the G groups applies (1 + xi_g) to its first B samples and (1 - xi_g)
    to its second B samples, preserving exact first-order mean = 1.
    """

    def __init__(self, models, depth_range=(0.35, 0.85), max_clip=0.35, depth_norm=True):
        if isinstance(models, (list, tuple)):
            self.models = list(models)
        else:
            self.models = [models]
        self.depth_range = depth_range
        self.max_clip = float(max_clip)
        self.depth_norm = bool(depth_norm)
        self.sigma_eff = 0.0
        self.enabled = False
        self.pair_batch_size = None
        self._handles = []
        self.layer_counts = []
        self.layer_scales = []

    def _select_layers_for_model(self, model):
        inner = _unwrap_module(model)
        bns = [m for m in inner.modules() if isinstance(m, nn.BatchNorm2d)]
        candidates = bns if len(bns) >= 3 else [
            m for m in inner.modules() if isinstance(m, nn.Conv2d)
        ]
        n = len(candidates)
        if n == 0:
            return []
        lo = max(1, int(n * self.depth_range[0]))
        if lo >= n:
            lo = max(0, n - 1)
        hi = max(lo + 1, int(n * self.depth_range[1]))
        hi = min(hi, n)
        return candidates[lo:hi]

    def _make_hook(self, layer_scale):
        def _hook_fn(module, inputs, output):
            if (not self.enabled) or self.sigma_eff <= 0.0:
                return output
            if output.dim() != 4:
                return output
            total = output.size(0)
            B_pair = self.pair_batch_size
            if B_pair is None or B_pair <= 0 or (total % (2 * B_pair) != 0):
                if total % 2 != 0:
                    return output
                B_pair = total // 2
            G = total // (2 * B_pair)
            C = output.size(1)
            sigma_layer = self.sigma_eff * layer_scale
            xi = torch.randn(G, 1, B_pair, C, 1, 1, device=output.device, dtype=output.dtype) * sigma_layer
            xi = xi.clamp(-self.max_clip, self.max_clip)
            scale = torch.cat([1.0 + xi, 1.0 - xi], dim=1).reshape(total, C, 1, 1)
            return output * scale

        return _hook_fn

    def __enter__(self):
        self._handles.clear()
        self.layer_counts.clear()
        self.layer_scales.clear()
        for m in self.models:
            layers = self._select_layers_for_model(m)
            L_i = len(layers)
            layer_scale = (1.0 / math.sqrt(max(L_i, 1))) if self.depth_norm else 1.0
            self.layer_counts.append(L_i)
            self.layer_scales.append(layer_scale)
            hook_fn = self._make_hook(layer_scale)
            for layer in layers:
                self._handles.append(layer.register_forward_hook(hook_fn))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self._handles:
            h.remove()
        self._handles.clear()


def _parse_ddca_config(attack_config):
    """Parse and validate DDCA hyperparameters from attack_config."""
    cfg = {
        'num_pairs': int(attack_config.get('ddca_num_pairs', 12)),
        'scale_start': float(attack_config.get('ddca_scale_start', 0.94)),
        'scale_end': float(attack_config.get('ddca_scale_end', 0.985)),
        'deg_start': float(attack_config.get('ddca_deg_start', 3.0)),
        'deg_end': float(attack_config.get('ddca_deg_end', 0.5)),
        'shift_start': float(attack_config.get('ddca_shift_start', 0.03)),
        'shift_end': float(attack_config.get('ddca_shift_end', 0.01)),
        'alpha_start': float(attack_config.get('ddca_alpha_start', 0.004)),
        'alpha_end': float(attack_config.get('ddca_alpha_end', 0.001)),
        'bright_max': float(attack_config.get('ddca_bright_max', 0.025)),
        'use_model_pert': bool(attack_config.get('ddca_use_model_pert', True)),
        'depth_min': float(attack_config.get('ddca_depth_min', 0.35)),
        'depth_max': float(attack_config.get('ddca_depth_max', 0.85)),
        'depth_norm': bool(attack_config.get('ddca_depth_norm', True)),
        'sigma_eff_start': float(attack_config.get('ddca_sigma_eff_start', 0.30)),
        'sigma_eff_end': float(attack_config.get('ddca_sigma_eff_end', 0.10)),
        'max_clip': float(attack_config.get('ddca_max_clip', 0.35)),
        'huber_mult': float(attack_config.get('ddca_huber_mult', 1.5)),
        'use_mmse': bool(attack_config.get('ddca_use_mmse', True)),
        'tau_mmse': float(attack_config.get('ddca_tau_mmse', 0.35)),
        'use_input_pert': bool(attack_config.get('ddca_use_input_pert', True)),
        'per_sample_norm': bool(attack_config.get('ddca_per_sample_norm', False)),
        'cosine_start_ratio': float(attack_config.get('ddca_cosine_start_ratio', 0.5)),
        'range_reg_weight': float(attack_config.get('ddca_range_reg_weight', 0.0)),
        'range_reg_thresh': float(attack_config.get('ddca_range_reg_thresh', 1.5)),
        'use_sam': bool(attack_config.get('ddca_use_sam', False)),
        'sam_start_ratio': float(attack_config.get('ddca_sam_start_ratio', 0.40)),
        'sam_alpha': float(attack_config.get('ddca_sam_alpha', 0.003)),
        'use_cosine_lr': bool(attack_config.get('ddca_use_cosine_lr', False)),
        'eta_min_ratio': float(attack_config.get('ddca_eta_min_ratio', 0.2)),
        'use_late_ema': bool(attack_config.get('ddca_use_late_ema', False)),
        'ema_start_ratio': float(attack_config.get('ddca_ema_start_ratio', 0.85)),
        'ema_decay': float(attack_config.get('ddca_ema_decay', 0.85)),
        'pair_group': int(attack_config.get('ddca_pair_group', 4)),
        'use_bf16': bool(attack_config.get('use_bf16', True)),
    }
    if cfg['num_pairs'] < 1:
        raise ValueError('ddca_num_pairs must be >= 1')
    return cfg


def _eval_ensemble_loss(opt_self, x_in, y_in, use_bf16=True):
    """Evaluate real ensemble identity loss under optional BF16 autocast."""
    amp_enabled = bool(use_bf16 and x_in.is_cuda)
    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=amp_enabled):
        if opt_self.use_poincare_loss:
            _, outputs = opt_self.targetnets[0](x_in)
            return poincare_loss(outputs, y_in).mean()
        if opt_self.identity_weight <= 0:
            return torch.tensor(0.0, device=x_in.device, dtype=torch.float32)
        iden_loss = opt_self.iden_loss(
            opt_self.targetnets, x_in, y_in, opt_self.attack_loss, opt_self.criterion, opt_self.lam
        )
        return iden_loss * opt_self.identity_weight


def ddca_aligned_gradient(
    opt_self,
    hook_ctx,
    imgs_det,
    targets_batch,
    step_ratio,
    cfg,
    collect_diag=False,
):
    """Compute DDCA aligned pixel gradient [B, C, H, W] using Mega-Batch + optional BF16."""
    B, C, H, W = imgs_det.shape
    device, dtype = imgs_det.device, imgs_det.dtype
    M = cfg['num_pairs']
    use_bf16 = cfg['use_bf16']

    r = 0.5 * (1.0 + math.cos(math.pi * step_ratio))
    scale_min = cfg['scale_end'] - (cfg['scale_end'] - cfg['scale_start']) * r
    max_deg = cfg['deg_end'] + (cfg['deg_start'] - cfg['deg_end']) * r
    max_shift = cfg['shift_end'] + (cfg['shift_start'] - cfg['shift_end']) * r
    alpha_noise = cfg['alpha_end'] + (cfg['alpha_start'] - cfg['alpha_end']) * r
    bright_amp = cfg['bright_max'] * (0.3 + 0.7 * r)
    sigma_eff = cfg['sigma_eff_end'] + (cfg['sigma_eff_start'] - cfg['sigma_eff_end']) * r

    x_det = imgs_det.detach()
    dyn_range = (
        x_det.amax(dim=(1, 2, 3), keepdim=True)
        - x_det.amin(dim=(1, 2, 3), keepdim=True)
    ).clamp(min=1e-6)

    g_raw_diag = None
    if collect_diag:
        hook_ctx.enabled = False
        x_raw_req = x_det.detach().requires_grad_(True)
        loss_raw = _eval_ensemble_loss(opt_self, x_raw_req, targets_batch, use_bf16=use_bf16)
        g_raw_diag = torch.autograd.grad(loss_raw, x_raw_req, retain_graph=False)[0].detach().float()

    if cfg['use_sam'] and step_ratio >= cfg['sam_start_ratio']:
        if g_raw_diag is not None:
            g0 = g_raw_diag
        else:
            hook_ctx.enabled = False
            x_s = x_det.detach().requires_grad_(True)
            loss_clean = _eval_ensemble_loss(opt_self, x_s, targets_batch, use_bf16=use_bf16)
            g0 = torch.autograd.grad(loss_clean, x_s, retain_graph=False)[0].detach().float()
        g0_norm = g0.flatten(1).norm(dim=1).view(B, 1, 1, 1).clamp(min=1e-8)
        sam_decay = min(1.0, max(0.0, (1.0 - step_ratio) / 0.15)) if step_ratio > 0.85 else 1.0
        rho = (cfg['sam_alpha'] * sam_decay) * dyn_range * math.sqrt(C * H * W)
        x_base_det = (x_det + rho * g0 / g0_norm).detach()
    else:
        x_base_det = x_det

    flip_schedule = torch.ones(M, device=device, dtype=dtype)
    flip_schedule[M // 2:] = -1.0

    sigma_pix = alpha_noise * dyn_range  # [B, 1, 1, 1]
    max_rad = max_deg * math.pi / 180.0
    pair_group = max(1, int(cfg['pair_group']))

    hook_ctx.enabled = cfg['use_model_pert']
    hook_ctx.sigma_eff = sigma_eff if cfg['use_model_pert'] else 0.0
    hook_ctx.pair_batch_size = B

    pair_grads = []
    loss_sum = 0.0

    for m0 in range(0, M, pair_group):
        g_cur = min(pair_group, M - m0)
        N = g_cur * B

        x_g = x_base_det.unsqueeze(0).expand(g_cur, B, C, H, W).clone().detach().requires_grad_(True)
        if cfg['use_input_pert']:
            flip_g = flip_schedule[m0:m0 + g_cur].unsqueeze(1).expand(g_cur, B).reshape(N)
            scale_g = torch.empty(N, device=device, dtype=dtype).uniform_(scale_min, 1.0)
            angle_g = torch.empty(N, device=device, dtype=dtype).uniform_(-max_rad, max_rad)
            shift_lim = torch.clamp(1.0 - scale_g, max=max_shift)
            tx_g = (torch.rand(N, device=device, dtype=dtype) * 2.0 - 1.0) * shift_lim
            ty_g = (torch.rand(N, device=device, dtype=dtype) * 2.0 - 1.0) * shift_lim

            grid_pos = _build_affine_grid(N, H, W, scale_g, +angle_g, +tx_g, +ty_g, flip_g, device, dtype)
            grid_neg = _build_affine_grid(N, H, W, scale_g, -angle_g, -tx_g, -ty_g, flip_g, device, dtype)

            x_g_flat = x_g.reshape(N, C, H, W)
            x_pos = F.grid_sample(x_g_flat, grid_pos, mode='bilinear', padding_mode='reflection', align_corners=False).view(g_cur, B, C, H, W)
            x_neg = F.grid_sample(x_g_flat, grid_neg, mode='bilinear', padding_mode='reflection', align_corners=False).view(g_cur, B, C, H, W)

            if bright_amp > 0.0:
                db = (torch.rand(g_cur, B, 1, 1, 1, device=device, dtype=dtype) * 2.0 - 1.0) * (bright_amp * dyn_range.unsqueeze(0))
                x_pos = x_pos + db
                x_neg = x_neg - db
            if alpha_noise > 0.0:
                eps = torch.randn_like(x_pos) * sigma_pix.unsqueeze(0)
                x_pos = x_pos + eps
                x_neg = x_neg - eps

            x_mega = torch.stack([x_pos, x_neg], dim=1).reshape(2 * N, C, H, W)
        else:
            x_mega = x_g.unsqueeze(1).expand(g_cur, 2, B, C, H, W).reshape(2 * N, C, H, W)
        y_mega = targets_batch.view(1, 1, B).expand(g_cur, 2, B).reshape(2 * N)

        loss_mega = _eval_ensemble_loss(opt_self, x_mega, y_mega, use_bf16=use_bf16)
        grad_g = torch.autograd.grad(loss_mega * float(g_cur), x_g, retain_graph=False)[0].detach().float()
        pair_grads.append(grad_g)
        if collect_diag:
            loss_sum += float(loss_mega.detach().item()) * float(g_cur)

    hook_ctx.enabled = False
    hook_ctx.pair_batch_size = None
    G_stack = torch.cat(pair_grads, dim=0)  # [M, B, C, H, W]

    if cfg['huber_mult'] > 0.0:
        norms = G_stack.flatten(2).norm(dim=2)
        med_norm = norms.median(dim=0, keepdim=True).values
        clip_coef = (cfg['huber_mult'] * med_norm / (norms + 1e-8)).clamp(max=1.0)
        G_clip = G_stack * clip_coef.view(M, B, 1, 1, 1)
    else:
        clip_coef = torch.ones((M, B), device=device, dtype=torch.float32)
        G_clip = G_stack

    mu = G_clip.mean(dim=0)
    if cfg['use_mmse'] and cfg['tau_mmse'] > 0.0 and M > 1:
        var = G_clip.var(dim=0, unbiased=True)
        mu_sq = mu.pow(2)
        eps_rel = 1e-8 * mu_sq.mean(dim=(1, 2, 3), keepdim=True).clamp(min=1e-20)
        wiener_w = mu_sq / (mu_sq + cfg['tau_mmse'] * (var / M) + eps_rel)
        grad_out = mu * wiener_w
    else:
        wiener_w = torch.ones_like(mu)
        grad_out = mu

    diag = {}
    if collect_diag:
        diag['mean_loss'] = loss_sum / M
        diag['mean_wiener_w'] = float(wiener_w.mean().item())
        diag['huber_clip_rate'] = float((clip_coef < 0.999).float().mean().item())
        if M > 1:
            g_flat = G_stack.flatten(2)
            pair_cos = F.cosine_similarity(g_flat[:-1], g_flat[1:], dim=2).mean().item()
        else:
            pair_cos = 1.0
        diag['pair_cos'] = float(pair_cos)
        if g_raw_diag is not None:
            grad_cos_raw = F.cosine_similarity(
                grad_out.flatten(1), g_raw_diag.flatten(1), dim=1
            ).mean().item()
            norm_out = grad_out.flatten(1).norm(dim=1)
            norm_raw = g_raw_diag.flatten(1).norm(dim=1).clamp(min=1e-8)
            diag['grad_cos_raw'] = float(grad_cos_raw)
            diag['norm_ratio'] = float((norm_out / norm_raw).mean().item())

    return grad_out.detach(), diag


def gmi_ddca(self, batch_i, z_batch, targets_batch, num_iterations):
    """Run GMI optimization with single-pass G(z) + Mega-Batch BF16 DDCA."""
    cfg = _parse_ddca_config(self.attack_config)
    targets_batch = targets_batch.view(-1).long().to(z_batch.device)
    z_batch = z_batch.detach().float()
    velocity = torch.zeros_like(z_batch)
    self.generator.eval()

    z_ema = None
    ema_start = int(num_iterations * cfg['ema_start_ratio'])
    print_every = 10 if self.stylegan else 100

    with AntitheticChannelPerturbation(
        self.targetnets,
        depth_range=(cfg['depth_min'], cfg['depth_max']),
        max_clip=cfg['max_clip'],
        depth_norm=cfg['depth_norm'],
    ) as hook_ctx:
        for iteration in range(num_iterations):
            step_ratio = iteration / max(num_iterations - 1, 1)
            is_log = bool(self.log_progress and (iteration == 0 or (iteration + 1) % print_every == 0))

            z_req = z_batch.detach().requires_grad_(True)
            if self.stylegan:
                x_raw = self.generator.synthesis(z_req, noise_mode='const', force_fp32=True)
            else:
                x_raw = self.generator(z_req)
            imgs, img_range = _normalize_generated_images_with_range(
                x_raw, per_sample=cfg['per_sample_norm']
            )

            grad_x, diag = ddca_aligned_gradient(
                opt_self=self,
                hook_ctx=hook_ctx,
                imgs_det=imgs.detach(),
                targets_batch=targets_batch,
                step_ratio=step_ratio,
                cfg=cfg,
                collect_diag=is_log,
            )

            if cfg['range_reg_weight'] > 0.0:
                x_det = x_raw.detach()
                excess = (x_det.abs() - cfg['range_reg_thresh']).clamp_min(0.0)
                grad_range = (cfg['range_reg_weight'] * x_det.sign() * excess).clamp(-0.5, 0.5)
                grad_x_raw = grad_x / img_range + grad_range
                z_grad = torch.autograd.grad(
                    outputs=x_raw,
                    inputs=z_req,
                    grad_outputs=grad_x_raw,
                    retain_graph=False,
                )[0].detach()
            else:
                z_grad = torch.autograd.grad(
                    outputs=imgs,
                    inputs=z_req,
                    grad_outputs=grad_x,
                    retain_graph=False,
                )[0].detach()

            cs = cfg['cosine_start_ratio']
            if cfg['use_cosine_lr'] and step_ratio >= cs:
                cos_r = 0.5 * (1.0 + math.cos(math.pi * (step_ratio - cs) / max(1.0 - cs, 1e-8)))
                cur_lr = self.lr * (cfg['eta_min_ratio'] + (1.0 - cfg['eta_min_ratio']) * cos_r)
            else:
                cur_lr = self.lr

            v_prev = velocity.clone()
            velocity = self.momentum * velocity - cur_lr * z_grad
            z_batch = z_batch - self.momentum * v_prev + (1.0 + self.momentum) * velocity
            z_batch = torch.clamp(z_batch.detach(), -self.clip_range, self.clip_range).float()

            if cfg['use_late_ema'] and iteration >= ema_start:
                d = cfg['ema_decay']
                z_ema = z_batch.clone() if z_ema is None else (d * z_ema + (1.0 - d) * z_batch)

            if is_log:
                with torch.no_grad():
                    _, outputs = self.targetnets[0](imgs.detach())
                    target_conf = outputs.softmax(dim=1).gather(1, targets_batch[:, None]).mean().item()
                print(
                    f'DDCA iteration {iteration + 1}: '
                    f'loss={diag["mean_loss"]:.4f}, '
                    f'target_conf={target_conf:.4f}, '
                    f'grad_norm={z_grad.norm().item():.4f}, '
                    f'wiener_w={diag["mean_wiener_w"]:.4f}, '
                    f'clip_rate={diag["huber_clip_rate"]:.3f}, '
                    f'pair_cos={diag["pair_cos"]:.4f}, '
                    f'grad_cos_raw={diag.get("grad_cos_raw", 0.0):.4f}, '
                    f'norm_ratio={diag.get("norm_ratio", 0.0):.3f}'
                )

    z_final = z_ema if (cfg['use_late_ema'] and z_ema is not None) else z_batch
    return z_final.detach()


def gmi_baseline_stab(self, batch_i, z_batch, targets_batch, num_iterations):
    """Single-view (K=1) Baseline with v2.1 stabilization (per-sample norm + deadzone anchor + cosine LR + late EMA)."""
    cfg = _parse_ddca_config(self.attack_config)
    targets_batch = targets_batch.view(-1).long().to(z_batch.device)
    z_batch = z_batch.detach().float()
    velocity = torch.zeros_like(z_batch)
    self.generator.eval()

    z_ema = None
    ema_start = int(num_iterations * cfg['ema_start_ratio'])
    print_every = 10 if self.stylegan else 100

    for iteration in range(num_iterations):
        step_ratio = iteration / max(num_iterations - 1, 1)
        is_log = bool(self.log_progress and (iteration == 0 or (iteration + 1) % print_every == 0))

        z_req = z_batch.detach().requires_grad_(True)
        if self.stylegan:
            x_raw = self.generator.synthesis(z_req, noise_mode='const', force_fp32=True)
        else:
            x_raw = self.generator(z_req)
        imgs, img_range = _normalize_generated_images_with_range(
            x_raw, per_sample=cfg['per_sample_norm']
        )

        imgs_det = imgs.detach().requires_grad_(True)
        loss_x = _eval_ensemble_loss(self, imgs_det, targets_batch, use_bf16=cfg['use_bf16'])
        grad_x = torch.autograd.grad(loss_x, imgs_det, retain_graph=False)[0].detach().float()

        if cfg['range_reg_weight'] > 0.0:
            x_det = x_raw.detach()
            excess = (x_det.abs() - cfg['range_reg_thresh']).clamp_min(0.0)
            grad_range = (cfg['range_reg_weight'] * x_det.sign() * excess).clamp(-0.5, 0.5)
            grad_x_raw = grad_x / img_range + grad_range
            z_grad = torch.autograd.grad(
                outputs=x_raw, inputs=z_req, grad_outputs=grad_x_raw, retain_graph=False
            )[0].detach()
        else:
            z_grad = torch.autograd.grad(
                outputs=imgs, inputs=z_req, grad_outputs=grad_x, retain_graph=False
            )[0].detach()

        cs = cfg['cosine_start_ratio']
        if cfg['use_cosine_lr'] and step_ratio >= cs:
            cos_r = 0.5 * (1.0 + math.cos(math.pi * (step_ratio - cs) / max(1.0 - cs, 1e-8)))
            cur_lr = self.lr * (cfg['eta_min_ratio'] + (1.0 - cfg['eta_min_ratio']) * cos_r)
        else:
            cur_lr = self.lr

        v_prev = velocity.clone()
        velocity = self.momentum * velocity - cur_lr * z_grad
        z_batch = z_batch - self.momentum * v_prev + (1.0 + self.momentum) * velocity
        z_batch = torch.clamp(z_batch.detach(), -self.clip_range, self.clip_range).float()

        if cfg['use_late_ema'] and iteration >= ema_start:
            d = cfg['ema_decay']
            z_ema = z_batch.clone() if z_ema is None else (d * z_ema + (1.0 - d) * z_batch)

        if is_log:
            with torch.no_grad():
                _, outputs = self.targetnets[0](imgs.detach())
                conf = outputs.softmax(dim=1).gather(1, targets_batch[:, None])
                print(
                    f'StabBase iteration {iteration + 1}: \t total_loss={loss_x.item():.4f} \t '
                    f'grad_norm={z_grad.norm().item():.4f} \t '
                    f'mean_conf={conf.mean().item():.4f} ({conf.min().item():.4f}, {conf.max().item():.4f})'
                )

    z_final = z_ema if (cfg['use_late_ema'] and z_ema is not None) else z_batch
    return z_final.detach()


def gmi_baseline_fast(self, batch_i, z_batch, targets_batch, num_iterations):
    """Mathematically equivalent Baseline with zero .item() sync and optional BF16."""
    use_bf16 = bool(self.attack_config.get('use_bf16', True))
    targets_batch = targets_batch.view(-1).long().to(z_batch.device)
    z_batch = z_batch.detach().float()
    v = torch.zeros_like(z_batch)
    self.generator.eval()
    print_every = 10 if self.stylegan else 100

    for i in range(num_iterations):
        z_req = z_batch.detach().requires_grad_(True)
        if self.stylegan:
            imgs = _normalize_generated_images(
                self.generator.synthesis(z_req, noise_mode='const', force_fp32=True)
            )
        else:
            imgs = self.generator(z_req)

        loss_x = _eval_ensemble_loss(self, imgs, targets_batch, use_bf16=use_bf16)
        z_grad = torch.autograd.grad(loss_x, z_req, retain_graph=False)[0].detach().float()

        v_prev = v.clone()
        v = self.momentum * v - self.lr * z_grad
        z_batch = z_batch - self.momentum * v_prev + (1.0 + self.momentum) * v
        z_batch = torch.clamp(z_batch.detach(), -self.clip_range, self.clip_range).float()

        if self.log_progress and (i == 0 or (i + 1) % print_every == 0):
            with torch.no_grad():
                _, outputs = self.targetnets[0](imgs.detach())
                conf = outputs.softmax(dim=1).gather(1, targets_batch[:, None])
                print(
                    f'iteration {i + 1}: \t total_loss={loss_x.item():.4f} \t '
                    f'mean_conf={conf.mean().item():.4f} ({conf.min().item():.4f}, {conf.max().item():.4f})'
                )

    return z_batch.detach()


def gmi_paa_fast(self, batch_i, z_batch, targets_batch, num_iterations):
    """Mathematically equivalent PAA with single-pass G(z), Mega-Batch views, zero .item() sync, and BF16."""
    num_samples = 50
    stdev_spread = 0.003
    view_group = max(1, int(self.attack_config.get('paa_view_group', 10)))
    use_bf16 = bool(self.attack_config.get('use_bf16', True))

    targets_batch = targets_batch.view(-1).long().to(z_batch.device)
    z_batch = z_batch.detach().float()
    v = torch.zeros_like(z_batch)
    self.generator.eval()
    print_every = 10 if self.stylegan else 100

    for i in range(num_iterations):
        z_req = z_batch.detach().requires_grad_(True)
        if self.stylegan:
            imgs = self.generator.synthesis(z_req, noise_mode='const', force_fp32=True)
        else:
            imgs = self.generator(z_req)

        imgs_det = imgs.detach()
        B, C, H, W = imgs_det.shape
        sigma = stdev_spread * (imgs_det.amax() - imgs_det.amin()).clamp_min(1e-8)
        smooth_grad = torch.zeros_like(imgs_det, dtype=torch.float32)

        for v0 in range(0, num_samples, view_group):
            v_cur = min(view_group, num_samples - v0)
            x_det = imgs_det.detach().requires_grad_(True)
            noisy = x_det.unsqueeze(0) + torch.randn((v_cur, B, C, H, W), device=x_det.device, dtype=x_det.dtype) * sigma
            vmin = noisy.amin(dim=(1, 2, 3, 4), keepdim=True).detach()
            vmax = noisy.amax(dim=(1, 2, 3, 4), keepdim=True).detach()
            noisy = (noisy - vmin) / (vmax - vmin).clamp_min(1e-8)

            noisy_flat = noisy.reshape(v_cur * B, C, H, W)
            y_v = targets_batch.unsqueeze(0).expand(v_cur, B).reshape(v_cur * B)
            loss_v = _eval_ensemble_loss(self, noisy_flat, y_v, use_bf16=use_bf16)
            grad_v = torch.autograd.grad(loss_v * float(v_cur), x_det, retain_graph=False)[0].detach().float()
            smooth_grad.add_(grad_v, alpha=1.0 / float(num_samples))

        z_grad = torch.autograd.grad(
            outputs=imgs,
            inputs=z_req,
            grad_outputs=smooth_grad,
            retain_graph=False,
        )[0].detach()

        v_prev = v.clone()
        v = self.momentum * v - self.lr * z_grad
        z_batch = z_batch - self.momentum * v_prev + (1.0 + self.momentum) * v
        z_batch = torch.clamp(z_batch.detach(), -self.clip_range, self.clip_range).float()

        if self.log_progress and (i == 0 or (i + 1) % print_every == 0):
            with torch.no_grad():
                _, outputs = self.targetnets[0](imgs_det)
                conf = outputs.softmax(dim=1).gather(1, targets_batch[:, None])
                print(
                    f'PAA iteration {i + 1}: \t mean_conf={conf.mean().item():.4f} '
                    f'({conf.min().item():.4f}, {conf.max().item():.4f})'
                )

    return z_batch.detach()


def gmi_taa_fast(self, batch_i, z_batch, targets_batch, num_iterations):
    """Mathematically equivalent TAA with single-pass G(z), Mega-Batch views, zero .item() sync, and BF16."""
    num_samples = 30
    view_group = max(1, int(self.attack_config.get('taa_view_group', 10)))
    use_bf16 = bool(self.attack_config.get('use_bf16', True))
    transformations = build_transformations()

    targets_batch = targets_batch.view(-1).long().to(z_batch.device)
    z_batch = z_batch.detach().float()
    v = torch.zeros_like(z_batch)
    self.generator.eval()
    print_every = 10 if self.stylegan else 100

    for i in range(num_iterations):
        z_req = z_batch.detach().requires_grad_(True)
        if self.stylegan:
            imgs = self.generator.synthesis(z_req, noise_mode='const', force_fp32=True)
        else:
            imgs = self.generator(z_req)

        imgs_det = imgs.detach()
        B, C, H, W = imgs_det.shape
        trans_grad = torch.zeros_like(imgs_det, dtype=torch.float32)

        for v0 in range(0, num_samples, view_group):
            v_cur = min(view_group, num_samples - v0)
            x_det = imgs_det.detach().requires_grad_(True)
            views = [transformations(x_det) for _ in range(v_cur)]
            trans_stack = torch.stack(views, dim=0)
            vmin = trans_stack.amin(dim=(1, 2, 3, 4), keepdim=True).detach()
            vmax = trans_stack.amax(dim=(1, 2, 3, 4), keepdim=True).detach()
            trans_stack = (trans_stack - vmin) / (vmax - vmin).clamp_min(1e-8)

            trans_flat = trans_stack.reshape(v_cur * B, C, H, W)
            y_v = targets_batch.unsqueeze(0).expand(v_cur, B).reshape(v_cur * B)
            loss_v = _eval_ensemble_loss(self, trans_flat, y_v, use_bf16=use_bf16)
            grad_v = torch.autograd.grad(loss_v * float(v_cur), x_det, retain_graph=False)[0].detach().float()
            trans_grad.add_(grad_v, alpha=1.0 / float(num_samples))

        z_grad = torch.autograd.grad(
            outputs=imgs,
            inputs=z_req,
            grad_outputs=trans_grad,
            retain_graph=False,
        )[0].detach()

        v_prev = v.clone()
        v = self.momentum * v - self.lr * z_grad
        z_batch = z_batch - self.momentum * v_prev + (1.0 + self.momentum) * v
        z_batch = torch.clamp(z_batch.detach(), -self.clip_range, self.clip_range).float()

        if self.log_progress and (i == 0 or (i + 1) % print_every == 0):
            with torch.no_grad():
                _, outputs = self.targetnets[0](imgs_det)
                conf = outputs.softmax(dim=1).gather(1, targets_batch[:, None])
                print(
                    f'TAA iteration {i + 1}: \t mean_conf={conf.mean().item():.4f} '
                    f'({conf.min().item():.4f}, {conf.max().item():.4f})'
                )

    return z_batch.detach()


def install_method(optimization_class, method_name: str):
    """Install selected GMI optimization method onto Optimization."""
    method_name = method_name.lower()
    if method_name == 'baseline':
        optimization_class.gmi_optimize = gmi_baseline_fast
    elif method_name == 'baseline_stab':
        optimization_class.gmi_optimize = gmi_baseline_stab
    elif method_name == 'paa':
        optimization_class.gmi_optimize = gmi_paa_fast
    elif method_name == 'taa':
        optimization_class.gmi_optimize = gmi_taa_fast
    elif method_name == 'ddca':
        optimization_class.gmi_optimize = gmi_ddca
    else:
        raise ValueError(f'Unknown method: {method_name}')
