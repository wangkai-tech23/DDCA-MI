"""Unified GMI benchmark launcher supporting baseline / paa / taa / ddca with Mega-Batch & BF16."""

import argparse
import json
import math
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

from attacks.ddca_v2_ablation import install_method
from attacks.optimize import Optimization
from datasets.custom_subset import ClassSubset
from metrics.fid_score import FID_Score
from metrics.prcd import PRCD
from utils import utils
from utils.attack_config_parser import AttackConfigParser
from utils.datasets import get_facescrub_idx_to_class
from utils.evaluation import evaluate_results
from utils.load_gan import get_DCGAN, get_stylegan
from utils.utils import write_list


def create_parser():
    parser = argparse.ArgumentParser(description='Performing GMI benchmark attack')
    parser.add_argument('-c', '--config', required=True, type=str, dest='config', help='Config .yaml file path')
    parser.add_argument('--method', required=True, choices=['baseline', 'baseline_stab', 'paa', 'taa', 'ddca'], help='Attack method')
    parser.add_argument('--exp_name', '-exp', default='gmi_bench', help='Experiment name')
    parser.add_argument('--stylegan', '-sg', action='store_true', help='Use StyleGAN2')
    parser.add_argument('--targets', type=str, default=None, help='Override attack.targets, e.g. 0-100')
    parser.add_argument('--num_candidates', type=int, default=None, help='Override candidates.num_candidates')
    parser.add_argument('--num_iterations', type=int, default=None, help='Override attack.num_iterations')
    parser.add_argument('--batch_size', type=int, default=None, help='Override attack.batch_size')
    parser.add_argument('--lr', type=float, default=None, help='Override attack.lr')
    parser.add_argument('--ddca_pair_group', type=int, default=4, help='Number of DDCA pairs per mega-batch')
    parser.add_argument('--paa_view_group', type=int, default=10, help='Number of PAA views per mega-batch')
    parser.add_argument('--taa_view_group', type=int, default=10, help='Number of TAA views per mega-batch')
    parser.add_argument('--no_bf16', action='store_true', help='Disable BF16 autocast on classifiers')
    parser.add_argument('--ddca_num_pairs', type=int, default=12, help='Number of DDCA antithetic pairs M (K=2M)')
    parser.add_argument('--ddca_huber_mult', type=float, default=1.5, help='DDCA Huber norm clip multiplier (<=0 disables)')
    parser.add_argument('--ddca_no_mmse', action='store_true', help='Disable DDCA Wiener MMSE shrinkage')
    parser.add_argument('--ddca_per_sample_norm', action='store_true', help='Enable per-sample min-max normalization')
    parser.add_argument('--ddca_cosine_lr', action='store_true', help='Enable cosine LR decay')
    parser.add_argument('--ddca_cosine_start', type=float, default=0.5, help='Cosine LR decay start ratio')
    parser.add_argument('--ddca_eta_min_ratio', type=float, default=0.2, help='Cosine LR minimum lr ratio')
    parser.add_argument('--ddca_late_ema', action='store_true', help='Enable late-stage latent EMA')
    parser.add_argument('--ddca_range_reg_weight', type=float, default=0.0, help='Deadzone pixel-range anchor weight')
    parser.add_argument('--ddca_range_reg_thresh', type=float, default=1.5, help='Deadzone pixel-range threshold')
    parser.add_argument('--ddca_no_input_pert', action='store_true', help='Disable DDCA input-domain perturbations')
    parser.add_argument('--ddca_no_model_pert', action='store_true', help='Disable DDCA model-domain BN perturbations')
    parser.add_argument('--skip_fid_prdc', action='store_true', help='Skip per-run FID/PRDC and save summary_opt.json')
    parser.add_argument('--shared_cand_path', type=str, default=None, help='Shared initial candidates .pt path')
    parser.add_argument('--save_dir', type=str, default=None, help='Deterministic output directory for resume')
    parser.add_argument('--resume', action='store_true', help='Resume from existing save_dir if present')
    return parser


def parse_arguments(parser):
    args = parser.parse_args()
    if not args.config:
        raise ValueError('Configuration file is missing.')
    config = AttackConfigParser(args.config)
    if args.targets is not None:
        config._config['attack']['targets'] = args.targets
    if args.num_candidates is not None:
        config._config['candidates']['num_candidates'] = args.num_candidates
    if args.num_iterations is not None:
        config._config['attack']['num_iterations'] = args.num_iterations
    if args.batch_size is not None:
        config._config['attack']['batch_size'] = int(args.batch_size)
    if args.lr is not None:
        config._config['attack']['lr'] = float(args.lr)
    config._config['attack']['ddca_pair_group'] = int(args.ddca_pair_group)
    config._config['attack']['paa_view_group'] = int(args.paa_view_group)
    config._config['attack']['taa_view_group'] = int(args.taa_view_group)
    config._config['attack']['use_bf16'] = not bool(args.no_bf16)
    config._config['attack']['ddca_num_pairs'] = int(args.ddca_num_pairs)
    config._config['attack']['ddca_huber_mult'] = float(args.ddca_huber_mult)
    config._config['attack']['ddca_use_mmse'] = not bool(args.ddca_no_mmse)
    config._config['attack']['ddca_per_sample_norm'] = bool(args.ddca_per_sample_norm)
    config._config['attack']['ddca_use_cosine_lr'] = bool(args.ddca_cosine_lr)
    config._config['attack']['ddca_cosine_start_ratio'] = float(args.ddca_cosine_start)
    config._config['attack']['ddca_eta_min_ratio'] = float(args.ddca_eta_min_ratio)
    config._config['attack']['ddca_use_late_ema'] = bool(args.ddca_late_ema)
    config._config['attack']['ddca_range_reg_weight'] = float(args.ddca_range_reg_weight)
    config._config['attack']['ddca_range_reg_thresh'] = float(args.ddca_range_reg_thresh)
    config._config['attack']['ddca_use_input_pert'] = not bool(args.ddca_no_input_pert)
    config._config['attack']['ddca_use_model_pert'] = not bool(args.ddca_no_model_pert)
    return config, args


def attack_single_id(
    target_id,
    targetnets,
    z,
    G,
    D,
    evaluation_model,
    targets_single_id,
    fea_mean,
    fea_logvar,
    config,
    args,
    save_dir,
    training_dataset,
    idx_to_class,
    batch_size,
    num_iterations,
    targetnets_name,
):
    id_save_dir = os.path.join(save_dir, f'{target_id:03d}')
    Path(id_save_dir).mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    final_z_path = f'{id_save_dir}/final_z_selected.pt'
    final_z_unselected_path = f'{id_save_dir}/final_z_unselected.pt'
    time_file = f'{id_save_dir}/id_time.json'

    if os.path.exists(final_z_unselected_path):
        z_optimized_unselected = torch.load(final_z_unselected_path, map_location='cpu', weights_only=False)
        print(f'Loaded z from {final_z_unselected_path}')
        if os.path.exists(time_file):
            with open(time_file, 'r', encoding='utf-8') as f:
                mi_time = float(json.load(f)['mi_time'])
        else:
            mi_time = 0.0
    else:
        print(
            f'Start attack ({args.method}) against {targetnets_name} optimizing z with shape {list(z.shape)} '
            f'and target {target_id}.'
        )
        optimization = Optimization(
            targetnets,
            G,
            D,
            evaluation_model,
            fea_mean,
            fea_logvar,
            config,
            stylegan=args.stylegan,
            save_dir=id_save_dir,
        )
        z_optimized = []
        num_batches = math.ceil(z.shape[0] / batch_size)
        for i in range(num_batches):
            z_batch = z[i * batch_size:(i + 1) * batch_size].cuda()
            targets_batch = targets_single_id[i * batch_size:(i + 1) * batch_size].cuda()
            print(
                f'\nOptimizing batch {i + 1} of {num_batches} '
                f'targeting classes {set(targets_batch.cpu().tolist())}.'
            )
            torch.cuda.empty_cache()
            z_batch_optimized = optimization.gmi_optimize(i, z_batch, targets_batch, num_iterations)
            z_optimized.append(z_batch_optimized.detach().cpu())

        z_optimized_unselected = torch.cat(z_optimized, dim=0)
        torch.cuda.empty_cache()
        mi_time = time.time() - start_time
        with open(time_file, 'w', encoding='utf-8') as f:
            json.dump({'mi_time': mi_time}, f)
        _ = write_list(f'{save_dir}/time_consumption', [['mi_time'], [mi_time]])

    print(f'Inversion execution time: {mi_time:.4f} seconds')

    final_z, final_targets = z_optimized_unselected, targets_single_id.cpu()
    torch.save(final_z.detach(), final_z_path)
    torch.save(z_optimized_unselected.detach(), final_z_unselected_path)

    gen_eval = G.synthesis if args.stylegan else G
    acc1, acc5, dist_fn = evaluate_results(
        evaluation_model,
        gen_eval,
        args.stylegan,
        batch_size,
        idx_to_class,
        final_z,
        final_targets,
        training_dataset,
        targets_single_id.cpu(),
        id_save_dir,
        save_dir,
    )
    return final_z, final_targets, acc1, acc5, dist_fn, mi_time


if __name__ == '__main__':
    torch.set_num_threads(4)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    gpu_devices = [i for i in range(torch.cuda.device_count())]

    parser = create_parser()
    config, args = parse_arguments(parser)
    install_method(Optimization, args.method)

    torch.manual_seed(config.seed)
    random.seed(config.seed)
    np.random.seed(config.seed)

    if config.dataset['name'].lower() == 'facescrub':
        idx_to_class = get_facescrub_idx_to_class()
    else:
        class KeyDict(dict):
            def __missing__(self, key):
                return key
        idx_to_class = KeyDict()

    targetnets, fea_mean, fea_logvar = config.create_target_models()
    targetnets_name = ','.join(net.name for net in targetnets)
    print(f'Target model name: {targetnets_name}')

    training_dataset, private_dataset = config.create_datasets()

    evaluation_model = config.create_evaluation_model()
    evaluation_model = torch.nn.DataParallel(evaluation_model)
    evaluation_model.to(device)
    evaluation_model.eval()

    targets = config.create_target_vector()

    if args.stylegan:
        G, D = get_stylegan(config.gan['prior'], config.gan['stylegan_model_dir'])
        print(f'num_ws: {G.num_ws}')
    else:
        G, D = get_DCGAN(
            config.gan['prior'],
            gan_type=config.improved_flag,
            gan_model_dir=config.gan['dcgan_model_dir'],
            n_classes=config.gan['n_classes'],
            z_dim=config.attack['z_dim'],
            target_model=targetnets[0].name,
        )

    attack_method = config.attack['method']
    dataset_name = config.dataset['name']
    attack_loss = config.attack['loss']
    num_iterations = config.attack['num_iterations']
    batch_size = config.attack['batch_size']
    z_dim = config.attack['z_dim']
    num_candidates = config.candidates['num_candidates']

    if args.save_dir is not None:
        save_dir = args.save_dir
    else:
        prefix = os.path.join(
            config.root_path,
            attack_method,
            f'{dataset_name}_{targetnets[0].name}',
            attack_loss,
        )
        current_time = datetime.now().strftime('%Y%m%d_%H%M%S')
        save_dir = f'{prefix}/{args.exp_name}_{current_time}'

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    config.save_config(save_dir)
    utils.Tee(os.path.join(save_dir, 'log.txt'))

    print(f'\nMethod: gmi_{args.method}')
    print('Attack parameters')
    for key in config.attack:
        print(f'\t{key}: {config.attack[key]}')
    print(f'Performing attack on {torch.cuda.device_count()} gpus and batch size {batch_size}.')

    cand_cache = args.shared_cand_path if args.shared_cand_path else os.path.join(save_dir, 'initial_candidates.pt')
    Path(os.path.dirname(cand_cache)).mkdir(parents=True, exist_ok=True)
    if (args.resume or args.shared_cand_path) and os.path.exists(cand_cache):
        z = torch.load(cand_cache, map_location=device, weights_only=False)
        if z.shape[0] >= targets.shape[0]:
            z = z[:targets.shape[0]]
            print(f'[CandCache] Loaded initial candidates from {cand_cache} (shape={list(z.shape)})')
        else:
            z = config.create_candidates(args.stylegan, G, targets, targetnets, z_dim, num_candidates, seed=config.seed)
            torch.save(z.detach().cpu(), cand_cache)
    else:
        z = config.create_candidates(args.stylegan, G, targets, targetnets, z_dim, num_candidates, seed=config.seed)
        torch.save(z.detach().cpu(), cand_cache)
        print(f'[CandCache] Saved initial candidates to {cand_cache} (shape={list(z.shape)})')

    all_final_z, all_final_targets = [], []
    per_id_acc1, per_id_acc5, per_id_dist, per_id_time = [], [], [], []

    total_start = time.time()
    for target_id in sorted(list(set(targets.tolist()))):
        print(f'\nAttack target class: [{target_id}]')
        indices = torch.where(targets == target_id)[0]
        z_subset = z[indices].to(device)
        targets_single_id = targets[indices].to(device)

        final_z, final_targets, acc1, acc5, dist_fn, mi_time = attack_single_id(
            target_id,
            targetnets,
            z_subset,
            G,
            D,
            evaluation_model,
            targets_single_id,
            fea_mean,
            fea_logvar,
            config,
            args,
            save_dir,
            training_dataset,
            idx_to_class,
            batch_size,
            num_iterations,
            targetnets_name,
        )
        all_final_z.append(final_z)
        all_final_targets.append(final_targets)
        per_id_acc1.append(acc1)
        per_id_acc5.append(acc5)
        per_id_dist.append(dist_fn)
        per_id_time.append(mi_time)

    all_final_z = torch.cat(all_final_z, dim=0)
    all_final_targets = torch.cat(all_final_targets, dim=0)
    torch.cuda.empty_cache()

    if args.skip_fid_prdc:
        total_time = time.time() - total_start
        summary_opt = {
            'exp_name': args.exp_name,
            'method': f'gmi_{args.method}',
            'gan': 'stylegan2' if args.stylegan else 'dcgan',
            'target_models': targetnets_name,
            'batch_size': int(batch_size),
            'lr': float(config.attack['lr']),
            'ddca_pair_group': int(args.ddca_pair_group),
            'use_bf16': bool(config.attack['use_bf16']),
            'ddca_num_pairs': int(args.ddca_num_pairs),
            'ddca_use_input_pert': not bool(args.ddca_no_input_pert),
            'ddca_use_model_pert': not bool(args.ddca_no_model_pert),
            'ddca_huber_mult': float(args.ddca_huber_mult),
            'ddca_use_mmse': not bool(args.ddca_no_mmse),
            'ddca_per_sample_norm': bool(args.ddca_per_sample_norm),
            'ddca_use_cosine_lr': bool(args.ddca_cosine_lr),
            'ddca_cosine_start_ratio': float(args.ddca_cosine_start),
            'ddca_eta_min_ratio': float(args.ddca_eta_min_ratio),
            'ddca_use_late_ema': bool(args.ddca_late_ema),
            'ddca_range_reg_weight': float(args.ddca_range_reg_weight),
            'ddca_range_reg_thresh': float(args.ddca_range_reg_thresh),
            'num_classes': len(per_id_acc1),
            'num_samples': int(all_final_z.shape[0]),
            'acc_top1': float(sum(per_id_acc1) / max(1, len(per_id_acc1))),
            'acc_top5': float(sum(per_id_acc5) / max(1, len(per_id_acc5))),
            'avg_dist_facenet': float(sum(per_id_dist) / max(1, len(per_id_dist))),
            'avg_time_per_id': float(sum(per_id_time) / max(1, len(per_id_time))),
            'total_time': float(total_time),
        }
        with open(os.path.join(save_dir, 'summary_opt.json'), 'w', encoding='utf-8') as f:
            json.dump(summary_opt, f, indent=2)
        print('SUMMARY_OPT:', json.dumps(summary_opt, indent=2))
        raise SystemExit(0)

    attack_dataset = TensorDataset(all_final_z.cpu(), all_final_targets.cpu())
    attack_dataset.targets = all_final_targets.cpu()
    private_subset = ClassSubset(
        private_dataset, target_classes=torch.unique(all_final_targets).cpu().tolist()
    )

    gen_eval = G.synthesis if args.stylegan else G
    fid_evaluation = FID_Score(
        private_subset,
        attack_dataset,
        device=device,
        crop_size=64,
        generator=gen_eval,
        batch_size=max(32, batch_size * 3),
        dims=2048,
        num_workers=4,
        gpu_devices=gpu_devices,
        stylegan=args.stylegan,
    )
    fid_score = fid_evaluation.compute_fid()
    print(f'FID score computed on {all_final_z.shape[0]} attack samples and {dataset_name}: {fid_score:.4f}')

    prdc = PRCD(
        private_subset,
        attack_dataset,
        device=device,
        crop_size=64,
        generator=gen_eval,
        batch_size=max(32, batch_size * 3),
        dims=2048,
        num_workers=4,
        gpu_devices=gpu_devices,
        stylegan=args.stylegan,
    )
    precision, recall, density, coverage = prdc.compute_metric(num_classes=config.num_classes, k=3)
    print(f'Precision: {precision:.4f}, Recall: {recall:.4f}, Density: {density:.4f}, Coverage: {coverage:.4f}')

    total_time = time.time() - total_start
    summary = {
        'exp_name': args.exp_name,
        'method': f'gmi_{args.method}',
        'gan': 'stylegan2' if args.stylegan else 'dcgan',
        'target_models': targetnets_name,
        'batch_size': int(batch_size),
        'lr': float(config.attack['lr']),
        'ddca_pair_group': int(args.ddca_pair_group),
        'paa_view_group': int(args.paa_view_group),
        'taa_view_group': int(args.taa_view_group),
        'use_bf16': bool(config.attack['use_bf16']),
        'ddca_num_pairs': int(args.ddca_num_pairs),
        'ddca_huber_mult': float(args.ddca_huber_mult),
        'ddca_use_mmse': not bool(args.ddca_no_mmse),
        'ddca_per_sample_norm': bool(args.ddca_per_sample_norm),
        'ddca_use_cosine_lr': bool(args.ddca_cosine_lr),
        'ddca_cosine_start_ratio': float(args.ddca_cosine_start),
        'ddca_eta_min_ratio': float(args.ddca_eta_min_ratio),
        'ddca_use_late_ema': bool(args.ddca_late_ema),
        'ddca_range_reg_weight': float(args.ddca_range_reg_weight),
        'ddca_range_reg_thresh': float(args.ddca_range_reg_thresh),
        'num_classes': len(per_id_acc1),
        'num_samples': int(all_final_z.shape[0]),
        'acc_top1': float(sum(per_id_acc1) / max(1, len(per_id_acc1))),
        'acc_top5': float(sum(per_id_acc5) / max(1, len(per_id_acc5))),
        'avg_dist_facenet': float(sum(per_id_dist) / max(1, len(per_id_dist))),
        'fid': float(fid_score),
        'precision': float(precision),
        'recall': float(recall),
        'density': float(density),
        'coverage': float(coverage),
        'avg_time_per_id': float(sum(per_id_time) / max(1, len(per_id_time))),
        'total_time': float(total_time),
    }
    with open(os.path.join(save_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print('SUMMARY:', json.dumps(summary, indent=2))
