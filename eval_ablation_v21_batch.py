"""Unified batch evaluator for DDCA-v2.1 4x11x30cls ablation (single real-feature pass per target)."""

import argparse
import csv
import json
import os
import time
import numpy as np
import torch
from torch.utils.data import TensorDataset

from datasets.custom_subset import ClassSubset
from metrics.fid_score import FID_Score
from metrics.prcd import PRCD
from utils.attack_config_parser import AttackConfigParser
from utils.load_gan import get_stylegan


TARGETS = [
    ("celeba_vgg16", "configs/bench/gmi_sg_lomma.yaml"),
    ("celeba_ir152", "configs/bench_celeba_ir152/cb_ir152_gmi_sg_lomma.yaml"),
    ("facescrub_vgg16", "configs/bench_facescrub/fs_gmi_sg_lomma.yaml"),
    ("facescrub_ir152", "configs/bench_facescrub_ir152/fs_ir152_gmi_sg_lomma.yaml"),
]

GROUPS = [
    ("B0_raw_base", "reuse", "baseline"),
    ("E0_a3_m4", "reuse", "ddca_a3_m4"),
    ("E1_persample", "abl", "E1_persample"),
    ("E2_persample_anchor", "abl", "E2_persample_anchor"),
    ("S0_stab_base", "abl", "S0_stab_base"),
    ("S1_stab_input", "abl", "S1_stab_input"),
    ("S2_stab_model", "abl", "S2_stab_model"),
    ("M01_K02", "abl", "M01_K02"),
    ("M02_K04", "abl", "M02_K04"),
    ("V21_full", "reuse", "ddca_a3_m4_v21"),
    ("M08_K16", "abl", "M08_K16"),
]


def load_per_class_metrics(group_dir, num_classes=30):
    p_csv = os.path.join(group_dir, "precision_list.csv")
    d_csv = os.path.join(group_dir, "distance_facenet.csv")
    if not os.path.exists(p_csv) or not os.path.exists(d_csv):
        return None
    acc1, acc5, dist = {}, {}, {}
    with open(p_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cid = int(r["target"])
            if 0 <= cid < num_classes:
                acc1[cid] = float(r["precision"])
                acc5[cid] = float(r["precision5"])
    with open(d_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cid = int(r["target"])
            if 0 <= cid < num_classes:
                dist[cid] = float(r["mean_dist"])
    if len(acc1) < num_classes or len(dist) < num_classes:
        return None

    times = []
    for cid in range(num_classes):
        tf = os.path.join(group_dir, f"{cid:03d}", "id_time.json")
        if os.path.exists(tf):
            with open(tf, "r", encoding="utf-8") as f:
                times.append(float(json.load(f)["mi_time"]))

    z_list, t_list = [], []
    for cid in range(num_classes):
        zp = os.path.join(group_dir, f"{cid:03d}", "final_z_unselected.pt")
        if not os.path.exists(zp):
            return None
        z_c = torch.load(zp, map_location="cpu", weights_only=False)
        z_list.append(z_c)
        t_list.append(torch.full((z_c.shape[0],), cid, dtype=torch.long))
    all_z = torch.cat(z_list, dim=0)
    all_t = torch.cat(t_list, dim=0)
    return {
        "acc1": acc1,
        "acc5": acc5,
        "dist": dist,
        "avg_time": float(np.mean(times)) if times else float("nan"),
        "all_z": all_z,
        "all_t": all_t,
    }


def compute_cached_prdc(prcd_eval, attack_dataset, real_emb_cache, target_classes, k=3):
    precision_list, recall_list, density_list, coverage_list = [], [], [], []
    for cls in target_classes:
        with torch.no_grad():
            embedding_fake = prcd_eval.compute_embedding(attack_dataset, cls)
            embedding_real = real_emb_cache[cls]
            if embedding_fake.shape[0] <= 1 or embedding_real.shape[0] <= 1:
                continue
            k_real = min(k, embedding_real.shape[0] - 1)
            k_fake = min(k, embedding_fake.shape[0] - 1)

            pair_dist_real = torch.sort(torch.cdist(embedding_real, embedding_real, p=2), dim=1, descending=False)[0]
            pair_dist_fake = torch.sort(torch.cdist(embedding_fake, embedding_fake, p=2), dim=1, descending=False)[0]
            radius_real = pair_dist_real[:, k_real]
            radius_fake = pair_dist_fake[:, k_fake]

            distances_fake_to_real = torch.cdist(embedding_fake, embedding_real, p=2)
            min_dist_fake_to_real, nn_real = distances_fake_to_real.min(dim=1)
            precision_list.append((min_dist_fake_to_real <= radius_real[nn_real]).float().mean().cpu().item())

            distances_real_to_fake = torch.cdist(embedding_real, embedding_fake, p=2)
            min_dist_real_to_fake, nn_fake = distances_real_to_fake.min(dim=1)
            recall_list.append((min_dist_real_to_fake <= radius_fake[nn_fake]).float().mean().cpu().item())

            num_samples = distances_fake_to_real.shape[0]
            sphere_counter = (distances_fake_to_real <= radius_real.repeat(num_samples, 1)).float().sum(dim=0).mean()
            density_list.append((sphere_counter / max(1, k_real)).cpu().item())

            num_neighbors = (distances_fake_to_real <= radius_real.repeat(num_samples, 1)).float().sum(dim=0)
            coverage_list.append((num_neighbors > 0).float().mean().cpu().item())

    if not precision_list:
        return 0.0, 0.0, 0.0, 0.0
    return (
        float(sum(precision_list) / len(precision_list)),
        float(sum(recall_list) / len(recall_list)),
        float(sum(density_list) / len(density_list)),
        float(sum(coverage_list) / len(coverage_list)),
    )


def main():
    parser = argparse.ArgumentParser(description="Batch FID/PRDC evaluator for DDCA-v2.1 30-class ablation")
    parser.add_argument("--num_classes", type=int, default=30)
    parser.add_argument("--reuse_root", type=str, default="./attack_results/gmi_4x4_100cls")
    parser.add_argument("--abl_root", type=str, default="./attack_results/ddca_v21_ablation")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_devices = [i for i in range(torch.cuda.device_count())]
    cls_list = list(range(args.num_classes))

    all_rows = []
    for tname, cfg_path in TARGETS:
        t0 = time.time()
        print(f"\n================ Evaluating {tname} (0-{args.num_classes}) ================")
        config = AttackConfigParser(cfg_path)
        config._config["attack"]["targets"] = f"0-{args.num_classes}"
        G, _ = get_stylegan(config.gan["prior"], config.gan["stylegan_model_dir"])
        G.eval()
        gen_eval = G.synthesis
        _, private_dataset = config.create_datasets()
        private_subset = ClassSubset(private_dataset, target_classes=cls_list)

        dummy_ds = TensorDataset(torch.zeros(1, 10, 512), torch.zeros(1, dtype=torch.long))
        dummy_ds.targets = torch.zeros(1, dtype=torch.long)

        fid_eval = FID_Score(
            private_subset, dummy_ds, device=device, crop_size=64, generator=gen_eval,
            batch_size=150, dims=2048, num_workers=4, gpu_devices=gpu_devices, stylegan=True,
        )
        prcd_eval = PRCD(
            private_subset, dummy_ds, device=device, crop_size=64, generator=gen_eval,
            batch_size=150, dims=2048, num_workers=4, gpu_devices=gpu_devices, stylegan=True,
        )

        print(f"[{tname}] Caching real Inception stats & PRCD embeddings once...")
        real_mu, real_sigma = fid_eval.compute_statistics(private_subset)
        real_emb_cache = {c: prcd_eval.compute_embedding(private_subset, c) for c in cls_list}

        loaded_groups = {}
        for gname, src_type, sub_dir in GROUPS:
            gdir = os.path.join(args.reuse_root if src_type == "reuse" else args.abl_root, tname, sub_dir)
            info = load_per_class_metrics(gdir, num_classes=args.num_classes)
            if info is None:
                print(f"  [WARN] Missing or incomplete {gname} at {gdir}")
                continue
            loaded_groups[gname] = (gdir, src_type, info)

        avail_names = list(loaded_groups.keys())
        for gname in avail_names:
            gdir, src_type, info = loaded_groups[gname]
            out_dir = os.path.join(args.abl_root, tname, gname)
            os.makedirs(out_dir, exist_ok=True)
            sum_path = os.path.join(out_dir, "summary_30cls.json")

            atk_ds = TensorDataset(info["all_z"], info["all_t"])
            atk_ds.targets = info["all_t"]
            fake_mu, fake_sigma = fid_eval.compute_statistics(atk_ds)
            fid_val = fid_eval.calculate_frechet_distance(real_mu, real_sigma, fake_mu, fake_sigma)
            prec, rec, dens, cov = compute_cached_prdc(prcd_eval, atk_ds, real_emb_cache, cls_list, k=3)

            acc1_vals = [info["acc1"][c] for c in cls_list]
            acc5_vals = [info["acc5"][c] for c in cls_list]
            dist_vals = [info["dist"][c] for c in cls_list]
            c60 = sum(1 for a in acc1_vals if a < 0.60)
            sb_coll = 0
            for c in cls_list:
                bo = max(loaded_groups[om][2]["acc1"][c] for om in avail_names if om != gname)
                if bo - info["acc1"][c] >= 0.30:
                    sb_coll += 1

            no24_cls = [c for c in cls_list if c != 24]
            acc1_no24 = float(np.mean([info["acc1"][c] for c in no24_cls]))

            row = {
                "target": tname,
                "group": gname,
                "source": src_type,
                "num_classes": args.num_classes,
                "acc_top1": float(np.mean(acc1_vals)),
                "acc_top1_med": float(np.median(acc1_vals)),
                "acc_top1_no24": acc1_no24,
                "acc_top5": float(np.mean(acc5_vals)),
                "avg_dist_facenet": float(np.mean(dist_vals)),
                "fid": float(fid_val),
                "precision": float(prec),
                "recall": float(rec),
                "density": float(dens),
                "coverage": float(cov),
                "lt_060": int(c60),
                "sb_collapse": int(sb_coll),
                "avg_time_per_id": float(info["avg_time"]),
            }
            with open(sum_path, "w", encoding="utf-8") as f:
                json.dump(row, f, indent=2)
            all_rows.append(row)
            print(
                f"  {gname:20s} | Acc1={row['acc_top1']*100:6.2f}% (no24 {row['acc_top1_no24']*100:6.2f}%) "
                f"| Dist={row['avg_dist_facenet']:7.2f} | FID={row['fid']:6.3f} | Prec={row['precision']:.4f} "
                f"| Cov={row['coverage']:.4f} | <0.6={c60:2d} | SB={sb_coll:2d} | Time={row['avg_time_per_id']:5.1f}s"
            )

        del G, fid_eval, prcd_eval, real_emb_cache
        torch.cuda.empty_cache()
        print(f"[{tname}] Batch eval finished in {(time.time() - t0)/60:.1f} min.")

    out_csv = os.path.join(args.abl_root, "summary_ablation_v21_all.csv")
    if all_rows:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            wr.writeheader()
            wr.writerows(all_rows)
        print(f"\nSaved master ablation summary CSV to {out_csv} ({len(all_rows)} rows).")


if __name__ == "__main__":
    main()
