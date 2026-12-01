#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
PY="${PYTHON_BIN:-python}"
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT_ROOT="./attack_results/gmi_4x4_100cls"
LOG_ROOT="./logs/gmi_4x4_100cls"
mkdir -p "${OUT_ROOT}" "${LOG_ROOT}"

BS=50
LR=0.05
DDCA_PG=4
DDCA_M=4

TARGETS=(
  "celeba_vgg16|configs/bench/gmi_sg_lomma.yaml"
  "celeba_ir152|configs/bench_celeba_ir152/cb_ir152_gmi_sg_lomma.yaml"
  "facescrub_vgg16|configs/bench_facescrub/fs_gmi_sg_lomma.yaml"
  "facescrub_ir152|configs/bench_facescrub_ir152/fs_ir152_gmi_sg_lomma.yaml"
)

for item in "${TARGETS[@]}"; do
  IFS='|' read -r tname cfg_path <<< "${item}"
  cand_path="${OUT_ROOT}/${tname}/initial_candidates.pt"
  save_dir="${OUT_ROOT}/${tname}/ddca_a3_m4_v21"
  log_file="${LOG_ROOT}/${tname}_ddca_a3_m4_v21.log"

  if [ -f "${save_dir}/summary.json" ]; then
    echo "[$(date '+%F %T')] [SKIP] ${tname} / ddca_a3_m4_v21 already completed (${save_dir}/summary.json exists)"
    continue
  fi

  echo "[$(date '+%F %T')] [START] ${tname} / ddca_a3_m4_v21 (bs=${BS}, lr=${LR}, M=4, K=8, per_sample_norm=on, cos=0.7->0.35, ema=0.85, range_reg=0.05@1.5)"
  ${PY} -u attack_gmi_v2.py \
    --config "${cfg_path}" \
    --method ddca \
    --stylegan \
    --targets 0-100 \
    --batch_size "${BS}" \
    --lr "${LR}" \
    --ddca_pair_group "${DDCA_PG}" \
    --ddca_num_pairs "${DDCA_M}" \
    --ddca_huber_mult 0.0 \
    --ddca_no_mmse \
    --ddca_per_sample_norm \
    --ddca_cosine_lr \
    --ddca_cosine_start 0.7 \
    --ddca_eta_min_ratio 0.35 \
    --ddca_late_ema \
    --ddca_range_reg_weight 0.05 \
    --ddca_range_reg_thresh 1.5 \
    --exp_name "${tname}_gmi_ddca_a3_m4_v21_100cls" \
    --shared_cand_path "${cand_path}" \
    --save_dir "${save_dir}" \
    --resume \
    >> "${log_file}" 2>&1
  echo "[$(date '+%F %T')] [DONE] ${tname} / ddca_a3_m4_v21"
done

${PY} - << 'EOF'
import csv
import json
import os

out_root = './attack_results/gmi_4x4_100cls'
targets = ['celeba_vgg16', 'celeba_ir152', 'facescrub_vgg16', 'facescrub_ir152']
methods = ['baseline', 'paa', 'taa', 'ddca', 'ddca_a3_m4', 'ddca_a3_m4_v2', 'ddca_a3_m4_v21']

rows = []
for t in targets:
    for m in methods:
        p = os.path.join(out_root, t, m, 'summary.json')
        if not os.path.exists(p):
            continue
        with open(p, 'r', encoding='utf-8') as f:
            d = json.load(f)
        rows.append({
            'target': t,
            'method': m,
            'acc_top1': d['acc_top1'],
            'acc_top5': d['acc_top5'],
            'avg_dist_facenet': d['avg_dist_facenet'],
            'fid': d['fid'],
            'precision': d['precision'],
            'recall': d['recall'],
            'density': d['density'],
            'coverage': d['coverage'],
            'avg_time_per_id': d['avg_time_per_id'],
            'total_time': d['total_time'],
        })

csv_path = os.path.join(out_root, 'summary_all_6methods.csv')
if rows:
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

print('\n=== ALL METHODS BENCHMARKS SUMMARY (100 CLASSES EACH) ===')
print(f"{'Target':16s} | {'Method':15s} | {'Acc@1':7s} | {'Acc@5':7s} | {'Dist':8s} | {'FID':7s} | {'Prec':6s} | {'Time/ID':8s}")
print('-' * 96)
for r in rows:
    print(
        f"{r['target']:16s} | {r['method']:15s} | "
        f"{r['acc_top1']*100:6.2f}% | {r['acc_top5']*100:6.2f}% | "
        f"{r['avg_dist_facenet']:8.2f} | {r['fid']:7.3f} | "
        f"{r['precision']:6.4f} | {r['avg_time_per_id']:6.1f}s"
    )
EOF
echo "[$(date '+%F %T')] [ALL_A3_M4_V21_COMPLETED]"
