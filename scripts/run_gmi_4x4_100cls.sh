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
TAA_VG=5
PAA_VG=5

# Targets: name | config_path
TARGETS=(
  "celeba_vgg16|configs/bench/gmi_sg_lomma.yaml"
  "celeba_ir152|configs/bench_celeba_ir152/cb_ir152_gmi_sg_lomma.yaml"
  "facescrub_vgg16|configs/bench_facescrub/fs_gmi_sg_lomma.yaml"
  "facescrub_ir152|configs/bench_facescrub_ir152/fs_ir152_gmi_sg_lomma.yaml"
)

METHODS=("baseline" "ddca" "taa" "paa")

for item in "${TARGETS[@]}"; do
  IFS='|' read -r tname cfg_path <<< "${item}"
  cand_path="${OUT_ROOT}/${tname}/initial_candidates.pt"
  mkdir -p "${OUT_ROOT}/${tname}"

  for method in "${METHODS[@]}"; do
    save_dir="${OUT_ROOT}/${tname}/${method}"
    log_file="${LOG_ROOT}/${tname}_${method}.log"

    if [ -f "${save_dir}/summary.json" ]; then
      echo "[$(date '+%F %T')] [SKIP] ${tname} / ${method} already completed (${save_dir}/summary.json exists)"
      continue
    fi

    echo "[$(date '+%F %T')] [START] ${tname} / ${method} (bs=${BS}, lr=${LR}, ddca_pg=${DDCA_PG}, taa_vg=${TAA_VG}, paa_vg=${PAA_VG}, bf16=on)"
    ${PY} -u attack_gmi_bench.py \
      --config "${cfg_path}" \
      --method "${method}" \
      --stylegan \
      --targets 0-100 \
      --batch_size "${BS}" \
      --lr "${LR}" \
      --ddca_pair_group "${DDCA_PG}" \
      --taa_view_group "${TAA_VG}" \
      --paa_view_group "${PAA_VG}" \
      --exp_name "${tname}_gmi_${method}_100cls" \
      --shared_cand_path "${cand_path}" \
      --save_dir "${save_dir}" \
      --resume \
      >> "${log_file}" 2>&1
    echo "[$(date '+%F %T')] [DONE] ${tname} / ${method}"
  done
done

${PY} - << 'EOF'
import csv
import json
import os

out_root = './attack_results/gmi_4x4_100cls'
targets = ['celeba_vgg16', 'celeba_ir152', 'facescrub_vgg16', 'facescrub_ir152']
methods = ['baseline', 'paa', 'taa', 'ddca']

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

csv_path = os.path.join(out_root, 'summary_all.csv')
if rows:
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

print('\n=== ALL 16 BENCHMARKS SUMMARY (100 CLASSES EACH) ===')
print(f"{'Target':16s} | {'Method':8s} | {'Acc@1':7s} | {'Acc@5':7s} | {'Dist':8s} | {'FID':7s} | {'Prec':6s} | {'Time/ID':8s}")
print('-' * 86)
for r in rows:
    print(
        f"{r['target']:16s} | {r['method']:8s} | "
        f"{r['acc_top1']*100:6.2f}% | {r['acc_top5']*100:6.2f}% | "
        f"{r['avg_dist_facenet']:8.2f} | {r['fid']:7.3f} | "
        f"{r['precision']:6.4f} | {r['avg_time_per_id']:6.1f}s"
    )
EOF
echo "[$(date '+%F %T')] [ALL_COMPLETED]"
