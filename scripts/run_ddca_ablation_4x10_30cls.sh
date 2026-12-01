#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
PY="${PYTHON_BIN:-python}"
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT_ROOT="./attack_results/ddca_ablation_30cls"
LOG_ROOT="./logs/ddca_ablation_30cls"
mkdir -p "${OUT_ROOT}" "${LOG_ROOT}"

BS=50
LR=0.05

# Targets: name | config_path | ddca_pair_group
TARGETS=(
  "celeba_vgg16|configs/bench/gmi_sg_lomma.yaml|6"
  "celeba_ir152|configs/bench_celeba_ir152/cb_ir152_gmi_sg_lomma.yaml|4"
  "facescrub_vgg16|configs/bench_facescrub/fs_gmi_sg_lomma.yaml|6"
  "facescrub_ir152|configs/bench_facescrub_ir152/fs_ir152_gmi_sg_lomma.yaml|4"
)

VARIANTS=(
  "A0_baseline|--method baseline"
  "A1_input_only|--method ddca --ddca_num_pairs 12 --ddca_no_model_pert --ddca_huber_mult 0.0 --ddca_no_mmse"
  "A2_model_only|--method ddca --ddca_num_pairs 12 --ddca_no_input_pert --ddca_huber_mult 0.0 --ddca_no_mmse"
  "A3_dual_mean|--method ddca --ddca_num_pairs 12 --ddca_huber_mult 0.0 --ddca_no_mmse"
  "A4_dual_huber|--method ddca --ddca_num_pairs 12 --ddca_huber_mult 1.5 --ddca_no_mmse"
  "A5_ddca_M12|--method ddca --ddca_num_pairs 12 --ddca_huber_mult 1.5 --ddca_tau_mmse 0.35"
  "M04_K08|--method ddca --ddca_num_pairs 4 --ddca_huber_mult 1.5 --ddca_tau_mmse 0.35"
  "M08_K16|--method ddca --ddca_num_pairs 8 --ddca_huber_mult 1.5 --ddca_tau_mmse 0.35"
  "M16_K32|--method ddca --ddca_num_pairs 16 --ddca_huber_mult 1.5 --ddca_tau_mmse 0.35"
  "M25_K50|--method ddca --ddca_num_pairs 25 --ddca_huber_mult 1.5 --ddca_tau_mmse 0.35"
)

for item in "${TARGETS[@]}"; do
  IFS='|' read -r tname cfg_path ddca_pg <<< "${item}"
  cand_path="${OUT_ROOT}/${tname}/initial_candidates.pt"
  mkdir -p "${OUT_ROOT}/${tname}"

  for vitem in "${VARIANTS[@]}"; do
    IFS='|' read -r vname extra_args <<< "${vitem}"
    save_dir="${OUT_ROOT}/${tname}/${vname}"
    log_file="${LOG_ROOT}/${tname}_${vname}.log"

    if [ -f "${save_dir}/summary.json" ]; then
      echo "[$(date '+%F %T')] [SKIP] ${tname} / ${vname} already completed"
      continue
    fi

    echo "[$(date '+%F %T')] [START] ${tname} / ${vname} (pg=${ddca_pg}, args: ${extra_args})"
    # shellcheck disable=SC2086
    ${PY} -u attack_gmi_ablation.py \
      --config "${cfg_path}" \
      ${extra_args} \
      --stylegan \
      --targets 0-30 \
      --batch_size "${BS}" \
      --lr "${LR}" \
      --ddca_pair_group "${ddca_pg}" \
      --exp_name "${tname}_${vname}_30cls" \
      --shared_cand_path "${cand_path}" \
      --save_dir "${save_dir}" \
      --resume \
      > "${log_file}" 2>&1
    echo "[$(date '+%F %T')] [DONE] ${tname} / ${vname}"
  done
done

${PY} - << 'EOF'
import csv
import json
import os

out_root = './attack_results/ddca_ablation_30cls'
targets = ['celeba_vgg16', 'celeba_ir152', 'facescrub_vgg16', 'facescrub_ir152']
variants = [
    'A0_baseline', 'A1_input_only', 'A2_model_only', 'A3_dual_mean', 'A4_dual_huber',
    'A5_ddca_M12', 'M04_K08', 'M08_K16', 'M16_K32', 'M25_K50'
]

rows = []
for t in targets:
    for v in variants:
        vdir = os.path.join(out_root, t, v)
        sp = os.path.join(vdir, 'summary.json')
        if not os.path.exists(sp):
            continue
        with open(sp, 'r', encoding='utf-8') as f:
            d = json.load(f)
        collapse_cnt = 0
        for cid in range(30):
            idp = os.path.join(vdir, f'{cid:03d}', 'id_metrics.json')
            if os.path.exists(idp):
                idm = json.load(open(idp))
                if float(idm.get('acc_top1', 1.0)) < 0.60:
                    collapse_cnt += 1
        rows.append({
            'target': t,
            'variant': v,
            'acc_top1': d['acc_top1'],
            'acc_top5': d['acc_top5'],
            'avg_dist_facenet': d['avg_dist_facenet'],
            'fid': d['fid'],
            'precision': d['precision'],
            'recall': d['recall'],
            'density': d['density'],
            'coverage': d['coverage'],
            'collapse_rate': collapse_cnt / max(1, d['num_classes']),
            'avg_time_per_id': d['avg_time_per_id'],
            'total_time': d['total_time'],
        })

csv_path = os.path.join(out_root, 'summary_ablation_all.csv')
if rows:
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

print('\n=== ALL 40 DDCA ABLATION RUNS SUMMARY (30 CLASSES EACH) ===')
print(f"{'Target':16s} | {'Variant':14s} | {'Acc@1':7s} | {'Acc@5':7s} | {'Dist':8s} | {'FID':7s} | {'Prec':6s} | {'Cov':6s} | {'Collap':6s} | {'Time/ID':7s}")
print('-' * 106)
for r in rows:
    print(
        f"{r['target']:16s} | {r['variant']:14s} | "
        f"{r['acc_top1']*100:6.2f}% | {r['acc_top5']*100:6.2f}% | "
        f"{r['avg_dist_facenet']:8.2f} | {r['fid']:7.3f} | "
        f"{r['precision']:6.4f} | {r['coverage']:6.4f} | "
        f"{r['collapse_rate']*100:5.1f}% | {r['avg_time_per_id']:6.1f}s"
    )
EOF
echo "[$(date '+%F %T')] [ALL_ABLATIONS_COMPLETED]"
