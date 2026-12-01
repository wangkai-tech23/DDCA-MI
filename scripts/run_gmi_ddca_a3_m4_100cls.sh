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

WAIT_PID="${WAIT_PID:-}"
BS=50
LR=0.05
DDCA_PG=4
DDCA_M=4
DDCA_HUBER=0.0

echo "[$(date '+%F %T')] [INIT] Relay daemon started. Waiting for PID=${WAIT_PID} (4x4 100cls) to finish..."

waited_mins=0
if [ -n "${WAIT_PID}" ]; then
while kill -0 "${WAIT_PID}" 2>/dev/null || pgrep -f "attack_gmi_bench\.py" >/dev/null 2>&1; do
  if [ $((waited_mins % 30)) -eq 0 ]; then
    paa_done=$(ls -1 "${OUT_ROOT}/facescrub_ir152/paa" 2>/dev/null | grep -E "^[0-9]{3}$" | wc -l || true)
    echo "[$(date '+%F %T')] [WAIT] Still running PID=${WAIT_PID}; facescrub_ir152/paa dirs=${paa_done}/100"
  fi
  sleep 60
  waited_mins=$((waited_mins + 1))
done
fi

echo "[$(date '+%F %T')] [WAIT_DONE] PID=${WAIT_PID} exited. Cooling down 15s for GPU release..."
sleep 15

if [ -f "${OUT_ROOT}/facescrub_ir152/paa/summary.json" ]; then
  echo "[$(date '+%F %T')] [VERIFY_PREV] facescrub_ir152/paa/summary.json present."
else
  echo "[$(date '+%F %T')] [WARN_PREV] facescrub_ir152/paa/summary.json not found; proceeding anyway."
fi

# Stage 2: Smoke test before launching 4x100 full runs
SMOKE_DIR="/tmp/ddca_a3_m4_smoke"
SMOKE_LOG="${LOG_ROOT}/ddca_a3_m4_smoke.log"
rm -rf "${SMOKE_DIR}" "${SMOKE_LOG}"
echo "[$(date '+%F %T')] [SMOKE_START] Running 1-class 10-iter smoke check for ddca_a3_m4..."

${PY} -u attack_gmi_bench_ext.py \
  --config "configs/bench/gmi_sg_lomma.yaml" \
  --method ddca \
  --stylegan \
  --targets 0-1 \
  --num_iterations 10 \
  --batch_size "${BS}" \
  --lr "${LR}" \
  --ddca_pair_group "${DDCA_PG}" \
  --ddca_num_pairs "${DDCA_M}" \
  --ddca_huber_mult "${DDCA_HUBER}" \
  --ddca_no_mmse \
  --exp_name "smoke_ddca_a3_m4" \
  --shared_cand_path "${OUT_ROOT}/celeba_vgg16/initial_candidates.pt" \
  --save_dir "${SMOKE_DIR}" \
  > "${SMOKE_LOG}" 2>&1

${PY} - << 'EOF'
import json, os, re

smoke_dir = "/tmp/ddca_a3_m4_smoke"
smoke_log = "./logs/gmi_4x4_100cls/ddca_a3_m4_smoke.log"

sp = os.path.join(smoke_dir, "summary.json")
assert os.path.exists(sp), f"Missing {sp}"
with open(sp, "r", encoding="utf-8") as f:
    s = json.load(f)

assert s["ddca_num_pairs"] == 4, s
assert abs(s["ddca_huber_mult"] - 0.0) < 1e-9, s
assert s["ddca_use_mmse"] is False, s

with open(smoke_log, "r", encoding="utf-8", errors="replace") as f:
    txt = f.read()

ddca_lines = [ln for ln in txt.splitlines() if "DDCA iteration " in ln]
assert len(ddca_lines) >= 2, "Expected DDCA iteration logs"
for ln in ddca_lines:
    assert "nan" not in ln.lower() and "inf" not in ln.lower(), f"Bad numeric value: {ln}"
    assert "wiener_w=1.0000" in ln, f"Wiener not disabled: {ln}"
    assert "clip_rate=0.000" in ln, f"Huber not disabled: {ln}"

print("SMOKE TEST VERIFIED:", json.dumps({
    "acc_top1": s["acc_top1"],
    "avg_time_per_id": s["avg_time_per_id"],
    "ddca_num_pairs": s["ddca_num_pairs"],
    "ddca_huber_mult": s["ddca_huber_mult"],
    "ddca_use_mmse": s["ddca_use_mmse"],
}))
EOF

rm -rf "${SMOKE_DIR}"
echo "[$(date '+%F %T')] [SMOKE_PASS] Smoke test passed and temporary dir cleaned."

# Stage 3: Full 4x100cls run for A3_dual_mean @ M=4, K=8
TARGETS=(
  "celeba_vgg16|configs/bench/gmi_sg_lomma.yaml"
  "celeba_ir152|configs/bench_celeba_ir152/cb_ir152_gmi_sg_lomma.yaml"
  "facescrub_vgg16|configs/bench_facescrub/fs_gmi_sg_lomma.yaml"
  "facescrub_ir152|configs/bench_facescrub_ir152/fs_ir152_gmi_sg_lomma.yaml"
)

for item in "${TARGETS[@]}"; do
  IFS='|' read -r tname cfg_path <<< "${item}"
  cand_path="${OUT_ROOT}/${tname}/initial_candidates.pt"
  save_dir="${OUT_ROOT}/${tname}/ddca_a3_m4"
  log_file="${LOG_ROOT}/${tname}_ddca_a3_m4.log"

  if [ -f "${save_dir}/summary.json" ]; then
    echo "[$(date '+%F %T')] [SKIP] ${tname} / ddca_a3_m4 already completed (${save_dir}/summary.json exists)"
    continue
  fi

  echo "[$(date '+%F %T')] [START] ${tname} / ddca_a3_m4 (bs=${BS}, lr=${LR}, ddca_pg=${DDCA_PG}, M=${DDCA_M}, K=8, huber=${DDCA_HUBER}, mmse=off, bf16=on)"
  ${PY} -u attack_gmi_bench_ext.py \
    --config "${cfg_path}" \
    --method ddca \
    --stylegan \
    --targets 0-100 \
    --batch_size "${BS}" \
    --lr "${LR}" \
    --ddca_pair_group "${DDCA_PG}" \
    --ddca_num_pairs "${DDCA_M}" \
    --ddca_huber_mult "${DDCA_HUBER}" \
    --ddca_no_mmse \
    --exp_name "${tname}_gmi_ddca_a3_m4_100cls" \
    --shared_cand_path "${cand_path}" \
    --save_dir "${save_dir}" \
    --resume \
    >> "${log_file}" 2>&1
  echo "[$(date '+%F %T')] [DONE] ${tname} / ddca_a3_m4"
done

# Stage 4: Write independent 5-method summary CSV
${PY} - << 'EOF'
import csv
import json
import os

out_root = './attack_results/gmi_4x4_100cls'
targets = ['celeba_vgg16', 'celeba_ir152', 'facescrub_vgg16', 'facescrub_ir152']
methods = ['baseline', 'paa', 'taa', 'ddca', 'ddca_a3_m4']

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

csv_path = os.path.join(out_root, 'summary_all_5methods.csv')
if rows:
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

print('\n=== ALL 5-METHOD BENCHMARKS SUMMARY (100 CLASSES EACH) ===')
print(f"{'Target':16s} | {'Method':10s} | {'Acc@1':7s} | {'Acc@5':7s} | {'Dist':8s} | {'FID':7s} | {'Prec':6s} | {'Time/ID':8s}")
print('-' * 90)
for r in rows:
    print(
        f"{r['target']:16s} | {r['method']:10s} | "
        f"{r['acc_top1']*100:6.2f}% | {r['acc_top5']*100:6.2f}% | "
        f"{r['avg_dist_facenet']:8.2f} | {r['fid']:7.3f} | "
        f"{r['precision']:6.4f} | {r['avg_time_per_id']:6.1f}s"
    )
EOF
echo "[$(date '+%F %T')] [ALL_A3_M4_COMPLETED]"
