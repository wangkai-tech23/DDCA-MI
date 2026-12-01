#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
PY="${PYTHON_BIN:-python}"
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

REUSE_ROOT="./attack_results/gmi_4x4_100cls"
OUT_ROOT="./attack_results/ddca_v21_ablation"
LOG_ROOT="./logs/ddca_v21_ablation"
mkdir -p "${OUT_ROOT}" "${LOG_ROOT}"

WAIT_PID="${WAIT_PID:-}"
BS=50
LR=0.05
DDCA_PG=4

echo "[$(date '+%F %T')] [INIT] Ablation relay daemon started. Waiting for PID=${WAIT_PID} (4x100cls v2.1) to finish..."

waited_halfmins=0
if [ -n "${WAIT_PID}" ]; then
while kill -0 "${WAIT_PID}" 2>/dev/null || pgrep -f "attack_gmi_v2\.py" >/dev/null 2>&1; do
  if [ $((waited_halfmins % 20)) -eq 0 ]; then
    ir_done=$(ls -1 "${REUSE_ROOT}/facescrub_ir152/ddca_a3_m4_v21" 2>/dev/null | grep -E "^[0-9]{3}$" | wc -l || true)
    echo "[$(date '+%F %T')] [WAIT] PID=${WAIT_PID} active; facescrub_ir152/v21 dirs=${ir_done}/100"
  fi
  sleep 30
  waited_halfmins=$((waited_halfmins + 1))
done
fi

echo "[$(date '+%F %T')] [WAIT_DONE] PID=${WAIT_PID} exited. Cooling down 15s for GPU release..."
sleep 15

# Stage 2 smoke already passed at 16:43:43
# Stage 3: 4 targets x 8 new ablation groups x 30 classes (targets 0-30)
TARGETS=(
  "celeba_vgg16|configs/bench/gmi_sg_lomma.yaml"
  "celeba_ir152|configs/bench_celeba_ir152/cb_ir152_gmi_sg_lomma.yaml"
  "facescrub_vgg16|configs/bench_facescrub/fs_gmi_sg_lomma.yaml"
  "facescrub_ir152|configs/bench_facescrub_ir152/fs_ir152_gmi_sg_lomma.yaml"
)

ABL_GROUPS=(
  "S0_stab_base|--method baseline_stab --ddca_per_sample_norm --ddca_cosine_lr --ddca_cosine_start 0.7 --ddca_eta_min_ratio 0.35 --ddca_late_ema --ddca_range_reg_weight 0.05 --ddca_range_reg_thresh 1.5"
  "S1_stab_input|--method ddca --ddca_num_pairs 4 --ddca_no_model_pert --ddca_huber_mult 0.0 --ddca_no_mmse --ddca_per_sample_norm --ddca_cosine_lr --ddca_cosine_start 0.7 --ddca_eta_min_ratio 0.35 --ddca_late_ema --ddca_range_reg_weight 0.05 --ddca_range_reg_thresh 1.5"
  "S2_stab_model|--method ddca --ddca_num_pairs 4 --ddca_no_input_pert --ddca_huber_mult 0.0 --ddca_no_mmse --ddca_per_sample_norm --ddca_cosine_lr --ddca_cosine_start 0.7 --ddca_eta_min_ratio 0.35 --ddca_late_ema --ddca_range_reg_weight 0.05 --ddca_range_reg_thresh 1.5"
  "E1_persample|--method ddca --ddca_num_pairs 4 --ddca_huber_mult 0.0 --ddca_no_mmse --ddca_per_sample_norm"
  "E2_persample_anchor|--method ddca --ddca_num_pairs 4 --ddca_huber_mult 0.0 --ddca_no_mmse --ddca_per_sample_norm --ddca_range_reg_weight 0.05 --ddca_range_reg_thresh 1.5"
  "M01_K02|--method ddca --ddca_num_pairs 1 --ddca_huber_mult 0.0 --ddca_no_mmse --ddca_per_sample_norm --ddca_cosine_lr --ddca_cosine_start 0.7 --ddca_eta_min_ratio 0.35 --ddca_late_ema --ddca_range_reg_weight 0.05 --ddca_range_reg_thresh 1.5"
  "M02_K04|--method ddca --ddca_num_pairs 2 --ddca_huber_mult 0.0 --ddca_no_mmse --ddca_per_sample_norm --ddca_cosine_lr --ddca_cosine_start 0.7 --ddca_eta_min_ratio 0.35 --ddca_late_ema --ddca_range_reg_weight 0.05 --ddca_range_reg_thresh 1.5"
  "M08_K16|--method ddca --ddca_num_pairs 8 --ddca_huber_mult 0.0 --ddca_no_mmse --ddca_per_sample_norm --ddca_cosine_lr --ddca_cosine_start 0.7 --ddca_eta_min_ratio 0.35 --ddca_late_ema --ddca_range_reg_weight 0.05 --ddca_range_reg_thresh 1.5"
)

for t_item in "${TARGETS[@]}"; do
  IFS='|' read -r tname cfg_path <<< "${t_item}"
  cand_path="${REUSE_ROOT}/${tname}/initial_candidates.pt"

  for g_item in "${ABL_GROUPS[@]}"; do
    IFS='|' read -r gname g_args <<< "${g_item}"
    save_dir="${OUT_ROOT}/${tname}/${gname}"
    log_file="${LOG_ROOT}/${tname}_${gname}.log"

    if [ -f "${save_dir}/summary_opt.json" ]; then
      echo "[$(date '+%F %T')] [SKIP] ${tname} / ${gname} already done"
      continue
    fi

    echo "[$(date '+%F %T')] [START] ${tname} / ${gname}"
    # shellcheck disable=SC2086
    ${PY} -u attack_gmi_v2_ablation.py \
      --config "${cfg_path}" \
      ${g_args} \
      --stylegan \
      --targets 0-30 \
      --batch_size "${BS}" \
      --lr "${LR}" \
      --ddca_pair_group "${DDCA_PG}" \
      --skip_fid_prdc \
      --exp_name "${tname}_${gname}_30cls" \
      --shared_cand_path "${cand_path}" \
      --save_dir "${save_dir}" \
      --resume \
      >> "${log_file}" 2>&1
    echo "[$(date '+%F %T')] [DONE] ${tname} / ${gname}"
  done
done

# Stage 4: Unified single-pass batch FID/PRDC evaluation & summary CSV
echo "[$(date '+%F %T')] [BATCH_EVAL_START] Computing cached FID/PRDC for all 44 groups..."
${PY} -u eval_ablation_v21_batch.py --num_classes 30 --reuse_root "${REUSE_ROOT}" --abl_root "${OUT_ROOT}" >> "${LOG_ROOT}/batch_eval.log" 2>&1
echo "[$(date '+%F %T')] [ALL_ABLATION_V21_COMPLETED]"
