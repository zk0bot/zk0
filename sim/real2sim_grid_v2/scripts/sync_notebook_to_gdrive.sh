#!/usr/bin/env bash
# Durable off-machine Observation Vault & Lab Notebook copy for zk0 Real-to-Sim.
# Policy (DT-2026-12-31-005 + CHARTER-20270101-R2S-SOTA-CHESS §4):
#   - Uses `rclone copy` ONLY (never `sync`, so nothing is ever deleted).
#   - Target strictly under `gdrive:Desktop11118/Business/zk0/Research/real2sim-lab-notebook/`.
#   - Syncs ALL multi-day lockstep captures, bare-board archive frames, calibs, bare arm XML/STLs,
#     board/piece assets, audited S8 masks, curated checkpoints (best*.pt, *_fp16.pt, LoRAs),
#     cells, scripts, knowledge, schema, colab_queue, colab_results, and fresh SHA256SUMS.txt.
#   - HARD SECURITY EXCLUSION: NEVER uploads `*_PRIVATE*` or `BLIND_ANSWER_KEY*`.
#   - Verifies read-back via `rclone lsf` and fail-closed zero-PRIVATE scan after copy.
set -euo pipefail

SRC="/home/ivelin/zk0-r2s-grid-v2"
DST_ROOT="gdrive:Desktop11118/Business/zk0/Research/real2sim-lab-notebook"
LOG="${SRC}/notebook/last_rclone_backup.log"
mkdir -p "${SRC}/notebook/entries"

TS_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
{
  echo "=== zk0 Real2Sim Observation Vault & Lab Notebook Backup @ ${TS_UTC} ==="

  # 0) Generate fresh SHA256SUMS.txt over all durable vault directories (strictly excluding PRIVATE keys!)
  echo "--- Generating fresh SHA256SUMS.txt ---"
  (
    cd "${SRC}"
    find notebook captures calib cells scripts knowledge schema colab_queue colab_results assets assets_wegiel arm_fork/so101-realistic-bare \
      cache_v32/real_arm_masks_v6 cache_v33/s8_real_masks_v33 cache_v34/s8_real_masks_v34 \
      cache_v34/s8_real_masks_lockstep20270101_1106 cache_v34/real_arm_masks_lockstep20270101_1106 \
      -type f \
      ! -path "*/__pycache__/*" ! -name "*.pyc" \
      ! -name "*_PRIVATE*" ! -name "*BLIND_ANSWER_KEY*" \
      ! -name "last_rclone_backup.log" 2>/dev/null | sort
    find models -type f \( -name "best*.pt" -o -name "*_fp16.pt" -o -name "train_summary.json" -o -name "adapter_config.json" -o -name "adapter_model.safetensors" \) 2>/dev/null | sort
  ) | (cd "${SRC}" && xargs -r sha256sum) > "${SRC}/SHA256SUMS.txt"
  echo "SHA256SUMS.txt entries: $(wc -l < "${SRC}/SHA256SUMS.txt")"

  # 1) Copy lab notebook + JSON entries + playbook + rebuildable manifest
  rclone copy "${SRC}/notebook" "${DST_ROOT}/notebook" \
    --transfers 4 --checkers 8 --stats 0 --exclude "last_rclone_backup.log"

  # 2) Copy durable observation vault directories (NO .venv, NO __pycache__, NO private blind keys!)
  for d in captures calib cells scripts knowledge schema colab_queue colab_results assets assets_wegiel; do
    if [ -d "${SRC}/${d}" ]; then
      rclone copy "${SRC}/${d}" "${DST_ROOT}/artifacts/${d}" \
        --transfers 4 --checkers 8 --stats 0 \
        --exclude "__pycache__/**" --exclude "*.pyc" \
        --exclude "*_PRIVATE*" --exclude "BLIND_ANSWER_KEY*"
    fi
  done

  # 2a) Copy bare SO-101 arm fork & audited S8 reference masks (enables 100% off-machine Colab/DGX S8 eval!)
  for sub in \
    "arm_fork/so101-realistic-bare" \
    "cache_v32/real_arm_masks_v6" \
    "cache_v33/s8_real_masks_v33" \
    "cache_v34/s8_real_masks_v34" \
    "cache_v34/s8_real_masks_lockstep20270101_1106" \
    "cache_v34/real_arm_masks_lockstep20270101_1106"; do
    if [ -d "${SRC}/${sub}" ]; then
      rclone copy "${SRC}/${sub}" "${DST_ROOT}/artifacts/${sub}" \
        --transfers 4 --checkers 8 --stats 0 \
        --exclude "*_PRIVATE*" --exclude "BLIND_ANSWER_KEY*"
    fi
  done

  # 2b) Copy curated trained checkpoints (best*.pt, *_fp16.pt, train_summary.json, LoRA adapters)
  if [ -d "${SRC}/models" ]; then
    rclone copy "${SRC}/models" "${DST_ROOT}/artifacts/models" \
      --transfers 4 --checkers 8 --stats 0 \
      --filter "- **/*_ep*.pt" \
      --filter "- **/last*.pt" \
      --filter "+ **/best*.pt" \
      --filter "+ **/*_fp16.pt" \
      --filter "+ **/train_summary.json" \
      --filter "+ **/adapter_config.json" \
      --filter "+ **/adapter_model.safetensors" \
      --filter "- *"
  fi

  # 2c) Copy runs & panels (excluding _blind_stage scratch and PRIVATE keys!)
  for pat in runs "runs_*" "judge_panel*"; do
    for path in ${SRC}/${pat}; do
      if [ -d "${path}" ]; then
        base="$(basename "${path}")"
        rclone copy "${path}" "${DST_ROOT}/artifacts/${base}" \
          --transfers 4 --checkers 8 --stats 0 \
          --exclude "__pycache__/**" --exclude "*.pyc" \
          --exclude "_blind_stage/**" \
          --exclude "*_PRIVATE*" --exclude "BLIND_ANSWER_KEY*"
      fi
    done
  done

  # 3) Top-level pre-registered bars, audits, licenses, requirements, directives, reports, and SHA256SUMS.txt
  rclone copy "${SRC}" "${DST_ROOT}/artifacts" \
    --max-depth 1 --transfers 4 --checkers 8 --stats 0 \
    --include "PASS_BARS*.md" \
    --include "AUDIT*.md" \
    --include "LICENSES*" \
    --include "requirements_freeze.txt" \
    --include "RESULTS*.md" \
    --include "NOTEBOOK_DIRECTIVE*.md" \
    --include "V3_*.md" \
    --include "SHA256SUMS.txt"

  echo "--- Read-back verification (rclone lsf) ---"
  echo "[notebook/entries/ count]: $(rclone lsf "${DST_ROOT}/notebook/entries" 2>/dev/null | wc -l)"
  echo "[artifacts/captures/]"
  rclone lsf "${DST_ROOT}/artifacts/captures" | sort
  echo "[artifacts/calib/]"
  rclone lsf "${DST_ROOT}/artifacts/calib" | sort
  echo "[artifacts/SHA256SUMS.txt]"
  rclone lsf --format "ps" "${DST_ROOT}/artifacts/SHA256SUMS.txt"
  echo "--- Fail-closed privacy scan (0 PRIVATE keys on Drive) ---"
  if rclone lsf -R "${DST_ROOT}" | grep -iE 'PRIVATE|BLIND_ANSWER_KEY'; then
    echo "CRITICAL PRIVACY VIOLATION DETECTED ON DRIVE!" >&2
    exit 99
  fi
  echo "PRIVACY CHECK PASS: 0 PRIVATE / BLIND_ANSWER_KEY files on Drive!"
  echo "=== VAULT BACKUP COMPLETE @ $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
} | tee "${LOG}"
