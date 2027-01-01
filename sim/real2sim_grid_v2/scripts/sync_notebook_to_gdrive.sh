#!/usr/bin/env bash
# Durable off-machine copy for zk0 Real-to-Sim Lab Notebook & Artifacts.
# Policy (DT-2026-12-31-005):
#   - Uses `rclone copy` ONLY (never `sync`, so nothing is ever deleted).
#   - Target strictly under `gdrive:Desktop11118/Business/zk0/Research/real2sim-lab-notebook/` (never My Drive root, never `ivelin117` alias).
#   - Excludes rebuildable `cache_*` and `models/` (documented in `notebook/MANIFEST_REBUILDABLE.md`).
#   - Verifies read-back via `rclone lsf` after copy.
set -euo pipefail

SRC="/home/ivelin/zk0-r2s-grid-v2"
DST_ROOT="gdrive:Desktop11118/Business/zk0/Research/real2sim-lab-notebook"
LOG="${SRC}/notebook/last_rclone_backup.log"
mkdir -p "${SRC}/notebook/entries"

TS_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
{
  echo "=== zk0 Real2Sim Lab Notebook Backup @ ${TS_UTC} ==="

  # 1) Copy lab notebook + JSON entries + playbook + rebuildable manifest
  rclone copy "${SRC}/notebook" "${DST_ROOT}/notebook" \
    --transfers 4 --checkers 8 --stats 0 --exclude "last_rclone_backup.log"

  # 2) Copy durable experiment artifacts (NO cache_* or .venv, NO __pycache__, NO private blind keys!)
  for d in captures calib cells scripts knowledge schema colab_queue colab_results; do
    if [ -d "${SRC}/${d}" ]; then
      rclone copy "${SRC}/${d}" "${DST_ROOT}/artifacts/${d}" \
        --transfers 4 --checkers 8 --stats 0 \
        --exclude "__pycache__/**" --exclude "*.pyc" \
        --exclude "*_PRIVATE*" --exclude "BLIND_ANSWER_KEY*"
    fi
  done

  # 2b) Copy curated trained checkpoints (best*.pt, train_summary.json, LoRA adapters) for full off-machine resumability
  if [ -d "${SRC}/models" ]; then
    rclone copy "${SRC}/models" "${DST_ROOT}/artifacts/models" \
      --transfers 4 --checkers 8 --stats 0 \
      --filter "- **/*_ep*.pt" \
      --filter "- **/last*.pt" \
      --filter "+ **/best*.pt" \
      --filter "+ **/train_summary.json" \
      --filter "+ **/adapter_config.json" \
      --filter "+ **/adapter_model.safetensors" \
      --filter "- *"
  fi

  for pat in runs "runs_*" "judge_panel*"; do
    for path in ${SRC}/${pat}; do
      if [ -d "${path}" ]; then
        base="$(basename "${path}")"
        rclone copy "${path}" "${DST_ROOT}/artifacts/${base}" \
          --transfers 4 --checkers 8 --stats 0 \
          --exclude "__pycache__/**" --exclude "*.pyc" \
          --exclude "*_PRIVATE*" --exclude "BLIND_ANSWER_KEY*"
      fi
    done
  done

  # Top-level pre-registered bars, audits, licenses, requirements, directives, reports
  rclone copy "${SRC}" "${DST_ROOT}/artifacts" \
    --max-depth 1 --transfers 4 --checkers 8 --stats 0 \
    --include "PASS_BARS*.md" \
    --include "AUDIT*.md" \
    --include "LICENSES*" \
    --include "requirements_freeze.txt" \
    --include "RESULTS*.md" \
    --include "NOTEBOOK_DIRECTIVE*.md" \
    --include "V3_*.md"

  echo "--- Read-back verification (rclone lsf) ---"
  echo "[notebook/]"
  rclone lsf "${DST_ROOT}/notebook" | sort
  echo "[notebook/entries/ count]: $(rclone lsf "${DST_ROOT}/notebook/entries" 2>/dev/null | wc -l)"
  echo "[artifacts/]"
  rclone lsf "${DST_ROOT}/artifacts" | sort
  echo "=== BACKUP COMPLETE @ $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
} | tee "${LOG}"
