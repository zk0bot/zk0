#!/usr/bin/env python3
"""
Grid v3.3 Phase 2: Train Apache-2.0 `LibreYOLO26m-seg` v2 (4-class RoI-cropped, imgsz=960)
on 100% synthetic MuJoCo renders (`cache_v33/synth_wegiel_v33_4c_roi/dataset.yaml`, 0 real labels!).
Runs 100% offline (`HF_HUB_OFFLINE=1`, safe under `unshare -rn`).
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from libreyolo import LibreYOLO

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
BASE_PT = Path("/home/ivelin/.cache/huggingface/hub/models--LibreYOLO--LibreYOLO26m-seg/snapshots/ec7536494e2ba6c50623b97331bbf9b7cc9f7782/LibreYOLO26m-seg.pt")
DATA_YAML = ROOT / "cache_v33" / "synth_wegiel_v33_4c_roi" / "dataset.yaml"
OUT_DIR = ROOT / "models" / "libreyolo26m_seg_wegiel_v33_4c_roi"


def main() -> int:
    t0 = time.time()
    assert BASE_PT.exists(), f"Missing base checkpoint: {BASE_PT}"
    assert DATA_YAML.exists(), f"Missing dataset yaml: {DATA_YAML}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[TRAIN v33-4c-RoI] Loading Apache-2.0 base: {BASE_PT}")
    model = LibreYOLO(str(BASE_PT))
    res = model.train(
        data=str(DATA_YAML),
        epochs=35,
        batch=8,
        imgsz=960,
        device="0",
        seed=2027,
        eval_interval=5,
        eval_max_det=48,
        project=str(OUT_DIR),
        name="run1",
    )
    cands = (
        sorted(OUT_DIR.rglob("best*.pt"))
        + sorted(Path("runs/train").rglob("best*.pt"))
        + sorted(OUT_DIR.rglob("last*.pt"))
        + sorted(Path("runs/train").rglob("last*.pt"))
    )
    cands = sorted(cands, key=lambda p: p.stat().st_mtime, reverse=True)
    assert cands, f"No trained checkpoint found under {OUT_DIR}"
    best_src = cands[0]
    best_dst = OUT_DIR / "best_wegiel_v33_4c.pt"
    if best_src != best_dst:
        shutil.copy2(best_src, best_dst)
    print(f"[TRAIN v33-4c-RoI DONE] {best_dst} ({best_dst.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s | res={res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
