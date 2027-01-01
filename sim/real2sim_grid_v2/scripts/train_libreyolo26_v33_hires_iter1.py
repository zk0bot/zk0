#!/usr/bin/env python3
"""
HIRES Directive Step 4(f): Recursive Iter-1 Multi-Scale Fine-Tune of Apache-2.0 `LibreYOLO26m-seg`
(`train_libreyolo26_v33_hires_iter1.py`).

Fine-tunes `best_wegiel_v33_4c.pt` (Iter 0, 0 real labels) on `cache_v33/synth_wegiel_v33_hires_iter1`
(100% synthetic multi-scale full-RoI + 2x2 SAHI tiles + crowded cluster-zoom crops targeting Iter-0
render-and-compare residuals; ZERO real camera frames in training!).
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
INIT_PT = ROOT / "models" / "libreyolo26m_seg_wegiel_v33_4c_roi" / "best_wegiel_v33_4c.pt"
DATA_YAML = ROOT / "cache_v33" / "synth_wegiel_v33_hires_iter1" / "dataset.yaml"
OUT_DIR = ROOT / "models" / "libreyolo26m_seg_wegiel_v33_hires_iter1"


def main() -> int:
    t0 = time.time()
    assert INIT_PT.exists(), f"Missing init checkpoint: {INIT_PT}"
    assert DATA_YAML.exists(), f"Missing dataset yaml: {DATA_YAML}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[TRAIN HIRES-ITER1] Warm-starting Apache-2.0 LibreYOLO26m-seg from: {INIT_PT}")
    model = LibreYOLO(str(INIT_PT))
    res = model.train(
        data=str(DATA_YAML),
        epochs=6,
        batch=8,
        imgsz=960,
        lr0=0.0025,
        device="0",
        seed=202701,
        eval_interval=3,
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
    best_dst = OUT_DIR / "best_wegiel_v33_hires_iter1.pt"
    if best_src != best_dst:
        shutil.copy2(best_src, best_dst)
    print(f"[TRAIN HIRES-ITER1 DONE] {best_dst} ({best_dst.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s | res={res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
