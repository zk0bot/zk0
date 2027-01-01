#!/usr/bin/env python3
"""
Grid v3.3 Training & Zero-Shot Real-Bench Probe for Apache-2.0 LibreYOLO26m-seg
(`train_libreyolo26_v33.py`).

Trains 100% on synthetic Asset-Index MuJoCo renders (`cache_v33/synth_wegiel_v33_yolo/dataset.yaml`),
zero real bench labels ever touched, then saves best weights to `models/libreyolo26m_seg_wegiel_v33/`
and runs an offline zero-shot visual probe on `captures/static_3cam_20261231/`.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("WANDB_MODE", "disabled")

import cv2
import numpy as np
import torch
from libreyolo import LibreYOLO

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
DATA_YAML = ROOT / "cache_v33" / "synth_wegiel_v33_yolo" / "dataset.yaml"
BASE_PT = Path("/home/ivelin/.cache/huggingface/hub/models--LibreYOLO--LibreYOLO26m-seg/snapshots/ec7536494e2ba6c50623b97331bbf9b7cc9f7782/LibreYOLO26m-seg.pt")
OUT_MODEL_DIR = ROOT / "models" / "libreyolo26m_seg_wegiel_v33"
STATIC_DIR = ROOT / "captures" / "static_3cam_20261231"
ART_DIR = Path("/home/ivelin/.gemini/antigravity-cli/brain/c1e93ba3-fcab-4dd5-9c2d-81df52f10654/grid_v2")


def main() -> int:
    t0 = time.time()
    OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== Training Apache-2.0 LibreYOLO26m-seg on {DATA_YAML} (RTX 3090, 0 real labels) ===")
    model = LibreYOLO(str(BASE_PT))
    res = model.train(
        data=str(DATA_YAML),
        epochs=30,
        batch=16,
        imgsz=640,
        device="0",
        seed=101,
        eval_interval=5,
        eval_max_det=48,
        project=str(OUT_MODEL_DIR),
        name="run1",
    )
    print(f"=== Training done in {time.time() - t0:.1f}s | res={res} ===")

    # Locate best checkpoint (check OUT_MODEL_DIR and default runs/train/)
    cands = (
        sorted(OUT_MODEL_DIR.rglob("best*.pt"))
        + sorted(Path("runs/train").rglob("best*.pt"))
        + sorted(OUT_MODEL_DIR.rglob("last*.pt"))
        + sorted(Path("runs/train").rglob("last*.pt"))
    )
    cands = sorted(cands, key=lambda p: p.stat().st_mtime, reverse=True)
    assert cands, f"No trained checkpoint found under {OUT_MODEL_DIR}"
    best_pt = cands[0]
    dst_pt = OUT_MODEL_DIR / "best_wegiel_v33.pt"
    if best_pt != dst_pt:
        shutil.copy2(best_pt, dst_pt)
    print(f"Saved best checkpoint -> {dst_pt} ({dst_pt.stat().st_size / 1e6:.2f} MB)")

    # Zero-shot offline visual probe on the 3 real bench frames!
    det_model = LibreYOLO(str(dst_pt))
    panels = []
    counts = {}
    for ck in ("top", "side", "low_opp"):
        im_p = str(STATIC_DIR / f"static_{ck}.jpg")
        im = cv2.imread(im_p).copy()
        r = det_model(im_p, conf=0.25)
        n_det = len(r) if hasattr(r, "__len__") else 0
        counts[ck] = n_det
        try:
            vis = r.plot() if hasattr(r, "plot") else im
            if isinstance(vis, np.ndarray):
                im = vis
        except Exception as exc:
            print(f"  [warn plot {ck}]: {exc}")
        cv2.putText(im, f"LibreYOLO26m-seg ZERO-SHOT {ck.upper()} dets={n_det}", (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 255, 0), 2)
        panels.append(cv2.resize(im, (640, 360)))
    ART_DIR.mkdir(parents=True, exist_ok=True)
    proof = ART_DIR / "v33_libreyolo26_zeroshot_real_probe.jpg"
    cv2.imwrite(str(proof), np.hstack(panels), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"=== ZERO-SHOT REAL BENCH PROBE: counts={counts} -> {proof} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
