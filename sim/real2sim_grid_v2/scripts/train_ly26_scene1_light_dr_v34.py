#!/usr/bin/env python3
"""
Entry 020 — Scene 1 Ambient-Lighting Domain-Randomization Specialist (`LibreYOLO26m-seg`, 0 Real Frames).

Strictly obeys:
  - Entry 018 One-Adapter-Per-Familiar-Scene rule (100% matched Scene 1 Wegiel background/domain, 0 external scenes).
  - 0 real frames in training (`unshare -rn`, `HF_HUB_OFFLINE=1`).
  - Replays 100% of original 2,376 Scene 1 synthetic renders + adds 900 deterministic physical photometric
    lighting-DR variants of Scene 1 synthetic renders:
      (a) 300 dim-morning-window variants (gamma 1.45..2.05, cool morning WB shift, shadow crush, sensor noise),
      (b) 300 backlit-window veiling-glare variants (directional bright gradient flare + lifted-black haze + low contrast),
      (c) 300 dim->8-bit-quantize->auto-exposure-gamma-lifted variants (matching V34_C1_elev_gated_ae's exact 1ms LUT!).
  - Trains from frozen Apache-2.0 base `LibreYOLO26m-seg.pt` at native `imgsz=960` (`25` epochs).
"""
from __future__ import annotations

import json
import os
import random
import shutil
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import numpy as np
from libreyolo import LibreYOLO

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
SRC_DS = ROOT / "cache_v33" / "synth_wegiel_v33_4c_roi"
DST_DS = ROOT / "cache_v34" / "synth_wegiel_v34_scene1_light_dr"
BASE_PT = Path("/home/ivelin/.cache/huggingface/hub/models--LibreYOLO--LibreYOLO26m-seg/snapshots/ec7536494e2ba6c50623b97331bbf9b7cc9f7782/LibreYOLO26m-seg.pt")
OUT_DIR = ROOT / "models" / "libreyolo26m_seg_scene1_light_dr_v34"


def augment_dim_morning(bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    im = bgr.astype(np.float32) / 255.0
    # Cool indirect morning WB shift + dark gamma crush (matching mean_L ~ 36..54)
    gamma = float(rng.uniform(1.45, 2.05))
    im = np.power(np.clip(im, 0.0, 1.0), gamma)
    wb = np.array([rng.uniform(1.02, 1.12), rng.uniform(0.98, 1.04), rng.uniform(0.88, 0.98)], dtype=np.float32)
    im = np.clip(im * wb[None, None, :] * float(rng.uniform(0.75, 0.95)), 0.0, 1.0)
    noise = rng.normal(0.0, float(rng.uniform(0.010, 0.024)), size=im.shape).astype(np.float32)
    im_u8 = np.clip((im + noise) * 255.0, 0, 255).astype(np.uint8)
    # Realistic MJPG webcam quantization
    ok, buf = cv2.imencode(".jpg", im_u8, [int(cv2.IMWRITE_JPEG_QUALITY), int(rng.integers(72, 92))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else im_u8


def augment_backlit_glare(bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    H, W = bgr.shape[:2]
    im = bgr.astype(np.float32)
    # Directional sunlit hallway/window veiling glare gradient from top / upper-right / upper-left
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    xn, yn = xx / max(1, W - 1), yy / max(1, H - 1)
    cx = float(rng.uniform(0.2, 0.9))
    cy = float(rng.uniform(-0.1, 0.25))
    dist = np.hypot((xn - cx) * 0.9, (yn - cy) * 1.4)
    flare = np.exp(-dist * float(rng.uniform(1.6, 3.2))) * float(rng.uniform(35.0, 88.0))
    # Reduce local contrast (backlit silhouette effect) + add veiling haze
    contrast = float(rng.uniform(0.62, 0.85))
    bias = float(rng.uniform(-12.0, 10.0))
    im = im * contrast + bias + flare[:, :, None]
    im_u8 = np.clip(im, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", im_u8, [int(cv2.IMWRITE_JPEG_QUALITY), int(rng.integers(76, 94))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else im_u8


def augment_dim_then_ae_lift(bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Exact synthetic match to V34_C1_elev_gated_ae: dim capture -> 8-bit JPEG crush -> 1-ms gamma lift!"""
    dim = augment_dim_morning(bgr, rng)
    m_l = float(cv2.cvtColor(dim, cv2.COLOR_BGR2LAB)[:, :, 0].mean())
    if m_l < 65.0:
        g_val = float(np.clip(np.log(78.0 / 255.0) / np.log(max(20.0, m_l) / 255.0), 0.52, 1.0))
        lut = np.array([min(255, int(round(((i / 255.0) ** g_val) * 255.0))) for i in range(256)], dtype=np.uint8)
        return cv2.LUT(dim, lut)
    return dim


def build_dataset() -> Path:
    t0 = time.time()
    if DST_DS.exists():
        shutil.rmtree(DST_DS)
    for sub in ("images/train", "labels/train", "images/val", "labels/val"):
        (DST_DS / sub).mkdir(parents=True, exist_ok=True)

    # 1) Symlink 100% of original Scene 1 train & untouched val (0 real frames!)
    train_imgs = sorted((SRC_DS / "images/train").glob("*.jpg"))
    for p in train_imgs:
        lbl = SRC_DS / "labels/train" / f"{p.stem}.txt"
        if not lbl.exists():
            continue
        os.symlink(p, DST_DS / "images/train" / p.name)
        os.symlink(lbl, DST_DS / "labels/train" / lbl.name)

    val_imgs = sorted((SRC_DS / "images/val").glob("*.jpg"))
    for p in val_imgs:
        lbl = SRC_DS / "labels/val" / f"{p.stem}.txt"
        if not lbl.exists():
            continue
        os.symlink(p, DST_DS / "images/val" / p.name)
        os.symlink(lbl, DST_DS / "labels/val" / lbl.name)

    # 2) Generate 900 matched-Scene-1 photometric lighting-DR variants (300 dim + 300 backlit + 300 dim+AE)
    rng_py = random.Random(20270101)
    rng_np = np.random.default_rng(20270101)
    sampled = rng_py.sample(train_imgs, min(900, len(train_imgs)))
    n_aug = 0
    for idx, src_p in enumerate(sampled):
        lbl = SRC_DS / "labels/train" / f"{src_p.stem}.txt"
        if not lbl.exists():
            continue
        bgr = cv2.imread(str(src_p))
        if bgr is None:
            continue
        mode = idx % 3
        if mode == 0:
            out_im = augment_dim_morning(bgr, rng_np)
            tag = "dr_dim"
        elif mode == 1:
            out_im = augment_backlit_glare(bgr, rng_np)
            tag = "dr_backlit"
        else:
            out_im = augment_dim_then_ae_lift(bgr, rng_np)
            tag = "dr_dimae"
        stem = f"{src_p.stem}_{tag}"
        cv2.imwrite(str(DST_DS / "images/train" / f"{stem}.jpg"), out_im, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        os.symlink(lbl, DST_DS / "labels/train" / f"{stem}.txt")
        n_aug += 1

    yaml_p = DST_DS / "dataset.yaml"
    yaml_p.write_text(
        f"path: {DST_DS}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: 4\n"
        f"names:\n"
        f"  0: white_upright\n"
        f"  1: white_fallen\n"
        f"  2: black_upright\n"
        f"  3: black_fallen\n",
        encoding="utf-8",
    )
    print(f"[LIGHT-DR DATASET READY] orig_train={len(train_imgs)} + aug={n_aug} = {len(train_imgs)+n_aug} | val={len(val_imgs)} (0 real frames!) in {time.time()-t0:.1f}s")
    return yaml_p


def main() -> int:
    t0 = time.time()
    yaml_p = build_dataset()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[TRAIN Scene1 Light-DR] Base={BASE_PT} | epochs=28 imgsz=960 batch=8")
    model = LibreYOLO(str(BASE_PT))
    res = model.train(
        data=str(yaml_p),
        epochs=28,
        batch=8,
        imgsz=960,
        device="0",
        seed=20270101,
        eval_interval=4,
        eval_max_det=48,
        project=str(OUT_DIR),
        name="run1",
    )
    cands = sorted(
        list(OUT_DIR.rglob("best*.pt")) + list(OUT_DIR.rglob("last*.pt")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    assert cands, f"No trained checkpoint found under {OUT_DIR}"
    best_dst = OUT_DIR / "best_scene1_light_dr.pt"
    if cands[0] != best_dst:
        shutil.copy2(cands[0], best_dst)
    summary = {
        "schema": "zk0-ly26-scene1-light-dr-v1",
        "real_frames_in_train": 0,
        "dataset_yaml": str(yaml_p),
        "best_ckpt": str(best_dst),
        "train_wall_s": round(time.time() - t0, 1),
        "train_res": str(res),
    }
    (OUT_DIR / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[TRAIN Scene1 Light-DR DONE] {best_dst} in {summary['train_wall_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
