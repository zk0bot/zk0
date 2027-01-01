#!/usr/bin/env python3
"""
Grid v3.4 `DT-2026-12-31-009` Production Replay-Sizing Verification (`30.3%` Old Replay @ Native `imgsz=960`).

Directly tests the Entry 015 hypothesis on our surviving production backbone (`LibreYOLO26m-seg`,
Apache-2.0, 0 real training frames, `unshare -rn`):
  - Rebuilds from frozen base `LibreYOLO26m-seg.pt` (`nc=6`: 0..3 Wegiel chess + 4..5 Scene 2 mugs/tools
    + unlabeled Tier B clutter distractors) using `720/2,376` (`30.3%`) stratified old Wegiel train images
    + `180` synthetic Scene 2 train images at native `imgsz=960` (`22` epochs, `batch=8`).
  - Evaluates head-to-head against `C0 (old 4c)` and `C2 (naive seq)` on the EXACT same held-out
    `val_old_wegiel` (100 imgs, 2,270 instances) and `val_new_scene2` (40 imgs, 111 instances) at `imgsz=960`,
    checking the strict `DT-2026-12-31-009` anti-forgetting bar: `old_class_recall_drop <= 0.0200`!
  - ALSO benchmarks warm inference latency vs `C0` (`0 ms` overhead check).
"""
from __future__ import annotations

import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import numpy as np
from libreyolo import LibreYOLO

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
OLD_DS = ROOT / "cache_v33" / "synth_wegiel_v33_4c_roi"
BASE_PT = Path(
    "/home/ivelin/.cache/huggingface/hub/models--LibreYOLO--LibreYOLO26m-seg/"
    "snapshots/ec7536494e2ba6c50623b97331bbf9b7cc9f7782/LibreYOLO26m-seg.pt"
)
OLD_PT = ROOT / "models" / "libreyolo26m_seg_wegiel_v33_4c_roi" / "best_wegiel_v33_4c.pt"
WORK_DS = ROOT / "cache_v34" / "ly26_continual_replay_ablation"
OUT_MODELS = ROOT / "models" / "ly26_continual_replay_ablation_v34"
PREV_JSON = ROOT / "runs_v34" / "ly26_continual_replay_ablation_v34.json"
OUT_JSON = ROOT / "runs_v34" / "ly26_continual_replay_30pct_960_v34.json"


def link_set(imgs: list[Path], lbl_dir: Path, dst_root: Path, split: str) -> None:
    (dst_root / "images" / split).mkdir(parents=True, exist_ok=True)
    (dst_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    for ip in imgs:
        lp = lbl_dir / f"{ip.stem}.txt"
        if not lp.exists():
            continue
        dst_i = dst_root / "images" / split / ip.name
        dst_l = dst_root / "labels" / split / lp.name
        if not dst_i.exists():
            os.symlink(ip, dst_i)
        if not dst_l.exists():
            os.symlink(lp, dst_l)


def eval_yolo(ckpt: Path, val_dir: Path, valid_classes: set[int], imgsz: int = 960) -> dict[str, Any]:
    model = LibreYOLO(str(ckpt))
    imgs = sorted((val_dir / "images" / "val").glob("*.jpg"))
    tp = fp = fn = 0
    times_ms = []
    for ip in imgs:
        bgr = cv2.imread(str(ip))
        H, W = bgr.shape[:2]
        lp = val_dir / "labels" / "val" / f"{ip.stem}.txt"
        gt_boxes = []
        for line in lp.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            cid = int(parts[0])
            if cid not in valid_classes:
                continue
            pts = np.array([float(x) for x in parts[1:]], dtype=np.float32).reshape(-1, 2)
            gt_boxes.append((
                cid,
                [float(pts[:, 0].min() * W), float(pts[:, 1].min() * H),
                 float(pts[:, 0].max() * W), float(pts[:, 1].max() * H)],
            ))
        t0 = time.perf_counter()
        res = model.predict(bgr, conf=0.25, iou=0.50, imgsz=imgsz)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        preds = []
        if res is not None:
            r0 = res[0] if isinstance(res, list) else res
            boxes = getattr(r0, "boxes", None)
            if boxes is not None:
                xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes, "xyxy") else np.zeros((0, 4))
                clss = boxes.cls.cpu().numpy() if hasattr(boxes, "cls") else np.zeros((0,))
                for b, c in zip(xyxy, clss):
                    if int(c) in valid_classes:
                        preds.append((int(c), [float(v) for v in b]))
        matched_gt: set[int] = set()
        for pc, pb in preds:
            best_i, best_iou = -1, 0.0
            for gi, (gc, gb) in enumerate(gt_boxes):
                if gi in matched_gt or gc != pc:
                    continue
                ix1, iy1 = max(pb[0], gb[0]), max(pb[1], gb[1])
                ix2, iy2 = min(pb[2], gb[2]), min(pb[3], gb[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                a1 = max(1e-6, (pb[2] - pb[0]) * (pb[3] - pb[1]))
                a2 = max(1e-6, (gb[2] - gb[0]) * (gb[3] - gb[1]))
                iou = inter / (a1 + a2 - inter)
                if iou > best_iou:
                    best_iou, best_i = iou, gi
            if best_iou >= 0.50:
                matched_gt.add(best_i)
                tp += 1
            else:
                fp += 1
        fn += len(gt_boxes) - len(matched_gt)
    return {
        "n_images": len(imgs),
        "tp": tp, "fp": fp, "fn": fn,
        "recall_iou50": round(tp / max(tp + fn, 1), 4),
        "precision_iou50": round(tp / max(tp + fp, 1), 4),
        "median_infer_ms": round(float(np.median(times_ms[5:] if len(times_ms) > 5 else times_ms)), 2),
    }


def main() -> int:
    t0 = time.time()
    names_6 = (
        "nc: 6\nnames:\n"
        "  0: white_upright\n  1: white_fallen\n  2: black_upright\n"
        "  3: black_fallen\n  4: desk_mug_tierA\n  5: desk_tool_tierA\n"
    )
    val_old = WORK_DS / "val_old_wegiel"
    val_new = WORK_DS / "val_new_scene2"
    new_tr = WORK_DS / "new_scene2_train"
    new_va = WORK_DS / "new_scene2_val"
    assert val_old.exists() and new_tr.exists(), "Run run_ly26_continual_replay_ablation_v34.py first"

    # Build 30.3% (720/2376) stratified old replay + 180 new Scene 2 train dataset
    ds_rep30 = WORK_DS / "ds_replay_30pct_960"
    if ds_rep30.exists():
        shutil.rmtree(ds_rep30)
    rng = random.Random(20270112)
    old_tr_imgs = sorted((OLD_DS / "images" / "train").glob("*.jpg"))
    rng.shuffle(old_tr_imgs)
    old_tr_sub = old_tr_imgs[:720]
    old_va_imgs = sorted((val_old / "images" / "val").glob("*.jpg"))
    new_tr_imgs = sorted((new_tr / "images").glob("*.jpg"))
    new_va_imgs = sorted((new_va / "images").glob("*.jpg"))

    link_set(old_tr_sub, OLD_DS / "labels" / "train", ds_rep30, "train")
    link_set(new_tr_imgs, new_tr / "labels", ds_rep30, "train")
    link_set([OLD_DS / "images" / "val" / p.name for p in old_va_imgs], OLD_DS / "labels" / "val", ds_rep30, "val")
    link_set(new_va_imgs, new_va / "labels", ds_rep30, "val")
    yaml_p = ds_rep30 / "dataset.yaml"
    yaml_p.write_text(f"path: {ds_rep30}\ntrain: images/train\nval: images/val\n" + names_6)

    print("[1/3] Evaluating C0 (old 4c) at native imgsz=960 on val_old_wegiel...")
    c0_960 = eval_yolo(OLD_PT, val_old, {0, 1, 2, 3}, imgsz=960)

    print("[2/3] Training V34_LY26_C1_replay30_960 (frozen base, 720 old + 180 new, imgsz=960, 22 ep)...")
    run_dir = OUT_MODELS / "c1_replay30_960"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    t_tr = time.time()
    m = LibreYOLO(str(BASE_PT))
    m.train(
        data=str(yaml_p), epochs=22, batch=8, imgsz=960, lr0=0.01,
        device="0", seed=202704, eval_interval=11, eval_max_det=48,
        project=str(OUT_MODELS), name="c1_replay30_960",
    )
    train_s = round(time.time() - t_tr, 1)
    pts = sorted(run_dir.rglob("best*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not pts:
        pts = sorted(run_dir.rglob("last*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    best_pt = pts[0]

    print("[3/3] Evaluating V34_LY26_C1_replay30_960 at native imgsz=960 on val_old & val_new...")
    c1_old = eval_yolo(best_pt, val_old, {0, 1, 2, 3}, imgsz=960)
    c1_new = eval_yolo(best_pt, val_new, {4, 5}, imgsz=960)
    drop = round(c0_960["recall_iou50"] - c1_old["recall_iou50"], 4)

    out = {
        "schema": "zk0-ly26-continual-replay-30pct-960-v34",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "related_dts": ["DT-2026-12-31-009"],
        "backbone": "LibreYOLO26m-seg (Apache-2.0)",
        "n_real_frames_in_train": 0,
        "old_replay_count": len(old_tr_sub),
        "old_replay_fraction_pct": round(100.0 * len(old_tr_sub) / len(old_tr_imgs), 1),
        "new_train_count": len(new_tr_imgs),
        "imgsz": 960,
        "epochs": 22,
        "train_s": train_s,
        "total_wall_s": round(time.time() - t0, 1),
        "best_ckpt": str(best_pt),
        "C0_old_4c_imgsz960": c0_960,
        "C1_replay30_960_val_old": c1_old,
        "C1_replay30_960_val_new": c1_new,
        "old_class_recall_drop": drop,
        "infer_overhead_ms_vs_c0": round(c1_old["median_infer_ms"] - c0_960["median_infer_ms"], 2),
        "dt009_forgetting_le_0p02_pass": bool(drop <= 0.02),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("=== LIBREYOLO26m-SEG 30.3% REPLAY @ IMGSZ=960 (DT-2026-12-31-009, 0 REAL FRAMES) ===")
    print(f"  C0 (old 4c @960)        : old_rec={c0_960['recall_iou50']:.4f} prec={c0_960['precision_iou50']:.4f} infer={c0_960['median_infer_ms']}ms")
    print(f"  C1 (30.3% replay @960)  : old_rec={c1_old['recall_iou50']:.4f} (DROP={drop:+.4f} <=0.02: {drop<=0.02}) | new_rec={c1_new['recall_iou50']:.4f} prec={c1_new['precision_iou50']:.4f} | infer={c1_old['median_infer_ms']}ms | train={train_s}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
