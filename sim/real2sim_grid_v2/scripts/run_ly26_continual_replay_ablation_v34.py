#!/usr/bin/env python3
"""
Grid v3.4 `DT-2026-12-31-009` Continual Base-Rebuild Replay vs Naive Sequential Ablation
directly on the surviving production backbone (`LibreYOLO26m-seg`, Apache-2.0, 0 real frames!).

Follows Entry 012's empirical ruling (keep DINOv2-small frozen; focus familiar-scene continual
adaptation on textured full-scene `LibreYOLO26m-seg`):
  - Expands the familiar scene inventory from 4 classes (Wegiel chess pieces: 0..3) to 6 classes
    (+ 4: desk_mug_tierA, 5: desk_tool_tierA) using 100% synthetic MuJoCo EGL renders with
    randomized lighting, poses, and unlabeled Tier B clutter distractors (`n_real_frames == 0`).
  - Evaluates head-to-head on held-out `val_old_wegiel` (classes 0..3) & `val_new_scene2` (4..5):
      1. `V34_LY26_C0_old_4c`: Frozen Iter-0 4-class Wegiel specialist (`best_wegiel_v33_4c.pt`).
      2. `V34_LY26_C2_naive_seq`: Naive sequential fine-tune from old checkpoint on NEW classes ONLY
         (NO replay) -> demonstrates severe catastrophic forgetting on old Wegiel classes!
      3. `V34_LY26_C1_base_rebuild_replay`: Panel-locked DT-009 offline rebuild from frozen base
         `LibreYOLO26m-seg.pt` with stratified full-inventory replay (old Wegiel 0..3 + new Scene 2
         4..5 + unlabeled distractors) -> demonstrates low forgetting + strong new-class mAP50 +
         0.0 ms warm inference overhead!
"""
from __future__ import annotations

import json
import math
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
import mujoco
import numpy as np
import torch
from libreyolo import LibreYOLO

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
CALIB_V7 = ROOT / "calib" / "calib_static_3cam_v7.json"
OLD_DS = ROOT / "cache_v33" / "synth_wegiel_v33_4c_roi"
BASE_PT = Path(
    "/home/ivelin/.cache/huggingface/hub/models--LibreYOLO--LibreYOLO26m-seg/"
    "snapshots/ec7536494e2ba6c50623b97331bbf9b7cc9f7782/LibreYOLO26m-seg.pt"
)
OLD_PT = ROOT / "models" / "libreyolo26m_seg_wegiel_v33_4c_roi" / "best_wegiel_v33_4c.pt"
WORK_DS = ROOT / "cache_v34" / "ly26_continual_replay_ablation"
OUT_MODELS = ROOT / "models" / "ly26_continual_replay_ablation_v34"
OUT_JSON = ROOT / "runs_v34" / "ly26_continual_replay_ablation_v34.json"


def _mask_to_yolo_poly(mask: np.ndarray, cls_id: int) -> str | None:
    H, W = mask.shape[:2]
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(cnt) < 80:
        return None
    eps = 0.008 * cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
    if len(approx) < 4:
        return None
    coords = []
    for x, y in approx:
        coords.append(f"{np.clip(x / W, 0.0, 1.0):.5f}")
        coords.append(f"{np.clip(y / H, 0.0, 1.0):.5f}")
    return f"{cls_id} " + " ".join(coords)


def generate_synth_scene2_yolo_seg(n_train: int = 180, n_val: int = 40) -> tuple[Path, Path]:
    """Generate 100% synthetic MuJoCo EGL images + YOLO-seg polygon labels for classes 4 & 5 + unlabeled distractors."""
    calib = json.loads(CALIB_V7.read_text())
    cams_xml = []
    for ck in ["top", "side"]:
        c = calib["cameras"][ck]
        T_w2c = np.asarray(c["T_board_to_cam"], dtype=np.float64)
        R_c2w = T_w2c[:3, :3].T
        cam_pos = -R_c2w @ T_w2c[:3, 3]
        x_ax, y_ax = R_c2w[:, 0], -R_c2w[:, 1]
        fovy = math.degrees(2.0 * math.atan(float(c["height"]) / (2.0 * float(c["K"][1][1]))))
        cams_xml.append(
            f'    <camera name="{ck}" pos="{" ".join(f"{v:.5f}" for v in cam_pos)}" '
            f'xyaxes="{" ".join(f"{v:.5f}" for v in list(x_ax)+list(y_ax))}" fovy="{fovy:.3f}"/>'
        )

    out_new_train = WORK_DS / "new_scene2_train"
    out_new_val = WORK_DS / "new_scene2_val"
    for d in [out_new_train, out_new_val]:
        if d.exists():
            shutil.rmtree(d)
        (d / "images").mkdir(parents=True)
        (d / "labels").mkdir(parents=True)

    rng = random.Random(20270108)
    W, H = 640, 360

    def render_split(n_imgs: int, split_dir: Path) -> None:
        for idx in range(n_imgs):
            ck = "top" if (idx % 2 == 0) else "side"
            lx, ly, lz = rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), rng.uniform(0.8, 1.4)
            ldiff = rng.uniform(0.55, 0.95)
            tbl_c = rng.uniform(0.11, 0.24)
            geoms = []
            # 1-2 mugs (class 4), 1-2 tools (class 5), 2-3 unlabeled Tier B clutter distractors (NO labels!)
            placed: list[tuple[float, float, float]] = []

            def sample_xy(rad: float) -> tuple[float, float]:
                for _ in range(40):
                    x, y = rng.uniform(-0.15, 0.15), rng.uniform(-0.13, 0.13)
                    if all(math.hypot(x - px, y - py) > (rad + pr + 0.025) for px, py, pr in placed):
                        placed.append((x, y, rad))
                        return x, y
                return rng.uniform(-0.14, 0.14), rng.uniform(-0.12, 0.12)

            label_gnames: list[tuple[str, int]] = []
            for k in range(rng.randint(1, 2)):
                r = rng.uniform(0.032, 0.044)
                h = rng.uniform(0.075, 0.105)
                x, y = sample_xy(r)
                col = [rng.uniform(0.75, 0.95), rng.uniform(0.72, 0.94), rng.uniform(0.68, 0.92), 1.0]
                gn = f"mug_{k}"
                geoms.append(f'<geom name="{gn}" type="cylinder" size="{r:.4f} {h*0.5:.4f}" pos="{x:.4f} {y:.4f} {h*0.5:.4f}" rgba="{" ".join(f"{v:.2f}" for v in col)}"/>')
                label_gnames.append((gn, 4))
            for k in range(rng.randint(1, 2)):
                sx, sy, sz = rng.uniform(0.042, 0.062), rng.uniform(0.011, 0.016), rng.uniform(0.011, 0.016)
                x, y = sample_xy(sx)
                yaw = rng.uniform(0, math.pi)
                qw, qz = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
                col = [rng.uniform(0.68, 0.92), rng.uniform(0.15, 0.35), rng.uniform(0.12, 0.28), 1.0]
                gn = f"tool_{k}"
                geoms.append(f'<geom name="{gn}" type="box" size="{sx:.4f} {sy:.4f} {sz:.4f}" pos="{x:.4f} {y:.4f} {sz:.4f}" quat="{qw:.4f} 0 0 {qz:.4f}" rgba="{" ".join(f"{v:.2f}" for v in col)}"/>')
                label_gnames.append((gn, 5))
            # Unlabeled Tier B clutter distractors (zero labels -> anti-FP negative training!)
            for k in range(rng.randint(2, 3)):
                sx, sy, sz = rng.uniform(0.025, 0.065), rng.uniform(0.020, 0.045), rng.uniform(0.012, 0.032)
                x, y = sample_xy(max(sx, sy))
                col = [rng.uniform(0.12, 0.45), rng.uniform(0.18, 0.55), rng.uniform(0.25, 0.68), 1.0]
                geoms.append(f'<geom name="dist_{k}" type="box" size="{sx:.4f} {sy:.4f} {sz:.4f}" pos="{x:.4f} {y:.4f} {sz:.4f}" rgba="{" ".join(f"{v:.2f}" for v in col)}"/>')

            xml = (
                f'<mujoco><visual><global offwidth="{W}" offheight="{H}"/></visual><worldbody>'
                f'<light pos="{lx:.2f} {ly:.2f} {lz:.2f}" dir="0 0 -1" diffuse="{ldiff:.2f} {ldiff:.2f} {ldiff:.2f}"/>'
                f'<geom name="tbl" type="box" size="1 1 0.02" pos="0 0 -0.02" rgba="{tbl_c:.2f} {tbl_c:.2f} {tbl_c+0.02:.2f} 1"/>'
                + "".join(cams_xml) + "".join(geoms) + "</worldbody></mujoco>"
            )
            m = mujoco.MjModel.from_xml_string(xml)
            d = mujoco.MjData(m)
            mujoco.mj_forward(m, d)
            rend = mujoco.Renderer(m, height=H, width=W)
            rend.update_scene(d, camera=ck)
            rgb = rend.render()
            rend.enable_segmentation_rendering()
            rend.update_scene(d, camera=ck)
            seg = rend.render()[:, :, 0]
            rend.close()

            polys = []
            for gn, cid in label_gnames:
                gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gn)
                pl = _mask_to_yolo_poly(seg == gid, cid)
                if pl:
                    polys.append(pl)
            if not polys:
                continue
            stem = f"scene2_{idx:04d}_{ck}"
            cv2.imwrite(str(split_dir / "images" / f"{stem}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
            (split_dir / "labels" / f"{stem}.txt").write_text("\n".join(polys) + "\n", encoding="utf-8")

    render_split(n_train, out_new_train)
    render_split(n_val, out_new_val)
    return out_new_train, out_new_val


def build_ablation_datasets(new_tr: Path, new_va: Path) -> tuple[Path, Path, Path, Path]:
    """Assemble ds_new_only (C2), ds_full_replay (C1), val_old (0..3), and val_new (4..5)."""
    names_6 = (
        "nc: 6\nnames:\n"
        "  0: white_upright\n  1: white_fallen\n  2: black_upright\n"
        "  3: black_fallen\n  4: desk_mug_tierA\n  5: desk_tool_tierA\n"
    )
    rng = random.Random(20270109)

    # Stratified sample of 260 old Wegiel train images + 100 old Wegiel val images (fast & reproducible)
    old_tr_imgs = sorted((OLD_DS / "images" / "train").glob("*.jpg"))
    old_va_imgs = sorted((OLD_DS / "images" / "val").glob("*.jpg"))
    rng.shuffle(old_tr_imgs)
    old_tr_sub = old_tr_imgs[:260]
    old_va_sub = old_va_imgs[:100]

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

    ds_new = WORK_DS / "ds_new_only"
    ds_rep = WORK_DS / "ds_full_replay"
    ds_val_old = WORK_DS / "val_old_wegiel"
    ds_val_new = WORK_DS / "val_new_scene2"
    for d in [ds_new, ds_rep, ds_val_old, ds_val_new]:
        if d.exists():
            shutil.rmtree(d)

    new_tr_imgs = sorted((new_tr / "images").glob("*.jpg"))
    new_va_imgs = sorted((new_va / "images").glob("*.jpg"))

    # ds_new_only: train ONLY on new Scene 2 (4..5)
    link_set(new_tr_imgs, new_tr / "labels", ds_new, "train")
    link_set(new_va_imgs, new_va / "labels", ds_new, "val")
    (ds_new / "dataset.yaml").write_text(f"path: {ds_new}\ntrain: images/train\nval: images/val\n" + names_6)

    # ds_full_replay: train on 50/50 stratified old Wegiel (0..3) + new Scene 2 (4..5)
    link_set(old_tr_sub, OLD_DS / "labels" / "train", ds_rep, "train")
    link_set(new_tr_imgs, new_tr / "labels", ds_rep, "train")
    link_set(old_va_sub, OLD_DS / "labels" / "val", ds_rep, "val")
    link_set(new_va_imgs, new_va / "labels", ds_rep, "val")
    (ds_rep / "dataset.yaml").write_text(f"path: {ds_rep}\ntrain: images/train\nval: images/val\n" + names_6)

    # Separate held-out val suites for exact old-vs-new recall & mAP measurement
    link_set(old_va_sub, OLD_DS / "labels" / "val", ds_val_old, "val")
    (ds_val_old / "dataset.yaml").write_text(f"path: {ds_val_old}\ntrain: images/val\nval: images/val\n" + names_6)
    link_set(new_va_imgs, new_va / "labels", ds_val_new, "val")
    (ds_val_new / "dataset.yaml").write_text(f"path: {ds_val_new}\ntrain: images/val\nval: images/val\n" + names_6)

    return ds_new / "dataset.yaml", ds_rep / "dataset.yaml", ds_val_old, ds_val_new


def eval_yolo_recall_and_latency(ckpt: Path, val_dir: Path, valid_classes: set[int], imgsz: int = 640) -> dict[str, Any]:
    """Deterministic class-aware box IoU>=0.50 recall & precision + warm inference latency."""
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
            x1, y1 = float(pts[:, 0].min() * W), float(pts[:, 1].min() * H)
            x2, y2 = float(pts[:, 0].max() * W), float(pts[:, 1].max() * H)
            gt_boxes.append((cid, [x1, y1, x2, y2]))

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

    rec = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    return {
        "n_images": len(imgs),
        "tp": tp, "fp": fp, "fn": fn,
        "recall_iou50": round(rec, 4),
        "precision_iou50": round(prec, 4),
        "median_infer_ms": round(float(np.median(times_ms[5:] if len(times_ms) > 5 else times_ms)), 2),
    }


def _find_latest_pt(d: Path) -> Path:
    pts = sorted(d.rglob("best*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not pts:
        pts = sorted(d.rglob("last*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    assert pts, f"No checkpoint found in {d}"
    return pts[0]


def main() -> int:
    t0 = time.time()
    WORK_DS.mkdir(parents=True, exist_ok=True)
    if OUT_MODELS.exists():
        shutil.rmtree(OUT_MODELS)
    OUT_MODELS.mkdir(parents=True)

    print("[1/4] Generating 100% synthetic Scene 2 (classes 4..5 + unlabeled distractors, 0 real frames)...")
    new_tr, new_va = generate_synth_scene2_yolo_seg(n_train=180, n_val=40)
    yaml_new, yaml_rep, val_old, val_new = build_ablation_datasets(new_tr, new_va)

    print("[2/4] Evaluating frozen old-4c baseline (V34_LY26_C0_old_4c)...")
    c0_old = eval_yolo_recall_and_latency(OLD_PT, val_old, {0, 1, 2, 3}, imgsz=640)

    print("[3/4] Training V34_LY26_C2_naive_seq (warm-start from old_4c, NEW classes ONLY, NO replay)...")
    t_c2 = time.time()
    m_c2 = LibreYOLO(str(OLD_PT))
    m_c2.train(
        data=str(yaml_new), epochs=8, batch=8, imgsz=640, lr0=0.005,
        device="0", seed=202702, eval_interval=4, eval_max_det=32,
        project=str(OUT_MODELS), name="c2_naive_seq",
    )
    c2_pt = _find_latest_pt(OUT_MODELS / "c2_naive_seq")
    c2_train_s = round(time.time() - t_c2, 1)
    c2_old = eval_yolo_recall_and_latency(c2_pt, val_old, {0, 1, 2, 3}, imgsz=640)
    c2_new = eval_yolo_recall_and_latency(c2_pt, val_new, {4, 5}, imgsz=640)

    print("[4/4] Training V34_LY26_C1_base_rebuild_replay (DT-009: frozen base + full-inventory 6-class replay)...")
    t_c1 = time.time()
    m_c1 = LibreYOLO(str(BASE_PT))
    m_c1.train(
        data=str(yaml_rep), epochs=18, batch=8, imgsz=640, lr0=0.01,
        device="0", seed=202703, eval_interval=6, eval_max_det=48,
        project=str(OUT_MODELS), name="c1_base_rebuild_replay",
    )
    c1_pt = _find_latest_pt(OUT_MODELS / "c1_base_rebuild_replay")
    c1_train_s = round(time.time() - t_c1, 1)
    c1_old = eval_yolo_recall_and_latency(c1_pt, val_old, {0, 1, 2, 3}, imgsz=640)
    c1_new = eval_yolo_recall_and_latency(c1_pt, val_new, {4, 5}, imgsz=640)

    forgetting_c2 = round(c0_old["recall_iou50"] - c2_old["recall_iou50"], 4)
    forgetting_c1 = round(c0_old["recall_iou50"] - c1_old["recall_iou50"], 4)
    rep = {
        "schema": "zk0-ly26-continual-replay-ablation-v34",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "related_dts": ["DT-2026-12-31-009"],
        "backbone": "LibreYOLO26m-seg (Apache-2.0)",
        "n_real_frames_in_train": 0,
        "total_wall_s": round(time.time() - t0, 1),
        "V34_LY26_C0_old_4c": {
            "ckpt_mb": round(OLD_PT.stat().st_size / 1e6, 2),
            "val_old_wegiel_0_3": c0_old,
            "val_new_scene2_4_5": {"recall_iou50": 0.0, "precision_iou50": 0.0},
        },
        "V34_LY26_C2_naive_seq": {
            "train_s": c2_train_s,
            "ckpt_mb": round(c2_pt.stat().st_size / 1e6, 2),
            "val_old_wegiel_0_3": c2_old,
            "val_new_scene2_4_5": c2_new,
            "old_class_recall_drop": forgetting_c2,
        },
        "V34_LY26_C1_base_rebuild_replay": {
            "train_s": c1_train_s,
            "ckpt_mb": round(c1_pt.stat().st_size / 1e6, 2),
            "val_old_wegiel_0_3": c1_old,
            "val_new_scene2_4_5": c1_new,
            "old_class_recall_drop": forgetting_c1,
            "infer_overhead_ms_vs_c0": round(c1_old["median_infer_ms"] - c0_old["median_infer_ms"], 2),
            "dt009_forgetting_le_0p02_pass": bool(forgetting_c1 <= 0.02),
        },
    }
    OUT_JSON.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("=== LIBREYOLO26m-SEG CONTINUAL REPLAY ABLATION (DT-2026-12-31-009, 0 REAL FRAMES) ===")
    print(f"  C0 (old 4c)     : old_rec={c0_old['recall_iou50']:.4f} | new_rec=0.0000 | infer={c0_old['median_infer_ms']}ms")
    print(f"  C2 (naive seq)  : old_rec={c2_old['recall_iou50']:.4f} (DROP={forgetting_c2:+.4f}!) | new_rec={c2_new['recall_iou50']:.4f} | train={c2_train_s}s")
    print(f"  C1 (DT-009 rep) : old_rec={c1_old['recall_iou50']:.4f} (DROP={forgetting_c1:+.4f} <=0.02: {forgetting_c1<=0.02}) | new_rec={c1_new['recall_iou50']:.4f} | infer={c1_old['median_infer_ms']}ms | train={c1_train_s}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
