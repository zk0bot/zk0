#!/usr/bin/env python3
"""
Grid v3.2 Clean, Candidate-Blind, Non-Circular S8 Real Piece Mask Builder (`build_clean_s8_masks_v32.py`).

Strictly non-circular & independent of ALL evaluated Grid v3.2 detectors:
  - Uses Apache-2.0 `IDEA-Research/grounding-dino-tiny` (NOT used by ANY cell C0..C6!)
    on full frame + 2x2 board-RoI tiles with open-vocabulary prompt `"chess piece."`,
    refined per instance by Apache-2.0 `facebook/sam2.1-hiera-tiny`!
  - Adds a conservative dark-walnut + green-felt seed pass (ONLY unmistakable dark walnut
    L<30 or green felt, ZERO bright-light-square heuristics so glossy empty maple squares
    NEVER leak into SIDE or LOW_OPP!).
  - Subtracts calibrated real arm masks (`real_arm_masks_v6`) and rejects flat board-square
    spills (SAM masks whose interior matches the quadratic bare-board Lab plane).
  - Splits `fg_dark` vs `fg_light` using wood-relative CIE `(L*, b*)` so shadowed white
    pieces stay in `fg_light` and dark walnut stays in `fg_dark`.
  - Emits `real_fg_masks_audit_overlay.jpg` for human & independent blind-judge visual QA.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
STATIC_DIR = ROOT / "captures" / "static_3cam_20261231"
OUT_DIR = ROOT / "cache_v32" / "s8_real_masks_v32"
SQ_M = 0.03010
IMG_W, IMG_H = 1920, 1080


def project_3d(pts: np.ndarray, T: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    rv, _ = cv2.Rodrigues(T[:3, :3])
    tv = T[:3, 3].reshape(3, 1)
    pr, _ = cv2.projectPoints(pts.reshape(-1, 1, 3).astype(np.float64), rv, tv, K, dist)
    return pr.reshape(-1, 2)


def board_roi_mask(cam: dict[str, Any], pad_m: float = 0.022, z_max: float = 0.070) -> np.ndarray:
    K, dist, T = np.array(cam["K"]), np.array(cam["dist"]), np.array(cam["T_board_to_cam"])
    h = 4.0 * SQ_M + pad_m
    corners = np.array([
        [-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0],
        [-h, -h, z_max], [h, -h, z_max], [h, h, z_max], [-h, h, z_max],
    ], dtype=np.float64)
    uv = project_3d(corners, T, K, dist).astype(np.int32)
    roi = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    cv2.fillConvexPoly(roi, cv2.convexHull(uv), 255)
    return roi


def fit_quadratic_lab_surface(lab: np.ndarray, mask_bool: np.ndarray) -> np.ndarray:
    ys, xs = np.where(mask_bool)
    if len(xs) < 200:
        med = np.median(lab[mask_bool], axis=0) if len(xs) else np.array([100.0, 128.0, 128.0])
        return np.broadcast_to(med[None, None, :], lab.shape).copy()
    step = max(1, len(xs) // 8000)
    xs_s, ys_s = xs[::step].astype(np.float64) / IMG_W, ys[::step].astype(np.float64) / IMG_H
    vals = lab[ys[::step], xs[::step]].astype(np.float64)
    med = np.median(vals, axis=0)
    mad = np.maximum(2.5, np.median(np.abs(vals - med), axis=0))
    inl = (np.abs(vals[:, 0] - med[0]) < 3.0 * mad[0]) & (np.hypot(vals[:, 1] - med[1], vals[:, 2] - med[2]) < 14.0)
    if int(inl.sum()) < 100:
        inl = np.ones(len(vals), dtype=bool)
    X = np.column_stack([np.ones(len(xs_s)), xs_s, ys_s, xs_s ** 2, xs_s * ys_s, ys_s ** 2])
    coeffs = np.zeros((6, 3), dtype=np.float64)
    for _ in range(2):
        Xi, vi = X[inl], vals[inl]
        for ch in range(3):
            coeffs[:, ch], *_ = np.linalg.lstsq(Xi, vi[:, ch], rcond=None)
        pred = X @ coeffs
        inl = (np.abs(vals[:, 0] - pred[:, 0]) < 22.0) & (np.hypot(vals[:, 1] - pred[:, 1], vals[:, 2] - pred[:, 2]) < 12.0)
        if int(inl.sum()) < 100:
            break
    gy, gx = np.mgrid[0:IMG_H, 0:IMG_W]
    xn, yn = gx.astype(np.float32) / IMG_W, gy.astype(np.float32) / IMG_H
    bg = np.zeros_like(lab, dtype=np.float32)
    for ch in range(3):
        c = coeffs[:, ch]
        bg[:, :, ch] = c[0] + c[1] * xn + c[2] * yn + c[3] * xn * xn + c[4] * xn * yn + c[5] * yn * yn
    return bg


def nms_boxes(boxes: list[list[float]], scores: list[float], iou_thr: float = 0.55) -> list[list[float]]:
    if not boxes:
        return []
    b = np.array(boxes, dtype=np.float32)
    s = np.array(scores, dtype=np.float32)
    order = np.argsort(-s)
    keep = []
    areas = np.maximum(1.0, (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))
    while len(order) > 0:
        i = int(order[0])
        keep.append(boxes[i])
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(b[i, 0], b[rest, 0])
        yy1 = np.maximum(b[i, 1], b[rest, 1])
        xx2 = np.minimum(b[i, 2], b[rest, 2])
        yy2 = np.minimum(b[i, 3], b[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(1.0, areas[i] + areas[rest] - inter)
        order = rest[iou < iou_thr]
    return keep


def detect_gdino_tiled(
    rgb: np.ndarray,
    roi: np.ndarray,
    gd_proc: Any,
    gd_model: Any,
    device: torch.device,
    score_thr: float = 0.16,
) -> list[list[float]]:
    """Run candidate-blind Grounding DINO Tiny on full frame + 2x2 overlapping tiles over board RoI."""
    ys, xs = np.where(roi > 0)
    if len(xs) < 100:
        return []
    rx0, rx1 = max(0, int(xs.min()) - 20), min(IMG_W, int(xs.max()) + 20)
    ry0, ry1 = max(0, int(ys.min()) - 20), min(IMG_H, int(ys.max()) + 20)
    mx, my = (rx0 + rx1) // 2, (ry0 + ry1) // 2
    ov_x, ov_y = int((rx1 - rx0) * 0.14), int((ry1 - ry0) * 0.14)

    crops = [
        (0, 0, IMG_W, IMG_H),
        (rx0, ry0, rx1, ry1),
        (rx0, ry0, min(IMG_W, mx + ov_x), min(IMG_H, my + ov_y)),
        (max(0, mx - ov_x), ry0, rx1, min(IMG_H, my + ov_y)),
        (rx0, max(0, my - ov_y), min(IMG_W, mx + ov_x), ry1),
        (max(0, mx - ov_x), max(0, my - ov_y), rx1, ry1),
    ]
    all_boxes: list[list[float]] = []
    all_scores: list[float] = []
    roi_area = float((roi > 0).sum())
    prompt = "chess piece. wooden chess piece."

    for (x0, y0, x1, y1) in crops:
        if x1 - x0 < 64 or y1 - y0 < 64:
            continue
        pil = Image.fromarray(rgb[y0:y1, x0:x1])
        inputs = gd_proc(images=pil, text=prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = gd_model(**inputs)
        res = gd_proc.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=score_thr, text_threshold=0.14, target_sizes=[pil.size[::-1]]
        )[0]
        for box, sc in zip(res["boxes"].cpu().numpy(), res["scores"].cpu().numpy()):
            bx0, by0, bx1, by1 = float(box[0] + x0), float(box[1] + y0), float(box[2] + x0), float(box[3] + y0)
            bw, bh = bx1 - bx0, by1 - by0
            area = bw * bh
            if area < 300.0 or area > min(roi_area * 0.30, 140000.0):
                continue
            # Require box center inside board RoI (rejects arm/wall/tripod detections!)
            cx, cy = int(np.clip(round(0.5 * (bx0 + bx1)), 0, IMG_W - 1)), int(np.clip(round(0.5 * (by0 + by1)), 0, IMG_H - 1))
            if roi[cy, cx] == 0:
                continue
            all_boxes.append([bx0, by0, bx1, by1])
            all_scores.append(float(sc))

    return nms_boxes(all_boxes, all_scores, iou_thr=0.60)


def build_clean_real_masks(calib: dict[str, Any], arm_masks: dict[str, np.ndarray] | None = None) -> dict[str, dict[str, np.ndarray]]:
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gd_proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny", local_files_only=True)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-tiny", local_files_only=True).to(device).eval()
    sam_proc = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-tiny", local_files_only=True)
    sam_model = Sam2Model.from_pretrained("facebook/sam2.1-hiera-tiny", local_files_only=True).to(device).eval()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, dict[str, np.ndarray]] = {}
    audit_panels = []

    for ck in ["top", "side", "low_opp"]:
        bgr = cv2.imread(str(STATIC_DIR / f"static_{ck}.jpg"))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        c = calib["cameras"][ck]
        K, dist, T = np.array(c["K"]), np.array(c["dist"]), np.array(c["T_board_to_cam"])

        roi = board_roi_mask(c, pad_m=0.022, z_max=0.072 if ck != "top" else 0.036)
        if arm_masks and ck in arm_masks:
            arm_dil = cv2.dilate(arm_masks[ck], np.ones((7, 7), np.uint8), iterations=1)
            roi = cv2.bitwise_and(roi, cv2.bitwise_not(arm_dil))

        # Static background exclusions on grazing cameras (zero brick wall / desk sticker / tripod!)
        if ck == "low_opp":
            roi[:, :210] = 0
            roi[:340, :] = 0
        elif ck == "side":
            roi[:245, :] = 0
            sticker_w = np.array([[-0.265, 0.015, -0.026], [-0.155, 0.015, -0.026], [-0.155, 0.135, -0.026], [-0.265, 0.135, -0.026]])
            cv2.fillConvexPoly(roi, cv2.convexHull(project_3d(sticker_w, T, K, dist).astype(np.int32)), 0)

        # Build bare-board Lab plane model (used ONLY to reject flat empty-square SAM spills & compute seam_frac)
        play_mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
        seam_mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
        light_int = np.zeros((IMG_H, IMG_W), dtype=bool)
        dark_int = np.zeros((IMG_H, IMG_W), dtype=bool)
        is_light_px = np.zeros((IMG_H, IMG_W), dtype=bool)
        for f in range(8):
            for r in range(8):
                x0, x1 = (r - 4.0) * SQ_M, (r - 3.0) * SQ_M
                y0, y1 = (4.0 - f) * SQ_M, (3.0 - f) * SQ_M
                w4 = np.array([[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]])
                uv = project_3d(w4, T, K, dist).astype(np.int32)
                is_l = ((f + r) % 2) == 1
                cv2.fillConvexPoly(play_mask, uv, 255)
                cv2.polylines(seam_mask, [uv], True, 255, thickness=9)
                sm = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
                cv2.fillConvexPoly(sm, uv, 255)
                if is_l:
                    is_light_px |= (sm > 0)
                sm_er = cv2.erode(sm, np.ones((15, 15), np.uint8), iterations=1) > 0
                if is_l:
                    light_int |= sm_er
                else:
                    dark_int |= sm_er

        bg_lab = np.where(
            is_light_px[:, :, None],
            fit_quadratic_lab_surface(lab, light_int),
            fit_quadratic_lab_surface(lab, dark_int),
        )
        dL = lab[:, :, 0] - bg_lab[:, :, 0]
        dAB = np.hypot(lab[:, :, 1] - bg_lab[:, :, 1], lab[:, :, 2] - bg_lab[:, :, 2])
        is_bare_board = (play_mask > 0) & (np.abs(dL) < 16.0) & (dAB < 10.0)
        is_felt = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 98) & (hsv[:, :, 1] >= 45)

        # 1) Candidate-blind Grounding DINO Tiny tiled boxes!
        prompt_boxes = detect_gdino_tiled(rgb, roi, gd_proc, gd_model, device, score_thr=0.16)

        # 2) Conservative unmistakable dark-walnut + green-felt supplementary seed boxes
        #    (require edge gradient grad_blur >= 10 so flat cast shadows on bare board squares are NOT seeded!)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        grad_blur = cv2.GaussianBlur(
            cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)),
            (5, 5), 1.0,
        )
        on_play_clean = (play_mask > 0) & (seam_mask == 0) & (roi > 0)
        dark_or_felt = on_play_clean & (is_felt | ((lab[:, :, 0] < 30.0) & (dAB < 20.0) & (grad_blur >= 12.0)))
        if ck == "low_opp":
            # Also catch dark walnut piece silhouettes projecting slightly above back board edge in LOW_OPP
            above_dark = (roi > 0) & (play_mask == 0) & (lab[:, :, 0] < 34.0) & (lab[:, :, 1] >= 123.0) & (lab[:, :, 2] >= 122.0)
            play_dil = cv2.dilate(play_mask, np.ones((28, 28), np.uint8), iterations=1) > 0
            n_ad, lab_ad, st_ad, _ = cv2.connectedComponentsWithStats(above_dark.astype(np.uint8) * 255, connectivity=8)
            for adi in range(1, n_ad):
                cm_ad = lab_ad == adi
                if np.logical_and(cm_ad, play_dil).any() and 150 <= int(st_ad[adi, cv2.CC_STAT_AREA]) <= 14000 and int(st_ad[adi, cv2.CC_STAT_HEIGHT]) < 190:
                    dark_or_felt |= cm_ad
        df_u8 = cv2.morphologyEx(dark_or_felt.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n_cc, _, st_cc, _ = cv2.connectedComponentsWithStats(df_u8, connectivity=8)
        for ci in range(1, n_cc):
            area = int(st_cc[ci, cv2.CC_STAT_AREA])
            if 180 <= area <= 18000:
                bx, by, bw, bh = [int(st_cc[ci, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT)]
                prompt_boxes.append([float(max(0, bx - 6)), float(max(0, by - 6)), float(min(IMG_W, bx + bw + 6)), float(min(IMG_H, by + bh + 6))])

        # 3) Per-box SAM 2.1 refinement with strict anti-board-spill filter!
        pil_im = Image.fromarray(rgb)
        sam_accum = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
        n_kept = 0
        for sb in prompt_boxes:
            sam_in = sam_proc(images=pil_im, input_boxes=[[sb]], return_tensors="pt").to(device)
            with torch.no_grad():
                sout = sam_model(**sam_in)
            ms = sam_proc.post_process_masks(sout.pred_masks.cpu(), sam_in["original_sizes"])[0]
            scores = sout.iou_scores.cpu().numpy().reshape(-1)
            # Pick highest-scoring mask that doesn't spill outside box or onto bare checkerboard!
            order = np.argsort(-scores)
            box_area = max(1.0, (sb[2] - sb[0]) * (sb[3] - sb[1]))
            for bi in order:
                mc = (ms[0, int(bi)].numpy() > 0.5) & (roi > 0)
                m_area = int(mc.sum())
                if m_area < 120 or m_area > box_area * 1.30 or m_area > 90000:
                    continue
                # Reject flat empty board squares (>55% bare board Lab match!)
                bare_frac = float(np.logical_and(mc, is_bare_board).sum()) / float(m_area)
                if bare_frac > 0.55:
                    continue
                sam_accum[mc] = 255
                n_kept += 1
                break

        fg = sam_accum
        # Wood-relative dark vs light split (shadowed white has b*>+8; dark walnut has L<52 & b*<+9.5!)
        b_c = lab[:, :, 2] - 128.0
        fg_dark = ((fg > 0) & (lab[:, :, 0] < 52.0) & (b_c < 9.5) & (~is_felt)).astype(np.uint8) * 255
        fg_light = ((fg > 0) & (fg_dark == 0)).astype(np.uint8) * 255

        seam_frac = float(np.logical_and(fg > 0, seam_mask > 0).sum()) / max(1, int((fg > 0).sum()))
        out[ck] = {"fg": fg, "fg_dark": fg_dark, "fg_light": fg_light, "roi": roi}
        for mk, mv in out[ck].items():
            cv2.imwrite(str(OUT_DIR / f"{ck}_{mk}.png"), mv)
        print(
            f"  [CLEAN S8 v32 {ck:7s}] prompts={len(prompt_boxes):3d} kept={n_kept:3d} "
            f"fg={int((fg>0).sum()):7d} (dark={int((fg_dark>0).sum()):6d}, light={int((fg_light>0).sum()):6d}) seam_frac={seam_frac:.3f}"
        )

        ov = bgr.copy()
        ov[fg_light > 0] = (ov[fg_light > 0] * 0.5 + np.array([255, 220, 0]) * 0.5).astype(np.uint8)
        ov[fg_dark > 0] = (ov[fg_dark > 0] * 0.5 + np.array([0, 120, 255]) * 0.5).astype(np.uint8)
        roi_cnts, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, roi_cnts, -1, (0, 255, 0), 2)
        cv2.putText(ov, f"{ck.upper()} GDino+SAM2 fg={int((fg>0).sum())} seam={seam_frac:.2f}", (20, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2)
        audit_panels.append(cv2.resize(ov, (640, 360)))

    del gd_model, sam_model
    torch.cuda.empty_cache()
    cv2.imwrite(str(OUT_DIR / "real_fg_masks_audit_overlay.jpg"), np.hstack(audit_panels), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"[CLEAN S8 v32 SAVED] {OUT_DIR} + real_fg_masks_audit_overlay.jpg")
    return out


if __name__ == "__main__":
    calib_p = ROOT / "calib" / "calib_static_3cam_v6.json"
    calib = json.loads(calib_p.read_text())
    arm_dir = ROOT / "cache_v32" / "real_arm_masks_v6"
    arm_masks = {ck: cv2.imread(str(arm_dir / f"{ck}_arm.png"), 0) for ck in ["top", "side", "low_opp"] if (arm_dir / f"{ck}_arm.png").exists()}
    build_clean_real_masks(calib, arm_masks if len(arm_masks) == 3 else None)
