#!/usr/bin/env python3
"""
Grid v3.3 Stage S3+S4 Detector Adapter: Apache-2.0 `LibreYOLO26m-seg` (MIT `libreyolo` runtime).
100% offline (`unshare -rn`), trained purely on Asset-Index synthetic MuJoCo renders (0 real labels).

Upgrades per Grid v3.3 3-seat Expert Panel Consensus (`PANEL_CONSENSUS_v33.md`):
  1. CRITICAL BUG FIX: `libreyolo.__call__` expects OpenCV **BGR** numpy arrays (matching file-path read),
     NOT RGB! Passing BGR directly eliminates the R<->B channel swap that dropped recall & caused paperclip FPs.
  2. Supports BOTH 4-class Asset-Index-general checkpoints (`{white,black}x{upright,fallen}`, v2)
     AND 24-class checkpoints (v1) seamlessly by reading `model.names` from the checkpoint.
  3. Optional calibrated 3D workspace RoI crop (`use_roi_crop=True`, matching v2 RoI training):
     projects the 3D board + table workspace hull per camera (`pad=0.055m, z=[-0.03,0.085m]`),
     crops the full-res 1920x1080 image around the workspace, runs `LibreYOLO` at native `imgsz=960`
     (~7.5x active piece pixels!), and maps bboxes & masks back into full 1920x1080 frame coordinates.
  4. Class-agnostic Mask-IoU NMS (`0.45`) + containment suppression (`0.75`) to prevent duplicate
     overlapping detections across classes (e.g., white_queen_upright + white_king_upright on same mask).
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2
import numpy as np
import torch
from libreyolo import LibreYOLO

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
DEFAULT_CKPT_V2 = ROOT / "models" / "libreyolo26m_seg_wegiel_v33_4c_roi" / "best_wegiel_v33_4c.pt"
DEFAULT_CKPT_V1 = ROOT / "models" / "libreyolo26m_seg_wegiel_v33" / "best_wegiel_v33.pt"
PIECE_TYPES = ["pawn", "rook", "knight", "bishop", "queen", "king"]
CLASS_NAMES_24 = [f"{c}_{pt}_{pc}" for c in ("white", "black") for pt in PIECE_TYPES for pc in ("upright", "fallen")]
CLASS_NAMES_4 = ["white_upright", "white_fallen", "black_upright", "black_fallen"]
SQ_M = 0.03010


def compute_workspace_roi_bbox(
    cam: dict[str, Any],
    W: int,
    H: int,
    pad_m: float = 0.065,
    z_min: float = -0.028,
    z_max: float = 0.090,
    margin_px: int = 36,
) -> tuple[int, int, int, int]:
    """Deterministically project the 3D workspace bounding box to a tight 16:9-friendly crop rect (x0, y0, x1, y1)."""
    K = np.array(cam["K"], dtype=np.float64)
    dist = np.array(cam["dist"], dtype=np.float64)
    T = np.array(cam["T_board_to_cam"], dtype=np.float64)
    h = 4.0 * SQ_M + pad_m
    corners = np.array([
        [-h, -h, z_min], [h, -h, z_min], [h, h, z_min], [-h, h, z_min],
        [-h, -h, z_max], [h, -h, z_max], [h, h, z_max], [-h, h, z_max],
    ], dtype=np.float64)
    rv, _ = cv2.Rodrigues(T[:3, :3])
    tv = T[:3, 3].reshape(3, 1)
    uv, _ = cv2.projectPoints(corners.reshape(-1, 1, 3), rv, tv, K, dist)
    uv = uv.reshape(-1, 2)
    x0 = max(0, int(np.floor(uv[:, 0].min())) - margin_px)
    y0 = max(0, int(np.floor(uv[:, 1].min())) - margin_px)
    x1 = min(W, int(np.ceil(uv[:, 0].max())) + margin_px)
    y1 = min(H, int(np.ceil(uv[:, 1].max())) + margin_px)
    # Guard against degenerate crops
    if (x1 - x0) < 256 or (y1 - y0) < 256:
        return (0, 0, W, H)
    # Ensure even dims
    x0 = x0 - (x0 % 2)
    y0 = y0 - (y0 % 2)
    x1 = min(W, x1 + (x1 % 2))
    y1 = min(H, y1 + (y1 % 2))
    return (x0, y0, x1, y1)


def _mask_nms_and_containment(
    dets: list[dict[str, Any]],
    iou_thr: float = 0.45,
    contain_thr: float = 0.75,
) -> list[dict[str, Any]]:
    """Class-agnostic Mask-IoU NMS + containment suppression (higher-score mask keeps the instance)."""
    if len(dets) <= 1:
        return dets
    order = sorted(range(len(dets)), key=lambda i: -dets[i]["score"])
    kept: list[dict[str, Any]] = []
    kept_bool: list[np.ndarray] = []
    kept_area: list[int] = []
    kept_box: list[list[float]] = []

    for idx in order:
        d = dets[idx]
        mb = d["mask"] > 0
        area = int(mb.sum())
        if area < 40:
            continue
        b = d["bbox"]
        suppressed = False
        for kb, ka, kbox in zip(kept_bool, kept_area, kept_box):
            # Fast bbox overlap pre-check
            if b[2] <= kbox[0] or kbox[2] <= b[0] or b[3] <= kbox[1] or kbox[3] <= b[1]:
                continue
            inter = int(np.logical_and(mb, kb).sum())
            if inter == 0:
                continue
            union = area + ka - inter
            iou = inter / max(1, union)
            contain = inter / max(1, min(area, ka))
            if iou >= iou_thr or contain >= contain_thr:
                suppressed = True
                break
        if not suppressed:
            kept.append(d)
            kept_bool.append(mb)
            kept_area.append(area)
            kept_box.append(b)
    return kept


def _parse_class_name(cname: str) -> tuple[str, str | None, str]:
    parts = cname.split("_")
    if len(parts) == 2:
        # 4-class Asset-Index-general format: {white,black}_{upright,fallen}
        return parts[0], None, parts[1]
    if len(parts) >= 3:
        return parts[0], parts[1], parts[2]
    return "white", None, "upright"


def _run_model_on_crop(
    model: LibreYOLO,
    bgr: np.ndarray,
    crop_box: tuple[int, int, int, int],
    class_names: list[str],
    conf_thresh: float,
    imgsz: int | None,
    border_margin_px: int = 0,
    is_tile: bool = False,
) -> list[dict[str, Any]]:
    H, W = bgr.shape[:2]
    x0, y0, x1, y1 = crop_box
    inp_bgr = bgr[y0:y1, x0:x1].copy()
    ch, cw = inp_bgr.shape[:2]
    if ch < 32 or cw < 32:
        return []
    call_kw: dict[str, Any] = {"conf": conf_thresh}
    if imgsz is not None:
        call_kw["imgsz"] = imgsz
    res = model(inp_bgr, **call_kw)

    dets: list[dict[str, Any]] = []
    boxes = getattr(res, "boxes", None)
    masks = getattr(res, "masks", None)
    if boxes is None or len(boxes) == 0:
        return dets
    xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.asarray(boxes.xyxy)
    confs = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
    clss = boxes.cls.cpu().numpy().astype(int) if hasattr(boxes.cls, "cpu") else np.asarray(boxes.cls, dtype=int)
    m_arr = None
    if masks is not None:
        md = getattr(masks, "data", masks)
        m_arr = md.cpu().numpy() if hasattr(md, "cpu") else np.asarray(md)

    for i in range(len(xyxy)):
        bx0, by0, bx1, by1 = [float(v) for v in xyxy[i]]
        # In SAHI tile passes, mildly downweight boxes clipped flush against an internal tile seam
        # so the overlapping neighbor tile (which sees the full object cleanly) wins Mask-IoU NMS!
        sc = float(confs[i])
        if is_tile and border_margin_px > 0:
            touches_seam = (
                (x0 > 0 and bx0 < border_margin_px)
                or (y0 > 0 and by0 < border_margin_px)
                or (x1 < W and (cw - bx1) < border_margin_px)
                or (y1 < H and (ch - by1) < border_margin_px)
            )
            if touches_seam:
                sc *= 0.82

        cid = int(clss[i])
        cname = class_names[cid] if 0 <= cid < len(class_names) else class_names[0]
        col, pt, pc = _parse_class_name(cname)

        m_full = np.zeros((H, W), dtype=np.uint8)
        if m_arr is not None and i < len(m_arr):
            m_raw = m_arr[i]
            if m_raw.shape != (ch, cw):
                m_raw = cv2.resize(m_raw.astype(np.float32), (cw, ch), interpolation=cv2.INTER_LINEAR)
            m_full[y0:y1, x0:x1] = (m_raw > 0.5).astype(np.uint8) * 255
        else:
            cv2.rectangle(m_full, (int(bx0 + x0), int(by0 + y0)), (int(bx1 + x0), int(by1 + y0)), 255, -1)

        if int((m_full > 0).sum()) < 40:
            continue
        dets.append({
            "bbox": [bx0 + x0, by0 + y0, bx1 + x0, by1 + y0],
            "score": sc,
            "color": col,
            "piece_type_hint": pt,
            "pose_class": pc,
            "mask": m_full,
        })
    return dets


def _find_crowded_cluster_boxes(
    dets: list[dict[str, Any]],
    W: int,
    H: int,
    radius_px: float = 190.0,
    min_neighbors: int = 4,
    max_clusters: int = 2,
) -> list[tuple[int, int, int, int]]:
    """Auto-detect crowded object clusters from coarse detections for SAHI cluster-zoom pass (HIRES_DIRECTIVE)."""
    if len(dets) < min_neighbors:
        return []
    centers = np.array([[0.5 * (d["bbox"][0] + d["bbox"][2]), 0.5 * (d["bbox"][1] + d["bbox"][3])] for d in dets])
    used = np.zeros(len(dets), dtype=bool)
    clusters: list[tuple[int, tuple[int, int, int, int]]] = []
    for _ in range(max_clusters):
        best_idx, best_members = -1, []
        for i in range(len(dets)):
            if used[i]:
                continue
            dists = np.linalg.norm(centers - centers[i], axis=1)
            members = [j for j in range(len(dets)) if (not used[j]) and dists[j] <= radius_px]
            if len(members) > len(best_members):
                best_idx, best_members = i, members
        if len(best_members) < min_neighbors:
            break
        for j in best_members:
            used[j] = True
        xs0 = min(dets[j]["bbox"][0] for j in best_members)
        ys0 = min(dets[j]["bbox"][1] for j in best_members)
        xs1 = max(dets[j]["bbox"][2] for j in best_members)
        ys1 = max(dets[j]["bbox"][3] for j in best_members)
        pad = 72
        cx0, cy0 = max(0, int(xs0) - pad), max(0, int(ys0) - pad)
        cx1, cy1 = min(W, int(xs1) + pad), min(H, int(ys1) + pad)
        clusters.append((len(best_members), (cx0 - cx0 % 2, cy0 - cy0 % 2, min(W, cx1 + cx1 % 2), min(H, cy1 + cy1 % 2))))
    return [box for _, box in clusters]


def stage_s3_libreyolo26_seg(
    view_bgrs: dict[str, np.ndarray],
    cam_params: dict[str, dict[str, Any]],
    ckpt_path: Path | None = None,
    conf_thresh: float = 0.25,
    use_roi_crop: bool | None = None,
    imgsz: int | None = None,
    use_sahi_tiles: bool = False,
    sahi_cluster_zoom: bool = False,
    tile_ckpt_path: Path | None = None,
    tile_conf_thresh: float = 0.45,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    t0 = time.time()
    if ckpt_path is None:
        ckpt_path = DEFAULT_CKPT_V2 if DEFAULT_CKPT_V2.exists() else DEFAULT_CKPT_V1
    model = LibreYOLO(str(ckpt_path))
    tile_model = LibreYOLO(str(tile_ckpt_path)) if (tile_ckpt_path is not None and tile_ckpt_path != ckpt_path and tile_ckpt_path.exists()) else model
    raw_names = getattr(model, "names", None)
    if isinstance(raw_names, dict) and len(raw_names) > 0:
        class_names = [str(raw_names[i]) for i in range(len(raw_names))]
    elif isinstance(raw_names, (list, tuple)) and len(raw_names) > 0:
        class_names = [str(n) for n in raw_names]
    else:
        class_names = CLASS_NAMES_4 if "4c" in str(ckpt_path) else CLASS_NAMES_24

    is_4c = len(class_names) == 4
    if use_roi_crop is None:
        use_roi_crop = is_4c or ("roi" in str(ckpt_path).lower())
    if imgsz is None and is_4c:
        imgsz = 960

    view_dets: dict[str, list[dict[str, Any]]] = {}
    counts: dict[str, int] = {}
    tiles_run: dict[str, int] = {}

    for vname, bgr in view_bgrs.items():
        if vname not in cam_params:
            continue
        H, W = bgr.shape[:2]
        roi_box = compute_workspace_roi_bbox(cam_params[vname], W, H) if use_roi_crop else (0, 0, W, H)
        rx0, ry0, rx1, ry1 = roi_box

        # Pass 1: Coarse calibrated workspace RoI pass
        coarse_dets = _mask_nms_and_containment(
            _run_model_on_crop(model, bgr, roi_box, class_names, conf_thresh, imgsz, is_tile=False),
            iou_thr=0.45, contain_thr=0.72,
        )
        n_tiles = 1

        # Pass 2 & 3: Seam-Safe Coarse-to-Fine SAHI 2x2 + Crowded Cluster-Zoom Fusion (HIRES_DIRECTIVE):
        #   - Tile/zoom detections that overlap an existing coarse detection (IoU >= 0.40) SHARPEN that
        #     coarse mask in-place (higher native pixel resolution without duplicating instances!).
        #   - Tile/zoom detections are added as NEW instances ONLY if high-confidence (>= max(tile_conf_thresh, 0.62)),
        #     interior to the tile (not clipped on an internal seam), and disjoint from existing coarse masks (< 0.18 overlap)!
        tile_raw: list[dict[str, Any]] = []
        if use_sahi_tiles:
            mx, my = (rx0 + rx1) // 2, (ry0 + ry1) // 2
            ov_x, ov_y = int((rx1 - rx0) * 0.14), int((ry1 - ry0) * 0.14)
            tile_boxes = [
                (rx0, ry0, min(rx1, mx + ov_x), min(ry1, my + ov_y)),
                (max(rx0, mx - ov_x), ry0, rx1, min(ry1, my + ov_y)),
                (rx0, max(ry0, my - ov_y), min(rx1, mx + ov_x), ry1),
                (max(rx0, mx - ov_x), max(ry0, my - ov_y), rx1, ry1),
            ]
            for tb in tile_boxes:
                tile_raw.extend(_run_model_on_crop(tile_model, bgr, tb, class_names, tile_conf_thresh, imgsz, border_margin_px=24, is_tile=True))
                n_tiles += 1

        if sahi_cluster_zoom:
            c_boxes = _find_crowded_cluster_boxes(coarse_dets, W, H)
            for cb in c_boxes:
                tile_raw.extend(_run_model_on_crop(tile_model, bgr, cb, class_names, tile_conf_thresh, imgsz, border_margin_px=20, is_tile=True))
                n_tiles += 1

        if tile_raw:
            tile_clean = _mask_nms_and_containment(tile_raw, iou_thr=0.40, contain_thr=0.65)
            fused_dets = [dict(d) for d in coarse_dets]
            c_bools = [d["mask"] > 0 for d in fused_dets]
            c_areas = [int(b.sum()) for b in c_bools]
            c_boxes_xy = [d["bbox"] for d in fused_dets]
            new_adds: list[dict[str, Any]] = []
            for td in tile_clean:
                tb = td["bbox"]
                tm = td["mask"] > 0
                ta = int(tm.sum())
                if ta < 80:
                    continue
                best_ci, best_iou, max_ov = -1, 0.0, 0.0
                for ci, (cb, ca, cbox) in enumerate(zip(c_bools, c_areas, c_boxes_xy)):
                    if tb[2] <= cbox[0] or cbox[2] <= tb[0] or tb[3] <= cbox[1] or cbox[3] <= tb[1]:
                        continue
                    inter = int(np.logical_and(tm, cb).sum())
                    if inter == 0:
                        continue
                    iou_c = inter / max(1, ta + ca - inter)
                    ov_c = inter / max(1, min(ta, ca))
                    if ov_c > max_ov:
                        max_ov = ov_c
                    if iou_c > best_iou:
                        best_iou = iou_c
                        best_ci = ci
                if best_ci >= 0 and best_iou >= 0.42:
                    # Sharpen matched coarse mask with high-res tile mask (never duplicates count!)
                    if td["score"] >= fused_dets[best_ci]["score"] - 0.08:
                        fused_dets[best_ci]["mask"] = td["mask"]
                        fused_dets[best_ci]["bbox"] = td["bbox"]
                        c_bools[best_ci] = tm
                        c_areas[best_ci] = ta
                        c_boxes_xy[best_ci] = tb
                elif max_ov < 0.18 and td["score"] >= max(tile_conf_thresh, 0.62):
                    # Genuine uncovered object discovered at high resolution!
                    new_adds.append(td)
            dets = _mask_nms_and_containment(fused_dets + new_adds, iou_thr=0.40, contain_thr=0.65)
        else:
            dets = coarse_dets
        view_dets[vname] = dets
        counts[vname] = len(dets)
        tiles_run[vname] = n_tiles

    if tile_model is not model:
        del tile_model
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    mode_str = "4c-RoI" if is_4c else "24c"
    if use_sahi_tiles:
        mode_str += "+SAHI2x2"
    if sahi_cluster_zoom:
        mode_str += "+ClusterZoom"
    meta = {
        "stage": "S3+S4",
        "backbone": f"LibreYOLO26m-seg ({mode_str}, imgsz={imgsz}, BGR-fixed, Mask-NMS; Apache-2.0 weights, MIT runtime; 0 real labels)",
        "ckpt": str(ckpt_path),
        "use_roi_crop": bool(use_roi_crop),
        "use_sahi_tiles": bool(use_sahi_tiles),
        "sahi_cluster_zoom": bool(sahi_cluster_zoom),
        "tiles_run": tiles_run,
        "counts": counts,
        "wall_s": round(time.time() - t0, 3),
        "cache_hit": False,
    }
    return view_dets, meta
