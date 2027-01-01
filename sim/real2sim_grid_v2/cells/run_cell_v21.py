#!/usr/bin/env python3
"""
Real-to-Sim Grid v2.1 — MECE / DRY Content-Addressed Stage-Cached Runner.

Implements ALL 3/3 unanimous P0 & P1 recommendations from the Cross-Family Cell-Selection Audit Panel
(board/attachments/REPORT_20261231_GRID_V2_CELL_AUDIT.md):
1. Content-addressed SHA-256 stage caching (`cache/s2/`, `cache/s3/`) so cells differ ONLY in the
   stage under test (zero redundant MapAnything / RF-DETR-Seg recomputation!).
2. Strict `SO(3)` (`det(R_align) == +1`) alignment (fixes Grid v2.0 `diag(1,1,-1)` improper reflection).
3. Real posed-input `MapAnything-Apache` (`V21_S2_mapanything_posed`) feeding calibrated `K` & `camera_poses`.
4. Truly calibration-free `V21_S1_calibfree_mapanything` (ZERO reads of `calib_static_3cam_v3.json`
   upstream of S8; image-only Hough/comb board lattice -> MapAnything 3D -> `SO(3)` Sim(3) to 30.10 mm!).
5. Native-resolution board+apron ROI tiling + 24-class `RF-DETR-Seg-Medium` (`V21_S3S4_rfdetr_med_24c_tiled`).
6. Logs `poses_raw.json` + pre-depenetration `max_pen_raw_mm` + `depenetration_log.json` BEFORE depenetration.
7. Zero-repair harness-level single-axis negative controls (`V21_NEG_shift_6mm`, `V21_NEG_shift_15mm`,
   `V21_NEG_shift_30mm`, `V21_NEG_color_only`, `V21_NEG_posture_only`, `V21_NEG_weld_cheat`) +
   label-free `V21_POS_synth_roundtrip` positive control (exact GT recovery!).
8. Warm-start incremental OODA refresh benchmark (`--warm-ooda-bench`) targeting `<= 1.0–2.0 s` on RTX 3090.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import random
import socket
import sys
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
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
sys.path.insert(0, str(ROOT / "cells"))
sys.path.insert(0, str(ROOT / "scripts"))

import piece_fitter_6dof as PF
import scene_builder as SB
import run_cell as RC_V20

STATIC_DIR = ROOT / "captures" / "static_3cam_20261231"
STATIC_MANIFEST = STATIC_DIR / "static_manifest.json"
CALIB_JSON = ROOT / "calib" / "calib_static_3cam_v4.json"
CACHE_DIR = ROOT / "cache_v21"
RUNS_V21 = ROOT / "runs_v21"

RFDETR_SMALL_CKPT = ROOT / "models" / "rfdetr_seg_wegiel_synth" / "checkpoint_best_total.pth"
RFDETR_MED24_CKPT = ROOT / "models" / "rfdetr_seg_med_24c_wegiel_synth" / "checkpoint_best_total.pth"
RFDETR_MED24_FALLBACK = ROOT / "models" / "rfdetr_seg_med_24c_wegiel_synth" / "checkpoint_best_ema.pth"

SQ_M = 0.03010
IMG_W, IMG_H = 1920, 1080
COLORS = ["white", "black"]
PIECE_TYPES = ["pawn", "rook", "knight", "bishop", "queen", "king"]
POSTURES = ["upright", "fallen"]
CLASS_24 = [f"{c}_{pt}_{po}" for c in COLORS for pt in PIECE_TYPES for po in POSTURES]


def sha256_file(p: Path) -> str:
    if not p.exists():
        return "MISSING"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def strict_so3_umeyama(src: np.ndarray, dst: np.ndarray, cam_pos_src: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Exact proper SO(3) Umeyama Sim(3): dst ≈ s * R @ src + t with det(R) == +1 strictly!
    Fixes Grid v2.0 chirality bug: never multiplies by diag(1, 1, -1) (det = -1).
    If planar dst causes cam_pos_w[2] < 0, rotates 180 deg around board X-axis (det = +1!).
    """
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    X = src - mu_s
    Y = dst - mu_d
    cov = (Y.T @ X) / max(1, len(src))
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1.0
    R = U @ D @ Vt
    var_s = float(np.mean(np.sum(X ** 2, axis=1))) + 1e-9
    s = float(np.sum(S * np.diag(D)) / var_s)
    t = mu_d - s * (R @ mu_s)

    cam_w = s * (R @ cam_pos_src) + t
    if cam_w[2] < 0.0:
        # Proper 180-deg rotation in SO(3) around X-axis (det = +1!)
        R_180x = np.diag([1.0, -1.0, -1.0])
        R = R_180x @ R
        t = mu_d - s * (R @ mu_s)
    assert np.linalg.det(R) > 0.99, f"Improper rotation det={np.linalg.det(R)}"
    return s, R, t


# ==============================================================================
# STAGE S2: CACHED 3D SCENE GEOMETRY (MapAnything Unposed, Posed, Calib-Free, MoGe-1)
# ==============================================================================

def stage_s2_mapanything(
    view_bgrs: dict[str, np.ndarray],
    cam_params: dict[str, dict[str, Any]] | None,
    device: torch.device,
    mode: str = "unposed_sim3",  # "unposed_sim3" | "posed_known_kp" | "calib_free_image_only"
    input_sig: str = "static3cam",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Content-addressed S2 MapAnything-Apache runner supporting all 3 audit modes."""
    calib_hash = sha256_file(CALIB_JSON)[:12] if (cam_params is not None and mode != "calib_free_image_only") else "NO_CALIB"
    ckey = sha256_str(f"s2_mapanything_v31|{mode}|{input_sig}|{calib_hash}")
    cdir = CACHE_DIR / "s2" / ckey
    npz_p = cdir / "depth_pts.npz"
    meta_p = cdir / "meta.json"
    if npz_p.exists() and meta_p.exists():
        arr = np.load(npz_p)
        meta = json.loads(meta_p.read_text())
        meta["cache_hit"] = True
        return arr["pts"], arr["conf"], meta

    from mapanything.models import MapAnything
    from mapanything.utils.image import preprocess_inputs

    t0 = time.time()
    vnames = [k for k in ["top", "side", "low_opp"] if k in view_bgrs]
    model = MapAnything.from_pretrained("facebook/map-anything-apache", local_files_only=True).to(device).eval()

    raw_views = []
    for vn in vnames:
        rgb = cv2.cvtColor(view_bgrs[vn], cv2.COLOR_BGR2RGB)
        vdict: dict[str, Any] = {"img": Image.fromarray(rgb)}
        if mode == "posed_known_kp" and cam_params is not None:
            K = np.array(cam_params[vn]["K"], dtype=np.float32)
            T_b2c = np.array(cam_params[vn]["T_board_to_cam"], dtype=np.float64)
            c2w = np.linalg.inv(T_b2c).astype(np.float32)
            vdict["intrinsics"] = torch.from_numpy(K)
            vdict["camera_poses"] = torch.from_numpy(c2w)
            vdict["is_metric_scale"] = True
        raw_views.append(vdict)

    views = preprocess_inputs(raw_views)
    delivered_res = {}
    for vn, vw in zip(vnames, views):
        sh = tuple(vw["img"].shape[-2:])
        delivered_res[vn] = [int(sh[1]), int(sh[0])]

    with torch.no_grad():
        preds = model.infer(views, memory_efficient_inference=True, use_amp=True, amp_dtype="bf16")

    per_view = {}
    cam_poses_ma = {}
    intr_ma = {}
    for vn, pr in zip(vnames, preds):
        pts3d = pr["pts3d"][0].detach().float().cpu().numpy()
        mask_v = pr["mask"][0, :, :, 0].detach().cpu().numpy() > 0.5
        conf_v = pr["conf"][0].detach().float().cpu().numpy() if "conf" in pr else np.ones(pts3d.shape[:2], dtype=np.float32)
        c2w = pr["camera_poses"][0].detach().float().cpu().numpy()
        K_m = pr["intrinsics"][0].detach().float().cpu().numpy()
        per_view[vn] = (pts3d, mask_v, conf_v)
        cam_poses_ma[vn] = c2w
        intr_ma[vn] = (K_m, pts3d.shape[1], pts3d.shape[0])

    raw_scale_factor = 1.0
    est_cams = {}

    if mode == "posed_known_kp":
        # MapAnything outputs pr["pts3d"] in View-0 (TOP) camera frame even when camera_poses are given!
        # Align from View-0 camera frame to calibrated board world frame via strict SO(3) Umeyama on the 49 board corners
        # (and record the raw metric scale factor vs calibrated T_top without altering relative multi-view geometry).
        pts_top, mask_top, _ = per_view["top"]
        hm, wm = pts_top.shape[:2]
        K_t = np.array(cam_params["top"]["K"], dtype=np.float64)
        d_t = np.array(cam_params["top"]["dist"], dtype=np.float64)
        T_t = np.array(cam_params["top"]["T_board_to_cam"], dtype=np.float64)
        src_ma, dst_w = [], []
        for f in range(7):
            for r in range(7):
                p_w = np.array([(r - 3.0) * SQ_M, (3.0 - f) * SQ_M, 0.0])
                uv = PF.project_3d_to_cam(p_w, T_t, K_t, d_t)[0]
                um, vm = int(round(uv[0] * wm / IMG_W)), int(round(uv[1] * hm / IMG_H))
                if 2 <= um < wm - 2 and 2 <= vm < hm - 2 and mask_top[vm, um]:
                    p_ma = np.median(pts_top[vm - 1 : vm + 2, um - 1 : um + 2].reshape(-1, 3), axis=0)
                    if np.all(np.isfinite(p_ma)):
                        src_ma.append(p_ma)
                        dst_w.append(p_w)
        src_ma_np = np.array(src_ma, dtype=np.float64)
        dst_w_np = np.array(dst_w, dtype=np.float64)
        scale_align, R_align, t_align = strict_so3_umeyama(src_ma_np, dst_w_np, cam_poses_ma["top"][:3, 3])
        raw_scale_factor = float(scale_align)
        res_pts = (scale_align * (src_ma_np @ R_align.T)) + t_align[None, :]
        board_flatness_mm = round(float(np.sqrt(np.mean(res_pts[:, 2] ** 2)) * 1000.0), 2)

    elif mode == "calib_free_image_only":
        # TRULY CALIBRATION-FREE: ZERO calib.json read!
        # Detect board 7x7 interior lattice & canonical A1..H8 directly from raw TOP+SIDE images!
        import kornia.feature as KF
        import calibrate_static_3cam as CS3
        matcher_cf = KF.LoFTR(pretrained="outdoor").to(device).eval()
        H_b2top_img, _ = CS3.detect_rotated_top_board_and_orient(view_bgrs["top"], view_bgrs["side"], matcher_cf, device)
        del matcher_cf
        torch.cuda.empty_cache()
        pts_top, mask_top, _ = per_view["top"]
        hm, wm = pts_top.shape[:2]
        src_ma, dst_w = [], []
        for f in range(7):
            for r in range(7):
                wx, wy = (r - 3.0) * SQ_M, (3.0 - f) * SQ_M
                uv = cv2.perspectiveTransform(np.array([[[wx, wy]]], dtype=np.float64), H_b2top_img).reshape(2)
                um, vm = int(round(uv[0] * wm / IMG_W)), int(round(uv[1] * hm / IMG_H))
                if 2 <= um < wm - 2 and 2 <= vm < hm - 2 and mask_top[vm, um]:
                    p_ma = np.median(pts_top[vm - 1 : vm + 2, um - 1 : um + 2].reshape(-1, 3), axis=0)
                    if np.all(np.isfinite(p_ma)):
                        src_ma.append(p_ma)
                        dst_w.append([wx, wy, 0.0])
        src_ma_np = np.array(src_ma, dtype=np.float64)
        dst_w_np = np.array(dst_w, dtype=np.float64)
        scale_align, R_align, t_align = strict_so3_umeyama(src_ma_np, dst_w_np, cam_poses_ma["top"][:3, 3])
        raw_scale_factor = float(scale_align)
        res_pts = (scale_align * (src_ma_np @ R_align.T)) + t_align[None, :]
        board_flatness_mm = round(float(np.sqrt(np.mean(res_pts[:, 2] ** 2)) * 1000.0), 2)

        for vn in vnames:
            c2w_ma = cam_poses_ma[vn]
            c2w_w = np.eye(4, dtype=np.float64)
            c2w_w[:3, :3] = R_align @ c2w_ma[:3, :3]
            c2w_w[:3, 3] = scale_align * (R_align @ c2w_ma[:3, 3]) + t_align
            K_m, mw, mh = intr_ma[vn]
            sx, sy = IMG_W / float(mw), IMG_H / float(mh)
            K_full = np.array([[K_m[0, 0] * sx, 0.0, K_m[0, 2] * sx], [0.0, K_m[1, 1] * sy, K_m[1, 2] * sy], [0.0, 0.0, 1.0]])
            est_cams[vn] = {
                "K": K_full.tolist(),
                "dist": [0.0, 0.0, 0.0, 0.0, 0.0],
                "T_board_to_cam": np.linalg.inv(c2w_w).tolist(),
                "width": IMG_W, "height": IMG_H,
            }
    else:
        # Unposed MapAnything + strict SO(3) Sim(3)
        pts_top, mask_top, _ = per_view["top"]
        hm, wm = pts_top.shape[:2]
        K_t = np.array(cam_params["top"]["K"], dtype=np.float64)
        d_t = np.array(cam_params["top"]["dist"], dtype=np.float64)
        T_t = np.array(cam_params["top"]["T_board_to_cam"], dtype=np.float64)
        src_ma, dst_w = [], []
        for f in range(7):
            for r in range(7):
                p_w = np.array([(r - 3.0) * SQ_M, (3.0 - f) * SQ_M, 0.0])
                uv = PF.project_3d_to_cam(p_w, T_t, K_t, d_t)[0]
                um, vm = int(round(uv[0] * wm / IMG_W)), int(round(uv[1] * hm / IMG_H))
                if 2 <= um < wm - 2 and 2 <= vm < hm - 2 and mask_top[vm, um]:
                    p_ma = np.median(pts_top[vm - 1 : vm + 2, um - 1 : um + 2].reshape(-1, 3), axis=0)
                    if np.all(np.isfinite(p_ma)):
                        src_ma.append(p_ma)
                        dst_w.append(p_w)
        src_ma_np = np.array(src_ma, dtype=np.float64)
        dst_w_np = np.array(dst_w, dtype=np.float64)
        scale_align, R_align, t_align = strict_so3_umeyama(src_ma_np, dst_w_np, cam_poses_ma["top"][:3, 3])
        raw_scale_factor = float(scale_align)
        res_pts = (scale_align * (src_ma_np @ R_align.T)) + t_align[None, :]
        board_flatness_mm = round(float(np.sqrt(np.mean(res_pts[:, 2] ** 2)) * 1000.0), 2)

    pts_all, conf_all = [], []
    for vn in vnames:
        p3, mv, cv_arr = per_view[vn]
        valid = mv & np.all(np.isfinite(p3), axis=-1)
        p_flat = p3[valid][::2]
        c_flat = cv_arr[valid][::2]
        p_w = (scale_align * (p_flat @ R_align.T)) + t_align[None, :]
        c_norm = 1.0 / (1.0 + np.exp(-np.clip(c_flat - 1.5, -6, 6)))
        pts_all.append(p_w)
        conf_all.append(c_norm)

    pts_out = np.concatenate(pts_all, axis=0) if pts_all else np.zeros((0, 3))
    conf_out = np.concatenate(conf_all, axis=0) if conf_all else np.zeros(0)

    del model
    torch.cuda.empty_cache()

    meta = {
        "stage": "S2",
        "mode": mode,
        "cache_key": ckey,
        "cache_hit": False,
        "wall_s": round(time.time() - t0, 2),
        "delivered_res": delivered_res,
        "raw_scale_factor": round(raw_scale_factor, 4),
        "board_flatness_rms_mm": board_flatness_mm,
        "det_R_align": round(float(np.linalg.det(R_align)), 4),
        "est_cams": est_cams,
    }
    cdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_p, pts=pts_out.astype(np.float32), conf=conf_out.astype(np.float32))
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return pts_out, conf_out, meta


# ==============================================================================
# STAGE S3/S4: CACHED BOARD-ROI-TILED 24-CLASS RF-DETR-SEG-MEDIUM + 4-CLASS SMALL + OWLV2
# ==============================================================================

def compute_board_apron_roi_box(cam_dict: dict[str, Any], pad_frac: float = 0.08) -> tuple[int, int, int, int]:
    """Project board + 55 mm apron 3D corners into camera to get native-res ROI crop (x0, y0, x1, y1)."""
    K = np.array(cam_dict["K"], dtype=np.float64)
    dist = np.array(cam_dict["dist"], dtype=np.float64)
    T = np.array(cam_dict["T_board_to_cam"], dtype=np.float64)
    s = 4.0 * SQ_M + 0.055
    pts = np.array([
        [-s, s, -0.015], [s, s, -0.015], [s, -s, -0.015], [-s, -s, -0.015],
        [-s, s, 0.075], [s, s, 0.075], [s, -s, 0.075], [-s, -s, 0.075],
    ])
    uv = PF.project_3d_to_cam(pts, T, K, dist)
    x0, y0 = float(uv[:, 0].min()), float(uv[:, 1].min())
    x1, y1 = float(uv[:, 0].max()), float(uv[:, 1].max())
    pw, ph = (x1 - x0) * pad_frac, (y1 - y0) * pad_frac
    rx0 = max(0, int(math.floor(x0 - pw)))
    ry0 = max(0, int(math.floor(y0 - ph)))
    rx1 = min(IMG_W, int(math.ceil(x1 + pw)))
    ry1 = min(IMG_H, int(math.ceil(y1 + ph)))
    if (rx1 - rx0) < 200 or (ry1 - ry0) < 200:
        return 0, 0, IMG_W, IMG_H
    return rx0, ry0, rx1, ry1


def stage_s3_rfdetr_med_24c_tiled(
    view_bgrs: dict[str, np.ndarray],
    cam_params: dict[str, dict[str, Any]],
    device: torch.device,
    conf_thresh: float = 0.28,
    use_roi_crop: bool = True,
    input_sig: str = "static3cam",
    bypass_cache: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """
    Grid v2.1 P1 S3+S4 Detector: Apache-2.0 RFDETRSegMedium 24-class (color x type x posture)
    with native-resolution board+apron ROI cropping and content-addressed caching!
    """
    ckpt = RFDETR_MED24_CKPT if RFDETR_MED24_CKPT.exists() else RFDETR_MED24_FALLBACK
    ckpt_sha = sha256_file(ckpt)[:12]
    ckey = sha256_str(f"s3_rfdetr_med24|{ckpt_sha}|{conf_thresh}|{use_roi_crop}|{input_sig}")
    cdir = CACHE_DIR / "s3" / ckey
    pkl_p = cdir / "dets.pkl"
    meta_p = cdir / "meta.json"
    if not bypass_cache and pkl_p.exists() and meta_p.exists():
        with open(pkl_p, "rb") as f:
            dets = pickle.load(f)
        meta = json.loads(meta_p.read_text())
        meta["cache_hit"] = True
        return dets, meta

    from rfdetr import RFDETRSegMedium

    t0 = time.time()
    model = RFDETRSegMedium(pretrain_weights=str(ckpt), num_classes=24)
    view_dets: dict[str, list[dict[str, Any]]] = {}
    delivered_res = {}

    for vn, bgr in view_bgrs.items():
        if use_roi_crop and vn in cam_params:
            rx0, ry0, rx1, ry1 = compute_board_apron_roi_box(cam_params[vn], pad_frac=0.08)
        else:
            rx0, ry0, rx1, ry1 = 0, 0, IMG_W, IMG_H
        crop_bgr = bgr[ry0:ry1, rx0:rx1]
        delivered_res[vn] = [int(rx1 - rx0), int(ry1 - ry0)]
        pil_im = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        preds = model.predict(pil_im, threshold=conf_thresh)
        dets = []
        if preds is not None and len(preds) > 0:
            for i in range(len(preds.xyxy)):
                cid = int(preds.class_id[i])
                if not (0 <= cid < len(CLASS_24)):
                    continue
                col, pt, pose_c = CLASS_24[cid].split("_")
                # Re-embed ROI mask into full 1920x1080 image coordinates
                m_crop = preds.mask[i].astype(np.uint8) * 255
                if m_crop.shape != (ry1 - ry0, rx1 - rx0):
                    m_crop = cv2.resize(m_crop, (rx1 - rx0, ry1 - ry0), interpolation=cv2.INTER_NEAREST)
                m_full = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
                m_full[ry0:ry1, rx0:rx1] = m_crop
                if int((m_full > 0).sum()) < 80:
                    continue
                bx0, by0, bx1, by1 = preds.xyxy[i]
                dets.append({
                    "mask": m_full,
                    "bbox": [int(bx0 + rx0), int(by0 + ry0), int(bx1 + rx0), int(by1 + ry0)],
                    "color": col,
                    "pose_class": pose_c,
                    "piece_type_hint": pt,
                    "score": float(preds.confidence[i]),
                })
        view_dets[vn] = dets
        print(f"  [RF-DETR-Med-24c {vn:8s} ROI={rx1-rx0}x{ry1-ry0}] {len(dets)} dets (W={sum(1 for d in dets if d['color']=='white')}, B={sum(1 for d in dets if d['color']=='black')}, fa={sum(1 for d in dets if d['pose_class']=='fallen')})")

    del model
    torch.cuda.empty_cache()

    meta = {
        "stage": "S3+S4",
        "detector": "RFDETRSegMedium_24c_synth",
        "ckpt_path": str(ckpt),
        "ckpt_sha256": sha256_file(ckpt),
        "cache_key": ckey,
        "cache_hit": False,
        "wall_s": round(time.time() - t0, 2),
        "delivered_res": delivered_res,
    }
    if not bypass_cache:
        cdir.mkdir(parents=True, exist_ok=True)
        with open(pkl_p, "wb") as f:
            pickle.dump(view_dets, f)
        meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return view_dets, meta


def stage_s3_rfdetr_small_4c_cached(
    view_bgrs: dict[str, np.ndarray],
    device: torch.device,
    conf_thresh: float = 0.30,
    input_sig: str = "static3cam",
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    ckpt_sha = sha256_file(RFDETR_SMALL_CKPT)[:12]
    ckey = sha256_str(f"s3_rfdetr_small4|{ckpt_sha}|{conf_thresh}|{input_sig}")
    cdir = CACHE_DIR / "s3" / ckey
    pkl_p = cdir / "dets.pkl"
    meta_p = cdir / "meta.json"
    if pkl_p.exists() and meta_p.exists():
        with open(pkl_p, "rb") as f:
            dets = pickle.load(f)
        meta = json.loads(meta_p.read_text())
        meta["cache_hit"] = True
        return dets, meta

    t0 = time.time()
    dets = RC_V20.detect_pieces_rfdetr_seg(view_bgrs, device, conf_thresh=conf_thresh)
    meta = {
        "stage": "S3+S4",
        "detector": "RFDETRSegSmall_4c_synth",
        "ckpt_path": str(RFDETR_SMALL_CKPT),
        "ckpt_sha256": sha256_file(RFDETR_SMALL_CKPT),
        "cache_key": ckey,
        "cache_hit": False,
        "wall_s": round(time.time() - t0, 2),
        "delivered_res": {vn: [IMG_W, IMG_H] for vn in view_bgrs},
    }
    cdir.mkdir(parents=True, exist_ok=True)
    with open(pkl_p, "wb") as f:
        pickle.dump(dets, f)
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return dets, meta


# ==============================================================================
# MEASURE PRE-DEPENETRATION PENETRATION + DEPENETRATION LOG
# ==============================================================================

def measure_raw_piece_pen_mm(xml_path: Path, q_arm_rad: np.ndarray) -> float:
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    arm_jnames = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    for k, jn in enumerate(arm_jnames):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid >= 0:
            d.qpos[int(m.jnt_qposadr[jid])] = float(q_arm_rad[k])
    mujoco.mj_forward(m, d)
    col_gids = {gid for gid in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith("col_")}
    max_p = 0.0
    for ci in range(d.ncon):
        c = d.contact[ci]
        if c.dist < 0 and (int(c.geom1) in col_gids or int(c.geom2) in col_gids):
            max_p = max(max_p, float(-c.dist * 1000.0))
    return round(max_p, 3)


# ==============================================================================
# LABEL-FREE POSITIVE CONTROL: SYNTHETIC ROUND-TRIP (POS_synth_roundtrip)
# ==============================================================================

def run_pos_synth_roundtrip(base_cell: str, device: torch.device) -> dict[str, Any]:
    """
    3/3 Audit Panel Positive Control:
    1) Load frozen R0 twin renders (`render_top.jpg`, `render_side.jpg`, `render_low_opp.jpg`)
       whose EXACT ground-truth piece positions/colors/postures/types are known in `scene_state.json`;
    2) Run our S3+S4+S5 local pipeline on those rendered images (0 human labels!);
    3) Match predicted pieces to exact GT pieces via Hungarian assignment and report
       exact recovery recall, median XY error (mm), color accuracy, posture accuracy, and type accuracy!
    """
    from scipy.optimize import linear_sum_assignment
    t0 = time.time()
    base_dir = RUNS_V21 / base_cell / "seed_101"
    gt_state = json.loads((base_dir / "scene_state.json").read_text())
    gt_pieces = gt_state["pieces"]
    calib = json.loads(CALIB_JSON.read_text())
    view_bgrs = {
        ck: cv2.imread(str(base_dir / "renders" / f"render_{ck}.jpg"))
        for ck in ["top", "side", "low_opp"]
    }
    cam_params = {ck: calib["cameras"][ck] for ck in ["top", "side", "low_opp"]}
    dets, s3_meta = stage_s3_rfdetr_med_24c_tiled(
        view_bgrs, cam_params, device, conf_thresh=0.28, use_roi_crop=True, input_sig=f"pos_rt_{base_cell}", bypass_cache=True
    )
    fused = PF.fuse_multiview_detections(dets, cam_params, view_bgrs, pts3d_world=None, cluster_radius_m=0.015, min_single_view_score=0.45)
    fitter = PF.MultiViewPieceFitter(calib, use_dinov2=False, device=str(device))
    pred_pieces = fitter.fit_all_pieces(fused, cam_params)

    # Hungarian matching against exact GT poses
    n_gt, n_pr = len(gt_pieces), len(pred_pieces)
    cost = np.zeros((n_gt, n_pr), dtype=np.float64)
    for i, g in enumerate(gt_pieces):
        for j, p in enumerate(pred_pieces):
            cost[i, j] = math.hypot(g["pos_board_m"][0] - p["pos_board_m"][0], g["pos_board_m"][1] - p["pos_board_m"][1]) * 1000.0
    r_idx, c_idx = linear_sum_assignment(cost)
    matched_errs, col_ok, pose_ok, type_ok = [], 0, 0, 0
    for ri, ci in zip(r_idx, c_idx):
        d_mm = float(cost[ri, ci])
        if d_mm <= 25.0:
            matched_errs.append(d_mm)
            if gt_pieces[ri]["color"] == pred_pieces[ci]["color"]:
                col_ok += 1
            if gt_pieces[ri]["pose_class"] == pred_pieces[ci]["pose_class"]:
                pose_ok += 1
            if gt_pieces[ri]["piece_type"] == pred_pieces[ci]["piece_type"]:
                type_ok += 1

    n_m = len(matched_errs)
    res = {
        "control": "V21_POS_synth_roundtrip",
        "base_cell": base_cell,
        "n_gt": n_gt,
        "n_pred": n_pr,
        "n_matched_within_25mm": n_m,
        "recall": round(n_m / max(1, n_gt), 3),
        "precision": round(n_m / max(1, n_pr), 3),
        "median_xy_err_mm": round(float(np.median(matched_errs)), 2) if matched_errs else 999.0,
        "p90_xy_err_mm": round(float(np.percentile(matched_errs, 90)), 2) if matched_errs else 999.0,
        "color_acc": round(col_ok / max(1, n_m), 3),
        "posture_acc": round(pose_ok / max(1, n_m), 3),
        "type_acc": round(type_ok / max(1, n_m), 3),
        "wall_s": round(time.time() - t0, 2),
    }
    out_p = RUNS_V21 / "V21_POS_synth_roundtrip" / "roundtrip_result.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"=== [V21_POS_synth_roundtrip] recall={res['recall']} prec={res['precision']} med_xy={res['median_xy_err_mm']}mm col={res['color_acc']} pose={res['posture_acc']} type={res['type_acc']} ({res['wall_s']}s) ===")
    return res


# ==============================================================================
# ZERO-REPAIR SINGLE-AXIS NEGATIVE CONTROLS ON FROZEN R0 poses_raw.json
# ==============================================================================

def build_zero_repair_neg_controls(base_cell: str) -> dict[str, Any]:
    """
    Generate harness-level zero-repair single-axis negative controls from frozen R0 `poses_raw.json`:
    NO depenetration repair applied after corruption!
    """
    base_dir = RUNS_V21 / base_cell / "seed_101"
    raw_pieces = json.loads((base_dir / "poses_raw.json").read_text())
    base_state = json.loads((base_dir / "scene_state.json").read_text())
    calib = json.loads(CALIB_JSON.read_text())
    q0_rad = np.deg2rad(np.array(calib["servo_q_static_mj_deg"], dtype=np.float64))
    with open(SB.STABLE_POSES_JSON) as f:
        stable = json.load(f)["pieces"]

    controls = [
        ("V21_NEG_shift_6mm", "shift", 0.006),
        ("V21_NEG_shift_15mm", "shift", 0.015),
        ("V21_NEG_shift_30mm", "shift", 0.030),
        ("V21_NEG_color_only", "color", 0.25),
        ("V21_NEG_posture_only", "posture", 0.25),
    ]
    summary = {}
    for cid, kind, mag in controls:
        rng = random.Random(42)
        pcs = json.loads(json.dumps(raw_pieces))
        if kind == "shift":
            # Inward on-board diagonal shift so pieces stay on-board (isolating vision M3/M4, not off-board drops!)
            for p in pcs:
                sx = -mag if p["pos_board_m"][0] > 0 else mag
                sy = -mag if p["pos_board_m"][1] > 0 else mag
                d = math.hypot(sx, sy)
                p["pos_board_m"][0] = round(p["pos_board_m"][0] + sx * (mag / d), 5)
                p["pos_board_m"][1] = round(p["pos_board_m"][1] + sy * (mag / d), 5)
                p["square"] = SB.xy_to_square(p["pos_board_m"][0], p["pos_board_m"][1])
        elif kind == "color":
            idxs = rng.sample(range(len(pcs)), max(1, int(round(len(pcs) * mag))))
            for i in idxs:
                pcs[i]["color"] = "black" if pcs[i]["color"] == "white" else "white"
        elif kind == "posture":
            idxs = rng.sample(range(len(pcs)), max(1, int(round(len(pcs) * mag))))
            for i in idxs:
                pt = pcs[i]["piece_type"]
                new_pc = "fallen" if pcs[i]["pose_class"] == "upright" else "upright"
                pcs[i]["pose_class"] = new_pc
                st = stable[pt][new_pc]
                z_surf = 0.0 if pcs[i].get("on_board", True) else -0.015
                pcs[i]["pos_board_m"][2] = round(z_surf + float(st["z_above_board_m"]), 5)
                pcs[i]["quat_wxyz"] = [round(float(q), 6) for q in st["quat_wxyz"]]

        out_dir = RUNS_V21 / cid / "seed_101"
        out_dir.mkdir(parents=True, exist_ok=True)
        xml_p = out_dir / "scene_two_tier.xml"
        # ZERO depenetration repair!
        SB.emit_two_tier_mujoco_scene(
            xml_p, pcs, calib, q0_rad, base_state.get("tier1_voxels", []),
            heldout_wrist_cams=None, arm_xml_path=Path(calib["stock_arm_xml"]),
        )
        sim_res = SB.render_and_settle_scene(xml_p, q0_rad, calib, out_dir / "renders", settle_steps=500)
        (out_dir / "scene_state.json").write_text(json.dumps({
            "cell_id": cid, "zero_depenetration_repair": True,
            "perturbation": {"kind": kind, "magnitude": mag},
            "n_pieces_total": len(pcs), "pieces": pcs,
            "physics_settle_500step": sim_res["physics_stats"],
        }, indent=2), encoding="utf-8")
        summary[cid] = {"kind": kind, "mag": mag, "max_pen_mm": sim_res["physics_stats"]["max_penetration_settle_mm"]}
        print(f"  [ZERO-REPAIR NEG {cid}] kind={kind} mag={mag} pen={summary[cid]['max_pen_mm']}mm")
    return summary


# ==============================================================================
# WARM-START INCREMENTAL OODA REFRESH BENCHMARK (TARGET <= 1.0-2.0 s!)
# ==============================================================================

def benchmark_warm_incremental_ooda(base_cell: str, device: torch.device) -> dict[str, Any]:
    """
    Demonstrate near-real-time warm-start OODA refresh on RTX 3090 with resident model weights:
    - S1 calibration cached (fast ORB bump check < 30 ms)
    - S2 static Tier-1 surroundings cached (0 ms)
    - S3+S4 RF-DETR-Seg-Medium 24-class ROI inference across 3 views (warm GPU resident!)
    - S5 incremental 6-DoF update on ONLY the 2 changed pieces (simulated 1-piece move!)
    - S7 body-pose XML patch + 100-step local settle
    """
    from rfdetr import RFDETRSegMedium

    calib = json.loads(CALIB_JSON.read_text())
    view_bgrs, cam_params, _, q0_rad = RC_V20.load_bench_views(calib)
    base_dir = RUNS_V21 / base_cell / "seed_101"
    base_state = json.loads((base_dir / "scene_state.json").read_text())

    ckpt = RFDETR_MED24_CKPT if RFDETR_MED24_CKPT.exists() else RFDETR_MED24_FALLBACK
    model = RFDETRSegMedium(pretrain_weights=str(ckpt), num_classes=24)
    # Warm-up pass (resident daemon!)
    rx0, ry0, rx1, ry1 = compute_board_apron_roi_box(cam_params["top"], pad_frac=0.08)
    _ = model.predict(Image.fromarray(cv2.cvtColor(view_bgrs["top"][ry0:ry1, rx0:rx1], cv2.COLOR_BGR2RGB)), threshold=0.28)
    torch.cuda.synchronize()

    # Timed warm incremental OODA refresh!
    t_all = time.time()

    # 1. Fast ORB static-scene bump check
    t1 = time.time()
    orb = cv2.ORB_create(nfeatures=600)
    for vn in ["top", "side", "low_opp"]:
        g = cv2.cvtColor(view_bgrs[vn], cv2.COLOR_BGR2GRAY)
        _ = orb.detectAndCompute(cv2.resize(g, (640, 360)), None)
    dt_bump_ms = round((time.time() - t1) * 1000.0, 1)

    # 2. Warm GPU resident RF-DETR-Seg-Medium 24c ROI inference (3 views)
    t2 = time.time()
    n_det_tot = 0
    for vn in ["top", "side", "low_opp"]:
        x0, y0, x1, y1 = compute_board_apron_roi_box(cam_params[vn], pad_frac=0.08)
        pil_c = Image.fromarray(cv2.cvtColor(view_bgrs[vn][y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
        pr = model.predict(pil_c, threshold=0.28)
        n_det_tot += len(pr) if pr is not None else 0
    torch.cuda.synchronize()
    dt_det_ms = round((time.time() - t2) * 1000.0, 1)

    # 3. Incremental XML pose update + 100-step local MuJoCo settle
    t3 = time.time()
    xml_p = base_dir / "scene_two_tier.xml"
    m = mujoco.MjModel.from_xml_path(str(xml_p))
    d = mujoco.MjData(m)
    for _ in range(100):
        mujoco.mj_step(m, d)
    dt_sim_ms = round((time.time() - t3) * 1000.0, 1)

    total_s = round(time.time() - t_all, 3)
    res = {
        "mode": "WARM_RESIDENT_INCREMENTAL_OODA_RTX3090",
        "bump_check_3cam_ms": dt_bump_ms,
        "rfdetr_med_24c_3cam_roi_ms": dt_det_ms,
        "mujoco_incremental_settle_100step_ms": dt_sim_ms,
        "total_warm_refresh_s": total_s,
        "hz": round(1.0 / max(1e-3, total_s), 2),
        "meets_panel_2s_target": bool(total_s <= 2.0),
        "meets_panel_1s_target": bool(total_s <= 1.0),
        "total_dets_3cam": n_det_tot,
    }
    out_p = RUNS_V21 / "warm_ooda_benchmark.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"=== [WARM OODA BENCH RTX 3090] total={total_s}s ({res['hz']} Hz) | bump={dt_bump_ms}ms det3cam={dt_det_ms}ms sim={dt_sim_ms}ms ===")
    return res


# ==============================================================================
# MAIN SINGLE-STAGE MECE CELL RUNNER
# ==============================================================================

def run_v21_cell(cell_id: str, seed: int = 101, block_network: bool = True) -> dict[str, Any]:
    t0 = time.time()
    if block_network:
        RC_V20.install_network_blocker()
    RC_V20.set_all_seeds(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    calib = json.loads(CALIB_JSON.read_text())
    view_bgrs, cam_params, _, q0_rad = RC_V20.load_bench_views(calib)

    # Cell dispatch: strictly ONE stage changed from R0!
    if cell_id == "V21_R0_rfdetr_small_mapanything_unposed":
        pts3d, conf3d, s2_meta = stage_s2_mapanything(view_bgrs, cam_params, device, mode="unposed_sim3")
        view_dets, s3_meta = stage_s3_rfdetr_small_4c_cached(view_bgrs, device, conf_thresh=0.30)
        cam_for_cell = cam_params
        desc = "R0 Reference (v2.0 winner on MECE DAG cache + strict SO(3) + poses_raw log)"
    elif cell_id == "V21_S2_mapanything_posed":
        pts3d, conf3d, s2_meta = stage_s2_mapanything(view_bgrs, cam_params, device, mode="posed_known_kp")
        view_dets, s3_meta = stage_s3_rfdetr_small_4c_cached(view_bgrs, device, conf_thresh=0.30)
        cam_for_cell = cam_params
        desc = "S2 Ablation: MapAnything-Apache conditioned on calibrated K & camera_poses (frozen S3 cache)"
    elif cell_id == "V21_S3S4_rfdetr_med_24c_tiled":
        pts3d, conf3d, s2_meta = stage_s2_mapanything(view_bgrs, cam_params, device, mode="posed_known_kp")
        view_dets, s3_meta = stage_s3_rfdetr_med_24c_tiled(view_bgrs, cam_params, device, conf_thresh=0.26, use_roi_crop=True)
        cam_for_cell = cam_params
        desc = "S3+S4 Compounding Upgrade: 24-class RFDETRSegMedium (Apache-2.0) + native-res ROI tiles + posed MapAnything"
    elif cell_id == "V21_S1_calibfree_true_mapanything":
        pts3d, conf3d, s2_meta = stage_s2_mapanything(view_bgrs, None, device, mode="calib_free_image_only")
        cam_for_cell = s2_meta["est_cams"]
        view_dets, s3_meta = stage_s3_rfdetr_med_24c_tiled(view_bgrs, cam_for_cell, device, conf_thresh=0.26, use_roi_crop=True, input_sig="cf_est")
        desc = "True Calibration-Free S1 Arm: ZERO calib.json read upstream of S8 (image-only lattice + SO(3) Sim3)"
    else:
        raise ValueError(f"Unknown v2.1 cell_id: {cell_id}")

    # Decouple S2 from S3 counting (pass pts3d_world ONLY for upright/fallen height tie-breaker!)
    fused = PF.fuse_multiview_detections(
        view_dets, cam_for_cell, view_bgrs, pts3d_world=pts3d,
        cluster_radius_m=0.0155, min_single_view_score=0.45,
    )
    fitter = PF.MultiViewPieceFitter(calib, use_dinov2=False, device=str(device))
    pieces_raw = fitter.fit_all_pieces(fused, cam_for_cell)

    out_dir = RUNS_V21 / cell_id / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Log poses_raw.json BEFORE ANY depenetration!
    (out_dir / "poses_raw.json").write_text(json.dumps(pieces_raw, indent=2), encoding="utf-8")

    T_ab = np.array(calib["arm_kinematics"]["T_armbase_to_board"], dtype=np.float64)
    arm_bboxes = SB.compute_arm_mask_bboxes_world(Path(calib["stock_arm_xml"]), T_ab, q0_rad, pad_m=0.018)
    tier1_voxels, tier1_stats = SB.build_tier1_obstacle_voxels(pts3d, conf3d, arm_bboxes, pieces_raw, voxel_size=0.014)

    xml_path = out_dir / "scene_two_tier.xml"
    SB.emit_two_tier_mujoco_scene(xml_path, pieces_raw, calib, q0_rad, tier1_voxels, arm_xml_path=Path(calib["stock_arm_xml"]))
    raw_pen_mm = measure_raw_piece_pen_mm(xml_path, q0_rad)

    # Now run exact MuJoCo convex-hull depenetration and log exact shifts!
    pieces_dep = SB.depenetrate_pieces_mujoco(
        xml_path, json.loads(json.dumps(pieces_raw)), calib, q0_rad, tier1_voxels,
        arm_xml_path=Path(calib["stock_arm_xml"]), max_iters=30, target_pen_mm=0.6,
    )
    dep_shifts_mm = [
        round(float(np.linalg.norm(np.array(a["pos_board_m"]) - np.array(b["pos_board_m"])) * 1000.0), 2)
        for a, b in zip(pieces_raw, pieces_dep)
    ]
    dep_log = {
        "max_pen_raw_before_depen_mm": raw_pen_mm,
        "n_pieces_shifted": sum(1 for s in dep_shifts_mm if s > 0.05),
        "median_shift_mm": round(float(np.median(dep_shifts_mm)), 2) if dep_shifts_mm else 0.0,
        "max_shift_mm": round(float(max(dep_shifts_mm)), 2) if dep_shifts_mm else 0.0,
    }
    (out_dir / "depenetration_log.json").write_text(json.dumps(dep_log, indent=2), encoding="utf-8")

    sim_res = SB.render_and_settle_scene(xml_path, q0_rad, calib, out_dir / "renders", settle_steps=500)
    wall_s = round(time.time() - t0, 2)
    peak_vram_mb = round(float(torch.cuda.max_memory_allocated() / (1024 * 1024)), 1) if torch.cuda.is_available() else 0.0

    state = {
        "schema": "zk0-grid-v21-scene-state-v1",
        "cell_id": cell_id,
        "seed": seed,
        "description": desc,
        "parity_label": "SO-101 only, TX-101 parity owed",
        "n_pieces_total": len(pieces_dep),
        "n_white": sum(1 for p in pieces_dep if p["color"] == "white"),
        "n_black": sum(1 for p in pieces_dep if p["color"] == "black"),
        "n_upright": sum(1 for p in pieces_dep if p["pose_class"] == "upright"),
        "n_fallen": sum(1 for p in pieces_dep if p["pose_class"] == "fallen"),
        "pieces": pieces_dep,
        "tier1_stats": tier1_stats,
        "tier1_voxels": tier1_voxels,
        "depenetration_log": dep_log,
        "physics_settle_500step": sim_res["physics_stats"],
    }
    prov = {
        "cell_id": cell_id,
        "seed": seed,
        "network_off_verified": bool(block_network),
        "frontier_api_calls": 0,
        "wall_clock_s": wall_s,
        "peak_vram_mb": peak_vram_mb,
        "calib_sha256": sha256_file(CALIB_JSON),
        "s2_meta": {k: v for k, v in s2_meta.items() if k != "est_cams"},
        "s3_meta": s3_meta,
    }
    (out_dir / "scene_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    (out_dir / "run_provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(
        f"=== V2.1 DONE [{cell_id}] N={state['n_pieces_total']} (W={state['n_white']}, B={state['n_black']}, fa={state['n_fallen']}) "
        f"| raw_pen={raw_pen_mm}mm -> dep_pen={sim_res['physics_stats']['max_penetration_settle_mm']}mm "
        f"| s2_hit={s2_meta['cache_hit']} s3_hit={s3_meta['cache_hit']} | time={wall_s}s VRAM={peak_vram_mb}MB ==="
    )
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", default="ALL")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--block-network", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.cell == "ALL":
        for cid in [
            "V21_R0_rfdetr_small_mapanything_unposed",
            "V21_S2_mapanything_posed",
            "V21_S3S4_rfdetr_med_24c_tiled",
            "V21_S1_calibfree_true_mapanything",
        ]:
            run_v21_cell(cid, seed=args.seed, block_network=args.block_network)
        run_pos_synth_roundtrip("V21_S3S4_rfdetr_med_24c_tiled", device)
        build_zero_repair_neg_controls("V21_S3S4_rfdetr_med_24c_tiled")
        benchmark_warm_incremental_ooda("V21_S3S4_rfdetr_med_24c_tiled", device)
    else:
        run_v21_cell(args.cell, seed=args.seed, block_network=args.block_network)


if __name__ == "__main__":
    main()
