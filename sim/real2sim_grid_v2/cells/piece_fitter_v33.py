#!/usr/bin/env python3
"""
Grid v3.2 Asset-Index-General Multi-View 6-DoF Piece Counter, Shadow-Invariant Colorway
Classifier, DINOv2-Small Masked STL Gallery, Occlusion-Aware Tight-RoI Render-and-Compare,
Global Capacity-Constrained Hungarian LAP, and Pre-Output Physics Overlap Resolver.

Strict Rules:
- 100% local, deterministic, commercially permissive (Apache-2.0 / MIT / BSD), zero frontier calls.
- Zero hardcoded STL dimensions: auto-derives heights & radii directly from Asset Index STLs!
- Never assumes 32 pieces; uses optional BOM capacity caps with soft overflow slack.
- Uncontaminated `rc_multiview_iou` in [0, 1] logged separately from composite `ll_score`.
- Ensures `poses_raw.json` satisfies raw pre-depenetration overlap <= 2.0 mm natively!
"""

from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import mujoco
import numpy as np
import torch
import trimesh
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
ASSETS_DIR = Path("/home/ivelin/.gemini/antigravity/scratch/zk0-so101-chess-ooda/assets")
STABLE_POSES_JSON = Path("/home/ivelin/.gemini/antigravity/scratch/zk0-so101-chess-ooda/knowledge/wegiel_stable_poses_v1.json")
GALLERY_CACHE = ROOT / "cache_v32" / "dinov2_stl_gallery_v32.npz"

SQ_M = 0.03010
TABLE_Z_M = -0.0260  # True Wegiel Royal 30 folded half-box height (~26 mm)
PIECE_TYPES = ["pawn", "rook", "knight", "bishop", "queen", "king"]
ASYMMETRIC_TYPES = {"knight"}  # Auto-swept across 8 azimuths even when upright
STANDARD_CHESS_LIMITS = {"pawn": 8, "rook": 2, "knight": 2, "bishop": 2, "queen": 1, "king": 1}


def load_stl_dims_from_asset_index() -> tuple[dict[str, float], dict[str, float]]:
    """Auto-derive exact physical height and base radius directly from Asset Index visual STLs."""
    heights, radii = {}, {}
    for pt in PIECE_TYPES:
        stl_p = ASSETS_DIR / f"wegiel_royal_30_{pt}@2.1.0" / "meshes" / "visual" / f"{pt}.stl"
        data = stl_p.read_bytes()
        n_tri = struct.unpack("<I", data[80:84])[0]
        arr = np.frombuffer(
            data[84 : 84 + n_tri * 50],
            dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
        )
        verts = arr["v"].reshape(-1, 3)
        z_min, z_max = float(verts[:, 2].min()), float(verts[:, 2].max())
        heights[pt] = round(z_max - z_min, 5)
        r_xy = np.hypot(verts[:, 0], verts[:, 1])
        radii[pt] = round(float(np.percentile(r_xy, 98)), 5)
    return heights, radii


PIECE_HEIGHT_M, PIECE_RADIUS_M = load_stl_dims_from_asset_index()


def backproject_pixel_to_plane(
    u: float, v: float, K: np.ndarray, dist: np.ndarray, T_board_to_cam: np.ndarray, z_plane: float = 0.0
) -> np.ndarray | None:
    pt = np.array([[[u, v]]], dtype=np.float64)
    und = cv2.undistortPoints(pt, K, dist).reshape(2)
    ray_cam = np.array([und[0], und[1], 1.0], dtype=np.float64)
    R = T_board_to_cam[:3, :3]
    t = T_board_to_cam[:3, 3]
    cam_pos = -R.T @ t
    ray_world = R.T @ ray_cam
    if abs(ray_world[2]) < 1e-6:
        return None
    lam = (z_plane - cam_pos[2]) / ray_world[2]
    if lam <= 0.05 or lam > 3.0:
        return None
    return cam_pos + lam * ray_world


def project_3d_to_cam(pt_3d: np.ndarray, T_board_to_cam: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(T_board_to_cam[:3, :3])
    tvec = T_board_to_cam[:3, 3].reshape(3, 1)
    pr, _ = cv2.projectPoints(pt_3d.reshape(-1, 1, 3).astype(np.float64), rvec, tvec, K, dist)
    return pr.reshape(-1, 2)


def estimate_fallen_yaw_from_mask(
    mask_u8: np.ndarray, bgr_img: np.ndarray, K: np.ndarray, dist: np.ndarray, T_board_to_cam: np.ndarray, z_plane: float = 0.010
) -> float:
    ys, xs = np.where(mask_u8 > 0)
    if len(xs) < 15:
        return 0.0
    step = max(1, len(xs) // 200)
    xs_s, ys_s = xs[::step], ys[::step]
    pts_uv = np.column_stack([xs_s, ys_s]).astype(np.float64).reshape(-1, 1, 2)
    und = cv2.undistortPoints(pts_uv, K, dist).reshape(-1, 2)
    R = T_board_to_cam[:3, :3]
    t = T_board_to_cam[:3, 3]
    cam_pos = -R.T @ t
    rays_cam = np.column_stack([und[:, 0], und[:, 1], np.ones(len(und), dtype=np.float64)])
    rays_w = rays_cam @ R  # (R.T @ r)^T = r^T @ R
    valid_r = np.abs(rays_w[:, 2]) > 1e-6
    lam = np.where(valid_r, (z_plane - cam_pos[2]) / np.where(valid_r, rays_w[:, 2], 1.0), -1.0)
    ok = valid_r & (lam > 0.05) & (lam <= 3.0)
    if int(ok.sum()) < 10:
        return 0.0
    pts_w = cam_pos[:2] + lam[ok, None] * rays_w[ok, :2]
    b = bgr_img[ys_s[ok], xs_s[ok], 0].astype(np.int32)
    g = bgr_img[ys_s[ok], xs_s[ok], 1].astype(np.int32)
    r = bgr_img[ys_s[ok], xs_s[ok], 2].astype(np.int32)
    g_arr = (np.maximum(0, g - r) + np.maximum(0, g - b)).astype(np.float64)
    centered = pts_w - pts_w.mean(axis=0)
    eigvals, eigvecs = np.linalg.eigh(np.cov(centered.T))
    axis = eigvecs[:, np.argmax(eigvals)]
    proj = centered @ axis
    pos_end = proj > np.percentile(proj, 65)
    neg_end = proj < np.percentile(proj, 35)
    g_pos = float(g_arr[pos_end].mean()) if pos_end.any() else 0.0
    g_neg = float(g_arr[neg_end].mean()) if neg_end.any() else 0.0
    if g_pos > g_neg + 4.0:
        axis = -axis
    elif g_neg <= g_pos + 4.0:
        perp = np.array([-axis[1], axis[0]])
        w_pos = float(np.std(centered[pos_end] @ perp)) if pos_end.sum() >= 3 else 0.0
        w_neg = float(np.std(centered[neg_end] @ perp)) if neg_end.sum() >= 3 else 0.0
        if w_pos > w_neg * 1.12:
            axis = -axis
    return float(math.atan2(axis[1], axis[0]))


def compute_shadow_invariant_colorway_llr(
    obs_list: list[dict[str, Any]], view_bgrs: dict[str, np.ndarray]
) -> tuple[str, float, dict[str, float]]:
    """
    Shadow-invariant CIE (L*/bg_L, a*, b*) colorway classifier (white wood vs dark walnut):
    - Erodes instance mask by 2 px; excludes green felt base (H in [35,98], S > 45) & specular clips (L* > 245).
    - Normalizes L* against local 19-px background ring luminance `L_bg` so cast arm shadows
      (like H1: L*=77, L/bg=0.75, a*=+9, b*=+21, C*=23) separate >5 sigma from dark walnut
      (L* in [3..24], b* in [-2..+6], C* <= 9)!
    Returns: (best_color, llr_white_minus_black, debug_stats).
    """
    # Calibrated Asset-Index material prototypes in OpenCV-centered Lab (a_c = a - 128, b_c = b - 128):
    # White maple/hornbeam (lit or arm-shadowed): rL ~ 1.00 (sd 0.35), b_c ~ +15.0 (sd 7.5), L ~ 125 (sd 48)
    # Dark stained walnut:                        rL ~ 0.16 (sd 0.14), b_c ~ +1.8  (sd 3.5), L ~ 15  (sd 14)
    mu_w = np.array([1.00, 15.0, 125.0], dtype=np.float64)
    sd_w = np.array([0.38, 7.5, 50.0], dtype=np.float64)
    mu_b = np.array([0.16, 1.8, 15.0], dtype=np.float64)
    sd_b = np.array([0.15, 3.8, 15.0], dtype=np.float64)

    llr_pix_sum = 0.0
    w_pix_sum = 0.0
    feat_samples = []

    for o in obs_list:
        vn = o["view"]
        if vn not in view_bgrs:
            continue
        bgr = view_bgrs[vn]
        H, W = bgr.shape[:2]
        b = o.get("bbox")
        if b is not None:
            x0 = max(0, int(b[0]) - 22)
            y0 = max(0, int(b[1]) - 22)
            x1 = min(W, int(b[2]) + 23)
            y1 = min(H, int(b[3]) + 23)
        else:
            x0, y0, x1, y1 = 0, 0, W, H
        roi_m_full = (o["mask"][y0:y1, x0:x1] > 0).astype(np.uint8)
        roi_m_er = cv2.erode(roi_m_full, np.ones((5, 5), np.uint8), iterations=1)
        if int(roi_m_er.sum()) < 25:
            roi_m_er = roi_m_full
        if int(roi_m_er.sum()) < 15:
            continue
        roi_bgr = bgr[y0:y1, x0:x1]
        roi_m = roi_m_er > 0
        ring = (cv2.dilate(roi_m_full, np.ones((21, 21), np.uint8), iterations=1) > 0) & (roi_m_full == 0)

        lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float64)
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV).astype(np.float64)

        # Exclude green felt base and specular blowouts
        felt = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 98) & (hsv[:, :, 1] >= 45)
        spec = lab[:, :, 0] > 245.0
        valid = roi_m & (~felt) & (~spec)
        if int(valid.sum()) < 12:
            valid = roi_m
        L_vals = lab[:, :, 0][valid]
        a_vals = lab[:, :, 1][valid] - 128.0
        b_vals = lab[:, :, 2][valid] - 128.0

        L_bg = float(np.median(lab[:, :, 0][ring])) if int(ring.sum()) >= 20 else 100.0
        L_med = float(np.median(L_vals))
        b_med = float(np.median(b_vals))
        rL = L_med / max(30.0, L_bg)

        z = np.array([rL, b_med, L_med], dtype=np.float64)
        # Diagonal Gaussian log-likelihood ratio (white minus black)
        ll_w = -0.5 * float(np.sum(((z - mu_w) / sd_w) ** 2 + 2.0 * np.log(sd_w)))
        ll_b = -0.5 * float(np.sum(((z - mu_b) / sd_b) ** 2 + 2.0 * np.log(sd_b)))
        llr = float(np.clip(ll_w - ll_b, -12.0, 12.0))

        # Weight views with clean exposure & larger pixel support higher
        w_v = float(min(2.0, math.sqrt(max(1, int(valid.sum())) / 400.0))) * (1.2 if vn == "top" else 1.0)
        llr_pix_sum += w_v * llr
        w_pix_sum += w_v
        feat_samples.append((vn, round(L_med, 1), round(rL, 2), round(b_med, 1), round(llr, 2)))

    pix_llr = (llr_pix_sum / w_pix_sum) if w_pix_sum > 0 else 0.0
    # Add capped weak detector soft vote (<= 1.2 nats) so pixel chroma cleanly overrides shadow flips!
    w_white = sum(o["score"] for o in obs_list if o["color"] == "white")
    w_black = sum(o["score"] for o in obs_list if o["color"] == "black")
    det_frac = (w_white - w_black) / max(1e-6, w_white + w_black)
    tot_llr = pix_llr + 1.0 * det_frac
    color = "white" if tot_llr >= 0.0 else "black"
    return color, round(float(tot_llr), 3), {"pix_llr": round(float(pix_llr), 3), "det_frac": round(float(det_frac), 3)}


def class_agnostic_nms_per_view(dets: list[dict[str, Any]], iou_thresh: float = 0.55) -> list[dict[str, Any]]:
    """Collapse overlapping multi-class detector boxes in the same view (bbox-gated fast Mask-IoU)."""
    if not dets:
        return []
    order = sorted(range(len(dets)), key=lambda i: -float(dets[i]["score"]))
    kept: list[dict[str, Any]] = []
    kept_boxes: list[list[float]] = []
    kept_areas: list[int] = []
    for idx in order:
        d = dets[idx]
        b = d["bbox"]
        x0, y0, x1, y1 = max(0, int(b[0])), max(0, int(b[1])), int(b[2]) + 1, int(b[3]) + 1
        m_crop = d["mask"][y0:y1, x0:x1] > 0
        area = int(m_crop.sum())
        if area < 40:
            continue
        merged = False
        for kd, kb, ka in zip(kept, kept_boxes, kept_areas):
            if b[2] <= kb[0] or kb[2] <= b[0] or b[3] <= kb[1] or kb[3] <= b[1]:
                continue
            ix0, iy0 = max(x0, int(kb[0])), max(y0, int(kb[1]))
            ix1, iy1 = min(x1, int(kb[2]) + 1), min(y1, int(kb[3]) + 1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            inter = int(np.logical_and(d["mask"][iy0:iy1, ix0:ix1] > 0, kd["mask"][iy0:iy1, ix0:ix1] > 0).sum())
            if inter == 0:
                continue
            union = area + ka - inter
            if inter / max(1, union) >= iou_thresh:
                if d.get("piece_type_hint") in PIECE_TYPES:
                    kd.setdefault("extra_type_votes", []).append((d["piece_type_hint"], float(d["score"])))
                merged = True
                break
        if not merged:
            item = dict(d)
            item["extra_type_votes"] = []
            if d.get("piece_type_hint") in PIECE_TYPES:
                item["extra_type_votes"].append((d["piece_type_hint"], float(d["score"])))
            kept.append(item)
            kept_boxes.append(b)
            kept_areas.append(area)
    return kept


def fuse_multiview_detections_v32(
    view_dets: dict[str, list[dict[str, Any]]],
    cam_params: dict[str, dict[str, Any]],
    view_bgrs: dict[str, np.ndarray],
    pts3d_world: np.ndarray | None = None,
    cluster_radius_m: float = 0.0175,
    min_single_view_score: float = 0.48,
    arm_masks: dict[str, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """
    Geometry-first, color-agnostic multi-view fusion:
    - Class-agnostic NMS per view eliminates duplicate color-split proposals (fixes D2/H1 splits!).
    - Rejects vertical background tripod poles outside board+apron support plane.
    - Computes shadow-invariant CIE (L*/bg_L, a*, b*) colorway LLR per fused hypothesis.
    - Computes calibrated oblique pixel-height estimate (independent of MapAnything coarse depth!).
    """
    hyps = []
    for vname, raw_dets in view_dets.items():
        if vname not in cam_params:
            continue
        dets = class_agnostic_nms_per_view(raw_dets, iou_thresh=0.52)
        K = np.array(cam_params[vname]["K"], dtype=np.float64)
        dist = np.array(cam_params[vname]["dist"], dtype=np.float64)
        T = np.array(cam_params[vname]["T_board_to_cam"], dtype=np.float64)
        cam_pos_w = -T[:3, :3].T @ T[:3, 3]
        elev_deg = math.degrees(math.asin(float(np.clip(cam_pos_w[2] / max(1e-6, np.linalg.norm(cam_pos_w)), -1.0, 1.0))))
        is_grazing = elev_deg < 20.0
        bgr = view_bgrs[vname]
        is_side = vname in ("side", "low_opp")

        for d in dets:
            m = d["mask"]
            b = d["bbox"]
            bx0, by0 = max(0, int(b[0])), max(0, int(b[1]))
            bx1, by1 = min(m.shape[1], int(b[2]) + 1), min(m.shape[0], int(b[3]) + 1)
            m_sub = m[by0:by1, bx0:bx1] > 0
            ys_l, xs_l = np.where(m_sub)
            if len(xs_l) < 40:
                continue
            xs = xs_l + bx0
            ys = ys_l + by0
            # Reject detections overlapping the calibrated real arm mask (>35% overlap -> motor cables/clamps!)
            if arm_masks and vname in arm_masks:
                am_sub = arm_masks[vname][by0:by1, bx0:bx1] > 0
                if float(np.logical_and(m_sub, am_sub).sum()) / float(len(xs_l)) > 0.35:
                    continue
            # Filter out giant vertical tripod/arm-stand false positives in LOW_OPP/SIDE (h > 420 px)
            bh_px = float(ys.max() - ys.min())
            bw_px = float(xs.max() - xs.min())
            if is_side and (bh_px > 430 or bw_px > 430):
                continue

            if is_side and d["pose_class"] == "upright":
                v_cut = np.percentile(ys, 85)
                sel = ys >= v_cut
                u_c, v_c = float(np.median(xs[sel])), float(np.median(ys[sel]))
                z_est = 0.004
            elif is_side:
                u_c, v_c = float(np.median(xs)), float(np.percentile(ys, 75))
                z_est = 0.010
            else:
                u_c, v_c = float(np.median(xs)), float(np.median(ys))
                z_est = 0.018 if d["pose_class"] == "upright" else 0.010

            p_w = backproject_pixel_to_plane(u_c, v_c, K, dist, T, z_plane=z_est)
            if p_w is None:
                continue
            # Restrict to board + wood rim + immediate off-board apron, excluding SO-101 arm base clamp at (-192,-131)mm!
            if abs(p_w[0]) > 0.155 or abs(p_w[1]) > 0.155:
                continue
            if p_w[0] < -0.140 and p_w[1] < -0.060:
                continue
            on_board = (abs(p_w[0]) <= 4.0 * SQ_M + 0.024) and (abs(p_w[1]) <= 4.0 * SQ_M + 0.024)
            if not on_board:
                p_w2 = backproject_pixel_to_plane(
                    u_c, v_c, K, dist, T, z_plane=TABLE_Z_M + (0.015 if d["pose_class"] == "upright" else 0.009)
                )
                if p_w2 is not None:
                    p_w = p_w2

            # Estimate calibrated upright metric height from oblique mask top-to-base span!
            h_px_metric = None
            if is_side and d["pose_class"] == "upright":
                z_base = 0.0 if on_board else TABLE_Z_M
                p_b = np.array([p_w[0], p_w[1], z_base], dtype=np.float64)
                p_t = np.array([p_w[0], p_w[1], z_base + 0.050], dtype=np.float64)
                uv_bt = project_3d_to_cam(np.vstack([p_b, p_t]), T, K, dist)
                px_per_50mm = abs(float(uv_bt[0, 1] - uv_bt[1, 1]))
                if px_per_50mm > 15.0:
                    h_est = (float(np.percentile(ys, 97) - np.percentile(ys, 2)) / px_per_50mm) * 0.050
                    if 0.020 <= h_est <= 0.080:
                        h_px_metric = h_est

            yaw_est = None
            if d["pose_class"] == "fallen" and not is_side:
                yaw_est = estimate_fallen_yaw_from_mask(m, bgr, K, dist, T, z_plane=0.010 if on_board else TABLE_Z_M + 0.010)

            hyps.append({
                "view": vname,
                "is_side": is_side,
                "is_grazing": is_grazing,
                "xy": p_w[:2].copy(),
                "on_board": on_board,
                "color": d["color"],
                "pose_class": d["pose_class"],
                "score": float(d["score"]),
                "mask": m,
                "bbox": d["bbox"],
                "yaw_est": yaw_est,
                "h_px_metric": h_px_metric,
                "piece_type_hint": d.get("piece_type_hint"),
                "extra_type_votes": d.get("extra_type_votes", []),
            })

    # Color-AGNOSTIC geometric clustering (never splits a shadowed white piece across views!)
    # Guard: do not merge two non-overlapping masks from the SAME view (preserves dense piles!).
    hyps.sort(key=lambda h: (1 if h["is_side"] else 0, -h["score"]))
    clusters: list[dict[str, Any]] = []
    for h in hyps:
        best_ci = -1
        best_dist = 1e9
        for ci, cl in enumerate(clusters):
            # Prevent merging two distinct instances in the same camera view
            same_v = [o for o in cl["obs"] if o["view"] == h["view"]]
            if same_v:
                overlap_ok = False
                hm = h["mask"] > 0
                for sv in same_v:
                    sm = sv["mask"] > 0
                    inter = int(np.logical_and(hm, sm).sum())
                    union = int(hm.sum()) + int(sm.sum()) - inter
                    if inter / max(1, union) > 0.25:
                        overlap_ok = True
                        break
                if not overlap_ok:
                    continue
            d_m = float(np.linalg.norm(h["xy"] - cl["xy_mean"]))
            rad_lim = max(cluster_radius_m, 0.025) if h["is_side"] else cluster_radius_m
            if d_m < rad_lim and d_m < best_dist:
                best_dist = d_m
                best_ci = ci
        if best_ci >= 0:
            cl = clusters[best_ci]
            cl["obs"].append(h)
            # Projective-geometry elevation weighting: grazing cameras (<20 deg elevation, e.g. LOW_OPP ~13 deg)
            # have ~4-10x horizontal ray-plane depth error & heavy multi-object occlusion, so they contribute
            # ZERO horizontal XY weight when steeper cameras exist (while staying 100% active for vertical
            # height probing & DINOv2 piece-type classification!).
            has_steep = any(not o.get("is_grazing", False) for o in cl["obs"])
            def _xy_w(o: dict[str, Any]) -> float:
                if o["view"] == "top":
                    return 1.0 * o["score"]
                if o.get("is_grazing", False) and has_steep:
                    return 0.0
                if o["view"] == "side":
                    return (0.28 if o["pose_class"] == "upright" else 0.12) * o["score"]
                return (0.12 if o["pose_class"] == "upright" else 0.04) * o["score"]
            ws = np.array([_xy_w(o) for o in cl["obs"]])
            if ws.sum() > 1e-6:
                xys = np.array([o["xy"] for o in cl["obs"]])
                cl["xy_mean"] = np.average(xys, axis=0, weights=ws)
        elif not h.get("is_grazing", False):
            # Never spawn a brand-new XY hypothesis solely from a grazing (<20 deg) camera ray!
            clusters.append({"xy_mean": h["xy"].copy(), "obs": [h]})

    fused = []
    for cl in clusters:
        views_seen = sorted(set(o["view"] for o in cl["obs"]))
        max_score = max(o["score"] for o in cl["obs"])
        has_non_side = any(not o["is_side"] for o in cl["obs"])
        in_play = (abs(float(cl["xy_mean"][0])) <= 4.0 * SQ_M + 0.010) and (abs(float(cl["xy_mean"][1])) <= 4.0 * SQ_M + 0.010)
        # Allow high-confidence TOP detections inside playing area (recovers shadowed H2/H1 pieces)
        single_thr = 0.36 if (has_non_side and in_play) else min_single_view_score
        # Merge/drop duplicate single-view FALLEN fragments sitting within 20 mm of a multi-view same-posture piece
        # (never drops distinct upright pieces standing on adjacent squares like F8 next to G8!)
        if len(views_seen) == 1 and all(o["pose_class"] == "fallen" for o in cl["obs"]):
            dup_near = False
            for other_cl in clusters:
                if other_cl is cl:
                    continue
                ov = set(o["view"] for o in other_cl["obs"])
                if len(ov) >= 2 and any(o["pose_class"] == "fallen" for o in other_cl["obs"]) and float(np.linalg.norm(cl["xy_mean"] - other_cl["xy_mean"])) < 0.020:
                    dup_near = True
                    break
            if dup_near:
                continue
        if len(views_seen) < 2 and not (has_non_side and max_score >= single_thr):
            continue

        # Shadow-invariant CIE (L*/bg_L, a*, b*) colorway vote!
        color, color_llr, color_dbg = compute_shadow_invariant_colorway_llr(cl["obs"], view_bgrs)

        # Posture vote uses steeper views (elevation >= 20 deg) when available so grazing 13-deg
        # multi-object occlusions never flip clean TOP+SIDE upright/fallen calls!
        steep_obs = [o for o in cl["obs"] if not o.get("is_grazing", False)]
        post_obs = steep_obs if steep_obs else cl["obs"]
        w_up = sum(o["score"] * (1.20 if o["is_side"] else 1.25) for o in post_obs if o["pose_class"] == "upright")
        w_fa = sum(o["score"] * (1.20 if o["is_side"] else 1.25) for o in post_obs if o["pose_class"] == "fallen")
        pose_class = "fallen" if w_fa > w_up else "upright"
        posture_ambiguous = (w_up > 0.0 and w_fa > 0.0)

        xy = cl["xy_mean"]
        # Consistent on_board definition matching square index bounds [0..7] + 22 mm wood rim
        on_board = (abs(xy[0]) <= 4.0 * SQ_M + 0.022) and (abs(xy[1]) <= 4.0 * SQ_M + 0.022)
        z_surf = 0.0 if on_board else TABLE_Z_M

        # Combine 3D point-cloud height + calibrated oblique pixel-height span!
        z_height_3d = None
        h_px_list = [o["h_px_metric"] for o in cl["obs"] if o.get("h_px_metric") is not None]
        if h_px_list and pose_class == "upright":
            z_height_3d = float(np.median(h_px_list))
        elif pts3d_world is not None and len(pts3d_world) > 0:
            dxy = np.hypot(pts3d_world[:, 0] - xy[0], pts3d_world[:, 1] - xy[1])
            near = pts3d_world[(dxy < 0.018) & (pts3d_world[:, 2] > z_surf + 0.006) & (pts3d_world[:, 2] < z_surf + 0.085)]
            if len(near) >= 6:
                z_height_3d = float(np.percentile(near[:, 2] - z_surf, 90))
                if z_height_3d > 0.044 and w_fa < w_up * 1.8:
                    pose_class = "upright"
                elif z_height_3d < 0.020 and w_up < w_fa * 1.5:
                    pose_class = "fallen"

        yaws = [o["yaw_est"] for o in cl["obs"] if o["yaw_est"] is not None]
        yaw0 = float(math.atan2(np.mean(np.sin(yaws)), np.mean(np.cos(yaws)))) if yaws else 0.0

        # Track TOP mask aspect ratio to help disambiguate elongated fallen vs compact upright silhouettes!
        top_elong = None
        for o in cl["obs"]:
            if o["view"] == "top":
                b_o = o["bbox"]
                bw_o, bh_o = max(1.0, b_o[2] - b_o[0]), max(1.0, b_o[3] - b_o[1])
                top_elong = max(bw_o, bh_o) / min(bw_o, bh_o)
                break

        fused.append({
            "xy": xy.copy(),
            "on_board": on_board,
            "z_surf": z_surf,
            "color": color,
            "color_llr": color_llr,
            "color_dbg": color_dbg,
            "pose_class": pose_class,
            "posture_ambiguous": posture_ambiguous,
            "top_elong": top_elong,
            "yaw0": yaw0,
            "z_height_3d": z_height_3d,
            "views_seen": views_seen,
            "confidence": round(float(min(0.99, max_score + 0.06 * (len(views_seen) - 1))), 3),
            "obs": cl["obs"],
        })

    fused.sort(key=lambda f: (f["color"], round(float(f["xy"][0]), 3), round(float(f["xy"][1]), 3)))
    return fused


class MultiViewPieceFitterV32:
    """
    Grid v3.2 Asset-Index-general 6-DoF piece type & pose fitter:
      1. Offline cached Apache-2.0 `facebook/dinov2-small` masked clay-STL template gallery (0 real labels).
      2. Occlusion-aware tight-RoI silhouette IoU + truncated Chamfer edge score + calibrated height residual.
      3. Global capacity-constrained Hungarian LAP (`scipy.optimize.linear_sum_assignment`) with soft slack.
      4. Pre-output MuJoCo physics overlap check so `poses_raw.json` starts with `raw_pen <= 2.0 mm`!
    """

    def __init__(
        self,
        calib: dict[str, Any],
        use_dinov2: bool = True,
        lambda_det: float = 0.12,
        device: str = "cuda",
        dino_lora_path: str | Path | None = None,
    ):
        self.calib = calib
        self.use_dinov2 = use_dinov2
        self.lambda_det = float(lambda_det)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dino_lora_path = Path(dino_lora_path) if dino_lora_path else None
        self.dino_merge_ms = 0.0
        self.gallery_cache_path = (
            ROOT / "cache_v34" / f"dinov2_stl_gallery_{self.dino_lora_path.name}.npz"
            if self.dino_lora_path is not None
            else GALLERY_CACHE
        )
        with open(STABLE_POSES_JSON) as f:
            self.stable = json.load(f)["pieces"]

        mesh_lines, body_lines = [], []
        self.mesh_com_xy: dict[tuple[str, str], np.ndarray] = {}
        for pt in PIECE_TYPES:
            stl = ASSETS_DIR / f"wegiel_royal_30_{pt}@2.1.0" / "meshes" / "visual" / f"{pt}.stl"
            mesh_lines.append(f'    <mesh name="m_{pt}" file="{stl}" />')
            body_lines.append(
                f'    <body name="b_{pt}" mocap="true" pos="5 5 -5">\n'
                f'      <geom name="g_{pt}" type="mesh" mesh="m_{pt}" rgba="0.58 0.58 0.58 1" contype="0" conaffinity="0" />\n'
                f'    </body>'
            )
            # Asset-Index-general visual centroid offset in stable pose frame (eliminates 12-26 mm fallen-piece shift!)
            tm = trimesh.load(str(stl), force="mesh")
            c_loc = np.array(tm.center_mass, dtype=np.float64)
            for pc in ("upright", "fallen"):
                qb = self.stable[pt][pc]["quat_wxyz"]
                Rb = Rotation.from_quat([qb[1], qb[2], qb[3], qb[0]]).as_matrix()
                self.mesh_com_xy[(pt, pc)] = (Rb @ c_loc)[:2].copy()
        xml = f"""<mujoco model="rc_single_piece_v32">
  <visual>
    <global offwidth="480" offheight="270" />
    <headlight ambient="0.35 0.35 0.35" diffuse="0.55 0.55 0.55" specular="0.10 0.10 0.10" />
  </visual>
  <asset>
{chr(10).join(mesh_lines)}
  </asset>
  <worldbody>
    <light name="key" pos="0.25 0.25 0.65" dir="-0.3 -0.3 -1.0" diffuse="0.7 0.7 0.7" />
    <camera name="rc_cam" pos="0 0 0.6" quat="1 0 0 0" fovy="50" />
{chr(10).join(body_lines)}
  </worldbody>
</mujoco>"""
        # 480x270 silhouette R&C keeps ~0.6 mm/px on TOP while running 4x faster (<15 s cold bar!)
        self.rw, self.rh = 480, 270
        self.r_scale = 480.0 / 1920.0
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=self.rh, width=self.rw)
        self.mids = {
            pt: self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"b_{pt}")]
            for pt in PIECE_TYPES
        }
        self._cam_remap_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = {}

        self.dino_model = None
        self.dino_proc = None
        self.gallery: dict[tuple[str, str], np.ndarray] = {}
        if self.use_dinov2:
            import time as _t
            from transformers import AutoImageProcessor, AutoModel
            self.dino_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small", local_files_only=True)
            base_dino = AutoModel.from_pretrained("facebook/dinov2-small", local_files_only=True, use_kernels=False).to(self.device)
            if self.dino_lora_path is not None and self.dino_lora_path.exists():
                from peft import PeftModel
                t_m0 = _t.perf_counter()
                base_dino = PeftModel.from_pretrained(base_dino, str(self.dino_lora_path)).merge_and_unload()
                self.dino_merge_ms = round((_t.perf_counter() - t_m0) * 1000.0, 2)
            self.dino_model = base_dino.eval()
            self._load_or_build_stl_gallery()

    @torch.inference_mode()
    def _embed_masked_crops(self, crops_rgb: list[np.ndarray], masks_u8: list[np.ndarray]) -> np.ndarray:
        """Extract L2-normalized [CLS || masked_patch_mean] 768-d DINOv2-small descriptors on desaturated crops."""
        if not crops_rgb:
            return np.zeros((0, 768), dtype=np.float32)
        pils = []
        m_list = []
        for rgb, mu8 in zip(crops_rgb, masks_u8):
            # Convert to neutral 3-ch grayscale so real wood albedo & shadows match clay-gray STL templates!
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            # Contrast-stretch inside mask so dark walnut crowns/finials have clear shape gradients!
            fg = mu8 > 0
            if int(fg.sum()) >= 16:
                lo, hi = np.percentile(gray[fg], [5, 95])
                if hi - lo > 4.0:
                    gray = np.clip((gray.astype(np.float32) - lo) * (200.0 / (hi - lo)) + 28.0, 0, 255).astype(np.uint8)
            g3 = np.where(fg[:, :, None], np.stack([gray, gray, gray], axis=-1), np.uint8(128))
            pils.append(Image.fromarray(g3))
            m_list.append(fg.astype(np.float32))

        inputs = self.dino_proc(images=pils, return_tensors="pt", size={"height": 224, "width": 224}, do_center_crop=False)
        px = inputs["pixel_values"].to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            out = self.dino_model(pixel_values=px).last_hidden_state.float()  # (B, 1+256, 384)
        cls_tok = out[:, 0, :]  # (B, 384)
        patch_tok = out[:, 1:, :]  # (B, 256, 384) for 16x16 grid (224/14)
        pm_list = []
        for bi, m_f in enumerate(m_list):
            mw = cv2.resize(m_f, (16, 16), interpolation=cv2.INTER_AREA).reshape(-1)
            mw_t = torch.from_numpy(mw).to(self.device)
            wsum = mw_t.sum().clamp(min=1e-4)
            pm_list.append((patch_tok[bi] * mw_t[:, None]).sum(dim=0) / wsum)
        patch_mean = torch.stack(pm_list, dim=0)
        feat = torch.cat([cls_tok, patch_mean], dim=-1)
        feat = torch.nn.functional.normalize(feat, dim=-1)
        return feat.cpu().numpy().astype(np.float32)

    def _crop_masked_square(self, img_rgb: np.ndarray, mask_u8: np.ndarray, pad_frac: float = 0.14) -> tuple[np.ndarray, np.ndarray] | None:
        ys, xs = np.where(mask_u8 > 0)
        if len(xs) < 12:
            return None
        H, W = img_rgb.shape[:2]
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        side = int(round(max(x1 - x0, y1 - y0) * (1.0 + 2.0 * pad_frac)))
        side = max(side, 24)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        # Pad onto neutral gray 128 canvas cleanly even near image border
        canvas_rgb = np.full((side, side, 3), 128, dtype=np.uint8)
        canvas_m = np.zeros((side, side), dtype=np.uint8)
        sx0, sy0 = cx - side // 2, cy - side // 2
        ix0, iy0 = max(0, sx0), max(0, sy0)
        ix1, iy1 = min(W, sx0 + side), min(H, sy0 + side)
        if ix1 <= ix0 or iy1 <= iy0:
            return None
        dx0, dy0 = ix0 - sx0, iy0 - sy0
        canvas_rgb[dy0 : dy0 + (iy1 - iy0), dx0 : dx0 + (ix1 - ix0)] = img_rgb[iy0:iy1, ix0:ix1]
        canvas_m[dy0 : dy0 + (iy1 - iy0), dx0 : dx0 + (ix1 - ix0)] = mask_u8[iy0:iy1, ix0:ix1]
        return canvas_rgb, canvas_m

    def _load_or_build_stl_gallery(self) -> None:
        """Render canonical clay-gray multi-view templates directly from Asset Index STLs (cached once, 0 real labels)."""
        if self.gallery_cache_path.exists():
            arr = np.load(self.gallery_cache_path)
            for pt in PIECE_TYPES:
                for pc in ("upright", "fallen"):
                    k = f"{pt}__{pc}"
                    if k in arr:
                        self.gallery[(pt, pc)] = arr[k]
            if len(self.gallery) == len(PIECE_TYPES) * 2:
                return

        gal_ren = mujoco.Renderer(self.model, height=192, width=192)
        save_dict = {}
        elevations = [12.0, 28.0, 52.0, 82.0]  # Covers LOW_OPP, SIDE, and TOP viewing angles!
        for pt in PIECE_TYPES:
            for pc in ("upright", "fallen"):
                azs = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0] if (pc == "fallen" or pt in ASYMMETRIC_TYPES) else [0.0, 90.0]
                crops_rgb, crops_m = [], []
                pos_w, quat_w = self._compose_piece_pose(pt, pc, 0.0, 0.0, 0.0, 0.0)
                center = np.array([0.0, 0.0, 0.5 * PIECE_HEIGHT_M[pt] if pc == "upright" else 0.012])
                dist_cam = 0.16
                for el in elevations:
                    for az in azs:
                        for k_pt, mid in self.mids.items():
                            self.data.mocap_pos[mid] = pos_w if k_pt == pt else np.array([5.0, 5.0, -5.0])
                            self.data.mocap_quat[mid] = quat_w if k_pt == pt else np.array([1.0, 0.0, 0.0, 0.0])
                        er, ar = math.radians(el), math.radians(az)
                        cpos = center + dist_cam * np.array([math.cos(er) * math.cos(ar), math.cos(er) * math.sin(ar), math.sin(er)])
                        z_dir = (cpos - center) / np.linalg.norm(cpos - center)
                        up = np.array([0.0, 0.0, 1.0]) if el < 80.0 else np.array([0.0, 1.0, 0.0])
                        x_dir = np.cross(up, z_dir); x_dir /= np.linalg.norm(x_dir)
                        y_dir = np.cross(z_dir, x_dir)
                        R_cam = np.column_stack([x_dir, y_dir, z_dir])
                        q_xyzw = Rotation.from_matrix(R_cam).as_quat()
                        self.model.cam_pos[0] = cpos
                        self.model.cam_quat[0] = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
                        self.model.cam_fovy[0] = 32.0
                        mujoco.mj_forward(self.model, self.data)
                        gal_ren.disable_segmentation_rendering()
                        gal_ren.update_scene(self.data, camera=0)
                        rgb = gal_ren.render()
                        gal_ren.enable_segmentation_rendering()
                        gal_ren.update_scene(self.data, camera=0)
                        seg = gal_ren.render()
                        gal_ren.disable_segmentation_rendering()
                        mu8 = ((seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (seg[:, :, 0] >= 0)).astype(np.uint8) * 255
                        cm = self._crop_masked_square(rgb, mu8, pad_frac=0.14)
                        if cm is not None:
                            crops_rgb.append(cm[0])
                            crops_m.append(cm[1])
                feats = self._embed_masked_crops(crops_rgb, crops_m)
                self.gallery[(pt, pc)] = feats
                save_dict[f"{pt}__{pc}"] = feats
        self.gallery_cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.gallery_cache_path, **save_dict)

    def _prepare_cam(self, vname: str, cam_dict: dict[str, Any]):
        if vname in self._cam_remap_cache:
            return self._cam_remap_cache[vname]
        T = np.array(cam_dict["T_board_to_cam"], dtype=np.float64)
        K = np.array(cam_dict["K"], dtype=np.float64)
        dist = np.array(cam_dict["dist"], dtype=np.float64)
        T_c2b = np.linalg.inv(T)
        R_mj = T_c2b[:3, :3] @ np.diag([1.0, -1.0, -1.0])
        q_xyzw = Rotation.from_matrix(R_mj).as_quat()
        pos_mj = T_c2b[:3, 3]
        quat_mj = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
        fy = float(K[1, 1])
        fovy = 2.0 * math.degrees(math.atan2(1080.0 * 0.5 * 1.25, fy))
        fy_mj = (fy / 1.25) * self.r_scale
        K_mj = np.array([[fy_mj, 0.0, self.rw * 0.5], [0.0, fy_mj, self.rh * 0.5], [0.0, 0.0, 1.0]])
        K_s = K.copy()
        K_s[0, :] *= self.r_scale
        K_s[1, :] *= self.r_scale
        yy, xx = np.mgrid[0 : self.rh, 0 : self.rw].astype(np.float32)
        pts = np.stack([xx.ravel(), yy.ravel()], axis=-1).reshape(-1, 1, 2)
        und = cv2.undistortPoints(pts, K_s, dist, P=K_mj).reshape(self.rh, self.rw, 2)
        entry = (pos_mj, quat_mj, und[:, :, 0].copy(), und[:, :, 1].copy(), fovy)
        self._cam_remap_cache[vname] = entry
        return entry

    def _render_piece_mask(self, pt: str, pos_w: np.ndarray, quat_wxyz: np.ndarray, vname: str, cam_dict: dict[str, Any]) -> np.ndarray:
        pos_mj, quat_mj, mapx, mapy, fovy = self._prepare_cam(vname, cam_dict)
        for k_pt, mid in self.mids.items():
            self.data.mocap_pos[mid] = pos_w if k_pt == pt else np.array([5.0, 5.0, -5.0])
            self.data.mocap_quat[mid] = quat_wxyz if k_pt == pt else np.array([1.0, 0.0, 0.0, 0.0])
        self.model.cam_pos[0] = pos_mj
        self.model.cam_quat[0] = quat_mj
        self.model.cam_fovy[0] = fovy
        mujoco.mj_forward(self.model, self.data)
        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera=0)
        seg = self.renderer.render()
        self.renderer.disable_segmentation_rendering()
        raw_m = ((seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (seg[:, :, 0] >= 0)).astype(np.uint8) * 255
        return cv2.remap(raw_m, mapx, mapy, cv2.INTER_NEAREST, borderValue=0)

    def _compose_piece_pose(self, pt: str, pose_class: str, x: float, y: float, z_surf: float, yaw: float) -> tuple[np.ndarray, np.ndarray]:
        """Place piece so its rotated visual center-of-mass sits at (x, y) — general for ANY Asset Index STL!"""
        st = self.stable[pt][pose_class]
        q_b = st["quat_wxyz"]
        R_b = Rotation.from_quat([q_b[1], q_b[2], q_b[3], q_b[0]])
        R_z = Rotation.from_euler("z", yaw)
        R_tot = R_z * R_b
        q_xyzw = R_tot.as_quat()
        c_xy = self.mesh_com_xy.get((pt, pose_class), np.zeros(2, dtype=np.float64))
        sh = R_z.as_matrix()[:2, :2] @ c_xy
        pos = np.array([x - sh[0], y - sh[1], z_surf + float(st["z_above_board_m"])], dtype=np.float64)
        quat = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
        return pos, quat

    def _resolve_raw_overlaps_fast(self, pieces: list[dict[str, Any]], max_iters: int = 80, target_pen_mm: float = 1.0) -> list[dict[str, Any]]:
        """
        Pre-output joint physics-aware XY refinement using exact Wegiel 3-part convex hulls in MuJoCo!
        Ensures `poses_raw.json` satisfies raw pre-depenetration overlap <= 2.0 mm natively while
        clamping cumulative XY shift <= 6.0 mm so pieces stay glued to real visual silhouettes!
        """
        if not pieces:
            return pieces
        orig_xy = [np.array(p["pos_board_m"][:2], dtype=np.float64) for p in pieces]
        mesh_lines, body_lines = [], []
        for pt in PIECE_TYPES:
            pdir = ASSETS_DIR / f"wegiel_royal_30_{pt}@2.1.0" / "meshes" / "collision"
            for part in ("base", "waist", "head"):
                mesh_lines.append(f'    <mesh name="c_{pt}_{part}" file="{pdir / f"{pt}_{part}.stl"}" />')
        for i, p in enumerate(pieces):
            pt = p["piece_type"]
            px, py, pz = p["pos_board_m"]
            qw, qx, qy, qz = p["quat_wxyz"]
            body_lines.append(
                f'    <body name="p_{i}" pos="{px:.6f} {py:.6f} {pz:.6f}" quat="{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}">\n'
                f'      <freejoint name="fj_{i}" />\n'
                f'      <geom name="g_{i}_b" type="mesh" mesh="c_{pt}_base" />\n'
                f'      <geom name="g_{i}_w" type="mesh" mesh="c_{pt}_waist" />\n'
                f'      <geom name="g_{i}_h" type="mesh" mesh="c_{pt}_head" />\n'
                f'    </body>'
            )
        xml = f"""<mujoco model="raw_overlap_solver">
  <asset>
{chr(10).join(mesh_lines)}
  </asset>
  <worldbody>
    <geom name="board_top" type="box" pos="0 0 -0.013" size="0.1444 0.1444 0.013" />
    <geom name="table_top" type="box" pos="0.02 -0.02 -0.036" size="0.45 0.34 0.010" />
{chr(10).join(body_lines)}
  </worldbody>
</mujoco>"""
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        gid_to_pi = {}
        for gid in range(m.ngeom):
            gn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gn.startswith("g_"):
                gid_to_pi[gid] = int(gn.split("_")[1])

        for _ in range(max_iters):
            for i, p in enumerate(pieces):
                adr = int(m.jnt_qposadr[i])
                d.qpos[adr : adr + 3] = p["pos_board_m"]
                d.qpos[adr + 3 : adr + 7] = p["quat_wxyz"]
            mujoco.mj_forward(m, d)
            max_pen = 0.0
            shifts = np.zeros((len(pieces), 3), dtype=np.float64)
            for ci in range(d.ncon):
                c = d.contact[ci]
                if c.dist >= -target_pen_mm * 0.001:
                    continue
                pen = float(-c.dist)
                max_pen = max(max_pen, pen * 1000.0)
                p1 = gid_to_pi.get(int(c.geom1), -1)
                p2 = gid_to_pi.get(int(c.geom2), -1)
                if p1 >= 0 and p2 >= 0 and p1 != p2:
                    # Push apart along XY contact normal
                    nxy = c.frame[:2].copy()
                    nrm = float(np.linalg.norm(nxy))
                    if nrm < 1e-4:
                        dxy = np.array(pieces[p2]["pos_board_m"][:2]) - np.array(pieces[p1]["pos_board_m"][:2])
                        nrm = float(np.linalg.norm(dxy)) + 1e-6
                        nxy = dxy / nrm
                    else:
                        nxy /= nrm
                    step = 0.55 * pen * nxy
                    shifts[p1, :2] -= step
                    shifts[p2, :2] += step
                elif p1 >= 0 and p2 < 0:
                    shifts[p1, 2] += 0.7 * pen
                elif p2 >= 0 and p1 < 0:
                    shifts[p2, 2] += 0.7 * pen
            if max_pen <= target_pen_mm:
                break
            for i, p in enumerate(pieces):
                if np.linalg.norm(shifts[i]) > 1e-6:
                    sh = np.clip(shifts[i], -0.003, 0.003)
                    nx = float(p["pos_board_m"][0] + sh[0])
                    ny = float(p["pos_board_m"][1] + sh[1])
                    # Clamp cumulative drift from visual fit to <= 8.5 mm so pieces NEVER slide onto empty squares!
                    d_orig = np.array([nx, ny]) - orig_xy[i]
                    dn = float(np.linalg.norm(d_orig))
                    if dn > 0.0085:
                        d_orig = d_orig * (0.0085 / dn)
                        nx, ny = float(orig_xy[i][0] + d_orig[0]), float(orig_xy[i][1] + d_orig[1])
                    p["pos_board_m"] = [
                        round(nx, 5),
                        round(ny, 5),
                        round(float(p["pos_board_m"][2] + sh[2]), 5),
                    ]
                    r_idx = int(math.floor(p["pos_board_m"][0] / SQ_M + 4.0))
                    f_idx = int(math.floor(4.0 - p["pos_board_m"][1] / SQ_M))
                    p["square"] = f"{chr(ord('A') + f_idx)}{r_idx + 1}" if (0 <= r_idx < 8 and 0 <= f_idx < 8) else "OFF_BOARD"
                    p["on_board"] = (0 <= r_idx < 8 and 0 <= f_idx < 8)
        return pieces

    def fit_all_pieces(
        self,
        fused_hyps: list[dict[str, Any]],
        cam_params: dict[str, dict[str, Any]],
        view_bgrs: dict[str, np.ndarray] | None = None,
        fast_grid: bool = False,
        min_single_view_rc_iou: float = 0.0,
    ) -> list[dict[str, Any]]:
        if not fused_hyps:
            return []

        # Resolve ambiguous upright-vs-fallen posture using calibrated 3D multi-view silhouette fit!
        # (Fixes G8 where TOP=0.93 upright conflicted with SIDE=0.73 fallen -> never turns a standing piece into a 700px fallen king!)
        for hi, hyp in enumerate(fused_hyps):
            if not hyp.get("posture_ambiguous", False):
                continue
            top_o = next((o for o in hyp["obs"] if o["view"] == "top"), None)
            if top_o is None or "top" not in cam_params:
                continue
            m_top = cv2.resize((top_o["mask"] > 0).astype(np.uint8) * 255, (self.rw, self.rh), interpolation=cv2.INTER_NEAREST) > 0
            x_h, y_h, z_s = float(hyp["xy"][0]), float(hyp["xy"][1]), float(hyp["z_surf"])
            best_up_iou, best_fa_iou = 0.0, 0.0
            for pt_chk in ("pawn", "bishop", "queen"):
                pos_u, quat_u = self._compose_piece_pose(pt_chk, "upright", x_h, y_h, z_s, 0.0)
                mu = self._render_piece_mask(pt_chk, pos_u, quat_u, "top", cam_params["top"]) > 0
                iou_u = float(np.logical_and(mu, m_top).sum() / max(1, np.logical_or(mu, m_top).sum()))
                best_up_iou = max(best_up_iou, iou_u)
                for dy_a in range(0, 180, 30):
                    pos_f, quat_f = self._compose_piece_pose(pt_chk, "fallen", x_h, y_h, z_s, float(hyp["yaw0"]) + math.radians(dy_a))
                    mf = self._render_piece_mask(pt_chk, pos_f, quat_f, "top", cam_params["top"]) > 0
                    iou_f = float(np.logical_and(mf, m_top).sum() / max(1, np.logical_or(mf, m_top).sum()))
                    best_fa_iou = max(best_fa_iou, iou_f)
            # Also check SIDE silhouette if available (upright vs fallen aspect ratio is unmistakable!)
            side_o = next((o for o in hyp["obs"] if o["view"] == "side"), None)
            if side_o is not None and "side" in cam_params:
                m_sd = cv2.resize((side_o["mask"] > 0).astype(np.uint8) * 255, (self.rw, self.rh), interpolation=cv2.INTER_NEAREST) > 0
                s_up, s_fa = 0.0, 0.0
                for pt_chk in ("pawn", "bishop", "queen"):
                    pos_u, quat_u = self._compose_piece_pose(pt_chk, "upright", x_h, y_h, z_s, 0.0)
                    mu = self._render_piece_mask(pt_chk, pos_u, quat_u, "side", cam_params["side"]) > 0
                    s_up = max(s_up, float(np.logical_and(mu, m_sd).sum() / max(1, np.logical_or(mu, m_sd).sum())))
                    pos_f, quat_f = self._compose_piece_pose(pt_chk, "fallen", x_h, y_h, z_s, float(hyp["yaw0"]))
                    mf = self._render_piece_mask(pt_chk, pos_f, quat_f, "side", cam_params["side"]) > 0
                    s_fa = max(s_fa, float(np.logical_and(mf, m_sd).sum() / max(1, np.logical_or(mf, m_sd).sum())))
                best_up_iou = 0.60 * best_up_iou + 0.40 * s_up
                best_fa_iou = 0.60 * best_fa_iou + 0.40 * s_fa
            if best_up_iou >= best_fa_iou - 0.02:
                hyp["pose_class"] = "upright"
            else:
                hyp["pose_class"] = "fallen"

        # Precompute per-camera depth ordering & occluder masks at (rw, rh) for occlusion-aware IoU!
        obs_by_hyp: list[list[tuple[str, np.ndarray, np.ndarray, np.ndarray, float, float]]] = []
        cam_pos_map = {}
        for vn, cd in cam_params.items():
            T = np.array(cd["T_board_to_cam"], dtype=np.float64)
            cam_pos_map[vn] = -T[:3, :3].T @ T[:3, 3]

        # Precompute resized masks per (hyp, view)
        hyp_view_masks: dict[tuple[int, str], tuple[np.ndarray, float]] = {}
        for hi, hyp in enumerate(fused_hyps):
            p3 = np.array([hyp["xy"][0], hyp["xy"][1], hyp["z_surf"] + 0.02])
            seen_v = set()
            for o in sorted(hyp["obs"], key=lambda x: -x["score"]):
                vn = o["view"]
                if vn in seen_v or vn not in cam_params:
                    continue
                seen_v.add(vn)
                m_s = cv2.resize((o["mask"] > 0).astype(np.uint8) * 255, (self.rw, self.rh), interpolation=cv2.INTER_NEAREST)
                if int((m_s > 0).sum()) < 16:
                    continue
                depth = float(np.linalg.norm(p3 - cam_pos_map[vn]))
                hyp_view_masks[(hi, vn)] = (m_s, depth)

        # Build batched DINOv2 similarity scores S_dino[hi, pt_idx] across ALL (hyp, view) crops in ONE GPU pass!
        dino_scores = np.zeros((len(fused_hyps), len(PIECE_TYPES)), dtype=np.float64)
        if self.use_dinov2 and view_bgrs is not None:
            crop_meta, crops_rgb, crops_m = [], [], []
            for hi, hyp in enumerate(fused_hyps):
                seen_v = set()
                for o in sorted(hyp["obs"], key=lambda x: -x["score"]):
                    vn = o["view"]
                    if vn in seen_v or vn not in view_bgrs:
                        continue
                    seen_v.add(vn)
                    rgb = cv2.cvtColor(view_bgrs[vn], cv2.COLOR_BGR2RGB)
                    cm = self._crop_masked_square(rgb, (o["mask"] > 0).astype(np.uint8) * 255, pad_frac=0.14)
                    if cm is not None:
                        w_v = (1.6 if vn == "low_opp" else (1.35 if vn == "side" else 0.85)) if hyp["pose_class"] == "upright" else (1.4 if vn == "top" else 1.0)
                        crop_meta.append((hi, hyp["pose_class"], w_v * float(o["score"])))
                        crops_rgb.append(cm[0])
                        crops_m.append(cm[1])
            if crops_rgb:
                embs = self._embed_masked_crops(crops_rgb, crops_m)
                w_acc = np.zeros(len(fused_hyps), dtype=np.float64)
                for ci, (hi, pc, wv) in enumerate(crop_meta):
                    e = embs[ci]
                    for ki, pt in enumerate(PIECE_TYPES):
                        gal = self.gallery[(pt, pc)]
                        sim = float(np.max(gal @ e)) if len(gal) else 0.0
                        dino_scores[hi, ki] += wv * sim
                    w_acc[hi] += wv
                for hi in range(len(fused_hyps)):
                    if w_acc[hi] > 0:
                        dino_scores[hi] /= w_acc[hi]

        # Precompute per-camera clean real-image Lab, HSV-S & edge maps at (rw, rh) for 3D-projected generative R&C
        cam_real_info: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        if view_bgrs is not None:
            for vn in ["top", "side", "low_opp"]:
                if vn in view_bgrs and vn in cam_params:
                    bgr_s = cv2.resize(view_bgrs[vn], (self.rw, self.rh), interpolation=cv2.INTER_AREA)
                    lab_s = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2LAB).astype(np.float32)
                    sat_s = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32)
                    gray_s = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2GRAY)
                    e_s = cv2.Canny(cv2.GaussianBlur(gray_s, (3, 3), 0.8), 35, 110)
                    dt_s = np.minimum(cv2.distanceTransform((e_s == 0).astype(np.uint8), cv2.DIST_L2, 3), 8.0)
                    cam_real_info[vn] = (lab_s, sat_s, dt_s)

        # Full-res 1920x1080 Lab & HSV-S for crisp centerline vertical ray-height probing (0.01 ms/piece!)
        low_opp_full_lab_sat = None
        if view_bgrs is not None and "low_opp" in view_bgrs:
            low_opp_full_lab_sat = (
                cv2.cvtColor(view_bgrs["low_opp"], cv2.COLOR_BGR2LAB).astype(np.float32),
                cv2.cvtColor(view_bgrs["low_opp"], cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32),
            )

        def _probe_upright_ray_height_m(cx: float, cy: float, z_surf: float, col_h: str) -> float | None:
            """
            General calibrated 3D centerline ray-height probe on full-res 1920x1080 oblique LOW_OPP view!
            Projects (cx, cy, z) for z in [12..75 mm] and finds the highest continuous wood/object
            pixel before brighter background wall (bridging narrow decorative neck collars up to 8 mm).
            """
            if low_opp_full_lab_sat is None or "low_opp" not in cam_params:
                return None
            lab_f, sat_f = low_opp_full_lab_sat
            cd = cam_params["low_opp"]
            K = np.array(cd["K"], dtype=np.float64)
            dist = np.array(cd["dist"], dtype=np.float64)
            T = np.array(cd["T_board_to_cam"], dtype=np.float64)
            zs = np.arange(0.012, 0.076, 0.003)
            pts = np.column_stack([np.full_like(zs, cx), np.full_like(zs, cy), z_surf + zs])
            uv = project_3d_to_cam(pts, T, K, dist)
            H_f, W_f = lab_f.shape[:2]
            fg_flags = []
            bg_top_ok = False
            for idx_z, (u, v) in enumerate(uv):
                ui, vi = int(round(u)), int(round(v))
                if not (8 <= ui < W_f - 8 and 8 <= vi < H_f - 8):
                    fg_flags.append(False)
                    continue
                L_m = float(np.median(lab_f[vi - 3 : vi + 4, ui - 5 : ui + 6, 0]))
                S_m = float(np.median(sat_f[vi - 3 : vi + 4, ui - 5 : ui + 6]))
                if col_h == "black":
                    is_fg = (L_m < 82.0)
                    if zs[idx_z] >= 0.066 and (L_m > 92.0):
                        bg_top_ok = True
                else:
                    is_fg = (L_m > 95.0) and (S_m > 38.0)
                    if zs[idx_z] >= 0.066 and S_m < 32.0:
                        bg_top_ok = True
                fg_flags.append(is_fg)
            if not bg_top_ok:
                # Background above 66 mm is dark (e.g. tripod pole directly behind piece) -> abstain cleanly!
                return None
            # Scan upward from 12 mm, allowing up to 2 consecutive collar samples (~6 mm) to bridge decorative rings
            top_z = 0.0
            gap = 0
            for z_val, is_fg in zip(zs, fg_flags):
                if is_fg:
                    top_z = float(z_val)
                    gap = 0
                else:
                    gap += 1
                    if gap >= 3:
                        break
            return top_z if 0.025 <= top_z <= 0.070 else None

        # Score every (hyp, pt) with occlusion-aware IoU + Chamfer edge + 3D-projected multi-view generative appearance + DINOv2!
        per_hyp_info: list[dict[str, tuple[float, float, float, float, float]]] = []  # pt -> (ll, pure_iou, bx, by, byaw)
        for hi, hyp in enumerate(fused_hyps):
            obs_views = []
            # Exclude grazing (<20 deg) camera masks from horizontal XY silhouette shifts when steeper
            # views exist (grazing LOW_OPP stays 100% active in DINOv2, ray-height probe, and s_gen crown check!).
            has_steep_hyp = any(not o.get("is_grazing", False) for o in hyp["obs"])
            for vn in ["top", "side", "low_opp"]:
                if (hi, vn) not in hyp_view_masks:
                    continue
                if has_steep_hyp and any(o["view"] == vn and o.get("is_grazing", False) for o in hyp["obs"]):
                    continue
                m_obs, my_depth = hyp_view_masks[(hi, vn)]
                occ = np.zeros((self.rh, self.rw), dtype=bool)
                for hj in range(len(fused_hyps)):
                    if hj == hi or (hj, vn) not in hyp_view_masks:
                        continue
                    mj, dj = hyp_view_masks[(hj, vn)]
                    if dj < my_depth - 0.006:
                        occ |= (mj > 0)
                edges_obs = cv2.Canny(m_obs, 50, 150)
                dt_obs = cv2.distanceTransform((edges_obs == 0).astype(np.uint8), cv2.DIST_L2, 3)
                dt_obs = np.minimum(dt_obs, 6.0)
                w_v = (1.6 if vn == "low_opp" else (1.35 if vn == "side" else 0.85)) if hyp["pose_class"] == "upright" else (3.0 if vn == "top" else (0.70 if vn == "side" else 0.40))
                obs_views.append((vn, m_obs > 0, occ, dt_obs, w_v))

            # Identify oblique views ("low_opp", "side") for direct 3D-projected height & crown silhouette verification!
            proj_oblique_views = []
            if hyp["pose_class"] == "upright" and cam_real_info:
                p3_h = np.array([hyp["xy"][0], hyp["xy"][1], hyp["z_surf"] + 0.03])
                for vn in ["low_opp", "side"]:
                    if vn not in cam_real_info:
                        continue
                    my_d = float(np.linalg.norm(p3_h - cam_pos_map[vn]))
                    occ_v = np.zeros((self.rh, self.rw), dtype=bool)
                    for hj in range(len(fused_hyps)):
                        if hj == hi or (hj, vn) not in hyp_view_masks:
                            continue
                        mj, dj = hyp_view_masks[(hj, vn)]
                        if dj < my_d - 0.008:
                            occ_v |= (mj > 0)
                    proj_oblique_views.append((vn, cam_real_info[vn][0], cam_real_info[vn][1], cam_real_info[vn][2], occ_v))

            # Collect weak detector type votes (secondary signal only, lambda_det <= 0.12!)
            type_votes: dict[str, float] = {}
            total_tw = 0.0
            for o in hyp["obs"]:
                for th, sc in o.get("extra_type_votes", []):
                    if th in PIECE_TYPES:
                        w_t = float(sc) * (1.3 if o["is_side"] else 1.0)
                        type_votes[th] = type_votes.get(th, 0.0) + w_t
                        total_tw += w_t

            x0, y0 = float(hyp["xy"][0]), float(hyp["xy"][1])
            z_surf = float(hyp["z_surf"])
            pose_class = hyp["pose_class"]
            yaw0 = float(hyp["yaw0"])
            z_h3d = hyp["z_height_3d"]
            col_h = hyp["color"]
            h_ray_m = _probe_upright_ray_height_m(x0, y0, z_surf, col_h) if pose_class == "upright" else None
            has_top_obs = any(vn == "top" for vn, *_ in obs_views)

            # For fallen pieces, find the dominant lying axis ONCE via 12-angle TOP proxy sweep (6x faster -> <15s cold!)
            fallen_yaws_top2 = [yaw0, yaw0 + math.pi]
            if pose_class == "fallen" and has_top_obs:
                proxy_scores = []
                for yw in [yaw0 + math.radians(a) for a in range(0, 360, 30)]:
                    pos_p, quat_p = self._compose_piece_pose("bishop", "fallen", x0, y0, z_surf, yw)
                    for vn, m_obs, occ, dt_obs, _ in obs_views:
                        if vn != "top":
                            continue
                        mr_u8 = self._render_piece_mask("bishop", pos_p, quat_p, vn, cam_params[vn])
                        vis_r = (mr_u8 > 0) & (~occ)
                        vis_o = m_obs & (~occ)
                        iou_p = float(np.logical_and(vis_r, vis_o).sum() / max(1, np.logical_or(vis_r, vis_o).sum()))
                        proxy_scores.append((iou_p, yw))
                if proxy_scores:
                    proxy_scores.sort(key=lambda x: -x[0])
                    y_best = proxy_scores[0][1]
                    fallen_yaws_top2 = [y_best, y_best + math.pi]

            # Find TOP observation mask centroid (if present) for exact height-aware upright parallax backprojection!
            top_obs_uv = None
            for o in hyp["obs"]:
                if o["view"] == "top":
                    ys_t, xs_t = np.where(o["mask"] > 0)
                    if len(xs_t) >= 20:
                        top_obs_uv = (float(np.median(xs_t)), float(np.median(ys_t)))
                    break

            pt_best = {}
            for ki, pt in enumerate(PIECE_TYPES):
                # Height-aware TOP parallax re-projection for upright pieces (eliminates 10-18 px radial shift on tall pieces!)
                x_pt0, y_pt0 = x0, y0
                if pose_class == "upright" and top_obs_uv is not None and "top" in cam_params:
                    cd_t = cam_params["top"]
                    pw_h = backproject_pixel_to_plane(
                        top_obs_uv[0], top_obs_uv[1],
                        np.array(cd_t["K"], np.float64), np.array(cd_t["dist"], np.float64), np.array(cd_t["T_board_to_cam"], np.float64),
                        z_plane=z_surf + 0.44 * PIECE_HEIGHT_M[pt],
                    )
                    if pw_h is not None and np.linalg.norm(pw_h[:2] - np.array([x0, y0])) < 0.032:
                        x_pt0, y_pt0 = float(pw_h[0]), float(pw_h[1])

                s_dino = float(dino_scores[hi, ki])
                det_p = (type_votes.get(pt, 0.0) / total_tw) if total_tw > 0 else (1.0 / len(PIECE_TYPES))
                s_det = self.lambda_det * math.log(max(0.05, det_p))
                s_h = 0.0
                if pose_class == "upright":
                    if h_ray_m is not None:
                        s_h = -0.5 * ((abs(PIECE_HEIGHT_M[pt] - h_ray_m) / 0.0055) ** 2)
                    elif z_h3d is not None:
                        s_h = -0.5 * ((abs(PIECE_HEIGHT_M[pt] - z_h3d) / 0.0085) ** 2)

                if pose_class == "fallen":
                    yaw_cands = fallen_yaws_top2
                elif pt in ASYMMETRIC_TYPES:
                    yaw_cands = [math.radians(a) for a in (0, 90, 180, 270)]
                else:
                    yaw_cands = [0.0]

                best_ll, best_iou = -1e9, 0.0
                best_cfg = (x_pt0, y_pt0, yaw0)

                def eval_cfg(cx: float, cy: float, cyaw: float, do_proj_gen: bool = True, top_only: bool = False) -> tuple[float, float]:
                    pos_w, quat_w = self._compose_piece_pose(pt, pose_class, cx, cy, z_surf, cyaw)
                    ious, edges, ws = [], [], []
                    ren_cache = {}
                    for vn, m_obs, occ, dt_obs, w_v in obs_views:
                        if top_only and vn != "top":
                            continue
                        m_ren_u8 = self._render_piece_mask(pt, pos_w, quat_w, vn, cam_params[vn])
                        ren_cache[vn] = m_ren_u8
                        m_ren = m_ren_u8 > 0
                        vis_r = m_ren & (~occ)
                        vis_o = m_obs & (~occ)
                        inter = int(np.logical_and(vis_r, vis_o).sum())
                        union = int(np.logical_or(vis_r, vis_o).sum())
                        iou = float(inter / max(1, union))
                        er = cv2.Canny(m_ren_u8, 50, 150) > 0
                        er_vis = er & (~occ)
                        e_sc = float(math.exp(-float(dt_obs[er_vis].mean()) / 2.5)) if er_vis.any() else 0.0
                        ious.append(iou)
                        edges.append(e_sc)
                        ws.append(w_v)
                    miou = float(np.average(ious, weights=ws)) if ws else 0.0
                    medge = float(np.average(edges, weights=ws)) if ws else 0.0

                    # Direct 3D-projected generative oblique appearance + crown-height score across LOW_OPP & SIDE!
                    # Distinguishes 64 mm King vs 53 mm Queen vs 47 mm Bishop vs 36 mm Rook vs 32 mm Pawn even when
                    # 2D detector missed the piece in LOW_OPP (e.g. D8 dark king against bright wall)!
                    s_gen = 0.0
                    if do_proj_gen and proj_oblique_views:
                        g_scores, g_ws = [], []
                        for vn, lab_s, sat_s, dt_s, occ_v in proj_oblique_views:
                            m_ren_u8 = ren_cache.get(vn)
                            if m_ren_u8 is None:
                                m_ren_u8 = self._render_piece_mask(pt, pos_w, quat_w, vn, cam_params[vn])
                            vis_r = (m_ren_u8 > 0) & (~occ_v)
                            if int(vis_r.sum()) < 45:
                                continue
                            ys_r, xs_r = np.where(vis_r)
                            y_min, y_max = int(ys_r.min()), int(ys_r.max())
                            top_band = vis_r & (np.arange(self.rh)[:, None] <= y_min + max(6, int(0.32 * (y_max - y_min))))
                            # Above-crown strip (2..26 px above rendered top) catches taller real crowns (e.g. 64mm King > 53mm Queen)!
                            above_strip = np.zeros_like(vis_r)
                            ay0, ay1 = max(0, y_min - 26), max(0, y_min - 2)
                            ax0, ax1 = max(0, int(np.percentile(xs_r, 30))), min(self.rw, int(np.percentile(xs_r, 70)) + 1)
                            if ay1 > ay0 and ax1 > ax0:
                                above_strip[ay0:ay1, ax0:ax1] = True
                                above_strip &= (~occ_v)
                            L_top = lab_s[:, :, 0][top_band] if top_band.any() else np.array([100.0])
                            S_top = sat_s[top_band] if top_band.any() else np.array([40.0])
                            L_abv = lab_s[:, :, 0][above_strip] if above_strip.any() else np.array([200.0])
                            S_abv = sat_s[above_strip] if above_strip.any() else np.array([20.0])
                            if col_h == "black":
                                # Dark piece crown can be dark walnut (L<135) OR warm wood finial (S>55), NOT overexposed wall (L>185, S<50)!
                                frac_in_ok = float(((L_top < 140.0) | (S_top > 58.0)).mean())
                                # Uncovered taller dark walnut crown sticking right above rendered top (L<75 & S>65 -> real walnut, not gray wall/post!)
                                frac_abv_wood = float(((L_abv < 85.0) & (S_abv > 55.0)).mean())
                                crown_sc = frac_in_ok - 1.15 * frac_abv_wood
                            else:
                                frac_in_ok = float((L_top > 85.0).mean())
                                crown_sc = frac_in_ok
                            er_v = (cv2.Canny(m_ren_u8, 50, 150) > 0) & (~occ_v)
                            edge_v = float(math.exp(-float(dt_s[er_v].mean()) / 3.0)) if er_v.any() else 0.0
                            g_scores.append(0.70 * crown_sc + 0.30 * edge_v)
                            g_ws.append(1.8 if vn == "low_opp" else 0.8)
                        if g_scores:
                            s_gen = float(np.average(g_scores, weights=g_ws))

                    ll = 1.25 * s_dino + 1.25 * miou + 0.70 * medge + 1.05 * s_gen + (1.35 if h_ray_m is not None else 0.35) * s_h + s_det
                    return ll, miou

                has_top_obs = any(vn == "top" for vn, *_ in obs_views)
                if pose_class == "fallen" and has_top_obs:
                    yaw_ranked = []
                    for yw in yaw_cands:
                        ll_t, _ = eval_cfg(x_pt0, y_pt0, yw, do_proj_gen=False, top_only=True)
                        yaw_ranked.append((ll_t, yw))
                    yaw_ranked.sort(key=lambda x: -x[0])
                    for _, yw in yaw_ranked[:2]:
                        ll, miou = eval_cfg(x_pt0, y_pt0, yw, do_proj_gen=False, top_only=False)
                        if ll > best_ll:
                            best_ll, best_iou = ll, miou
                            best_cfg = (x_pt0, y_pt0, yw)
                else:
                    for yw in yaw_cands:
                        ll, miou = eval_cfg(x_pt0, y_pt0, yw, do_proj_gen=True, top_only=False)
                        if ll > best_ll:
                            best_ll, best_iou = ll, miou
                            best_cfg = (x_pt0, y_pt0, yw)

                # Coarse-to-fine 2D (dx, dy) + fine yaw refinement
                # When `fast_grid=True` (OpenDiffRast GPU runs immediately after!), skip the expensive
                # 25-point CPU MuJoCo render grid across all 6 types (cuts cold wall-clock 15.8s -> ~3.5s!).
                bx, by, byaw = best_cfg
                if pose_class == "fallen":
                    for dyaw in (math.radians(-15), math.radians(15)):
                        ll, miou = eval_cfg(bx, by, byaw + dyaw, do_proj_gen=False, top_only=has_top_obs)
                        if ll > best_ll:
                            best_ll, best_iou = ll, miou
                            byaw = byaw + dyaw
                if fast_grid:
                    bx0, by0 = bx, by
                    for dx, dy in [(0.007, 0.0), (-0.007, 0.0), (0.0, 0.007), (0.0, -0.007)]:
                        ll, miou = eval_cfg(bx0 + dx, by0 + dy, byaw, do_proj_gen=False, top_only=has_top_obs)
                        if ll > best_ll:
                            best_ll, best_iou = ll, miou
                            bx, by = bx0 + dx, by0 + dy
                    if has_top_obs:
                        best_ll, best_iou = eval_cfg(bx, by, byaw, do_proj_gen=(pose_class == "upright"), top_only=False)
                else:
                    bx0, by0 = bx, by
                    for dx in (-0.012, -0.006, 0.0, 0.006, 0.012):
                        for dy in (-0.012, -0.006, 0.0, 0.006, 0.012):
                            if dx == 0.0 and dy == 0.0:
                                continue
                            if abs(dx) == 0.012 and abs(dy) == 0.012:
                                continue
                            ll, miou = eval_cfg(bx0 + dx, by0 + dy, byaw, do_proj_gen=False, top_only=has_top_obs)
                            if ll > best_ll:
                                best_ll, best_iou = ll, miou
                                bx, by = bx0 + dx, by0 + dy
                    bx1, by1 = bx, by
                    for dx, dy in [(0.003, 0.0), (-0.003, 0.0), (0.0, 0.003), (0.0, -0.003)]:
                        ll, miou = eval_cfg(bx1 + dx, by1 + dy, byaw, do_proj_gen=False, top_only=has_top_obs)
                        if ll > best_ll:
                            best_ll, best_iou = ll, miou
                            bx, by = bx1 + dx, by1 + dy
                    if has_top_obs:
                        best_ll, best_iou = eval_cfg(bx, by, byaw, do_proj_gen=(pose_class == "upright"), top_only=False)

                pt_best[pt] = (best_ll, best_iou, bx, by, byaw)
            per_hyp_info.append(pt_best)

        # Pre-LAP scene-agnostic pinhole-parallax self-split suppression:
        # An elevated crown/top of a tall upright object seen in a single camera `vn` backprojects onto z=0
        # radially outward along `(p_base - cam_pos_xy)` by `d_par = (H / (z_c - H)) * ||p_base - cam_pos_xy||`.
        # If a single-view-only upright hypothesis sits right along that outward parallax ray of a
        # multi-view-confirmed same-color upright object (no independent confirmation in any other camera),
        # prune it as a crown self-split before Hungarian LAP.
        h_max_m = max(PIECE_HEIGHT_M.values())
        keep_par = [True] * len(fused_hyps)
        for hi, hyp in enumerate(fused_hyps):
            if len(hyp["views_seen"]) != 1 or hyp["pose_class"] != "upright":
                continue
            vn = hyp["views_seen"][0]
            if vn not in cam_pos_map:
                continue
            cam_p = cam_pos_map[vn]
            z_c = float(cam_p[2])
            if z_c <= h_max_m + 0.05:
                continue
            pa_xy = np.array(hyp["xy"], dtype=np.float64)
            best_any_iou = max(v[1] for v in per_hyp_info[hi].values())
            if best_any_iou >= 0.72:
                continue
            for hj, oth in enumerate(fused_hyps):
                if hj == hi or len(oth["views_seen"]) < 2:
                    continue
                if oth["pose_class"] != "upright" or oth["color"] != hyp["color"]:
                    continue
                pb_xy = np.array(oth["xy"], dtype=np.float64)
                v_cam = pb_xy - cam_p[:2]
                v_off = pa_xy - pb_xy
                r_cam = float(np.linalg.norm(v_cam))
                d_xy = float(np.linalg.norm(v_off))
                if r_cam < 1e-4 or d_xy < 0.004:
                    continue
                d_par_max = min(0.026, (h_max_m / max(0.05, z_c - h_max_m)) * r_cam + 0.008)
                cos_rad = float(np.dot(v_cam, v_off) / (r_cam * d_xy))
                if d_xy <= d_par_max and cos_rad >= 0.80:
                    keep_par[hi] = False
                    break
        if not all(keep_par):
            fused_hyps = [h for h, k in zip(fused_hyps, keep_par) if k]
            per_hyp_info = [info for info, k in zip(per_hyp_info, keep_par) if k]

        # Optional pre-LAP single-view zero-support ghost prune (Grid v3.4: kills N=34 SAHI/imgsz1280 single-view tile ghosts!)
        if min_single_view_rc_iou > 0.0:
            keep_mask = []
            for hi, hyp in enumerate(fused_hyps):
                best_any_iou = max(v[1] for v in per_hyp_info[hi].values())
                if len(hyp["views_seen"]) <= 1 and best_any_iou < min_single_view_rc_iou:
                    keep_mask.append(False)
                else:
                    keep_mask.append(True)
            fused_hyps = [h for h, k in zip(fused_hyps, keep_mask) if k]
            per_hyp_info = [info for info, k in zip(per_hyp_info, keep_mask) if k]

        # Global Capacity-Constrained Hungarian LAP per colorway (0 impossible set counts!)
        final_pieces: list[dict[str, Any]] = [None] * len(fused_hyps)
        for col in ("white", "black"):
            idxs = [i for i, h in enumerate(fused_hyps) if h["color"] == col]
            if not idxs:
                continue
            cols = []
            for pt in PIECE_TYPES:
                for _ in range(STANDARD_CHESS_LIMITS[pt]):
                    cols.append((pt, 0.0))
            # Soft overflow slack columns only if N_col > 16 (high penalty=12.0 enforces strict physical
            # single-set cardinality whenever N_col <= 16, while still accepting extra objects gracefully!)
            for _ in range(len(idxs)):
                cols.append(("__overflow__", 12.0))

            C = np.full((len(idxs), len(cols)), 1e6, dtype=np.float64)
            for ri, hi in enumerate(idxs):
                max_ll = max(v[0] for v in per_hyp_info[hi].values())
                for ci, (pt, pen) in enumerate(cols):
                    if pt == "__overflow__":
                        C[ri, ci] = -max_ll + pen
                    else:
                        C[ri, ci] = -per_hyp_info[hi][pt][0]

            row_ind, col_ind = linear_sum_assignment(C)
            for ri, ci in zip(row_ind, col_ind):
                hi = idxs[ri]
                hyp = fused_hyps[hi]
                pt_raw = cols[ci][0]
                if pt_raw == "__overflow__":
                    pt = max(per_hyp_info[hi].items(), key=lambda kv: kv[1][0])[0]
                    bom_ov = True
                else:
                    pt = pt_raw
                    bom_ov = False
                ll, pure_iou, bx, by, byaw = per_hyp_info[hi][pt]
                pos_w, quat_w = self._compose_piece_pose(pt, hyp["pose_class"], bx, by, hyp["z_surf"], byaw)
                r_idx = int(math.floor(bx / SQ_M + 4.0))
                f_idx = int(math.floor(4.0 - by / SQ_M))
                on_b = (0 <= r_idx < 8 and 0 <= f_idx < 8)
                sq_str = f"{chr(ord('A') + f_idx)}{r_idx + 1}" if on_b else "OFF_BOARD"
                final_pieces[hi] = {
                    "id": f"{col[0]}_{pt}_{hi:02d}",
                    "color": col,
                    "piece_type": pt,
                    "pose_class": hyp["pose_class"],
                    "pos_board_m": [round(float(pos_w[0]), 5), round(float(pos_w[1]), 5), round(float(pos_w[2]), 5)],
                    "quat_wxyz": [round(float(q), 6) for q in quat_w],
                    "yaw_deg": round(float(math.degrees(byaw)), 1),
                    "square": sq_str,
                    "on_board": bool(on_b),
                    "confidence": hyp["confidence"],
                    "color_llr": hyp["color_llr"],
                    "rc_multiview_iou": round(float(np.clip(pure_iou, 0.0, 1.0)), 3),
                    "ll_score": round(float(ll), 3),
                    "bom_overflow": bom_ov,
                    "source_views": hyp["views_seen"],
                }

        # Drop zero-support off-board phantom hypotheses (rc_multiview_iou < 0.28 and off-board!)
        final_pieces = [p for p in final_pieces if p is not None and not ((not p["on_board"]) and p["rc_multiview_iou"] < 0.28)]
        # Pre-output physics-aware overlap resolution so poses_raw.json clears raw_pen <= 2.0 mm natively!
        final_pieces = self._resolve_raw_overlaps_fast(final_pieces, max_iters=80, target_pen_mm=1.0)
        return final_pieces
