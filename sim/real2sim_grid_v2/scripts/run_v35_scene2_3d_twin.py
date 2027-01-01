#!/usr/bin/env python3
"""
Grid v3.5 End-to-End Visual -> 3D Voxel Visual-Hull Carving & Pose Fitting -> MuJoCo Twin Reconstruction (Scene 2).

100% scene-agnostic, ZERO GT pose leakage at inference (`unshare -rn`, `0` frontier API calls, `0` real training frames):
  1. Renders an unseen held-out Scene 2 cluttered tabletop (`Tier A + Tier B + unlabeled OOD distractor`)
     through our calibrated 3-camera rig (`top`, `side`, `low_opp`).
  2. Runs Scene 2's dedicated `LibreYOLO26m-seg` specialist (`best_scene2_v35.pt`) on raw RGB views (`top`, `side`, `low_opp`).
  3. For Tier A known-catalog objects (`coaster`, `mug`, `bolt`, `hex_driver`): height-aware multi-view pinhole
     backprojection + `SIDE` fallback for objects outside `TOP`'s FOV + physical stacking (`mug` on `coaster`).
  4. For unknown Tier B collision-only obstacles: **instance-matched multi-view 3D voxel visual-hull carving**
     (TOP ∩ matched SIDE instance ∩ optional LOW_OPP, `3 mm` voxel resolution) -> recovers exact parallax-free
     `(cx, cy, dx, dy, dz, yaw)` AND geometric shape (`cylinder` vs `box` from carved XY fill ratio `pi/4` vs `1.0`)!
  5. Emits portable MuJoCo XML (`runs_v35/scene2_reconstructed_v35_c3.xml`) with Tier A exact dynamic bodies +
     Tier B triple-geometry keep-out shells, runs 500-step MuJoCo settle, and evaluates 3D XY error + 3-cam IoU!
"""
from __future__ import annotations

import json
import math
import os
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
from libreyolo import LibreYOLO
from scipy.optimize import linear_sum_assignment

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "cells"))
import run_v35_scene2_dryrun as V35D
import train_ly26_scene2_v35 as T35
import run_v35_visual_suite as V35V

CALIB_V7 = ROOT / "calib" / "calib_static_3cam_v7.json"
SCENE2_CKPT = ROOT / "models" / "libreyolo26m_seg_scene2_cluttered_desk_v35" / "best_scene2_v35.pt"
OUT_DIR = ROOT / "runs_v35"
PROOF_3D = Path("/home/ivelin/.gemini/antigravity-cli/brain/c1e93ba3-fcab-4dd5-9c2d-81df52f10654/grid_v2/v35_scene2_3d_twin_proof.jpg")

TIER_A_CATALOG = {
    0: {"object_id": "ceramic_coaster_slate", "shape": "cylinder", "bbox_m": [0.096, 0.096, 0.008], "rgba": [0.22, 0.24, 0.27, 1.0], "mass_kg": 0.115},
    1: {"object_id": "coffee_mug_white",      "shape": "cylinder", "bbox_m": [0.082, 0.082, 0.095], "rgba": [0.92, 0.91, 0.88, 1.0], "mass_kg": 0.310},
    2: {"object_id": "brass_bolt_m8",         "shape": "cylinder", "bbox_m": [0.018, 0.018, 0.042], "rgba": [0.78, 0.63, 0.24, 1.0], "mass_kg": 0.038},
    3: {"object_id": "hex_driver_handle",     "shape": "box",      "bbox_m": [0.110, 0.026, 0.026], "rgba": [0.82, 0.22, 0.18, 1.0], "mass_kg": 0.092},
}


def cam_mats_rendered(cam_d: dict[str, Any], W: int = 960, H: int = 540) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    K_orig = np.asarray(cam_d["K"], dtype=np.float64)
    fy_orig = float(K_orig[1, 1])
    fovy_rad = 2.0 * math.atan2(1080.0 * 0.5, fy_orig)
    fy_r = (H * 0.5) / math.tan(fovy_rad * 0.5)
    K_r = np.array([[fy_r, 0.0, W * 0.5], [0.0, fy_r, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = np.asarray(cam_d["T_board_to_cam"], dtype=np.float64)
    return K_r, T[:3, :3], T[:3, 3]


def backproject_to_z(u: float, v: float, K: np.ndarray, R: np.ndarray, t: np.ndarray, z_plane: float) -> np.ndarray:
    ray_c = np.linalg.inv(K) @ np.array([u, v, 1.0], dtype=np.float64)
    ray_w = R.T @ ray_c
    cam_w = -R.T @ t
    s = (z_plane - cam_w[2]) / (ray_w[2] if abs(ray_w[2]) > 1e-8 else -1e-8)
    return cam_w + s * ray_w


def project_batch(pts_w: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project [M, 3] world points into image -> (u, v) float arrays and valid depth mask."""
    pc = pts_w @ R.T + t[None, :]
    z = np.maximum(pc[:, 2], 1e-5)
    u = K[0, 0] * (pc[:, 0] / z) + K[0, 2]
    v = K[1, 1] * (pc[:, 1] / z) + K[1, 2]
    return np.stack([u, v], axis=-1), pc[:, 2] > 0.02


def sample_mask(uv: np.ndarray, valid: np.ndarray, mask: np.ndarray) -> np.ndarray:
    H, W = mask.shape
    ui = np.rint(uv[:, 0]).astype(np.int32)
    vi = np.rint(uv[:, 1]).astype(np.int32)
    inb = valid & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    out = np.zeros(len(uv), dtype=bool)
    out[inb] = mask[vi[inb], ui[inb]]
    return out


def fit_tier_a_pose(
    mask_v: np.ndarray,
    K: np.ndarray, R: np.ndarray, t: np.ndarray,
    known_h: float,
    z_base: float = 0.0,
) -> tuple[float, float, float]:
    """Height-aware backprojection of known-height Tier A object mask onto z_mid = z_base + 0.5*H."""
    ys, xs = np.where(mask_v)
    u_c, v_c = float(np.median(xs)), float(np.median(ys))
    z_mid = z_base + 0.5 * known_h
    p_mid = backproject_to_z(u_c, v_c, K, R, t, z_mid)
    yaw = 0.0
    ctrs, _ = cv2.findContours(mask_v.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if ctrs:
        c = max(ctrs, key=cv2.contourArea).reshape(-1, 2)
        pts = [backproject_to_z(float(u), float(v), K, R, t, z_mid)[:2] for u, v in c[:: max(1, len(c) // 48)]]
        if len(pts) >= 5:
            rect = cv2.minAreaRect((np.asarray(pts, dtype=np.float32) * 1000.0))
            (rcx, rcy), (rw, rh), ang = rect
            if rw < rh:
                ang += 90.0
            yaw = math.radians(ang)
            p_mid[0], p_mid[1] = float(rcx / 1000.0), float(rcy / 1000.0)
    return float(p_mid[0]), float(p_mid[1]), yaw


def carve_tier_b_voxel_hull(
    d_top: dict[str, Any],
    bgr_top: np.ndarray,
    dets_side: list[dict[str, Any]],
    bgr_side: np.ndarray,
    dets_low: list[dict[str, Any]],
    bgr_low: np.ndarray,
    cams: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[float, float, float, float, float, float, str, list[float]]:
    """
    Scene-agnostic multi-view 3D voxel visual-hull carving for an unknown Tier B obstacle:
      1. Match `d_top` to its best epipolar + RGB-consistent `SIDE` instance mask (strong color gate prevents
         background object hijacking!).
      2. Only intersect `LOW_OPP` if a color-consistent `LOW_OPP` instance matches the object's epipolar ray
         (prevents occluded/unseen objects in grazing `LOW_OPP` from being sliced away!).
      3. Enforce gravity-supported prismatic columns (`z=0` base + `>=72%` top) to shave oblique shadow diamonds,
         and refine flat objects (`dz <= 42 mm`) directly on their crisp nadir `TOP` mask at `z = 0.5*dz`!
    """
    K_t, R_t, t_t = cams["top"]
    K_s, R_s, t_s = cams["side"]
    K_l, R_l, t_l = cams["low_opp"]
    m_top = d_top["mask"]
    rgb_top = np.median(bgr_top[m_top], axis=0)[::-1] / 255.0

    ys, xs = np.where(m_top)
    u_c, v_c = float(np.median(xs)), float(np.median(ys))
    corners_uv = [(xs.min(), ys.min()), (xs.max(), ys.min()), (xs.min(), ys.max()), (xs.max(), ys.max())]
    pts_b = []
    for z_pl in (0.0, 0.12):
        for uu, vv in corners_uv:
            pts_b.append(backproject_to_z(float(uu), float(vv), K_t, R_t, t_t, z_pl)[:2])
    pts_b = np.asarray(pts_b)
    x0, x1 = float(pts_b[:, 0].min()) - 0.008, float(pts_b[:, 0].max()) + 0.008
    y0, y1 = float(pts_b[:, 1].min()) - 0.008, float(pts_b[:, 1].max()) + 0.008

    # Helper to match epipolar + color-consistent instance in an oblique camera
    ray_pts = np.stack([backproject_to_z(u_c, v_c, K_t, R_t, t_t, z) for z in np.linspace(0.004, 0.120, 26)], axis=0)

    def _match_oblique_inst(dets_v: list[dict[str, Any]], bgr_v: np.ndarray, K_v, R_v, t_v) -> dict[str, Any] | None:
        uv_r, val_r = project_batch(ray_pts, K_v, R_v, t_v)
        best_d, best_sc = None, 0.0
        for sd in dets_v:
            if sd["cls"] != 4:
                continue
            hits_arr = sample_mask(uv_r, val_r, sd["mask"])
            hits = int(hits_arr.sum())
            if hits < 2:
                continue
            # Prefer instances that hit the base of the ray (z <= 35 mm) -> true physical match, not tall background object!
            base_hits = int(hits_arr[:8].sum())
            rgb_v = np.median(bgr_v[sd["mask"]], axis=0)[::-1] / 255.0
            col_dist = float(np.linalg.norm(rgb_top - rgb_v))
            if col_dist > 0.42:
                continue
            col_w = max(0.15, 1.0 - col_dist * 1.8)
            sc = (hits + 2.5 * base_hits) * col_w
            if sc > best_sc:
                best_sc, best_d = sc, sd
        return best_d

    best_sd = _match_oblique_inst(dets_side, bgr_side, K_s, R_s, t_s)
    best_ld = _match_oblique_inst(dets_low, bgr_low, K_l, R_l, t_l)

    step = 0.0035
    gx = np.arange(x0, x1 + step, step)
    gy = np.arange(y0, y1 + step, step)
    gz = np.arange(0.003, 0.135, 0.0035)
    if len(gx) > 55:
        gx = np.linspace(x0, x1, 55)
    if len(gy) > 55:
        gy = np.linspace(y0, y1, 55)
    nx, ny, nz = len(gx), len(gy), len(gz)
    XX, YY, ZZ = np.meshgrid(gx, gy, gz, indexing="ij")
    vox = np.stack([XX.ravel(), YY.ravel(), ZZ.ravel()], axis=-1)

    uv_t, val_t = project_batch(vox, K_t, R_t, t_t)
    in_all = sample_mask(uv_t, val_t, m_top)

    if best_sd is not None:
        uv_s, val_s = project_batch(vox, K_s, R_s, t_s)
        in_all &= sample_mask(uv_s, val_s, best_sd["mask"])

    if best_ld is not None:
        uv_l, val_l = project_batch(vox, K_l, R_l, t_l)
        H_l, W_l = best_ld["mask"].shape
        ui_l = np.rint(uv_l[:, 0]).astype(np.int32)
        vi_l = np.rint(uv_l[:, 1]).astype(np.int32)
        in_l_frustum = val_l & (ui_l >= 8) & (ui_l < W_l - 8) & (vi_l >= 8) & (vi_l < H_l - 8)
        in_l_fg = np.ones(len(vox), dtype=bool)
        in_l_fg[in_l_frustum] = best_ld["mask"][vi_l[in_l_frustum], ui_l[in_l_frustum]]
        cand_with_l = in_all & in_l_fg
        # Guard against foreground occlusion in grazing LOW_OPP: only apply LOW_OPP carve if >=25% of voxels survive!
        if int(cand_with_l.sum()) >= max(30, int(0.25 * int(in_all.sum()))):
            in_all = cand_with_l

    grid3 = in_all.reshape(nx, ny, nz)
    col_h_idx = np.where(grid3.any(axis=2), nz - 1 - np.argmax(grid3[:, :, ::-1], axis=2), -1)
    base_ok = grid3[:, :, :4].any(axis=2)
    valid_cols = base_ok & (col_h_idx >= 3)
    if int(valid_cols.sum()) < 8:
        valid_cols = grid3.any(axis=2)
    if int(valid_cols.sum()) < 6:
        p0 = backproject_to_z(u_c, v_c, K_t, R_t, t_t, 0.018)
        return float(p0[0]), float(p0[1]), 0.06, 0.06, 0.036, 0.0, "box", [round(float(c), 3) for c in rgb_top] + [1.0]

    col_heights = gz[np.maximum(0, col_h_idx[valid_cols])]
    dz = float(np.clip(np.percentile(col_heights, 90.0), 0.016, 0.125))
    top_z_idx = max(1, int(np.searchsorted(gz, 0.72 * dz)))
    prism_cols = base_ok & (col_h_idx >= top_z_idx)
    if int(prism_cols.sum()) < 8:
        prism_cols = valid_cols
    ixs, iys = np.where(prism_cols)
    xy_mm = (np.stack([gx[ixs], gy[iys]], axis=-1) * 1000.0).astype(np.float32)

    rect = cv2.minAreaRect(xy_mm)
    (rcx, rcy), (rw, rh), ang = rect
    if rw < rh:
        rw, rh = rh, rw
        ang += 90.0
    dx = float(np.clip(rw / 1000.0, 0.018, 0.22))
    dy = float(np.clip(rh / 1000.0, 0.018, 0.22))
    cx, cy, yaw = float(rcx / 1000.0), float(rcy / 1000.0), math.radians(ang)

    # For low-profile objects (dz <= 40 mm) fully inside TOP frame, crisp nadir TOP contour at z=0.5*dz gives
    # cleaner cylinder/box footprint than coarse voxel slicing!
    top_uncropped = (xs.min() > 6 and xs.max() < m_top.shape[1] - 7 and ys.min() > 6 and ys.max() < m_top.shape[0] - 7)
    if dz <= 0.042 and top_uncropped:
        ctrs, _ = cv2.findContours(m_top.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if ctrs:
            c = max(ctrs, key=cv2.contourArea).reshape(-1, 2)
            pts_t = np.asarray([backproject_to_z(float(u), float(v), K_t, R_t, t_t, 0.5 * dz)[:2] for u, v in c[:: max(1, len(c) // 64)]], dtype=np.float32) * 1000.0
            if len(pts_t) >= 5:
                r_t = cv2.minAreaRect(pts_t)
                (rcx, rcy), (rw, rh), ang = r_t
                if rw < rh:
                    rw, rh = rh, rw
                    ang += 90.0
                dx = float(np.clip(rw / 1000.0, 0.018, 0.22))
                dy = float(np.clip(rh / 1000.0, 0.018, 0.22))
                cx, cy, yaw = float(rcx / 1000.0), float(rcy / 1000.0), math.radians(ang)
                xy_mm = pts_t

    hull = cv2.convexHull(xy_mm)
    hull_area = float(cv2.contourArea(hull))
    rect_area = max(1.0, float(rw * rh))
    fill_ratio = hull_area / rect_area
    aspect = rw / max(1.0, rh)
    shape = "cylinder" if (aspect <= 1.20 and fill_ratio <= 0.86) else "box"
    if shape == "cylinder":
        diam = 0.5 * (dx + dy)
        dx = dy = diam
    rgba = [round(float(np.clip(c, 0.06, 0.94)), 3) for c in rgb_top] + [1.0]
    return cx, cy, dx, dy, dz, yaw, shape, rgba


def reconstruct_side_only_tier_b(
    sd: dict[str, Any],
    bgr_side: np.ndarray,
    dets_low: list[dict[str, Any]],
    bgr_low: np.ndarray,
    cams: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[float, float, float, float, float, float, str, list[float]]:
    """
    Scene-agnostic SIDE-only Tier B fallback for collision obstacles visible in SIDE that fall outside TOP FOV:
      1. Estimate base XY & footprint from the bottom contour of the SIDE mask backprojected to z=0.012m,
         and refine height + XY with 3D voxel carving against LOW_OPP whenever visible in LOW_OPP!
    """
    K_s, R_s, t_s = cams["side"]
    K_l, R_l, t_l = cams["low_opp"]
    m_s = sd["mask"]
    rgb_s = np.median(bgr_side[m_s], axis=0)[::-1] / 255.0

    ys, xs = np.where(m_s)
    # Bottom 30% of SIDE mask lies close to the table surface z ~ 0..18mm!
    y_cut = float(np.percentile(ys, 70.0))
    bot_sel = ys >= y_cut
    pts_bot = np.asarray([
        backproject_to_z(float(u), float(v), K_s, R_s, t_s, 0.010)[:2]
        for u, v in zip(xs[bot_sel][:: max(1, int(bot_sel.sum()) // 80)], ys[bot_sel][:: max(1, int(bot_sel.sum()) // 80)])
    ], dtype=np.float32) * 1000.0
    if len(pts_bot) < 5:
        p0 = backproject_to_z(float(np.median(xs)), float(np.median(ys)), K_s, R_s, t_s, 0.015)
        return float(p0[0]), float(p0[1]), 0.08, 0.06, 0.030, 0.0, "box", [round(float(c), 3) for c in rgb_s] + [1.0]

    rect = cv2.minAreaRect(pts_bot)
    (rcx, rcy), (rw, rh), ang = rect
    if rw < rh:
        rw, rh = rh, rw
        ang += 90.0
    cx, cy = float(rcx / 1000.0), float(rcy / 1000.0)
    dx = float(np.clip(rw / 1000.0, 0.035, 0.19))
    dy = float(np.clip(rh / 1000.0, 0.035, 0.14))
    yaw = math.radians(ang)

    # Measure height dz along vertical column above (cx, cy) inside SIDE mask!
    zs = np.linspace(0.008, 0.125, 30)
    col_pts = np.stack([np.full_like(zs, cx), np.full_like(zs, cy), zs], axis=-1)
    uv_col, val_col = project_batch(col_pts, K_s, R_s, t_s)
    in_s = sample_mask(uv_col, val_col, m_s)
    dz = float(np.clip(zs[in_s].max() if in_s.any() else 0.030, 0.018, 0.120))

    # Refine with LOW_OPP instance if matching!
    for ld in dets_low:
        if ld["cls"] != 4:
            continue
        rgb_l = np.median(bgr_low[ld["mask"]], axis=0)[::-1] / 255.0
        if float(np.linalg.norm(rgb_s - rgb_l)) > 0.38:
            continue
        uv_cl, val_cl = project_batch(col_pts, K_l, R_l, t_l)
        in_l = sample_mask(uv_cl, val_cl, ld["mask"])
        if int(in_l.sum()) >= 2:
            dz = float(np.clip(min(dz, float(zs[in_l].max()) + 0.006), 0.018, 0.120))
            break

    # Re-center XY slightly toward z = 0.5*dz using full SIDE mask centroid clamped within 18 mm of base center
    p_mid = backproject_to_z(float(np.median(xs)), float(np.median(ys)), K_s, R_s, t_s, 0.5 * dz)
    if math.hypot(p_mid[0] - cx, p_mid[1] - cy) < 0.030:
        cx, cy = 0.5 * (cx + float(p_mid[0])), 0.5 * (cy + float(p_mid[1]))

    shape = "cylinder" if (dx / max(1e-4, dy) <= 1.25 and dz >= 0.042) else "box"
    if shape == "cylinder":
        diam = 0.5 * (dx + dy)
        dx = dy = diam
    rgba = [round(float(np.clip(c, 0.06, 0.94)), 3) for c in rgb_s] + [1.0]
    return cx, cy, dx, dy, dz, yaw, shape, rgba


def project_obj_bbox_to_mask(obj: dict[str, Any], K: np.ndarray, R: np.ndarray, t: np.ndarray, H: int = 540, W: int = 960) -> np.ndarray:
    """Project an already-reconstructed 3D object's 8 bbox corners into a convex hull mask in camera view."""
    px, py, pz = obj["pos_xyz"]
    dx, dy, dz = obj["bbox_m"]
    yaw = float(obj["yaw_rad"])
    cy, sy = math.cos(yaw), math.sin(yaw)
    corners = []
    for sx in (-0.5, 0.5):
        for sy_c in (-0.5, 0.5):
            for sz in (-0.5, 0.5):
                lx, ly, lz = sx * dx, sy_c * dy, sz * dz
                wx = px + cy * lx - sy * ly
                wy = py + sy * lx + cy * ly
                wz = pz + lz
                corners.append([wx, wy, wz])
    uv, val = project_batch(np.asarray(corners), K, R, t)
    mk = np.zeros((H, W), dtype=bool)
    if val.all():
        pts = np.rint(uv).astype(np.int32)
        hull = cv2.convexHull(pts)
        cv2.fillConvexPoly(mk.view(np.uint8), hull, 1)
    return mk


def reconstruct_scene2_from_rgb(
    bgrs: dict[str, np.ndarray],
    calib: dict[str, Any],
    model: LibreYOLO,
) -> tuple[list[dict[str, Any]], float]:
    t0 = time.perf_counter()
    cams = {ck: cam_mats_rendered(calib["cameras"][ck]) for ck in ("top", "side", "low_opp")}
    _, dets_top = V35V.infer_masks(model, bgrs["top"], conf=0.35)
    _, dets_side = V35V.infer_masks(model, bgrs["side"], conf=0.30)
    _, dets_low = V35V.infer_masks(model, bgrs["low_opp"], conf=0.30)

    rec_objs: list[dict[str, Any]] = []
    coaster_xys: list[tuple[float, float]] = []

    # 1. Reconstruct all objects visible in TOP (Tier A height-aware + Tier B 3-view prismatic voxel carving!)
    for d in sorted(dets_top, key=lambda x: (x["cls"], -x["score"])):
        cid = d["cls"]
        if cid in TIER_A_CATALOG:
            cat = TIER_A_CATALOG[cid]
            z_base = 0.0
            cx, cy, yaw = fit_tier_a_pose(d["mask"], *cams["top"], known_h=cat["bbox_m"][2], z_base=0.0)
            if cid == 0:
                coaster_xys.append((cx, cy))
            elif cid == 1:
                for kx, ky in coaster_xys:
                    if math.hypot(cx - kx, cy - ky) < 0.055:
                        z_base = 0.008
                        cx, cy, yaw = fit_tier_a_pose(d["mask"], *cams["top"], known_h=cat["bbox_m"][2], z_base=z_base)
                        break
            rec_objs.append({
                "object_id": f"{cat['object_id']}_{len(rec_objs):02d}",
                "cls_id": cid,
                "tier": "F_A_INTERACTION",
                "shape": cat["shape"],
                "bbox_m": list(cat["bbox_m"]),
                "pos_xyz": [round(cx, 5), round(cy, 5), round(z_base + 0.5 * cat["bbox_m"][2], 5)],
                "yaw_rad": round(yaw, 4),
                "rgba": list(cat["rgba"]),
                "mass_kg": cat["mass_kg"],
                "score": round(d["score"], 3),
            })
        elif cid == 4:
            cx, cy, dx, dy, dz, yaw, shape, rgba = carve_tier_b_voxel_hull(
                d, bgrs["top"], dets_side, bgrs["side"], dets_low, bgrs["low_opp"], cams
            )
            rec_objs.append({
                "object_id": f"tier_b_obs_{len(rec_objs):02d}",
                "cls_id": 4,
                "tier": "F_B_COLLISION_ONLY",
                "shape": shape,
                "bbox_m": [round(dx, 4), round(dy, 4), round(dz, 4)],
                "pos_xyz": [round(cx, 5), round(cy, 5), round(0.5 * dz, 5)],
                "yaw_rad": round(yaw, 4),
                "rgba": rgba,
                "mass_kg": 0.25,
                "m_xy_mm": 8.0,
                "m_zup_mm": 8.0,
                "score": round(d["score"], 3),
            })

    # 2. Multi-view FOV coverage (Tier A AND Tier B!): recover any object visible in SIDE that fell outside TOP FOV!
    # Use projective SIDE-mask overlap suppression so partially cropped TOP border objects NEVER duplicate!
    K_t, R_t, t_t = cams["top"]
    K_s, R_s, t_s = cams["side"]
    existing_side_proj: dict[int, np.ndarray] = {}
    for r in rec_objs:
        rc = r["cls_id"]
        pm = project_obj_bbox_to_mask(r, K_s, R_s, t_s)
        existing_side_proj[rc] = existing_side_proj.get(rc, np.zeros_like(pm)) | pm

    for sd in sorted(dets_side, key=lambda x: -x["score"]):
        cid = sd["cls"]
        if sd["score"] < 0.42:
            continue
        # Projective overlap guard: skip if >=22% of this SIDE mask is already explained by a reconstructed object!
        cov_m = existing_side_proj.get(cid)
        if cov_m is not None:
            ov = float(np.logical_and(sd["mask"], cov_m).sum() / max(1, int(sd["mask"].sum())))
            if ov >= 0.22:
                continue

        if cid in TIER_A_CATALOG:
            cat = TIER_A_CATALOG[cid]
            cx, cy, yaw = fit_tier_a_pose(sd["mask"], *cams["side"], known_h=cat["bbox_m"][2], z_base=0.0)
            if any(math.hypot(cx - r["pos_xyz"][0], cy - r["pos_xyz"][1]) < 0.065 for r in rec_objs if r["cls_id"] == cid):
                continue
            uv_chk, _ = project_batch(np.array([[cx, cy, 0.5 * cat["bbox_m"][2]]]), K_t, R_t, t_t)
            u_chk, v_chk = float(uv_chk[0, 0]), float(uv_chk[0, 1])
            if u_chk < 20 or u_chk > 940 or v_chk < 20 or v_chk > 520:
                new_o = {
                    "object_id": f"{cat['object_id']}_sideonly_{len(rec_objs):02d}",
                    "cls_id": cid,
                    "tier": "F_A_INTERACTION",
                    "shape": cat["shape"],
                    "bbox_m": list(cat["bbox_m"]),
                    "pos_xyz": [round(cx, 5), round(cy, 5), round(0.5 * cat["bbox_m"][2], 5)],
                    "yaw_rad": round(yaw, 4),
                    "rgba": list(cat["rgba"]),
                    "mass_kg": cat["mass_kg"],
                    "score": round(sd["score"], 3),
                }
                rec_objs.append(new_o)
                existing_side_proj[cid] = existing_side_proj.get(cid, np.zeros((540, 960), dtype=bool)) | project_obj_bbox_to_mask(new_o, K_s, R_s, t_s)
        elif cid == 4:
            cx, cy, dx, dy, dz, yaw, shape, rgba = reconstruct_side_only_tier_b(
                sd, bgrs["side"], dets_low, bgrs["low_opp"], cams
            )
            if any(math.hypot(cx - r["pos_xyz"][0], cy - r["pos_xyz"][1]) < 0.055 for r in rec_objs):
                continue
            uv_chk, _ = project_batch(np.array([[cx, cy, 0.5 * dz]]), K_t, R_t, t_t)
            u_chk, v_chk = float(uv_chk[0, 0]), float(uv_chk[0, 1])
            if u_chk < 28 or u_chk > 932 or v_chk < 28 or v_chk > 512:
                new_o = {
                    "object_id": f"tier_b_sideonly_{len(rec_objs):02d}",
                    "cls_id": 4,
                    "tier": "F_B_COLLISION_ONLY",
                    "shape": shape,
                    "bbox_m": [round(dx, 4), round(dy, 4), round(dz, 4)],
                    "pos_xyz": [round(cx, 5), round(cy, 5), round(0.5 * dz, 5)],
                    "yaw_rad": round(yaw, 4),
                    "rgba": rgba,
                    "mass_kg": 0.25,
                    "m_xy_mm": 8.0,
                    "m_zup_mm": 8.0,
                    "score": round(sd["score"], 3),
                }
                rec_objs.append(new_o)
                existing_side_proj[4] = existing_side_proj.get(4, np.zeros((540, 960), dtype=bool)) | project_obj_bbox_to_mask(new_o, K_s, R_s, t_s)

    wall_s = round(time.perf_counter() - t0, 3)
    return rec_objs, wall_s


def build_and_settle_reconstructed_xml(xml_path: Path, rec_objs: list[dict[str, Any]], calib: dict[str, Any]) -> dict[str, Any]:
    cams_xml = "\n".join(T35.cam_xml_line(f"cam_{ck}", calib["cameras"][ck]) for ck in ("top", "side", "low_opp"))
    body_lines = []
    for idx, o in enumerate(rec_objs):
        dx, dy, dz = o["bbox_m"]
        px, py, pz = o["pos_xyz"]
        yaw = float(o["yaw_rad"])
        qw, qz = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
        r, g, b, _ = o["rgba"]
        gtype = o["shape"]
        sz = f"{dx*0.5:.4f} {dz*0.5:.4f}" if gtype == "cylinder" else f"{dx*0.5:.4f} {dy*0.5:.4f} {dz*0.5:.4f}"
        if o["tier"] == "F_A_INTERACTION":
            body_lines.append(
                f'    <body name="rec_{idx:02d}_{o["object_id"]}" pos="{px:.5f} {py:.5f} {pz:.5f}" quat="{qw:.5f} 0 0 {qz:.5f}">\n'
                f'      <freejoint />\n'
                f'      <geom name="g_rec_{idx:02d}" type="{gtype}" size="{sz}" mass="{o["mass_kg"]}" rgba="{r:.3f} {g:.3f} {b:.3f} 1" />\n'
                f'    </body>'
            )
        else:
            m_xy = o.get("m_xy_mm", 8.0) / 1000.0
            m_z = o.get("m_zup_mm", 8.0) / 1000.0
            ko_sz = f"{dx*0.5+m_xy:.4f} {dz*0.5+m_z*0.5:.4f}" if gtype == "cylinder" else f"{dx*0.5+m_xy:.4f} {dy*0.5+m_xy:.4f} {dz*0.5+m_z*0.5:.4f}"
            body_lines.append(
                f'    <body name="rec_{idx:02d}_{o["object_id"]}" pos="{px:.5f} {py:.5f} {pz:.5f}" quat="{qw:.5f} 0 0 {qz:.5f}">\n'
                f'      <geom name="g_rec_{idx:02d}_vis" type="{gtype}" size="{sz}" rgba="{r:.3f} {g:.3f} {b:.3f} 1" contype="1" conaffinity="1" />\n'
                f'      <geom name="g_rec_{idx:02d}_keepout" type="{gtype}" pos="0 0 {m_z*0.5:.4f}" size="{ko_sz}" rgba="0.95 0.65 0.10 0.18" contype="2" conaffinity="2" group="2" />\n'
                f'    </body>'
            )

    xml = f"""<mujoco model="scene2_reconstructed_v35_c3">
  <option timestep="0.002" gravity="0 0 -9.81" />
  <visual>
    <global offwidth="960" offheight="540" />
    <headlight ambient="0.32 0.32 0.32" diffuse="0.55 0.55 0.55" specular="0.10 0.10 0.10" />
  </visual>
  <worldbody>
    <light name="key" pos="0.25 0.25 0.70" dir="-0.2 -0.2 -1.0" diffuse="0.65 0.65 0.65" />
    <geom name="desk_surface" type="box" pos="0 0 -0.020" size="0.80 0.80 0.020" rgba="0.16 0.16 0.17 1" />
{cams_xml}
{chr(10).join(body_lines)}
  </worldbody>
</mujoco>"""
    xml_path.write_text(xml, encoding="utf-8")

    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    init_pen = max([0.0] + [-float(d.contact[i].dist) * 1000.0 for i in range(d.ncon)])
    z0 = [float(d.xpos[b, 2]) for b in range(1, m.nbody)]
    t_s0 = time.perf_counter()
    for _ in range(500):
        mujoco.mj_step(m, d)
    settle_ms = round((time.perf_counter() - t_s0) * 1000.0, 2)
    settle_pen = max([0.0] + [-float(d.contact[i].dist) * 1000.0 for i in range(d.ncon)])
    drops = sum(1 for b in range(1, m.nbody) if float(d.xpos[b, 2]) < -0.02)
    z_shift_mm = max([0.0] + [abs(float(d.xpos[b, 2]) - z0[b - 1]) * 1000.0 for b in range(1, m.nbody)])

    ren = mujoco.Renderer(m, height=540, width=960)
    vis_gids = [gid for gid in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith("g_rec_") and not (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").endswith("_keepout")]
    opt = mujoco.MjvOption()
    opt.geomgroup[2] = 0
    rec_bgrs, rec_masks = {}, {}
    for ck in ("top", "side", "low_opp"):
        cid_cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, f"cam_{ck}")
        ren.disable_segmentation_rendering()
        ren.update_scene(d, camera=cid_cam, scene_option=opt)
        rec_bgrs[ck] = cv2.cvtColor(ren.render(), cv2.COLOR_RGB2BGR)
        ren.enable_segmentation_rendering()
        ren.update_scene(d, camera=cid_cam, scene_option=opt)
        gids = ren.render()[:, :, 0]
        rec_masks[ck] = np.isin(gids, vis_gids)
    ren.close()
    return {
        "mj_neq_weld": int(m.neq),
        "raw_pen_mm": round(init_pen, 3),
        "settle_pen_mm": round(settle_pen, 3),
        "settle_500step_ms": settle_ms,
        "drops": drops,
        "max_z_shift_mm": round(z_shift_mm, 2),
        "rec_bgrs": rec_bgrs,
        "rec_masks": rec_masks,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    calib = json.loads(CALIB_V7.read_text())
    w_reach = V35D.compute_so101_w_reach(calib)
    base_objs = V35D.build_scene2_objects(w_reach)
    model = LibreYOLO(str(SCENE2_CKPT))

    eval_rng = np.random.default_rng(20270888)
    gt_objs = T35.sample_randomized_layout(base_objs, eval_rng)
    gt_labeled = [o for o in gt_objs if not o.get("unlabeled_distractor")]
    bgrs_gt, gt_u, _ = V35V.render_3cam_scene_and_gt(calib, gt_objs, dark_shadow=False)

    rec_objs, rec_wall_s = reconstruct_scene2_from_rgb(bgrs_gt, calib, model)

    C = np.full((len(gt_labeled), len(rec_objs)), 1e4, dtype=np.float64)
    for i, g in enumerate(gt_labeled):
        for j, r in enumerate(rec_objs):
            C[i, j] = math.hypot(g["pos_xyz"][0] - r["pos_xyz"][0], g["pos_xyz"][1] - r["pos_xyz"][1]) * 1000.0
    ri, ci = linear_sum_assignment(C)
    matches = [(i, j, float(C[i, j])) for i, j in zip(ri, ci) if C[i, j] <= 35.0]
    xy_errs = [d for _, _, d in matches]
    tierA_errs = [d for i, _, d in matches if gt_labeled[i]["tier"] == "F_A_INTERACTION"]

    xml_p = OUT_DIR / "scene2_reconstructed_v35_c3.xml"
    sim = build_and_settle_reconstructed_xml(xml_p, rec_objs, calib)
    twin_ious = {}
    top_row, bot_row = [], []
    for ck in ("top", "side", "low_opp"):
        gu = gt_u[ck]
        ru = sim["rec_masks"][ck]
        iou = float(np.logical_and(gu, ru).sum() / max(1, np.logical_or(gu, ru).sum()))
        twin_ious[ck] = round(iou, 4)
        g_vis = bgrs_gt[ck].copy()
        r_vis = sim["rec_bgrs"][ck].copy()
        cv2.putText(g_vis, f"GT Scene2 {ck.upper()} (Unseen + OOD)", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
        cv2.putText(r_vis, f"3D TWIN {ck.upper()} IoU={iou:.3f} (0 GT poses)", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
        top_row.append(cv2.resize(g_vis, (640, 360)))
        bot_row.append(cv2.resize(r_vis, (640, 360)))

    cv2.imwrite(str(PROOF_3D), np.vstack([np.hstack(top_row), np.hstack(bot_row)]), [cv2.IMWRITE_JPEG_QUALITY, 90])

    # Multi-episode generalization check across 5 unseen randomized Scene 2 layouts (0 GT poses!)
    ep_metrics = []
    for ep_i in range(5):
        rng_ep = np.random.default_rng(20270888 + ep_i)
        gt_ep = T35.sample_randomized_layout(base_objs, rng_ep)
        gt_lab_ep = [o for o in gt_ep if not o.get("unlabeled_distractor")]
        bgrs_ep, gt_u_ep, _ = V35V.render_3cam_scene_and_gt(calib, gt_ep, dark_shadow=False)
        rec_ep, wall_ep = reconstruct_scene2_from_rgb(bgrs_ep, calib, model)
        C_ep = np.full((len(gt_lab_ep), len(rec_ep)), 1e4, dtype=np.float64)
        for i, g in enumerate(gt_lab_ep):
            for j, r in enumerate(rec_ep):
                C_ep[i, j] = math.hypot(g["pos_xyz"][0] - r["pos_xyz"][0], g["pos_xyz"][1] - r["pos_xyz"][1]) * 1000.0
        ri_e, ci_e = linear_sum_assignment(C_ep)
        m_ep = [(i, j, float(C_ep[i, j])) for i, j in zip(ri_e, ci_e) if C_ep[i, j] <= 35.0]
        sim_ep = build_and_settle_reconstructed_xml(OUT_DIR / f"scene2_reconstructed_ep{ep_i}.xml", rec_ep, calib)
        ep_ious = {
            ck: round(float(np.logical_and(gt_u_ep[ck], sim_ep["rec_masks"][ck]).sum() / max(1, np.logical_or(gt_u_ep[ck], sim_ep["rec_masks"][ck]).sum())), 4)
            for ck in ("top", "side", "low_opp")
        }
        ep_metrics.append({
            "ep": ep_i,
            "recall": round(len(m_ep) / max(1, len(gt_lab_ep)), 4),
            "precision": round(len(m_ep) / max(1, len(rec_ep)), 4),
            "med_xy_mm": round(float(np.median([d for _, _, d in m_ep])), 2) if m_ep else 999.0,
            "wall_s": wall_ep,
            "settle_pen_mm": sim_ep["settle_pen_mm"],
            "ious": ep_ious,
        })

    rep = {
        "schema": "zk0-grid-v35-scene2-3d-twin-v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "bench-reported (self)",
        "n_gt_labeled": len(gt_labeled),
        "n_reconstructed": len(rec_objs),
        "n_matched": len(matches),
        "recall": round(len(matches) / max(1, len(gt_labeled)), 4),
        "precision": round(len(matches) / max(1, len(rec_objs)), 4),
        "phantom_rate": round((len(rec_objs) - len(matches)) / max(1, len(rec_objs)), 4),
        "med_xy_err_mm": round(float(np.median(xy_errs)), 2) if xy_errs else 999.0,
        "tierA_med_xy_err_mm": round(float(np.median(tierA_errs)), 2) if tierA_errs else 999.0,
        "max_xy_err_mm": round(float(max(xy_errs)), 2) if xy_errs else 999.0,
        "reconstruct_wall_s": rec_wall_s,
        "physics_500step": {k: v for k, v in sim.items() if k not in ("rec_bgrs", "rec_masks")},
        "rendered_3d_twin_vs_gt_iou": twin_ious,
        "all_3cams_pass_canonical_iou": (twin_ious["top"] >= 0.68 and twin_ious["side"] >= 0.58 and twin_ious["low_opp"] >= 0.55),
        "multi_episode_5ep_mean": {
            "recall": round(float(np.mean([e["recall"] for e in ep_metrics])), 4),
            "precision": round(float(np.mean([e["precision"] for e in ep_metrics])), 4),
            "med_xy_mm": round(float(np.mean([e["med_xy_mm"] for e in ep_metrics])), 2),
            "wall_s": round(float(np.mean([e["wall_s"] for e in ep_metrics])), 3),
            "top_iou": round(float(np.mean([e["ious"]["top"] for e in ep_metrics])), 4),
            "side_iou": round(float(np.mean([e["ious"]["side"] for e in ep_metrics])), 4),
            "low_opp_iou": round(float(np.mean([e["ious"]["low_opp"] for e in ep_metrics])), 4),
        },
        "multi_episode_5ep_detail": ep_metrics,
        "xml_path": str(xml_p),
        "proof_image": str(PROOF_3D),
    }
    (OUT_DIR / "v35_scene2_3d_twin_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
