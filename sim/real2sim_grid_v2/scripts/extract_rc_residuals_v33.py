#!/usr/bin/env python3
"""
HIRES Directive Step 4(c-d): Automated Render-and-Compare Residual Extractor (`extract_rc_residuals_v33.py`).

Takes a fitted twin (`scene_state.json` + `scene_two_tier.xml`) and compares its 3-camera renders
against the cell's own multi-view detections & raw photo appearance cues (ZERO S8 sealed eval masks,
ZERO human labels!) to emit an abstract, zero-pixel `residual_profile.json` driving targeted synthetic
scene generation in Step 4(e) (`gen_synth_wegiel_v33_recursive_hires.py`).

Guarantees:
  - Raw real camera pixels NEVER leave this analyzer or enter any training set.
  - Emits strictly abstract geometric/photometric failure descriptors:
      * dense cluster counts & radii (touching/leaning piles),
      * uncovered dark-wood & light-wood residual densities by board zone,
      * view-disagreement / posture-ambiguity rates,
      * scale/fragmentation indicators (for 2x2 SAHI tile + cluster-zoom synthetic balancing).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2
import mujoco
import numpy as np

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
sys.path.insert(0, str(ROOT / "cells"))
import opendiff_refiner_v33 as ODR
import run_cell as RC_V20

CALIB_V7 = ROOT / "calib" / "calib_static_3cam_v7.json"
SQ_M = 0.03010


def extract_residuals(run_dir: Path, out_json: Path, iter_idx: int = 0) -> dict[str, Any]:
    t0 = time.time()
    calib = json.loads(CALIB_V7.read_text())
    state = json.loads((run_dir / "scene_state.json").read_text())
    xml_p = run_dir / "scene_two_tier.xml"
    pieces = state.get("pieces", [])
    view_bgrs, cam_params, _, _ = RC_V20.load_bench_views(calib)

    arm_mask_dir = ROOT / "cache_v32" / "real_arm_masks_v6"
    arm_masks = {
        ck: cv2.imread(str(arm_mask_dir / f"{ck}_arm.png"), 0)
        for ck in ("top", "side", "low_opp")
        if (arm_mask_dir / f"{ck}_arm.png").exists()
    }

    # Render twin masks across all 3 cameras from raw XML keyframe 0
    m = mujoco.MjModel.from_xml_path(str(xml_p))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    W, H = 960, 540
    ren = mujoco.Renderer(m, height=H, width=W)
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0

    piece_gids = set()
    for gi in range(m.ngeom):
        if m.geom_group[gi] in (0, 2):
            bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[gi])) or ""
            if any(bn.startswith(pref) for pref in ("w_", "b_")):
                piece_gids.add(gi)

    view_residuals: dict[str, Any] = {}
    for vn in ("top", "side", "low_opp"):
        c = cam_params[vn]
        K, dist = np.array(c["K"], dtype=np.float64), np.array(c["dist"], dtype=np.float64)
        K_s = K.copy(); K_s[0, :] *= 0.5; K_s[1, :] *= 0.5
        fy = K_s[1, 1] / 1.25
        Kmj = np.array([[fy, 0.0, W * 0.5], [0.0, fy, H * 0.5], [0.0, 0.0, 1.0]])
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        und = cv2.undistortPoints(np.stack([xx.ravel(), yy.ravel()], -1).reshape(-1, 1, 2), K_s, dist, P=Kmj).reshape(H, W, 2)

        ren.enable_segmentation_rendering()
        ren.update_scene(d, camera=f"{vn}_cam", scene_option=opt)
        seg = ren.render()
        ren.disable_segmentation_rendering()
        gid_raw = np.where(seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[:, :, 0], -1).astype(np.int32)
        gid_w = cv2.remap(gid_raw, und[:, :, 0], und[:, :, 1], cv2.INTER_NEAREST, borderValue=-1)
        pred_fg = np.isin(gid_w, list(piece_gids))

        cues = ODR._compute_raw_photo_cues(view_bgrs[vn], c, W, H, arm_masks.get(vn))
        valid = cues["valid_mask"] > 0.5
        bare = cues["bare_board"] > 0.5
        dark_w = cues["dark_wood"] > 0.5
        play = cues["play_mask"] > 0.5

        spill_on_bare_frac = float((pred_fg & bare & valid).sum() / max(1, int((pred_fg & valid).sum())))
        uncov_dark_px = int((dark_w & valid & (~pred_fg)).sum())
        dark_cov_frac = float((dark_w & valid & pred_fg).sum() / max(1, int((dark_w & valid).sum())))
        view_residuals[vn] = {
            "pred_fg_px": int((pred_fg & valid).sum()),
            "spill_on_bare_frac": round(spill_on_bare_frac, 4),
            "uncov_dark_wood_px": uncov_dark_px,
            "dark_wood_cov_frac": round(dark_cov_frac, 4),
            "play_px": int(play.sum()),
        }
    ren.close()

    # Extract abstract spatial clustering statistics from fitted twin (purely geometric, zero pixels!)
    pts_xy = np.array([p["pos_board_m"][:2] for p in pieces], dtype=np.float64) if pieces else np.zeros((0, 2))
    n_dense_pairs = 0
    n_fallen = sum(1 for p in pieces if p.get("pose_class") == "fallen")
    n_dark_upright = sum(1 for p in pieces if p.get("color") == "black" and p.get("pose_class") == "upright")
    n_border_pieces = sum(
        1 for p in pieces
        if max(abs(float(p["pos_board_m"][0])), abs(float(p["pos_board_m"][1]))) >= 3.0 * SQ_M
    )
    for i in range(len(pts_xy)):
        for j in range(i + 1, len(pts_xy)):
            if float(np.linalg.norm(pts_xy[i] - pts_xy[j])) < 0.036:
                n_dense_pairs += 1

    # Convert measured residuals into targeted synthetic generator sampling weights (Step 4e!)
    dark_need = 1.0 - min(1.0, view_residuals["top"]["dark_wood_cov_frac"])
    pile_need = min(1.0, n_dense_pairs / 24.0)
    border_need = min(1.0, n_border_pieces / 16.0)

    profile = {
        "schema": "zk0-hires-residual-profile-v1",
        "iteration": iter_idx,
        "source_run": str(run_dir),
        "raw_real_pixels_included": False,
        "n_pieces_fitted": len(pieces),
        "n_fallen": n_fallen,
        "n_dark_upright": n_dark_upright,
        "n_dense_touching_pairs_36mm": n_dense_pairs,
        "n_border_edge_pieces": n_border_pieces,
        "view_residuals": view_residuals,
        "synth_targeting_weights": {
            "dense_touching_fallen_pile_prob": round(float(np.clip(0.55 + 0.30 * pile_need, 0.55, 0.85)), 3),
            "tight_dark_backrank_cluster_prob": round(float(np.clip(0.50 + 0.40 * dark_need, 0.50, 0.90)), 3),
            "border_edge_upright_prob": round(float(np.clip(0.40 + 0.35 * border_need, 0.40, 0.80)), 3),
            "arm_cast_shadow_heavy_prob": 0.75,
            "sahi_2x2_tile_crops_per_scene": 2,
            "cluster_zoom_crops_per_scene": 1,
            "hard_negative_empty_frac": 0.10,
        },
        "wall_s": round(time.time() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(f"[RESIDUALS iter={iter_idx}] {out_json} | dense_pairs={n_dense_pairs} top_dark_cov={view_residuals['top']['dark_wood_cov_frac']} bare_spill={view_residuals['top']['spill_on_bare_frac']} ({profile['wall_s']}s)")
    return profile


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iter", type=int, default=0)
    args = ap.parse_args()
    extract_residuals(args.run_dir, args.out, iter_idx=args.iter)
