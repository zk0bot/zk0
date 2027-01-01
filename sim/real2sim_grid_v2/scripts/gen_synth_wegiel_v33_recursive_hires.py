#!/usr/bin/env python3
"""
HIRES Directive Step 3 + 4(e): Residual-Driven Multi-Scale High-Res Synthetic Generator
(`gen_synth_wegiel_v33_recursive_hires.py`).

Generates 100% synthetic MuJoCo renders at native 1920x1080 (ZERO real camera frames!) targeting
the abstract failure patterns in `residual_profile.json`:
  1. Full calibrated workspace RoI images (for native `imgsz=960` and `imgsz=1280` cells),
  2. 2x2 overlapping SAHI tile crops (25–28% overlap) with exact visibility-gated clipped polygons
     (eliminates out-of-scale over-fragmentation on `V33_C1H` SAHI 2x2 and `V33_C1N` 1280px!),
  3. Crowded cluster-zoom crops (`~480x480..680x680`) centered on dense 4–7 touching/toppled/stacked
     piles & tight dark-on-dark walnut back-rank clusters,
  4. Heavy shadow, dark-on-dark walnut, white-on-light specular, arm-occlusion, border-edge upright,
     camera jitter, and unlabeled distractor clutter (paperclips, cables, cards).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
sys.path.insert(0, str(ROOT / "cells"))
sys.path.insert(0, str(ROOT / "scripts"))
import gen_synth_wegiel_v33_4c_roi as GEN_BASE
import libreyolo26_s3 as LY3

CALIB_V7 = ROOT / "calib" / "calib_static_3cam_v7.json"
STABLE_POSES_JSON = Path("/home/ivelin/.gemini/antigravity/scratch/zk0-so101-chess-ooda/knowledge/wegiel_stable_poses_v1.json")
CLASS_NAMES = GEN_BASE.CLASS_NAMES
CLASS_TO_ID = GEN_BASE.CLASS_TO_ID
SQ_M = GEN_BASE.SQ_M
TABLE_Z = GEN_BASE.TABLE_Z
FULL_W, FULL_H = 1920, 1080


def _emit_crop_sample(
    bgr_roi: np.ndarray,
    seg_roi: np.ndarray,
    crop_rect: tuple[int, int, int, int],
    active_slots: list[dict[str, Any]],
    pose_labels: dict[int, str],
    full_inst_areas: dict[int, int],
    img_out: Path,
    lbl_out: Path,
    min_vis_frac: float = 0.28,
    min_area_px: int = 130,
) -> int:
    cx0, cy0, cx1, cy1 = crop_rect
    sub_bgr = bgr_roi[cy0:cy1, cx0:cx1]
    sub_seg = seg_roi[cy0:cy1, cx0:cx1]
    sh, sw = sub_bgr.shape[:2]
    if sh < 128 or sw < 128:
        return 0
    lines = []
    for s in active_slots:
        si = s["slot"]
        tot_a = full_inst_areas.get(si, 0)
        if tot_a < 140:
            continue
        m_sub = ((sub_seg == s["vgid"]) | (sub_seg == s["fgid"])).astype(np.uint8) * 255
        a_sub = int((m_sub > 0).sum())
        if a_sub < min_area_px or (a_sub / max(1, tot_a)) < min_vis_frac:
            continue
        poly = GEN_BASE.mask_to_yolo_polygon(m_sub, sw, sh, max_pts=44)
        if poly is None:
            continue
        cls_id = CLASS_TO_ID[f"{s['color']}_{pose_labels[si]}"]
        lines.append(f"{cls_id} " + " ".join(f"{v:.5f}" for v in poly))
    cv2.imwrite(str(img_out), sub_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    lbl_out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def generate_recursive_hires_dataset(
    out_dir: Path,
    residual_profile_path: Path | None,
    n_scenes: int = 450,
    val_frac: float = 0.12,
    seed: int = 20270111,
) -> dict[str, Any]:
    t0 = time.time()
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    weights = {
        "dense_touching_fallen_pile_prob": 0.72,
        "tight_dark_backrank_cluster_prob": 0.75,
        "border_edge_upright_prob": 0.65,
        "arm_cast_shadow_heavy_prob": 0.75,
        "sahi_2x2_tile_crops_per_scene": 2,
        "cluster_zoom_crops_per_scene": 1,
        "hard_negative_empty_frac": 0.08,
    }
    if residual_profile_path and residual_profile_path.exists():
        rp = json.loads(residual_profile_path.read_text())
        weights.update(rp.get("synth_targeting_weights", {}))

    calib = json.loads(CALIB_V7.read_text())
    stable = json.loads(STABLE_POSES_JSON.read_text())["pieces"]
    model, meta = GEN_BASE.build_template_model(calib)
    data = mujoco.MjData(model)

    renderer = mujoco.Renderer(model, height=FULL_H, width=FULL_W, max_geom=2000)
    scn_opt = mujoco.MjvOption()
    scn_opt.geomgroup[3] = 0

    cam_remaps = {}
    base_cam_poses = {}
    for ck in ("top", "side", "low_opp"):
        c = calib["cameras"][ck]
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, f"{ck}_cam")
        base_cam_poses[ck] = (cid, model.cam_pos[cid].copy(), model.cam_quat[cid].copy())
        x0, y0, x1, y1 = LY3.compute_workspace_roi_bbox(c, FULL_W, FULL_H)
        K = np.array(c["K"], dtype=np.float64)
        dist = np.array(c["dist"], dtype=np.float64)
        fy_mj = float(K[1, 1]) / 1.25
        K_mj = np.array([[fy_mj, 0.0, FULL_W * 0.5], [0.0, fy_mj, FULL_H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        pts = np.stack([xx.ravel(), yy.ravel()], axis=-1).reshape(-1, 1, 2)
        und = cv2.undistortPoints(pts, K, dist, P=K_mj).reshape(y1 - y0, x1 - x0, 2)
        cam_remaps[ck] = (und[:, :, 0].copy(), und[:, :, 1].copy())

    arm_jnames = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    arm_qadr = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in arm_jnames]
    q_park = np.deg2rad(np.array(calib["servo_q_static_mj_deg"], dtype=np.float64))
    dist_bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, dn) for dn in meta["distractors"]]

    slot_info = []
    for s in meta["slots"]:
        si = s["slot"]
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"fj_{si:02d}")
        vgid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"v_{si:02d}")
        fgid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"f_{si:02d}")
        slot_info.append({**s, "qadr": int(model.jnt_qposadr[jid]), "vgid": int(vgid), "fgid": int(fgid)})

    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    yaml_lines = [
        f"path: {out_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(CLASS_NAMES)}",
        "names:",
    ] + [f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES)]
    (out_dir / "dataset.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    n_val = max(1, int(round(n_scenes * val_frac)))
    total_imgs = 0
    total_objs = 0
    counts_by_scale = {"full_roi": 0, "sahi_2x2_tile": 0, "cluster_zoom": 0}

    for sc in range(n_scenes):
        split = "val" if sc < n_val else "train"
        mujoco.mj_resetData(model, data)

        # Arm pose DR (including overhead cast-shadow hover poses!)
        q_arm = q_park.copy()
        if rng.random() < 0.55:
            q_arm += np_rng.uniform(-0.20, 0.20, size=6)
        else:
            q_arm[0] = rng.uniform(-0.90, 0.90)
            q_arm[1] = rng.uniform(-1.35, -0.20)
            q_arm[2] = rng.uniform(0.40, 1.55)
            q_arm[3] = rng.uniform(0.30, 1.45)
            q_arm[4] = rng.uniform(-1.6, 1.6)
            q_arm[5] = rng.uniform(0.1, 0.9)
        for k, adr in enumerate(arm_qadr):
            data.qpos[adr] = float(q_arm[k])

        # Heavy contrast lighting DR (dark-on-shadow + bright white-on-light glare!)
        amb_h = rng.uniform(0.10, 0.36)
        dif_h = rng.uniform(0.25, 0.65)
        spc_h = rng.uniform(0.08, 0.32)
        model.vis.headlight.ambient[:] = [amb_h, amb_h * rng.uniform(0.95, 1.05), amb_h * rng.uniform(0.90, 1.05)]
        model.vis.headlight.diffuse[:] = [dif_h, dif_h * rng.uniform(0.94, 1.04), dif_h * rng.uniform(0.88, 1.04)]
        model.vis.headlight.specular[:] = [spc_h, spc_h, spc_h]

        model.light_pos[0] = np.array([rng.uniform(-0.65, 0.70), rng.uniform(-0.65, 0.65), rng.uniform(0.42, 1.15)])
        model.light_dir[0] = -model.light_pos[0] / (np.linalg.norm(model.light_pos[0]) + 1e-6)
        lum0 = rng.uniform(0.42, 1.02)
        model.light_diffuse[0] = np.array([lum0, lum0 * rng.uniform(0.90, 1.03), lum0 * rng.uniform(0.82, 1.02)])
        lum1 = rng.uniform(0.08, 0.48)
        model.light_diffuse[1] = np.array([lum1, lum1, lum1 * rng.uniform(0.92, 1.10)])
        bw_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "back_wall")
        model.geom_rgba[bw_gid] = np.array([rng.uniform(0.58, 0.98), rng.uniform(0.58, 0.98), rng.uniform(0.56, 0.96), 1.0])

        # Procedural unlabeled distractors (paperclips, black cables, white cards)
        for dbid in dist_bids:
            if rng.random() < 0.78:
                side_d = rng.choice([0, 1, 2, 3])
                if side_d == 0:
                    dx, dy = rng.uniform(-0.18, 0.22), rng.uniform(-0.22, -0.155)
                elif side_d == 1:
                    dx, dy = rng.uniform(-0.22, -0.155), rng.uniform(-0.18, 0.18)
                elif side_d == 2:
                    dx, dy = rng.uniform(0.155, 0.22), rng.uniform(-0.18, 0.18)
                else:
                    dx, dy = rng.uniform(-0.18, 0.22), rng.uniform(0.155, 0.22)
                model.body_pos[dbid] = [dx, dy, TABLE_Z + 0.004]
                q_d = Rotation.from_euler("xyz", [rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), rng.uniform(0, 6.28)]).as_quat()
                model.body_quat[dbid] = [q_d[3], q_d[0], q_d[1], q_d[2]]
            else:
                model.body_pos[dbid] = [3.5, 3.5, -0.02]

        is_hard_neg = rng.random() < float(weights["hard_negative_empty_frac"])
        n_active = rng.randint(0, 3) if is_hard_neg else rng.randint(22, 32)
        active_slots = rng.sample(slot_info, n_active)
        active_set = {s["slot"] for s in active_slots}
        for s in slot_info:
            if s["slot"] not in active_set:
                data.qpos[s["qadr"] : s["qadr"] + 3] = [3.0 + 0.05 * s["slot"], 3.0, 0.05]
                data.qpos[s["qadr"] + 3 : s["qadr"] + 7] = [1.0, 0.0, 0.0, 0.0]

        w_rgb = np.array([rng.uniform(0.58, 0.96), rng.uniform(0.48, 0.84), rng.uniform(0.32, 0.66), 1.0])
        b_rgb = np.array([rng.uniform(0.025, 0.21), rng.uniform(0.014, 0.095), rng.uniform(0.010, 0.065), 1.0])

        # Residual-targeted arrangement patterns:
        #   - 1-2 tight touching fallen piles (radius ~38 mm, 4-7 pieces leaning/touching!)
        #   - Tight dark-on-dark walnut back-rank clusters (rank 7-8, 22-30 mm spacing!)
        #   - Border-edge upright pieces (rank 1/8, file A/H)
        pile1 = (rng.uniform(-0.065, 0.055), rng.uniform(-0.065, 0.055))
        pile2 = (rng.uniform(-0.065, 0.055), rng.uniform(-0.065, 0.055))
        dark_cluster_x = rng.choice([rng.uniform(0.065, 0.115), rng.uniform(-0.115, -0.065)])
        dark_cluster_y = rng.uniform(-0.085, 0.085)
        fallen_frac = rng.uniform(0.30, 0.62)

        placed_xy: list[tuple[float, float, float]] = []
        pose_labels: dict[int, str] = {}
        for s in active_slots:
            col, pt = s["color"], s["piece_type"]
            model.geom_rgba[s["vgid"]] = w_rgb * rng.uniform(0.88, 1.10) if col == "white" else b_rgb * rng.uniform(0.78, 1.22)
            model.geom_rgba[s["vgid"], 3] = 1.0

            is_fallen = rng.random() < fallen_frac
            pc = "fallen" if is_fallen else "upright"
            pose_labels[s["slot"]] = pc
            st = stable[pt][pc]
            min_r = 0.019 if is_fallen else 0.0185

            px, py, z_surf = 0.0, 0.0, 0.0
            for _ in range(45):
                r_m = rng.random()
                if is_fallen and r_m < float(weights["dense_touching_fallen_pile_prob"]):
                    pc_c = pile1 if rng.random() < 0.6 else pile2
                    px = float(np.clip(pc_c[0] + rng.gauss(0, 0.038), -0.115, 0.115))
                    py = float(np.clip(pc_c[1] + rng.gauss(0, 0.038), -0.115, 0.115))
                    z_surf = 0.0
                elif (not is_fallen) and col == "black" and r_m < float(weights["tight_dark_backrank_cluster_prob"]):
                    px = float(np.clip(dark_cluster_x + rng.gauss(0, 0.026), -0.116, 0.116))
                    py = float(np.clip(dark_cluster_y + rng.gauss(0, 0.055), -0.116, 0.116))
                    z_surf = 0.0
                elif (not is_fallen) and r_m < float(weights["border_edge_upright_prob"]):
                    edge_k = rng.choice([0, 1, 2, 3])
                    if edge_k == 0:
                        px, py = rng.uniform(0.085, 0.116), rng.uniform(-0.116, 0.116)
                    elif edge_k == 1:
                        px, py = rng.uniform(-0.116, -0.085), rng.uniform(-0.116, 0.116)
                    elif edge_k == 2:
                        px, py = rng.uniform(-0.116, 0.116), rng.uniform(0.085, 0.116)
                    else:
                        px, py = rng.uniform(-0.116, 0.116), rng.uniform(-0.116, -0.085)
                    z_surf = 0.0
                elif r_m < 0.92:
                    px, py, z_surf = rng.uniform(-0.116, 0.116), rng.uniform(-0.116, 0.116), 0.0
                else:
                    side_e = rng.choice([0, 1, 2])
                    if side_e == 0:
                        px, py = rng.uniform(-0.14, 0.14), rng.uniform(-0.165, -0.148)
                    elif side_e == 1:
                        px, py = rng.uniform(-0.165, -0.148), rng.uniform(-0.12, 0.12)
                    else:
                        px, py = rng.uniform(0.148, 0.165), rng.uniform(-0.12, 0.12)
                    z_surf = TABLE_Z
                if all(math.hypot(px - ox, py - oy) >= max(min_r, orad) for ox, oy, orad in placed_xy):
                    break
            placed_xy.append((px, py, min_r))

            yaw = rng.uniform(0.0, 2.0 * math.pi)
            qb = st["quat_wxyz"]
            R_tot = Rotation.from_euler("z", yaw) * Rotation.from_quat([qb[1], qb[2], qb[3], qb[0]])
            q_xyzw = R_tot.as_quat()
            z_drop = float(st["z_above_board_m"]) + (rng.uniform(0.002, 0.014) if is_fallen else 0.002)
            data.qpos[s["qadr"] : s["qadr"] + 3] = [px, py, z_surf + z_drop]
            data.qpos[s["qadr"] + 3 : s["qadr"] + 7] = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]

        n_settle = 110 if n_active > 0 else 5
        for _ in range(n_settle):
            for k, adr in enumerate(arm_qadr):
                data.qpos[adr] = float(q_arm[k])
            mujoco.mj_step(model, data)

        for s in active_slots:
            q = data.qpos[s["qadr"] + 3 : s["qadr"] + 7]
            R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
            pose_labels[s["slot"]] = "upright" if float(R[2, 2]) > 0.72 else "fallen"

        for ck in ("top", "side", "low_opp"):
            cid, cpos0, cquat0 = base_cam_poses[ck]
            model.cam_pos[cid] = cpos0 + np_rng.uniform(-0.007, 0.007, size=3)
            dq_cam = Rotation.from_euler("xyz", np_rng.uniform(-1.5, 1.5, size=3), degrees=True)
            R0 = Rotation.from_quat([cquat0[1], cquat0[2], cquat0[3], cquat0[0]])
            q_new = (R0 * dq_cam).as_quat()
            model.cam_quat[cid] = np.array([q_new[3], q_new[0], q_new[1], q_new[2]])
            mujoco.mj_forward(model, data)

            mapx, mapy = cam_remaps[ck]
            ch, cw = mapx.shape
            renderer.disable_segmentation_rendering()
            renderer.update_scene(data, camera=f"{ck}_cam", scene_option=scn_opt)
            rgb = renderer.render()
            bgr_w = cv2.remap(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), mapx, mapy, cv2.INTER_LINEAR, borderValue=(0, 0, 0))

            gamma = rng.uniform(0.72, 1.35)
            bgr_f = np.clip((bgr_w.astype(np.float32) / 255.0) ** gamma, 0.0, 1.0)
            bgr_f *= np_rng.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)
            if rng.random() < 0.55:
                bgr_f += np_rng.normal(0.0, rng.uniform(0.005, 0.022), size=bgr_f.shape).astype(np.float32)
            bgr_out = np.clip(bgr_f * 255.0, 0, 255).astype(np.uint8)
            if rng.random() < 0.20:
                bgr_out = cv2.GaussianBlur(bgr_out, (3, 3), rng.uniform(0.3, 0.8))

            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera=f"{ck}_cam", scene_option=scn_opt)
            seg_raw = renderer.render()
            renderer.disable_segmentation_rendering()
            seg_id = np.where(seg_raw[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg_raw[:, :, 0], -1)
            seg_w = cv2.remap(seg_id.astype(np.int32), mapx, mapy, cv2.INTER_NEAREST, borderValue=-1)

            full_areas: dict[int, int] = {}
            inst_centers: list[tuple[float, float]] = []
            for s in active_slots:
                m_i = (seg_w == s["vgid"]) | (seg_w == s["fgid"])
                a_i = int(m_i.sum())
                full_areas[s["slot"]] = a_i
                if a_i >= 140:
                    ys_i, xs_i = np.where(m_i)
                    inst_centers.append((float(xs_i.mean()), float(ys_i.mean())))

            # 1) Full workspace RoI sample
            stem = f"hires_sc{sc:04d}_{ck}"
            n_o = _emit_crop_sample(
                bgr_out, seg_w, (0, 0, cw, ch), active_slots, pose_labels, full_areas,
                out_dir / "images" / split / f"{stem}_full.jpg",
                out_dir / "labels" / split / f"{stem}_full.txt",
                min_vis_frac=0.25, min_area_px=140,
            )
            total_imgs += 1; total_objs += n_o; counts_by_scale["full_roi"] += 1

            # 2) SAHI 2x2 overlapping tiles (28% overlap matching `libreyolo26_s3.py` 1:1!)
            mx, my = cw // 2, ch // 2
            ov_x, ov_y = int(cw * 0.14), int(ch * 0.14)
            quads = [
                (0, 0, min(cw, mx + ov_x), min(ch, my + ov_y)),
                (max(0, mx - ov_x), 0, cw, min(ch, my + ov_y)),
                (0, max(0, my - ov_y), min(cw, mx + ov_x), ch),
                (max(0, mx - ov_x), max(0, my - ov_y), cw, ch),
            ]
            k_tiles = int(weights.get("sahi_2x2_tile_crops_per_scene", 2)) if split == "train" else 1
            for ti, qrect in enumerate(rng.sample(quads, min(k_tiles, len(quads)))):
                n_t = _emit_crop_sample(
                    bgr_out, seg_w, qrect, active_slots, pose_labels, full_areas,
                    out_dir / "images" / split / f"{stem}_t{ti}.jpg",
                    out_dir / "labels" / split / f"{stem}_t{ti}.txt",
                    min_vis_frac=0.30, min_area_px=130,
                )
                total_imgs += 1; total_objs += n_t; counts_by_scale["sahi_2x2_tile"] += 1

            # 3) Crowded Cluster-Zoom crop centered on densest 4+ cluster!
            if split == "train" and len(inst_centers) >= 4 and int(weights.get("cluster_zoom_crops_per_scene", 1)) > 0:
                pts_c = np.array(inst_centers)
                best_cnt, best_idx = 0, 0
                for ci in range(len(pts_c)):
                    cnt = int((np.linalg.norm(pts_c - pts_c[ci], axis=1) <= 190.0).sum())
                    if cnt > best_cnt:
                        best_cnt, best_idx = cnt, ci
                if best_cnt >= 3:
                    cx_c, cy_c = int(pts_c[best_idx, 0]), int(pts_c[best_idx, 1])
                    half_w = rng.randint(240, 340)
                    half_h = rng.randint(200, 300)
                    zx0, zy0 = max(0, cx_c - half_w), max(0, cy_c - half_h)
                    zx1, zy1 = min(cw, cx_c + half_w), min(ch, cy_c + half_h)
                    if (zx1 - zx0) >= 280 and (zy1 - zy0) >= 240:
                        n_z = _emit_crop_sample(
                            bgr_out, seg_w, (zx0, zy0, zx1, zy1), active_slots, pose_labels, full_areas,
                            out_dir / "images" / split / f"{stem}_cz.jpg",
                            out_dir / "labels" / split / f"{stem}_cz.txt",
                            min_vis_frac=0.32, min_area_px=150,
                        )
                        total_imgs += 1; total_objs += n_z; counts_by_scale["cluster_zoom"] += 1

        if (sc + 1) % 50 == 0 or sc + 1 == n_scenes:
            el = time.time() - t0
            print(f"  [GEN HIRES-REC] scene {sc+1:4d}/{n_scenes} | imgs={total_imgs} objs={total_objs} scales={counts_by_scale} | {el:.1f}s")

    manifest = {
        "schema": "zk0-synth-hires-manifest-v1",
        "out_dir": str(out_dir),
        "n_scenes": n_scenes,
        "total_images": total_imgs,
        "total_objects": total_objs,
        "counts_by_scale": counts_by_scale,
        "n_real_frames": 0,
        "residual_profile": str(residual_profile_path) if residual_profile_path else None,
        "weights_used": weights,
        "wall_s": round(time.time() - t0, 1),
    }
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"=== GEN HIRES-REC DONE: {total_imgs} imgs ({counts_by_scale}), {total_objs} objs, n_real_frames=0 ({manifest['wall_s']}s) ===")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "cache_v33" / "synth_wegiel_v33_hires_iter1")
    ap.add_argument("--residuals", type=Path, default=None)
    ap.add_argument("--scenes", type=int, default=450)
    ap.add_argument("--seed", type=int, default=20270111)
    args = ap.parse_args()
    generate_recursive_hires_dataset(args.out, args.residuals, n_scenes=args.scenes, seed=args.seed)
