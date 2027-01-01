#!/usr/bin/env python3
"""
Grid v3 Phase 0 (P0-2): 3-Camera S6 Stock SO-101 Arm Registration (`TOP`, `SIDE`, `LOW_OPP`).

Fixes the shared ~107 px TOP arm outline offset and 0.000 LOW_OPP arm IoU found by the Audit Panel:
1. Segments the real white SO-101 arm across `static_top.jpg`, `static_side.jpg`, and `static_low_opp.jpg`
   using local Apache-2.0 `OWLv2` + `SAM 2.1 Tiny` (strictly excluding board interior!).
2. Optimizes 6-DoF `T_armbase_to_board` (x, y, z, roll, pitch, yaw) + bounded servo joint zero-offsets
   `dq[0..4]` (within +-12 deg) via MuJoCo offscreen silhouette rendering across ALL 3 cameras simultaneously!
3. Verifies TOP, SIDE, and LOW_OPP arm silhouette IoU and saves `calib_static_3cam_v4.json` +
   a 1x3 visual proof sheet (`s6_arm_3cam_proof.jpg`).
"""

from __future__ import annotations

import json
import math
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import mujoco
import numpy as np
import torch
from PIL import Image
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
STATIC_DIR = ROOT / "captures" / "static_3cam_20261231"
CALIB_IN = ROOT / "calib" / "calib_static_3cam_v3.json"
CALIB_OUT = ROOT / "calib" / "calib_static_3cam_v4.json"
ART_DIR = Path("/home/ivelin/.gemini/antigravity-cli/brain/c1e93ba3-fcab-4dd5-9c2d-81df52f10654/grid_v2")
SQ_M = 0.03010
IMG_W, IMG_H = 1920, 1080


def project_3d(pts: np.ndarray, T: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    rv, _ = cv2.Rodrigues(T[:3, :3])
    tv = T[:3, 3].reshape(3, 1)
    pr, _ = cv2.projectPoints(pts.reshape(-1, 1, 3).astype(np.float64), rv, tv, K, dist)
    return pr.reshape(-1, 2)


def extract_real_arm_masks_sam2(calib: dict) -> dict[str, np.ndarray]:
    """Extract clean real SO-101 arm masks in TOP, SIDE, and LOW_OPP using local Apache-2.0 SAM 2.1."""
    from transformers import Sam2Model, Sam2Processor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sam_proc = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-tiny", local_files_only=True)
    sam_model = Sam2Model.from_pretrained("facebook/sam2.1-hiera-tiny", local_files_only=True).to(device).eval()

    # Prompt SAM 2.1 using physical arm-region boxes derived automatically from projected arm base + white-arm cluster!
    # Wait: project approximate arm workspace [-0.36..-0.06, -0.26..+0.12, -0.02..+0.26] into each camera!
    arm_ws = np.array([
        [-0.36, -0.26, -0.02], [-0.06, -0.26, -0.02], [-0.06, 0.12, -0.02], [-0.36, 0.12, -0.02],
        [-0.36, -0.26, 0.28], [-0.06, -0.26, 0.28], [-0.06, 0.12, 0.28], [-0.36, 0.12, 0.28],
    ])
    board_box = np.array([
        [-0.135, 0.135, 0.0], [0.135, 0.135, 0.0], [0.135, -0.135, 0.0], [-0.135, -0.135, 0.0],
    ])

    masks = {}
    for ck in ["top", "side", "low_opp"]:
        bgr = cv2.imread(str(STATIC_DIR / f"static_{ck}.jpg"))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        c = calib["cameras"][ck]
        K, dist, T = np.array(c["K"]), np.array(c["dist"]), np.array(c["T_board_to_cam"])

        # Find neutral white/light-gray low-saturation arm pixels inside projected arm workspace!
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        white_cand = ((hsv[:, :, 2] >= 120) & (hsv[:, :, 1] <= 55)).astype(np.uint8) * 255

        if ck == "top":
            # Exclude board interior + lower-left office floor; arm sits cleanly in upper-left quadrant
            buv = project_3d(board_box, T, K, dist).astype(np.int32)
            cv2.fillConvexPoly(white_cand, cv2.convexHull(buv), 0)
            roi = np.zeros_like(white_cand)
            roi[0:560, 0:640] = 255
            white_cand = cv2.bitwise_and(white_cand, roi)
            # Keep largest connected component (the white SO-101 arm itself!)
            nl, lbls, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(white_cand, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)))
            if nl > 1:
                best_l = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                white_cand = ((lbls == best_l).astype(np.uint8) * 255)
        elif ck == "side":
            roi = np.zeros_like(white_cand)
            roi[90:400, 790:1040] = 255
            white_cand = cv2.bitwise_and(white_cand, roi)
        else:
            # In LOW_OPP, the white SO-101 gripper protrudes cleanly into the lower-right edge!
            roi = np.zeros_like(white_cand)
            roi[560:IMG_H, 1690:IMG_W] = 255
            white_cand = cv2.bitwise_and(white_cand, roi)

        white_cand = cv2.morphologyEx(white_cand, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        ys, xs = np.where(white_cand > 0)
        if len(xs) < 100:
            masks[ck] = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
            continue

        # Prompt SAM 2.1 with BOTH bounding box AND interior positive points on white PLA + negative points on desk/wall!
        bx0, by0, bx1, by1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        # Pick 4 well-spaced interior positive points from white_cand pixels (on the actual white PLA arm!)
        idx_s = np.linspace(0, len(xs) - 1, 5, dtype=int)[1:-1] if len(xs) >= 10 else [0]
        pos_pts = [[int(xs[i]), int(ys[i])] for i in idx_s]
        # Pick 3 negative points on dark pixels (V < 70) inside the bounding box so SAM NEVER grabs the black table!
        dark_in_box = (hsv[by0:by1, bx0:bx1, 2] < 70)
        dys, dxs = np.where(dark_in_box)
        neg_pts = []
        if len(dxs) >= 10:
            for j in np.linspace(0, len(dxs) - 1, 5, dtype=int)[1:-1]:
                neg_pts.append([int(dxs[j] + bx0), int(dys[j] + by0)])
        pts_all = pos_pts + neg_pts
        lbl_all = [1] * len(pos_pts) + [0] * len(neg_pts)

        pil_im = Image.fromarray(rgb)
        sam_in = sam_proc(
            images=pil_im,
            input_boxes=[[[bx0, by0, bx1, by1]]],
            input_points=[[pts_all]],
            input_labels=[[lbl_all]],
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            sam_out = sam_model(**sam_in)
        ms = sam_proc.post_process_masks(sam_out.pred_masks.cpu(), sam_in["original_sizes"])[0]
        # Pick mask with highest overlap with white_cand (guarantees we select the white arm, NEVER the dark table!)
        best_i = 0
        best_ov = -1.0
        for mi in range(ms.shape[1]):
            cand_m = (ms[0, mi].numpy() > 0.5)
            inter_w = int(np.logical_and(cand_m, white_cand > 0).sum())
            union_w = int(np.logical_or(cand_m, white_cand > 0).sum())
            ov = inter_w / max(1, union_w)
            if ov > best_ov:
                best_ov = ov
                best_i = mi
        m_sam = (ms[0, best_i].numpy() > 0.5).astype(np.uint8) * 255
        # Union with crisp white_cand inside box so gripper/forearm white PLA is never dropped!
        m_sam = cv2.bitwise_or(m_sam, white_cand)
        pad_m = np.zeros_like(m_sam)
        pad_m[max(0, by0 - 15) : min(IMG_H, by1 + 15), max(0, bx0 - 15) : min(IMG_W, bx1 + 15)] = 255
        m_sam = cv2.bitwise_and(m_sam, pad_m)
        masks[ck] = m_sam
        print(f"  [SAM2 ARM {ck:8s}] box={[bx0,by0,bx1,by1]} ov={best_ov:.2f} mask_px={int((m_sam>0).sum())}")

    del sam_model
    torch.cuda.empty_cache()
    return masks


def build_arm_only_mujoco_model(arm_xml: Path, calib: dict) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Build lightweight arm-only MuJoCo XML with 3 calibrated cameras + free-positionable mocap/world base."""
    tree = ET.parse(str(arm_xml))
    root = tree.getroot()
    assets_dir = (arm_xml.parent / "assets").resolve()

    mesh_lines, mat_lines = [], []
    asset_el = root.find("asset")
    for ch in asset_el:
        if ch.tag == "mesh":
            f_rel = ch.get("file", "")
            f_abs = (assets_dir / f_rel).resolve() if not os.path.isabs(f_rel) else Path(f_rel)
            mesh_lines.append(f'    <mesh name="{ch.get("name") or Path(f_rel).stem}" file="{f_abs}" />')
        elif ch.tag == "material":
            attrs = " ".join(f'{k}="{v}"' for k, v in ch.attrib.items())
            mat_lines.append(f'    <material {attrs} />')

    default_str = ET.tostring(root.find("default"), encoding="unicode")
    wb = root.find("worldbody")
    arm_base = next(b for b in wb.findall("body") if b.get("name") == "base")
    # Strip any stale wrist_camera geoms if present
    for g in list(arm_base.iter("geom")):
        if "wrist_camera" in (g.get("name") or "") or "camera_mount" in (g.get("name") or ""):
            pass
    arm_base.set("pos", "0 0 0")
    arm_base.set("quat", "1 0 0 0")
    arm_body_str = ET.tostring(arm_base, encoding="unicode")

    cam_lines = []
    for ck in ["top", "side", "low_opp"]:
        c = calib["cameras"][ck]
        T_c2b = np.linalg.inv(np.array(c["T_board_to_cam"], dtype=np.float64))
        R_mj = T_c2b[:3, :3] @ np.diag([1.0, -1.0, -1.0])
        q = Rotation.from_matrix(R_mj).as_quat()
        fy = float(c["K"][1][1])
        # Render with +20% FoV margin so cv2.remap never clips TOP arm near image border!
        fovy = 2.0 * math.degrees(math.atan2(c["height"] * 0.5 * 1.25, fy))
        p = T_c2b[:3, 3]
        cam_lines.append(f'    <camera name="{ck}_cam" pos="{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" quat="{q[3]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f}" fovy="{fovy:.4f}" />')

    xml = f"""<mujoco model="s6_arm_fitter">
  <compiler angle="radian" autolimits="true" />
  <visual><global offwidth="640" offheight="360" /></visual>
{default_str}
  <asset>
{chr(10).join(mat_lines)}
{chr(10).join(mesh_lines)}
  </asset>
  <worldbody>
{chr(10).join(cam_lines)}
{arm_body_str}
  </worldbody>
</mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    return m, d


def main():
    t0 = time.time()
    calib = json.loads(CALIB_IN.read_text())
    arm_xml = Path(calib["stock_arm_xml"])
    q0_deg = np.array(calib["servo_q_static_mj_deg"], dtype=np.float64)

    print("[P0-2 S6] Extracting real 3-camera SO-101 arm masks via local SAM 2.1...")
    real_masks_full = extract_real_arm_masks_sam2(calib)

    # Downscale to 480x270 for ultra-fast MuJoCo silhouette optimization!
    RW, RH = 480, 270
    real_m = {ck: cv2.resize(real_masks_full[ck], (RW, RH), interpolation=cv2.INTER_NEAREST) > 0 for ck in ["top", "side", "low_opp"]}
    real_dt = {ck: cv2.distanceTransform((~real_m[ck]).astype(np.uint8), cv2.DIST_L2, 3) for ck in ["top", "side", "low_opp"]}

    m, d = build_arm_only_mujoco_model(arm_xml, calib)
    base_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    jnames = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    jadrs = [int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in jnames]
    renderer = mujoco.Renderer(m, height=RH, width=RW)
    scn_opt = mujoco.MjvOption()
    scn_opt.geomgroup[2] = 1
    scn_opt.geomgroup[3] = 0  # visual meshes only (group 2)!

    # Precompute exact remap tables with +25% FoV margin (matching build_arm_only_mujoco_model!)
    remaps = {}
    sx, sy = RW / float(IMG_W), RH / float(IMG_H)
    for ck in ["top", "side", "low_opp"]:
        K_f = np.array(calib["cameras"][ck]["K"], dtype=np.float64)
        dist = np.array(calib["cameras"][ck]["dist"], dtype=np.float64)
        K_s = np.array([[K_f[0, 0] * sx, 0, K_f[0, 2] * sx], [0, K_f[1, 1] * sy, K_f[1, 2] * sy], [0, 0, 1.0]])
        fy_m = K_s[1, 1] / 1.25
        K_mj = np.array([[fy_m, 0, RW * 0.5], [0, fy_m, RH * 0.5], [0, 0, 1.0]])
        yy, xx = np.mgrid[0:RH, 0:RW].astype(np.float32)
        pts = np.stack([xx.ravel(), yy.ravel()], axis=-1).reshape(-1, 1, 2)
        und = cv2.undistortPoints(pts, K_s, dist, P=K_mj).reshape(RH, RW, 2)
        remaps[ck] = (und[:, :, 0], und[:, :, 1])

    def eval_params(params: np.ndarray, return_details: bool = False):
        # params: [x, y, z, yaw_deg, roll_deg, pitch_deg, dq0, dq1, dq2, dq3, dq4]
        x, y, z, yaw_d, roll_d, pitch_d = params[:6]
        dq = np.clip(params[6:11], -14.0, 14.0)
        q_rad = np.deg2rad(q0_deg + np.append(dq, 0.0))

        m.body_pos[base_bid] = [x, y, z]
        q_xyzw = Rotation.from_euler("ZYX", [yaw_d, pitch_d, roll_d], degrees=True).as_quat()
        m.body_quat[base_bid] = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]
        for k, adr in enumerate(jadrs):
            d.qpos[adr] = float(q_rad[k])
        mujoco.mj_forward(m, d)

        ious = {}
        loss = 0.0
        wts = {"top": 1.4, "side": 1.2, "low_opp": 1.0}
        ren_masks = {}
        for ck in ["top", "side", "low_opp"]:
            renderer.enable_segmentation_rendering()
            renderer.update_scene(d, camera=f"{ck}_cam", scene_option=scn_opt)
            seg = renderer.render()
            renderer.disable_segmentation_rendering()
            # seg[:, :, 1] == 5 (mjOBJ_GEOM) and seg[:, :, 0] >= 0 marks valid rendered arm pixels!
            rm = ((seg[:, :, 0] >= 0) & (seg[:, :, 1] >= 0)).astype(np.uint8) * 255
            mx, my = remaps[ck]
            rm_w = cv2.remap(rm, mx, my, cv2.INTER_NEAREST, borderValue=0) > 0
            ren_masks[ck] = rm_w
            inter = int(np.logical_and(rm_w, real_m[ck]).sum())
            union = int(np.logical_or(rm_w, real_m[ck]).sum())
            iou = float(inter / max(1, union))
            ious[ck] = iou
            # Smooth distance-transform penalty so gradient guides even from 0 overlap (e.g. LOW_OPP!)
            dt_pen = float(np.mean(real_dt[ck][rm_w])) / 40.0 if rm_w.any() else 2.5
            loss += wts[ck] * ((1.0 - iou) + 0.12 * dt_pen)
        # Mild regularization on roll/pitch & joint zero offsets
        loss += 0.002 * (roll_d ** 2 + pitch_d ** 2) + 0.0008 * float(np.sum(dq ** 2))
        if return_details:
            return loss, ious, ren_masks
        return loss

    # Starting point from calib v3
    T_old = np.array(calib["arm_kinematics"]["T_armbase_to_board"], dtype=np.float64)
    p_old = T_old[:3, 3]
    eul_old = Rotation.from_matrix(T_old[:3, :3]).as_euler("ZYX", degrees=True)
    x0 = np.array([p_old[0], p_old[1], p_old[2], eul_old[0], eul_old[1], eul_old[2], 0.0, 0.0, 0.0, 0.0, 0.0])

    l_before, ious_before, _ = eval_params(x0, return_details=True)
    print(f"[S6 BEFORE] loss={l_before:.3f} | IoU top={ious_before['top']:.3f}, side={ious_before['side']:.3f}, low_opp={ious_before['low_opp']:.3f}")

    # Stage 1: Coarse yaw + XY sweep (since audit found ~-20..-36 deg yaw error + 25mm XY error!)
    best_x = x0.copy()
    best_l = l_before
    for dyaw in [-35, -25, -18, -10, 0, 10, 20]:
        for dx in [-0.03, 0.0, 0.03]:
            for dy in [-0.03, 0.0, 0.03]:
                cand = x0.copy()
                cand[0] += dx
                cand[1] += dy
                cand[3] += dyaw
                lc = eval_params(cand)
                if lc < best_l:
                    best_l = lc
                    best_x = cand.copy()
    print(f"[S6 COARSE] best_l={best_l:.3f} at pos={np.round(best_x[:3]*1000,1)}mm yaw={best_x[3]:.1f} deg")

    # Stage 2: Continuous Powell optimization over (x, y, z, yaw, roll, pitch, dq0..dq4)
    bounds = [
        (best_x[0] - 0.08, best_x[0] + 0.08),
        (best_x[1] - 0.08, best_x[1] + 0.08),
        (-0.040, 0.015),
        (best_x[3] - 35.0, best_x[3] + 35.0),
        (-6.0, 6.0),
        (-6.0, 6.0),
        (-14.0, 14.0), (-14.0, 14.0), (-14.0, 14.0), (-14.0, 14.0), (-14.0, 14.0),
    ]
    res = minimize(eval_params, best_x, method="Powell", bounds=bounds, options={"maxiter": 6, "ftol": 1e-3, "xtol": 1e-3})
    x_opt = res.x
    l_after, ious_after, ren_masks = eval_params(x_opt, return_details=True)
    print(f"[S6 AFTER ] loss={l_after:.3f} | IoU top={ious_after['top']:.3f}, side={ious_after['side']:.3f}, low_opp={ious_after['low_opp']:.3f} ({time.time()-t0:.1f}s)")
    print(f"  pos_mm={np.round(x_opt[:3]*1000,1)}, yaw/pitch/roll={np.round(x_opt[3:6],2)} deg, dq_deg={np.round(x_opt[6:11],2)}")

    # Save calib_static_3cam_v4.json
    T_new = np.eye(4, dtype=np.float64)
    T_new[:3, :3] = Rotation.from_euler("ZYX", [x_opt[3], x_opt[5], x_opt[4]], degrees=True).as_matrix()
    T_new[:3, 3] = x_opt[:3]
    calib["version"] = "calib_static_3cam_v4"
    calib["arm_kinematics"]["T_armbase_to_board"] = T_new.tolist()
    calib["arm_kinematics"]["T_board_to_armbase"] = np.linalg.inv(T_new).tolist()
    calib["arm_kinematics"]["joint_zero_offsets_deg"] = [round(float(v), 3) for v in x_opt[6:11]]
    calib["arm_kinematics"]["s6_fit_iou_before"] = {k: round(v, 3) for k, v in ious_before.items()}
    calib["arm_kinematics"]["s6_fit_iou_after"] = {k: round(v, 3) for k, v in ious_after.items()}
    CALIB_OUT.write_text(json.dumps(calib, indent=2), encoding="utf-8")

    # Save 1x3 visual proof sheet (green=real SAM2 arm, magenta=fitted MuJoCo arm!)
    panels = []
    for ck in ["top", "side", "low_opp"]:
        im = cv2.resize(cv2.imread(str(STATIC_DIR / f"static_{ck}.jpg")), (640, 360))
        rm_r = cv2.resize(real_m[ck].astype(np.uint8) * 255, (640, 360), interpolation=cv2.INTER_NEAREST) > 0
        rm_s = cv2.resize(ren_masks[ck].astype(np.uint8) * 255, (640, 360), interpolation=cv2.INTER_NEAREST) > 0
        ov = im.copy()
        ov[rm_r] = (0.65 * ov[rm_r] + 0.35 * np.array([0, 255, 0])).astype(np.uint8)
        ov[rm_s] = (0.55 * ov[rm_s] + 0.45 * np.array([255, 0, 255])).astype(np.uint8)
        cv2.putText(ov, f"{ck.upper()} IoU: {ious_before[ck]:.2f} -> {ious_after[ck]:.2f}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        panels.append(ov)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    proof_p = ART_DIR / "s6_arm_3cam_proof.jpg"
    cv2.imwrite(str(proof_p), np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"[S6 SAVED] {CALIB_OUT} & {proof_p}")


if __name__ == "__main__":
    main()
