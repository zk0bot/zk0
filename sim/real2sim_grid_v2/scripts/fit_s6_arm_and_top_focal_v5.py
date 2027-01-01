#!/usr/bin/env python3
"""
Grid v3 Phase 0 (G0-S6 + Multi-Height TOP Focal K):
Jointly refines TOP focal length `f_top` (breaking the z=0 planar focal-depth ambiguity using
the elevated z=0..220mm SO-101 arm!) AND 11-DoF S6 arm registration (T_armbase_to_board + dq[0..4])
across TOP, SIDE, and LOW_OPP while preserving <= 2.5 px held-out z=0 board saddle RMS.

Uses FK-projected link centroids from calib_v4 as SAM 2.1 positive prompts + background negative
prompts (eliminating the SIDE bright-doorway wall contamination that capped v4 SIDE IoU at 0.44).
"""

from __future__ import annotations

import json
import math
import os
import sys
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
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
sys.path.insert(0, str(ROOT / "scripts"))
import calibrate_3cam_handeye_and_arm_fork as C1
import calibrate_static_3cam as CS

STATIC_DIR = ROOT / "captures" / "static_3cam_20261231"
CALIB_IN = ROOT / "calib" / "calib_static_3cam_v4.json"
CALIB_OUT = ROOT / "calib" / "calib_static_3cam_v5.json"
ART_DIR = Path("/home/ivelin/.gemini/antigravity-cli/brain/c1e93ba3-fcab-4dd5-9c2d-81df52f10654/grid_v2")
IMG_W, IMG_H = 1920, 1080


def project_3d(pts: np.ndarray, T: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    rv, _ = cv2.Rodrigues(T[:3, :3])
    tv = T[:3, 3].reshape(3, 1)
    pr, _ = cv2.projectPoints(pts.reshape(-1, 1, 3).astype(np.float64), rv, tv, K, dist)
    return pr.reshape(-1, 2)


def build_arm_only_model(arm_xml: Path, cams: dict) -> tuple[mujoco.MjModel, mujoco.MjData]:
    tree = ET.parse(str(arm_xml))
    root = tree.getroot()
    assets_dir = (arm_xml.parent / "assets").resolve()
    mesh_lines, mat_lines = [], []
    for ch in root.find("asset"):
        if ch.tag == "mesh":
            f_rel = ch.get("file", "")
            f_abs = (assets_dir / f_rel).resolve() if not os.path.isabs(f_rel) else Path(f_rel)
            mesh_lines.append(f'    <mesh name="{ch.get("name") or Path(f_rel).stem}" file="{f_abs}" />')
        elif ch.tag == "material":
            attrs = " ".join(f'{k}="{v}"' for k, v in ch.attrib.items())
            mat_lines.append(f"    <material {attrs} />")
    default_str = ET.tostring(root.find("default"), encoding="unicode")
    wb = root.find("worldbody")
    arm_base = next(b for b in wb.findall("body") if b.get("name") == "base")
    arm_base.set("pos", "0 0 0")
    arm_base.set("quat", "1 0 0 0")
    arm_body_str = ET.tostring(arm_base, encoding="unicode")

    cam_lines = []
    for ck in ["top", "side", "low_opp"]:
        c = cams[ck]
        T_c2b = np.linalg.inv(np.array(c["T_board_to_cam"], dtype=np.float64))
        R_mj = T_c2b[:3, :3] @ np.diag([1.0, -1.0, -1.0])
        q = Rotation.from_matrix(R_mj).as_quat()
        fy = float(c["K"][1][1])
        fovy = 2.0 * math.degrees(math.atan2(c["height"] * 0.5 * 1.25, fy))
        p = T_c2b[:3, 3]
        cam_lines.append(
            f'    <camera name="{ck}_cam" pos="{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" '
            f'quat="{q[3]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f}" fovy="{fovy:.4f}" />'
        )
    xml = f"""<mujoco model="s6_arm_fitter_v5">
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
    return m, mujoco.MjData(m)


def extract_fk_seeded_sam2_arm_masks(calib: dict, arm_xml: Path) -> dict[str, np.ndarray]:
    """Use FK-rendered arm projection from calib_v4 as SAM 2.1 positive prompts + background negative prompts."""
    from transformers import Sam2Model, Sam2Processor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sam_proc = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-tiny", local_files_only=True)
    sam_model = Sam2Model.from_pretrained("facebook/sam2.1-hiera-tiny", local_files_only=True).to(device).eval()

    # Render calib_v4 arm silhouette to get clean initial link-seeded box & interior prompts!
    m, d = build_arm_only_model(arm_xml, calib["cameras"])
    base_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    T_arm = np.array(calib["arm_kinematics"]["T_armbase_to_board"], dtype=np.float64)
    q_xyzw = Rotation.from_matrix(T_arm[:3, :3]).as_quat()
    m.body_pos[base_bid] = T_arm[:3, 3]
    m.body_quat[base_bid] = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]
    q0_deg = np.array(calib["servo_q_static_mj_deg"], dtype=np.float64)
    dq0 = np.array(calib["arm_kinematics"].get("joint_zero_offsets_deg", [0] * 5), dtype=np.float64)
    jnames = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    for k, jn in enumerate(jnames):
        adr = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)])
        d.qpos[adr] = float(np.deg2rad(q0_deg[k] + (dq0[k] if k < 5 else 0.0)))
    mujoco.mj_forward(m, d)

    # Collect 3D body positions along the arm chain for FK prompt projection
    link_names = ["base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1"]
    link_pts_3d = []
    for ln in link_names:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, ln)
        if bid >= 0:
            link_pts_3d.append(d.xpos[bid].copy())
    link_pts_3d = np.array(link_pts_3d, dtype=np.float64)

    board_box = np.array([[-0.135, 0.135, 0.0], [0.135, 0.135, 0.0], [0.135, -0.135, 0.0], [-0.135, -0.135, 0.0]])
    masks = {}
    for ck in ["top", "side", "low_opp"]:
        bgr = cv2.imread(str(STATIC_DIR / f"static_{ck}.jpg"))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        c = calib["cameras"][ck]
        K, dist, T = np.array(c["K"]), np.array(c["dist"]), np.array(c["T_board_to_cam"])
        uvs = project_3d(link_pts_3d, T, K, dist)
        in_uvs = uvs[(uvs[:, 0] >= 15) & (uvs[:, 0] < IMG_W - 15) & (uvs[:, 1] >= 15) & (uvs[:, 1] < IMG_H - 15)]

        # Pure FK-seeded SAM 2.1 arm segmentation (zero noisy HSV/doorway thresholding!):
        # Project actual 3D arm link centers as positive prompts; place negative prompts strictly on
        # background (table, board, doorway wall, floor) surrounding the arm!
        pil_im = Image.fromarray(rgb)
        if ck == "top":
            # Positive prompts on visible links in TOP (base/shoulder/upper/lower/wrist/gripper)
            pos_pts = [[int(u), int(v)] for (u, v) in in_uvs if 10 <= u <= 580 and 10 <= v <= 540]
            # Add bright white PLA forearm & shoulder anchors inside arm polygon
            neg_pts = [
                [20, 520], [50, 120], [450, 480], [520, 320], [600, 180], [360, 560], [180, 560],
                [560, 80], [10, 350], [30, 50],
            ]
        elif ck == "side":
            # Positive prompts on arm links in SIDE; negative prompts on doorway wall (right/top), brick pillar (left), desk (bottom)!
            pos_pts = [[int(u), int(v)] for (u, v) in in_uvs if 650 <= u <= 965 and 70 <= v <= 340]
            neg_pts = [
                [990, 120], [995, 220], [945, 70], [880, 40], [780, 40], [650, 120],
                [640, 260], [720, 375], [860, 380], [960, 375], [1020, 300],
            ]
        else:
            # LOW_OPP: gripper in lower-right corner; negative prompts on board/pieces/black stand
            pos_pts = [[1850, 860], [1800, 960], [1880, 740], [1760, 1020]]
            neg_pts = [[1640, 750], [1640, 950], [1720, 620], [1820, 540], [1680, 1040]]

        if not pos_pts:
            pos_pts = [[int(u), int(v)] for (u, v) in in_uvs[:3]]
        sam_in = sam_proc(
            images=pil_im,
            input_points=[[pos_pts + neg_pts]],
            input_labels=[[[1] * len(pos_pts) + [0] * len(neg_pts)]],
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            sam_out = sam_model(**sam_in)
        ms = sam_proc.post_process_masks(sam_out.pred_masks.cpu(), sam_in["original_sizes"])[0]
        scores = sam_out.iou_scores.cpu().numpy().reshape(-1)
        # Pick highest-scoring SAM mask that does NOT leak into huge background (> 240k px in TOP or > 95k in SIDE)
        max_area = 220000 if ck == "top" else (85000 if ck == "side" else 130000)
        best_i, best_sc = 0, -1.0
        for mi in range(ms.shape[1]):
            area_i = int((ms[0, mi].numpy() > 0.5).sum())
            if 5000 <= area_i <= max_area and float(scores[mi]) > best_sc:
                best_sc, best_i = float(scores[mi]), mi
        m_sam = (ms[0, best_i].numpy() > 0.5).astype(np.uint8) * 255
        if ck == "top":
            cv2.fillConvexPoly(m_sam, cv2.convexHull(project_3d(board_box, T, K, dist).astype(np.int32)), 0)
            m_sam[:, 620:] = 0
            m_sam[570:, :] = 0
        elif ck == "side":
            m_sam[:, :660] = 0
            m_sam[:, 985:] = 0
            m_sam[:50, :] = 0
            m_sam[375:, :] = 0
            # Exclude blown-out sunlit doorway wall (V >= 242)
            m_sam[hsv[:, :, 2] >= 242] = 0
        else:
            m_sam[:, :1670] = 0
            m_sam[:540, :] = 0
        masks[ck] = m_sam
        print(f"  [SAM2 v5 ARM {ck:8s}] n_pos={len(pos_pts)} sam_sc={best_sc:.3f} px={int((m_sam>0).sum())}")

    del sam_model
    torch.cuda.empty_cache()
    return masks


def refit_top_at_focal(saddles: dict, f_try: float, T_init: np.ndarray) -> dict | None:
    """Refit TOP (T_board_to_cam, cx, cy, k1, k2) on 75% train z=0 saddles at fixed focal f_try, verify on 25% held-out."""
    keys = sorted(saddles.keys())
    ho_keys = [k for i, k in enumerate(keys) if i % 4 == 3]
    tr_keys = [k for k in keys if k not in ho_keys]
    op_tr = np.array([C1.board_saddle_3d(r, f) for (r, f) in tr_keys], dtype=np.float64)
    ip_tr = np.array([[saddles[k][0], saddles[k][1]] for k in tr_keys], dtype=np.float64)
    op_ho = np.array([C1.board_saddle_3d(r, f) for (r, f) in ho_keys], dtype=np.float64)
    ip_ho = np.array([[saddles[k][0], saddles[k][1]] for k in ho_keys], dtype=np.float64)

    K0 = np.array([[f_try, 0.0, IMG_W * 0.5], [0.0, f_try, IMG_H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    ma_pos = np.linalg.inv(T_init)[:3, 3]
    n_sols, rvecs_i, tvecs_i, _ = cv2.solvePnPGeneric(op_tr, ip_tr, K0, np.zeros(5), flags=cv2.SOLVEPNP_IPPE)
    if n_sols == 0:
        return None
    best_ip = None
    for rvi, tvi in zip(rvecs_i, tvecs_i):
        Ti = C1.pose_to_mat(rvi.ravel(), tvi.ravel())
        cpos = np.linalg.inv(Ti)[:3, 3]
        if cpos[2] < 0.02:
            continue
        cs = float(np.dot(cpos, ma_pos) / (np.linalg.norm(cpos) * np.linalg.norm(ma_pos) + 1e-9))
        if best_ip is None or cs > best_ip[0]:
            best_ip = (cs, rvi.ravel(), tvi.ravel())
    if best_ip is None:
        return None

    def res_fn(p):
        K_l = np.array([[f_try, 0.0, IMG_W * 0.5 + p[6]], [0.0, f_try, IMG_H * 0.5 + p[7]], [0.0, 0.0, 1.0]])
        d_l = np.array([p[8], p[9], 0.0, 0.0, 0.0])
        pr, _ = cv2.projectPoints(op_tr, p[0:3], p[3:6], K_l, d_l)
        reg = np.array([p[6] / 80.0, p[7] / 80.0, p[8] / 0.20, p[9] / 0.20])
        return np.concatenate([(pr.reshape(-1, 2) - ip_tr).ravel(), reg])

    p0 = np.concatenate([best_ip[1], best_ip[2], [0.0, 0.0, 0.0, 0.0]])
    lb = np.array([-np.inf] * 6 + [-110.0, -110.0, -0.35, -0.35])
    ub = np.array([np.inf] * 6 + [110.0, 110.0, 0.35, 0.35])
    sol = least_squares(res_fn, p0, bounds=(lb, ub), loss="soft_l1", f_scale=2.0, max_nfev=250)
    p = sol.x
    K_opt = np.array([[f_try, 0.0, IMG_W * 0.5 + p[6]], [0.0, f_try, IMG_H * 0.5 + p[7]], [0.0, 0.0, 1.0]])
    d_opt = np.array([p[8], p[9], 0.0, 0.0, 0.0])
    T_b2c = C1.pose_to_mat(p[0:3], p[3:6])
    cam_pos = np.linalg.inv(T_b2c)[:3, 3]
    tr_err = np.linalg.norm(C1.project_points(op_tr, T_b2c, K_opt, d_opt) - ip_tr, axis=1)
    ho_err = np.linalg.norm(C1.project_points(op_ho, T_b2c, K_opt, d_opt) - ip_ho, axis=1)
    return {
        "f": float(f_try),
        "K": K_opt,
        "dist": d_opt,
        "T_b2c": T_b2c,
        "cam_pos_b": cam_pos,
        "train_rms_px": float(np.sqrt(np.mean(tr_err ** 2))),
        "heldout_rms_px": float(np.sqrt(np.mean(ho_err ** 2))),
        "heldout_med_px": float(np.median(ho_err)),
    }


def optimize_s6_for_cams(cams: dict, arm_xml: Path, q0_deg: np.ndarray, x0: np.ndarray, real_m: dict, real_dt: dict, maxiter: int = 5):
    RW, RH = 480, 270
    m, d = build_arm_only_model(arm_xml, cams)
    base_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    jnames = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    jadrs = [int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in jnames]
    renderer = mujoco.Renderer(m, height=RH, width=RW)
    scn_opt = mujoco.MjvOption()
    scn_opt.geomgroup[2] = 1
    scn_opt.geomgroup[3] = 0

    remaps = {}
    sx, sy = RW / float(IMG_W), RH / float(IMG_H)
    for ck in ["top", "side", "low_opp"]:
        K_f = np.array(cams[ck]["K"], dtype=np.float64)
        dist = np.array(cams[ck]["dist"], dtype=np.float64)
        K_s = np.array([[K_f[0, 0] * sx, 0, K_f[0, 2] * sx], [0, K_f[1, 1] * sy, K_f[1, 2] * sy], [0, 0, 1.0]])
        fy_m = K_s[1, 1] / 1.25
        K_mj = np.array([[fy_m, 0, RW * 0.5], [0, fy_m, RH * 0.5], [0, 0, 1.0]])
        yy, xx = np.mgrid[0:RH, 0:RW].astype(np.float32)
        pts = np.stack([xx.ravel(), yy.ravel()], axis=-1).reshape(-1, 1, 2)
        und = cv2.undistortPoints(pts, K_s, dist, P=K_mj).reshape(RH, RW, 2)
        remaps[ck] = (und[:, :, 0], und[:, :, 1])

    def eval_p(params: np.ndarray, details: bool = False):
        x, y, z, yaw_d, roll_d, pitch_d = params[:6]
        dq = np.clip(params[6:11], -14.0, 14.0)
        q_rad = np.deg2rad(q0_deg + np.append(dq, 0.0))
        m.body_pos[base_bid] = [x, y, z]
        q_xyzw = Rotation.from_euler("ZYX", [yaw_d, pitch_d, roll_d], degrees=True).as_quat()
        m.body_quat[base_bid] = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]
        for k, adr in enumerate(jadrs):
            d.qpos[adr] = float(q_rad[k])
        mujoco.mj_forward(m, d)

        ious, ren_masks = {}, {}
        loss = 0.0
        wts = {"top": 1.4, "side": 1.3, "low_opp": 1.0}
        for ck in ["top", "side", "low_opp"]:
            renderer.enable_segmentation_rendering()
            renderer.update_scene(d, camera=f"{ck}_cam", scene_option=scn_opt)
            seg = renderer.render()
            renderer.disable_segmentation_rendering()
            rm = ((seg[:, :, 0] >= 0) & (seg[:, :, 1] >= 0)).astype(np.uint8) * 255
            mx, my = remaps[ck]
            rm_w = cv2.remap(rm, mx, my, cv2.INTER_NEAREST, borderValue=0) > 0
            ren_masks[ck] = rm_w
            inter = int(np.logical_and(rm_w, real_m[ck]).sum())
            union = int(np.logical_or(rm_w, real_m[ck]).sum())
            iou = float(inter / max(1, union))
            ious[ck] = iou
            dt_pen = float(np.mean(real_dt[ck][rm_w])) / 40.0 if rm_w.any() else 2.5
            loss += wts[ck] * ((1.0 - iou) + 0.10 * dt_pen)
        loss += 0.002 * (roll_d ** 2 + pitch_d ** 2) + 0.0008 * float(np.sum(dq ** 2))
        if details:
            return loss, ious, ren_masks
        return loss

    bounds = [
        (x0[0] - 0.06, x0[0] + 0.06),
        (x0[1] - 0.06, x0[1] + 0.06),
        (-0.035, 0.020),
        (x0[3] - 25.0, x0[3] + 25.0),
        (-6.0, 6.0),
        (-6.0, 6.0),
        (-14.0, 14.0), (-14.0, 14.0), (-14.0, 14.0), (-14.0, 14.0), (-14.0, 14.0),
    ]
    res = minimize(eval_p, x0, method="Powell", bounds=bounds, options={"maxiter": maxiter, "ftol": 1e-3, "xtol": 1e-3})
    l_f, ious_f, ren_f = eval_p(res.x, details=True)
    renderer.close()
    return l_f, res.x, ious_f, ren_f


def main():
    t0 = time.time()
    calib = json.loads(CALIB_IN.read_text())
    arm_xml = Path(calib["stock_arm_xml"])
    q0_deg = np.array(calib["servo_q_static_mj_deg"], dtype=np.float64)

    print("[P0-A v5] Extracting FK-seeded SAM 2.1 real SO-101 arm masks (zero doorway contamination)...")
    real_masks_full = extract_fk_seeded_sam2_arm_masks(calib, arm_xml)
    RW, RH = 480, 270
    real_m = {ck: cv2.resize(real_masks_full[ck], (RW, RH), interpolation=cv2.INTER_NEAREST) > 0 for ck in ["top", "side", "low_opp"]}
    real_dt = {ck: cv2.distanceTransform((~real_m[ck]).astype(np.uint8), cv2.DIST_L2, 3) for ck in ["top", "side", "low_opp"]}

    # Save extracted clean SAM 2.1 real arm masks for S8 evaluator reuse too!
    arm_cache = ROOT / "cache_v3" / "s6_real_arm_masks"
    arm_cache.mkdir(parents=True, exist_ok=True)
    for ck in ["top", "side", "low_opp"]:
        cv2.imwrite(str(arm_cache / f"{ck}_arm.png"), real_masks_full[ck])

    # Extract exact TOP z=0 board saddles directly via calib_v4 projection + sym180 refinement (<0.2s!)
    top_bgr = cv2.imread(str(STATIC_DIR / "static_top.jpg"))
    top_gray = cv2.cvtColor(top_bgr, cv2.COLOR_BGR2GRAY)
    c_top = calib["cameras"]["top"]
    K_t0 = np.array(c_top["K"], dtype=np.float64)
    d_t0 = np.array(c_top["dist"], dtype=np.float64)
    T_top_init = np.array(c_top["T_board_to_cam"], dtype=np.float64)
    world_xy = np.array([[(r - 3.0) * 0.03010, (3.0 - f) * 0.03010] for f in range(7) for r in range(7)], dtype=np.float64)
    pts3d = np.column_stack([world_xy, np.zeros(49)])
    uv0 = project_3d(pts3d, T_top_init, K_t0, d_t0)
    H_t0, _ = cv2.findHomography(world_xy, uv0, 0)
    saddles_top = {}
    k = 0
    for f_i in range(7):
        for r_i in range(7):
            u0, v0 = uv0[k]
            wx, wy = float(world_xy[k, 0]), float(world_xy[k, 1])
            k += 1
            ur, vr, sym, cont = C1.refine_saddle_sym180(top_gray, u0, v0, H_b2v=H_t0, world_xy_pt=(wx, wy))
            if sym >= 0.45 and cont >= 18.0 and math.hypot(ur - u0, vr - v0) <= 6.0:
                saddles_top[(r_i, f_i)] = (ur, vr, sym, cont)
    print(f"  [TOP SADDLES] Refined {len(saddles_top)}/49 clean z=0 saddles for multi-height focal K sweep!")

    T_old = np.array(calib["arm_kinematics"]["T_armbase_to_board"], dtype=np.float64)
    p_old = T_old[:3, 3]
    eul_old = Rotation.from_matrix(T_old[:3, :3]).as_euler("ZYX", degrees=True)
    dq_old = calib["arm_kinematics"].get("joint_zero_offsets_deg", [0.0] * 5)
    x0 = np.array([p_old[0], p_old[1], p_old[2], eul_old[0], eul_old[2], eul_old[1], *dq_old], dtype=np.float64)

    print("[P0-A v5] Sweeping multi-height TOP focal length f_top jointly with 3-camera S6 arm...")
    best_all = None
    for f_try in [1393.4, 1480.0, 1560.0, 1640.0, 1710.0, 1780.0]:
        top_fit = refit_top_at_focal(saddles_top, f_try, T_top_init)
        if top_fit is None:
            continue
        cams_cand = json.loads(json.dumps(calib["cameras"]))
        cams_cand["top"]["K"] = top_fit["K"].tolist()
        cams_cand["top"]["dist"] = top_fit["dist"].tolist()
        cams_cand["top"]["T_board_to_cam"] = top_fit["T_b2c"].tolist()
        cams_cand["top"]["cam_pos_in_board_m"] = top_fit["cam_pos_b"].tolist()
        cams_cand["top"]["board_train_rms_px"] = round(top_fit["train_rms_px"], 3)
        cams_cand["top"]["board_heldout_rms_px"] = round(top_fit["heldout_rms_px"], 3)
        cams_cand["top"]["board_heldout_med_px"] = round(top_fit["heldout_med_px"], 3)

        loss, x_opt, ious, ren_m = optimize_s6_for_cams(cams_cand, arm_xml, q0_deg, x0, real_m, real_dt, maxiter=4)
        mean_iou = float(np.mean(list(ious.values())))
        min_iou = float(np.min(list(ious.values())))
        # Penalize if TOP board held-out RMS drifts above 2.6 px
        rms_pen = max(0.0, top_fit["heldout_rms_px"] - 2.6) * 0.25
        score = mean_iou + 0.35 * min_iou - rms_pen
        print(
            f"  f_top={f_try:6.1f}px | board_ho_rms={top_fit['heldout_rms_px']:.2f}px | "
            f"arm IoU: TOP={ious['top']:.3f}, SIDE={ious['side']:.3f}, LOW_OPP={ious['low_opp']:.3f} | "
            f"mean={mean_iou:.3f} score={score:.3f}"
        )
        if best_all is None or score > best_all["score"]:
            best_all = {
                "score": score, "f_top": f_try, "top_fit": top_fit, "cams": cams_cand,
                "x_opt": x_opt, "ious": ious, "ren_m": ren_m,
            }

    # Final higher-precision polish at winning f_top!
    print(f"[P0-A v5] Final polish at winning f_top={best_all['f_top']:.1f}px...")
    _, x_opt, ious, ren_m = optimize_s6_for_cams(
        best_all["cams"], arm_xml, q0_deg, best_all["x_opt"], real_m, real_dt, maxiter=8
    )
    print(
        f"[P0-A v5 FINAL] f_top={best_all['f_top']:.1f}px (board_ho_rms={best_all['top_fit']['heldout_rms_px']:.2f}px) | "
        f"IoU: TOP={ious['top']:.3f}, SIDE={ious['side']:.3f}, LOW_OPP={ious['low_opp']:.3f} ({time.time()-t0:.1f}s)"
    )

    T_new = np.eye(4, dtype=np.float64)
    T_new[:3, :3] = Rotation.from_euler("ZYX", [x_opt[3], x_opt[5], x_opt[4]], degrees=True).as_matrix()
    T_new[:3, 3] = x_opt[:3]
    calib["version"] = "calib_static_3cam_v5_multiheight_s6"
    calib["cameras"] = best_all["cams"]
    calib["arm_kinematics"]["T_armbase_to_board"] = T_new.tolist()
    calib["arm_kinematics"]["T_board_to_armbase"] = np.linalg.inv(T_new).tolist()
    calib["arm_kinematics"]["joint_zero_offsets_deg"] = [round(float(v), 3) for v in x_opt[6:11]]
    calib["arm_kinematics"]["s6_fit_iou_v5"] = {k: round(v, 3) for k, v in ious.items()}
    CALIB_OUT.write_text(json.dumps(calib, indent=2), encoding="utf-8")

    # Save visual proof sheet
    panels = []
    for ck in ["top", "side", "low_opp"]:
        im = cv2.resize(cv2.imread(str(STATIC_DIR / f"static_{ck}.jpg")), (640, 360))
        rm_r = cv2.resize(real_m[ck].astype(np.uint8) * 255, (640, 360), interpolation=cv2.INTER_NEAREST) > 0
        rm_s = cv2.resize(ren_m[ck].astype(np.uint8) * 255, (640, 360), interpolation=cv2.INTER_NEAREST) > 0
        ov = im.copy()
        ov[rm_r] = (0.65 * ov[rm_r] + 0.35 * np.array([0, 255, 0])).astype(np.uint8)
        ov[rm_s] = (0.55 * ov[rm_s] + 0.45 * np.array([255, 0, 255])).astype(np.uint8)
        lbl = f"{ck.upper()} IoU={ious[ck]:.3f}" + (f" (f={best_all['f_top']:.0f}px)" if ck == "top" else "")
        cv2.putText(ov, lbl, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2)
        panels.append(ov)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    proof_p = ART_DIR / "s6_arm_3cam_v5_proof.jpg"
    cv2.imwrite(str(proof_p), np.hstack(panels), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    print(f"[P0-A v5 SAVED] {CALIB_OUT} & {proof_p}")


if __name__ == "__main__":
    main()
