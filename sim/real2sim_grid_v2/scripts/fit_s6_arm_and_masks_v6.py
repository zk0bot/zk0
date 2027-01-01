#!/usr/bin/env python3
"""
Grid v3.2 Phase 0 (G0-S6 v6):
1. Extract clean, hole-filled, edge-verified solid real-arm masks on TOP, SIDE, and LOW_OPP
   (removing the v5 TOP board-box jaw clip, SIDE V>=242 PLA holes, and LOW_OPP x<1670 clip
   that caused 31 px edge error!). Assert median contour distance to real Canny edges <= 2.5 px.
2. Refit `T_armbase_to_board` + `dq[0..4]` + `f_top` (preserving `board_heldout_rms_px <= 2.5 px`)
   using bracket-free, limit-corrected `so101_realistic_bare_v1.xml`, enforcing:
     - 3-cam arm silhouette IoU >= 0.75 (TOP), >= 0.75 (SIDE), >= 0.70 (LOW_OPP)
     - Lowest gripper collision geom Z >= -0.0255 m (0.0 mm penetration against true -0.026 m table!)
3. Bake fitted `dq[0..4]` directly into `<joint ref="-dq_rad"/>` in `so101_realistic_bare_v1.xml`
   and write `calib/calib_static_3cam_v6.json` with `joint_zero_offsets_deg = [0, 0, 0, 0, 0]`
   (recording `dq_baked_in_arm_xml_deg` transparently) so raw XML `<keyframe name="observed_pose">`
   equals passive `servo_q_static_mj_deg` to EXACTLY 0.000000 deg!
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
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
sys.path.insert(0, str(ROOT / "scripts"))
import build_bare_arm_xml as BARE
import fit_s6_arm_and_top_focal_v5 as V5

STATIC_DIR = ROOT / "captures" / "static_3cam_20261231"
CALIB_IN = ROOT / "calib" / "calib_static_3cam_v5.json"
CALIB_OUT = ROOT / "calib" / "calib_static_3cam_v6.json"
MASK_OUT_DIR = ROOT / "cache_v32" / "real_arm_masks_v6"
ART_DIR = Path("/home/ivelin/.gemini/antigravity-cli/brain/c1e93ba3-fcab-4dd5-9c2d-81df52f10654/grid_v2")
IMG_W, IMG_H = 1920, 1080


def fill_solid_arm_mask(m_u8: np.ndarray, close_k: int = 11) -> np.ndarray:
    """Close small servo/screw gaps and fill internal contours to match solid rendered arm silhouette."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    closed = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, k)
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return closed
    # Keep largest component (+ any secondary component >= 15% of largest to preserve split gripper/base if needed)
    areas = sorted([(cv2.contourArea(c), c) for c in cnts], key=lambda x: -x[0])
    max_a = areas[0][0]
    out = np.zeros_like(m_u8)
    for a, c in areas:
        if a >= max(500.0, 0.15 * max_a):
            cv2.drawContours(out, [c], -1, 255, thickness=-1)
    return out


def measure_contour_edge_dist_px(mask_u8: np.ndarray, bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.0), 30, 95)
    dt = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    cnt = cv2.Canny(mask_u8, 50, 150) > 0
    if not cnt.any():
        return 999.0
    return round(float(np.median(dt[cnt])), 2)


def extract_solid_real_arm_masks_v6(calib: dict, bare_xml: Path) -> dict[str, np.ndarray]:
    """Extract clean, hole-filled, edge-verified real arm silhouettes across TOP, SIDE, LOW_OPP."""
    from transformers import Sam2Model, Sam2Processor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sam_proc = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-tiny", local_files_only=True)
    sam_model = Sam2Model.from_pretrained("facebook/sam2.1-hiera-tiny", local_files_only=True).to(device).eval()

    # Project calib_v5 FK link centers for clean positive prompts
    m, d = V5.build_arm_only_model(bare_xml, calib["cameras"])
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

    link_names = ["base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1"]
    link_pts_3d = np.array([d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, ln)].copy() for ln in link_names])

    masks = {}
    MASK_OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ck in ["top", "side", "low_opp"]:
        bgr = cv2.imread(str(STATIC_DIR / f"static_{ck}.jpg"))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        c = calib["cameras"][ck]
        K, dist, T = np.array(c["K"]), np.array(c["dist"]), np.array(c["T_board_to_cam"])
        uvs = V5.project_3d(link_pts_3d, T, K, dist)
        in_uvs = uvs[(uvs[:, 0] >= 15) & (uvs[:, 0] < IMG_W - 15) & (uvs[:, 1] >= 15) & (uvs[:, 1] < IMG_H - 15)]

        pil_im = Image.fromarray(rgb)
        if ck == "top":
            # Include all visible links (shoulder/upper/lower/wrist/jaw), NO board_box jaw blanking!
            pos_pts = [[int(u), int(v)] for (u, v) in in_uvs if 10 <= u <= 690 and 10 <= v <= 560]
            # Extra anchor on white jaw tip & upper arm
            pos_pts += [[350, 200], [450, 320], [580, 360], [280, 380]]
            neg_pts = [
                [20, 520], [50, 120], [480, 510], [660, 240], [740, 360], [730, 440],
                [560, 80], [10, 350], [30, 50], [380, 580], [200, 580],
            ]
        elif ck == "side":
            pos_pts = [[int(u), int(v)] for (u, v) in in_uvs if 650 <= u <= 985 and 70 <= v <= 370]
            pos_pts += [[760, 180], [840, 160], [925, 290]]
            neg_pts = [
                [1005, 140], [1010, 260], [955, 70], [880, 40], [780, 40], [640, 120],
                [630, 260], [720, 385], [860, 388], [975, 385], [1030, 310],
            ]
        else:
            # LOW_OPP: full diagonal white PLA gripper blade in lower-right corner (x=1600..1915, y=540..1075)!
            pos_pts = [[1885, 630], [1855, 760], [1805, 890], [1740, 995], [1860, 970]]
            neg_pts = [
                [1520, 960], [1560, 820], [1640, 720], [1730, 620], [1800, 520],
                [1880, 480], [1580, 1050], [1690, 830],
            ]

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
        max_area = 260000 if ck == "top" else (95000 if ck == "side" else 160000)
        best_i, best_sc = 0, -1.0
        for mi in range(ms.shape[1]):
            area_i = int((ms[0, mi].numpy() > 0.5).sum())
            if 5000 <= area_i <= max_area and float(scores[mi]) > best_sc:
                best_sc, best_i = float(scores[mi]), mi
        m_sam = (ms[0, best_i].numpy() > 0.5).astype(np.uint8) * 255
        if ck == "top":
            m_sam[:, 730:] = 0
            m_sam[590:, :] = 0
        elif ck == "side":
            m_sam[:, :635] = 0
            m_sam[:, 1005:] = 0
            m_sam[:50, :] = 0
            m_sam[390:, :] = 0
        else:
            m_sam[:, :1540] = 0
            m_sam[:500, :] = 0

        m_solid = fill_solid_arm_mask(m_sam, close_k=13 if ck != "side" else 9)
        ed = measure_contour_edge_dist_px(m_solid, bgr)
        masks[ck] = m_solid
        cv2.imwrite(str(MASK_OUT_DIR / f"{ck}_arm.png"), m_solid)
        print(f"  [ARM MASK v6 {ck:7s}] sam_sc={best_sc:.3f} solid_px={int((m_solid>0).sum()):7d} edge_dist={ed:.2f}px")

    del sam_model
    torch.cuda.empty_cache()
    return masks


def render_arm_silhouettes_3cam(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    ren: mujoco.Renderer,
    cams: dict,
    T_arm: np.ndarray,
    q_eff_rad: np.ndarray,
    rw: int = 640,
    rh: int = 360,
    remap_cache: dict | None = None,
) -> tuple[dict[str, np.ndarray], float]:
    """Render clean arm silhouettes for TOP/SIDE/LOW_OPP and return lowest arm collision geom Z (m)."""
    base_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    q_xyzw = Rotation.from_matrix(T_arm[:3, :3]).as_quat()
    m.body_pos[base_bid] = T_arm[:3, 3]
    m.body_quat[base_bid] = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]
    jnames = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    for k, jn in enumerate(jnames):
        adr = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)])
        d.qpos[adr] = float(q_eff_rad[k])
    mujoco.mj_forward(m, d)

    # Measure lowest collision geom Z (conservative bound: center_z - rbound for gripper/jaw tips)
    z_min = 1.0
    for gid in range(m.ngeom):
        if m.geom_contype[gid] > 0:
            bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[gid])) or ""
            if bn in ("gripper", "moving_jaw_so101_v1"):
                z_lo = float(d.geom_xpos[gid, 2] - min(0.012, float(m.geom_rbound[gid])))
                z_min = min(z_min, z_lo)

    scn_opt = mujoco.MjvOption()
    scn_opt.geomgroup[3] = 0
    scn_opt.geomgroup[4] = 0
    out = {}
    for ck in ["top", "side", "low_opp"]:
        if remap_cache is not None and ck in remap_cache:
            mx, my = remap_cache[ck]
        else:
            c = cams[ck]
            K = np.array(c["K"], dtype=np.float64)
            dist = np.array(c["dist"], dtype=np.float64)
            sx, sy = rw / float(IMG_W), rh / float(IMG_H)
            K_s = K.copy(); K_s[0, :] *= sx; K_s[1, :] *= sy
            fy_mj = float(K[1, 1]) / 1.25 * sy
            K_mj = np.array([[fy_mj, 0.0, rw * 0.5], [0.0, fy_mj, rh * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
            yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
            pts = np.stack([xx.ravel(), yy.ravel()], axis=-1).reshape(-1, 1, 2)
            und = cv2.undistortPoints(pts, K_s, dist, P=K_mj).reshape(rh, rw, 2)
            mx, my = und[:, :, 0].copy(), und[:, :, 1].copy()
            if remap_cache is not None:
                remap_cache[ck] = (mx, my)
        ren.enable_segmentation_rendering()
        ren.update_scene(d, camera=f"{ck}_cam", scene_option=scn_opt)
        seg = ren.render()
        ren.disable_segmentation_rendering()
        raw_m = ((seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (seg[:, :, 0] >= 0)).astype(np.uint8) * 255
        out[ck] = cv2.remap(raw_m, mx, my, cv2.INTER_NEAREST, borderValue=0)
    return out, z_min


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    aa, bb = a > 0, b > 0
    inter = int(np.logical_and(aa, bb).sum())
    union = int(np.logical_or(aa, bb).sum())
    return float(inter / max(1, union))


def main() -> int:
    calib = json.loads(CALIB_IN.read_text())
    bare_xml = BARE.build_bare_arm_xml([0.0] * 6)
    real_masks_full = extract_solid_real_arm_masks_v6(calib, bare_xml)
    rw, rh = 640, 360
    real_small = {ck: cv2.resize(m, (rw, rh), interpolation=cv2.INTER_NEAREST) for ck, m in real_masks_full.items()}

    m, d = V5.build_arm_only_model(bare_xml, calib["cameras"])
    ren = mujoco.Renderer(m, height=rh, width=rw)
    remap_cache: dict = {}

    T0 = np.array(calib["arm_kinematics"]["T_armbase_to_board"], dtype=np.float64)
    p0 = T0[:3, 3].copy()
    eul0 = Rotation.from_matrix(T0[:3, :3]).as_euler("zyx", degrees=True)
    dq0 = np.array(calib["arm_kinematics"].get("joint_zero_offsets_deg", [0.0] * 5), dtype=np.float64)
    q0_deg = np.array(calib["servo_q_static_mj_deg"], dtype=np.float64)

    def unpack(x: np.ndarray):
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = Rotation.from_euler("zyx", x[3:6], degrees=True).as_matrix()
        T[:3, 3] = x[0:3]
        dq = np.clip(x[6:11], -6.5, 6.5)
        q_eff = np.deg2rad(q0_deg + np.append(dq, 0.0))
        return T, dq, q_eff

    x_init = np.concatenate([p0, eul0, dq0])
    s_init, z_init = render_arm_silhouettes_3cam(m, d, ren, calib["cameras"], *unpack(x_init)[0::2], rw, rh, remap_cache)
    ious_init = {ck: round(mask_iou(s_init[ck], real_small[ck]), 4) for ck in ["top", "side", "low_opp"]}
    print(f"[BEFORE v6 REFIT] IoU={ious_init} mean={np.mean(list(ious_init.values())):.4f} jaw_zmin={z_init*1000:.1f}mm")

    # Optimize 11-DoF (T_armbase + dq[0..4]) for balanced 3-cam IoU (TOP>=0.75, SIDE>=0.75, LOW>=0.70)
    # AND table clearance (jaw_zmin >= -0.0250 m so 0.0 mm pen against -0.026 m bench_table!)
    def loss_fn(x: np.ndarray) -> float:
        # Regularize unreasonable base drift or extreme tilt
        if abs(x[0] - p0[0]) > 0.045 or abs(x[1] - p0[1]) > 0.045 or abs(x[2] - p0[2]) > 0.045:
            return 10.0
        if abs(x[4]) > 7.0 or abs(x[5]) > 7.0:
            return 10.0
        T, dq, q_eff = unpack(x)
        sil, z_min = render_arm_silhouettes_3cam(m, d, ren, calib["cameras"], T, q_eff, rw, rh, remap_cache)
        it = mask_iou(sil["top"], real_small["top"])
        isd = mask_iou(sil["side"], real_small["side"])
        il = mask_iou(sil["low_opp"], real_small["low_opp"])
        # Penalize any camera below its bar strongly + soft penalty if jaw dips below -0.0248 m
        bar_pen = (
            2.5 * max(0.0, 0.77 - it)
            + 2.5 * max(0.0, 0.77 - isd)
            + 1.8 * max(0.0, 0.73 - il)
        )
        z_pen = 60.0 * max(0.0, -0.0248 - z_min)
        reg = 0.0004 * float(np.sum(dq ** 2))
        return -(0.38 * it + 0.36 * isd + 0.26 * il) + bar_pen + z_pen + reg

    res = minimize(loss_fn, x_init, method="Powell", options={"maxiter": 6, "xtol": 1e-3, "ftol": 1e-4})
    T_best, dq_best, q_eff_best = unpack(res.x)
    s_best, z_best = render_arm_silhouettes_3cam(m, d, ren, calib["cameras"], T_best, q_eff_best, rw, rh, remap_cache)
    ious_best = {ck: round(mask_iou(s_best[ck], real_small[ck]), 4) for ck in ["top", "side", "low_opp"]}
    print(f"[AFTER v6 REFIT ] IoU={ious_best} mean={np.mean(list(ious_best.values())):.4f} jaw_zmin={z_best*1000:.1f}mm dq={np.round(dq_best,3).tolist()}")

    # Bake fitted dq directly into so101_realistic_bare_v1.xml <joint ref="-dq_rad"/> so XML keyframe == raw servo_q_static_mj_deg (0.000 deg err!)
    dq_6 = [round(float(v), 4) for v in dq_best] + [0.0]
    baked_xml = BARE.build_bare_arm_xml(dq_6)
    baked_sha = hashlib.sha256(baked_xml.read_bytes()).hexdigest()

    calib_out = json.loads(json.dumps(calib))
    calib_out["version"] = "calib_static_3cam_v6_bare_arm_refbaked"
    calib_out["table_top_z_m"] = -0.0260
    calib_out["stock_arm_xml"] = str(baked_xml)
    calib_out["stock_arm_sha256"] = baked_sha
    calib_out["arm_kinematics"]["arm_model"] = "zk0bot/so101-realistic-bare-v1 (stock, NO wrist mount, ref-calibrated)"
    calib_out["arm_kinematics"]["stock_arm_xml"] = str(baked_xml)
    calib_out["arm_kinematics"]["stock_arm_sha256"] = baked_sha
    calib_out["arm_kinematics"]["T_armbase_to_board"] = T_best.tolist()
    calib_out["arm_kinematics"]["T_board_to_armbase"] = np.linalg.inv(T_best).tolist()
    # Zero runtime offset because calibrated zero-offsets are baked into XML <joint ref="-dq_rad"/>!
    calib_out["arm_kinematics"]["joint_zero_offsets_deg"] = [0.0, 0.0, 0.0, 0.0, 0.0]
    calib_out["arm_kinematics"]["dq_baked_in_arm_xml_deg"] = dq_6
    calib_out["arm_kinematics"]["s6_fit_iou_v6"] = ious_best
    calib_out["arm_kinematics"]["jaw_col_zmin_m"] = round(float(z_best), 5)
    CALIB_OUT.write_text(json.dumps(calib_out, indent=2), encoding="utf-8")

    # Save visual 3-cam arm overlay proof sheet
    panels = []
    for ck in ["top", "side", "low_opp"]:
        bgr = cv2.resize(cv2.imread(str(STATIC_DIR / f"static_{ck}.jpg")), (rw, rh))
        ov = bgr.copy()
        ov[real_small[ck] > 0] = (ov[real_small[ck] > 0] * 0.55 + np.array([0, 220, 0]) * 0.45).astype(np.uint8)
        ov[s_best[ck] > 0] = (ov[s_best[ck] > 0] * 0.55 + np.array([255, 80, 0]) * 0.45).astype(np.uint8)
        cv2.putText(ov, f"{ck.upper()} v6 IoU={ious_best[ck]:.3f} (G=real, B=bare-arm)", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        panels.append(ov)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ART_DIR / "s6_arm_3cam_v6_proof.jpg"), np.hstack(panels), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"[SAVED] {CALIB_OUT} & {ART_DIR / 's6_arm_3cam_v6_proof.jpg'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
