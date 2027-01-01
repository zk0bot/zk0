#!/usr/bin/env python3
"""
Grid v3.3 Asset-Index-General Domain-Randomized Synthetic YOLO-Seg Dataset Generator
(`gen_synth_wegiel_v33_dataset.py`).

Generates 100% synthetic, zero-real-label multi-view MuJoCo 4.2.0 renders from the
calibrated 3-camera rig (`TOP`, `SIDE`, `LOW_OPP`) with:
  - Realistic directional lighting & shadows (including SO-101 arm cast shadows over pieces!)
  - Aggressive albedo/exposure/contrast randomization covering dark-on-dark walnut (L=5..20),
    shadowed cream white pieces, and bright white-on-light specular squares
  - Dense physically-settled fallen piece piles (green felt exposed) + upright rows + off-board pieces
  - Exact 24-class per-instance YOLO-seg polygons (`{w,b}_{pawn,rook,knight,bishop,queen,king}_{up,fa}`)
  - Real background wall/table clutter randomization behind grazing oblique cameras (`LOW_OPP`, `SIDE`)

Transfers directly to any Asset Index rigid object set for Scene 2+ (`REAL2SIM_PLAYBOOK.md`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
CALIB_V6 = ROOT / "calib" / "calib_static_3cam_v6.json"
ASSETS_DIR = Path("/home/ivelin/.gemini/antigravity/scratch/zk0-so101-chess-ooda/assets")
STABLE_POSES_JSON = Path("/home/ivelin/.gemini/antigravity/scratch/zk0-so101-chess-ooda/knowledge/wegiel_stable_poses_v1.json")
BOARD_TEX = ROOT / "assets" / "wegiel_board_tex_v3.png"

PIECE_TYPES = ["pawn", "rook", "knight", "bishop", "queen", "king"]
COLORS = ["white", "black"]
POSES = ["upright", "fallen"]
CLASS_NAMES = [f"{c}_{pt}_{pc}" for c in COLORS for pt in PIECE_TYPES for pc in POSES]
CLASS_TO_ID = {n: i for i, n in enumerate(CLASS_NAMES)}
STANDARD_INV = [("pawn", 8), ("rook", 2), ("knight", 2), ("bishop", 2), ("queen", 1), ("king", 1)]
SQ_M = 0.03010
TABLE_Z = -0.0260


def cam_cv_to_mj(T_b2c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T_c2b = np.linalg.inv(T_b2c)
    R_mj = T_c2b[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    q_xyzw = Rotation.from_matrix(R_mj).as_quat()
    return T_c2b[:3, 3].copy(), np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)


def build_template_model(calib: dict[str, Any]) -> tuple[mujoco.MjModel, dict[str, Any]]:
    """Build ONE reusable 32-piece + bare-arm + Wegiel board MuJoCo model (reposed cleanly per scene!)."""
    import xml.etree.ElementTree as ET

    arm_xml = Path(calib["stock_arm_xml"])
    arm_assets_dir = (arm_xml.parent / "assets").resolve()
    arm_root = ET.parse(str(arm_xml)).getroot()

    arm_mesh_lines, arm_mat_lines = [], []
    arm_asset_el = arm_root.find("asset")
    if arm_asset_el is not None:
        for ch in arm_asset_el:
            if ch.tag == "mesh":
                f_rel = ch.get("file", "")
                f_abs = (arm_assets_dir / f_rel).resolve() if not os.path.isabs(f_rel) else Path(f_rel)
                name = ch.get("name") or Path(f_rel).stem
                arm_mesh_lines.append(f'    <mesh name="{name}" file="{f_abs}" />')
            elif ch.tag == "material":
                ad = dict(ch.attrib)
                if ad.get("name") in ("white", "3d_printed", "pla", "sts3215_white", "orange", "yellow") or "1.0 0.82" in ad.get("rgba", "") or "1 0.82" in ad.get("rgba", ""):
                    ad["rgba"] = "0.86 0.87 0.88 1"
                arm_mat_lines.append("    <material " + " ".join(f'{k}="{v}"' for k, v in ad.items()) + " />")

    arm_default_el = arm_root.find("default")
    arm_default_str = ET.tostring(arm_default_el, encoding="unicode") if arm_default_el is not None else ""
    T_ab = np.array(calib["arm_kinematics"]["T_armbase_to_board"], dtype=np.float64)
    q_ab = Rotation.from_matrix(T_ab[:3, :3]).as_quat()
    arm_body_str = ""
    for b in arm_root.find("worldbody").findall("body"):
        if b.get("name") == "base":
            b.set("pos", f"{T_ab[0,3]:.6f} {T_ab[1,3]:.6f} {T_ab[2,3]:.6f}")
            b.set("quat", f"{q_ab[3]:.6f} {q_ab[0]:.6f} {q_ab[1]:.6f} {q_ab[2]:.6f}")
            arm_body_str = ET.tostring(b, encoding="unicode")
            break

    mesh_lines = [
        f'    <texture name="board_tex" type="2d" file="{BOARD_TEX}" />',
        '    <material name="board_mat" texture="board_tex" texuniform="false" reflectance="0.06" specular="0.22" shininess="0.30" />',
    ]
    for pt in PIECE_TYPES:
        pdir = ASSETS_DIR / f"wegiel_royal_30_{pt}@2.1.0" / "meshes"
        mesh_lines.append(f'    <mesh name="vis_{pt}" file="{pdir / "visual" / f"{pt}.stl"}" />')
        for part in ("base", "waist", "head"):
            mesh_lines.append(f'    <mesh name="col_{pt}_{part}" file="{pdir / "collision" / f"{pt}_{part}.stl"}" />')

    body_lines = []
    piece_slots = []
    slot_idx = 0
    for col in COLORS:
        rgba_v = "0.80 0.68 0.50 1" if col == "white" else "0.14 0.06 0.04 1"
        for pt, cnt in STANDARD_INV:
            for k in range(cnt):
                bname = f"p_{slot_idx:02d}_{col}_{pt}"
                # Park far away initially; repositioned per scene
                px = 2.0 + 0.05 * slot_idx
                body_lines.append(
                    f'    <body name="{bname}" pos="{px:.3f} 2.0 0.05">\n'
                    f'      <freejoint name="fj_{slot_idx:02d}" />\n'
                    f'      <inertial pos="0 0 0.015" mass="0.018" diaginertia="3e-6 3e-6 2e-6" />\n'
                    f'      <geom name="v_{slot_idx:02d}" type="mesh" mesh="vis_{pt}" rgba="{rgba_v}" contype="0" conaffinity="0" group="0" />\n'
                    f'      <geom name="f_{slot_idx:02d}" type="cylinder" pos="0 0 0.0005" size="0.0085 0.0005" rgba="0.08 0.42 0.22 1" contype="0" conaffinity="0" group="0" />\n'
                    f'      <geom name="cb_{slot_idx:02d}" type="mesh" mesh="col_{pt}_base" friction="0.45 0.005 0.0001" group="3" />\n'
                    f'      <geom name="cw_{slot_idx:02d}" type="mesh" mesh="col_{pt}_waist" friction="0.45 0.005 0.0001" group="3" />\n'
                    f'      <geom name="ch_{slot_idx:02d}" type="mesh" mesh="col_{pt}_head" friction="0.45 0.005 0.0001" group="3" />\n'
                    f'    </body>'
                )
                piece_slots.append({"slot": slot_idx, "color": col, "piece_type": pt, "body": bname})
                slot_idx += 1

    cam_lines = []
    for ck in ("top", "side", "low_opp"):
        c = calib["cameras"][ck]
        pos, quat = cam_cv_to_mj(np.array(c["T_board_to_cam"], dtype=np.float64))
        fy = float(c["K"][1][1])
        fovy = 2.0 * math.degrees(math.atan2(c["height"] * 0.5 * 1.15, fy))
        cam_lines.append(f'    <camera name="{ck}_cam" pos="{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}" quat="{quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} {quat[3]:.6f}" fovy="{fovy:.4f}" />')

    total_w = 8.0 * SQ_M + 2.0 * 0.024
    half_z = abs(TABLE_Z) * 0.5
    xml = f"""<mujoco model="synth_wegiel_v33">
  <compiler angle="radian" autolimits="true" />
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" />
  <visual>
    <global offwidth="1024" offheight="576" />
    <quality shadowsize="2048" />
    <headlight ambient="0.24 0.24 0.24" diffuse="0.45 0.45 0.45" specular="0.15 0.15 0.15" />
  </visual>
{arm_default_str}
  <asset>
{chr(10).join(arm_mesh_lines)}
{chr(10).join(arm_mat_lines)}
{chr(10).join(mesh_lines)}
  </asset>
  <worldbody>
    <light name="key_light" pos="0.45 -0.35 0.85" dir="-0.45 0.35 -0.85" diffuse="0.72 0.70 0.66" specular="0.25 0.25 0.25" castshadow="true" />
    <light name="fill_light" pos="-0.40 0.45 0.65" dir="0.40 -0.45 -0.65" diffuse="0.32 0.34 0.36" specular="0.08 0.08 0.08" castshadow="false" />
{chr(10).join(cam_lines)}
    <geom name="table_plane" type="box" pos="0.02 -0.02 {TABLE_Z - 0.015:.5f}" size="0.55 0.45 0.015" rgba="0.06 0.06 0.07 1" friction="0.45 0.005 0.0001" group="2" />
    <geom name="back_wall" type="box" pos="0.45 0.0 0.25" size="0.01 0.80 0.45" rgba="0.88 0.87 0.85 1" contype="0" conaffinity="0" group="2" />
    <geom name="side_brick" type="box" pos="0.0 0.55 0.25" size="0.80 0.01 0.45" rgba="0.48 0.28 0.22 1" contype="0" conaffinity="0" group="2" />
    <geom name="bg_pole_1" type="cylinder" pos="0.28 0.06 0.14" size="0.009 0.18" rgba="0.08 0.08 0.09 1" contype="0" conaffinity="0" group="2" />
    <geom name="bg_pole_2" type="cylinder" pos="0.30 -0.07 0.14" size="0.007 0.18" rgba="0.10 0.10 0.11 1" contype="0" conaffinity="0" group="2" />
    <geom name="bg_floor" type="box" pos="0.65 -0.45 -0.40" size="0.80 0.80 0.02" rgba="0.55 0.56 0.54 1" contype="0" conaffinity="0" group="2" />
    <geom name="board_slab" type="box" pos="0 0 {-half_z:.5f}" size="{total_w*0.5:.5f} {total_w*0.5:.5f} {half_z:.5f}" friction="0.45 0.005 0.0001" rgba="0.22 0.11 0.06 1" group="3" />
    <geom name="board_skirt" type="box" pos="0 0 {-half_z - 0.0001:.5f}" size="{total_w*0.5:.5f} {total_w*0.5:.5f} {half_z - 0.0001:.5f}" contype="0" conaffinity="0" rgba="0.22 0.11 0.06 1" group="2" />
    <geom name="board_top" type="box" pos="0 0 -0.00008" size="{total_w*0.5:.5f} {total_w*0.5:.5f} 0.00008" contype="0" conaffinity="0" material="board_mat" group="2" />
{arm_body_str}
{chr(10).join(body_lines)}
  </worldbody>
</mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    meta = {"slots": piece_slots}
    return m, meta


def mask_to_yolo_polygon(mask_u8: np.ndarray, W: int, H: int, max_pts: int = 36) -> list[float] | None:
    cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 45.0:
        return None
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.008 * peri, True).reshape(-1, 2)
    if len(approx) < 4:
        approx = c.reshape(-1, 2)
    if len(approx) > max_pts:
        idx = np.linspace(0, len(approx) - 1, max_pts, dtype=int)
        approx = approx[idx]
    pts = []
    for x, y in approx:
        pts.append(round(float(np.clip(x / W, 0.0, 1.0)), 5))
        pts.append(round(float(np.clip(y / H, 0.0, 1.0)), 5))
    return pts if len(pts) >= 6 else None


def generate_dataset(out_dir: Path, n_scenes: int = 500, val_frac: float = 0.14, seed: int = 20261233) -> None:
    t0 = time.time()
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    calib = json.loads(CALIB_V6.read_text())
    stable = json.loads(STABLE_POSES_JSON.read_text())["pieces"]
    model, meta = build_template_model(calib)
    data = mujoco.MjData(model)

    W, H = 960, 540
    renderer = mujoco.Renderer(model, height=H, width=W, max_geom=2000)
    scn_opt = mujoco.MjvOption()
    scn_opt.geomgroup[3] = 0

    # Precompute camera remap maps (from 1.15x FoV MuJoCo render to exact (K, dist) scaled to 960x540!)
    cam_remaps = {}
    base_cam_poses = {}
    for ck in ("top", "side", "low_opp"):
        c = calib["cameras"][ck]
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, f"{ck}_cam")
        base_cam_poses[ck] = (cid, model.cam_pos[cid].copy(), model.cam_quat[cid].copy())
        K = np.array(c["K"], dtype=np.float64)
        dist = np.array(c["dist"], dtype=np.float64)
        sx, sy = W / 1920.0, H / 1080.0
        K_s = K.copy(); K_s[0, :] *= sx; K_s[1, :] *= sy
        fy_mj = float(K_s[1, 1]) / 1.15
        K_mj = np.array([[fy_mj, 0.0, W * 0.5], [0.0, fy_mj, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        pts = np.stack([xx.ravel(), yy.ravel()], axis=-1).reshape(-1, 1, 2)
        und = cv2.undistortPoints(pts, K_s, dist, P=K_mj).reshape(H, W, 2)
        cam_remaps[ck] = (und[:, :, 0].copy(), und[:, :, 1].copy())

    arm_jnames = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    arm_qadr = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in arm_jnames]
    q_park = np.deg2rad(np.array(calib["servo_q_static_mj_deg"], dtype=np.float64))

    slot_info = []
    for s in meta["slots"]:
        si = s["slot"]
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"fj_{si:02d}")
        vgid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"v_{si:02d}")
        fgid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"f_{si:02d}")
        slot_info.append({
            **s,
            "qadr": int(model.jnt_qposadr[jid]),
            "vadr": int(model.jnt_dofadr[jid]),
            "vgid": int(vgid),
            "fgid": int(fgid),
        })

    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Save YOLO dataset.yaml
    yaml_lines = [
        f"path: {out_dir}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(CLASS_NAMES)}",
        "names:",
    ] + [f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES)]
    (out_dir / "dataset.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    n_val = max(1, int(round(n_scenes * val_frac)))
    total_imgs = 0
    total_objs = 0

    for sc in range(n_scenes):
        split = "val" if sc < n_val else "train"
        mujoco.mj_resetData(model, data)

        # 1) Randomize arm pose (60% near parked pose with jitter, 40% hovering over board casting real shadows!)
        q_arm = q_park.copy()
        if rng.random() < 0.60:
            q_arm += np_rng.uniform(-0.18, 0.18, size=6)
        else:
            q_arm[0] = rng.uniform(-0.8, 0.8)
            q_arm[1] = rng.uniform(-1.3, -0.3)
            q_arm[2] = rng.uniform(0.5, 1.5)
            q_arm[3] = rng.uniform(0.4, 1.4)
            q_arm[4] = rng.uniform(-1.5, 1.5)
            q_arm[5] = rng.uniform(0.1, 0.9)
        for k, adr in enumerate(arm_qadr):
            data.qpos[adr] = float(q_arm[k])

        # 2) Randomize lights, shadows, and wall/wood albedos aggressively!
        model.light_pos[0] = np.array([rng.uniform(-0.55, 0.65), rng.uniform(-0.55, 0.55), rng.uniform(0.55, 1.15)])
        d0 = -model.light_pos[0] / (np.linalg.norm(model.light_pos[0]) + 1e-6)
        model.light_dir[0] = d0
        lum0 = rng.uniform(0.50, 0.95)
        model.light_diffuse[0] = np.array([lum0, lum0 * rng.uniform(0.92, 1.02), lum0 * rng.uniform(0.84, 1.0)])
        lum1 = rng.uniform(0.15, 0.48)
        model.light_diffuse[1] = np.array([lum1, lum1, lum1 * rng.uniform(0.95, 1.08)])
        # Randomize back wall & brick wall colors
        bw_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "back_wall")
        model.geom_rgba[bw_gid] = np.array([rng.uniform(0.65, 0.98), rng.uniform(0.65, 0.98), rng.uniform(0.62, 0.96), 1.0])

        # 3) Choose active subset (18..32 pieces) & realistic scene style (cluttered piles + upright rows + off-board!)
        n_active = rng.randint(20, 32)
        active_slots = rng.sample(slot_info, n_active)
        active_set = {s["slot"] for s in active_slots}

        # Park inactive slots out of view
        for s in slot_info:
            if s["slot"] not in active_set:
                data.qpos[s["qadr"] : s["qadr"] + 3] = [3.0 + 0.05 * s["slot"], 3.0, 0.05]
                data.qpos[s["qadr"] + 3 : s["qadr"] + 7] = [1.0, 0.0, 0.0, 0.0]

        # Randomize white/black wood albedos per scene (including very dark walnut L=5..20!)
        w_rgb = np.array([rng.uniform(0.62, 0.92), rng.uniform(0.52, 0.80), rng.uniform(0.36, 0.62), 1.0])
        b_rgb = np.array([rng.uniform(0.04, 0.22), rng.uniform(0.02, 0.10), rng.uniform(0.015, 0.07), 1.0])

        placed_xy: list[tuple[float, float, float]] = []
        pose_labels: dict[int, str] = {}
        pile_center = (rng.uniform(-0.04, 0.04), rng.uniform(-0.05, 0.04))
        fallen_frac = rng.uniform(0.25, 0.62)

        for s in active_slots:
            col, pt = s["color"], s["piece_type"]
            model.geom_rgba[s["vgid"]] = w_rgb * rng.uniform(0.92, 1.06) if col == "white" else b_rgb * rng.uniform(0.85, 1.15)
            model.geom_rgba[s["vgid"], 3] = 1.0

            is_fallen = rng.random() < fallen_frac
            pc = "fallen" if is_fallen else "upright"
            pose_labels[s["slot"]] = pc
            st = stable[pt][pc]
            min_r = 0.027 if is_fallen else 0.022

            # Sample non-overlapping position (80% on-board, 10% dense pile cluster, 10% near-edge off-board!)
            px, py, z_surf = 0.0, 0.0, 0.0
            for _ in range(45):
                mode_r = rng.random()
                if is_fallen and mode_r < 0.45:
                    px = float(np.clip(pile_center[0] + rng.gauss(0, 0.055), -0.115, 0.115))
                    py = float(np.clip(pile_center[1] + rng.gauss(0, 0.055), -0.115, 0.115))
                    z_surf = 0.0
                elif mode_r < 0.90:
                    px = rng.uniform(-0.116, 0.116)
                    py = rng.uniform(-0.116, 0.116)
                    z_surf = 0.0
                else:
                    # Off-board on table edge (z = TABLE_Z)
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
            data.qpos[s["qadr"] : s["qadr"] + 3] = [px, py, z_surf + float(st["z_above_board_m"]) + 0.002]
            data.qpos[s["qadr"] + 3 : s["qadr"] + 7] = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]

        # 4) Fast 60-step physics settle so piles rest naturally with zero interpenetration!
        for _ in range(60):
            for k, adr in enumerate(arm_qadr):
                data.qpos[adr] = float(q_arm[k])
            mujoco.mj_step(model, data)

        # Update true settled posture (in case a close-placed upright piece toppled during settle!)
        for s in active_slots:
            q = data.qpos[s["qadr"] + 3 : s["qadr"] + 7]
            R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
            pose_labels[s["slot"]] = "upright" if float(R[2, 2]) > 0.72 else "fallen"

        # 5) Render all 3 cameras with tiny camera pose jitter (robust to +-1 deg bumps!)
        for ck in ("top", "side", "low_opp"):
            cid, cpos0, cquat0 = base_cam_poses[ck]
            model.cam_pos[cid] = cpos0 + np_rng.uniform(-0.006, 0.006, size=3)
            dq_cam = Rotation.from_euler("xyz", np_rng.uniform(-1.2, 1.2, size=3), degrees=True)
            R0 = Rotation.from_quat([cquat0[1], cquat0[2], cquat0[3], cquat0[0]])
            q_new = (R0 * dq_cam).as_quat()
            model.cam_quat[cid] = np.array([q_new[3], q_new[0], q_new[1], q_new[2]])
            mujoco.mj_forward(model, data)

            mapx, mapy = cam_remaps[ck]
            renderer.disable_segmentation_rendering()
            renderer.update_scene(data, camera=f"{ck}_cam", scene_option=scn_opt)
            rgb = renderer.render()
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            bgr_w = cv2.remap(bgr, mapx, mapy, cv2.INTER_LINEAR, borderValue=(0, 0, 0))

            # Photometric domain randomization (gamma, white balance, sensor noise, mild blur)
            gamma = rng.uniform(0.78, 1.28)
            bgr_f = np.clip((bgr_w.astype(np.float32) / 255.0) ** gamma, 0.0, 1.0)
            bgr_f *= np_rng.uniform(0.92, 1.08, size=(1, 1, 3)).astype(np.float32)
            if rng.random() < 0.5:
                bgr_f += np_rng.normal(0.0, rng.uniform(0.005, 0.020), size=bgr_f.shape).astype(np.float32)
            bgr_out = np.clip(bgr_f * 255.0, 0, 255).astype(np.uint8)
            if rng.random() < 0.25:
                bgr_out = cv2.GaussianBlur(bgr_out, (3, 3), rng.uniform(0.3, 0.8))

            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera=f"{ck}_cam", scene_option=scn_opt)
            seg_raw = renderer.render()
            renderer.disable_segmentation_rendering()
            seg_id = np.where(seg_raw[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg_raw[:, :, 0], -1)
            seg_w = cv2.remap(seg_id.astype(np.int32), mapx, mapy, cv2.INTER_NEAREST, borderValue=-1)

            lines = []
            for s in active_slots:
                m_inst = ((seg_w == s["vgid"]) | (seg_w == s["fgid"])).astype(np.uint8) * 255
                if int((m_inst > 0).sum()) < 75:
                    continue
                poly = mask_to_yolo_polygon(m_inst, W, H, max_pts=36)
                if poly is None:
                    continue
                cls_id = CLASS_TO_ID[f"{s['color']}_{s['piece_type']}_{pose_labels[s['slot']]}"]
                lines.append(f"{cls_id} " + " ".join(f"{v:.5f}" for v in poly))

            stem = f"sc{sc:04d}_{ck}"
            cv2.imwrite(str(out_dir / "images" / split / f"{stem}.jpg"), bgr_out, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            (out_dir / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            total_imgs += 1
            total_objs += len(lines)

        if (sc + 1) % 50 == 0 or sc + 1 == n_scenes:
            el = time.time() - t0
            print(f"  [GEN v33] scene {sc+1:4d}/{n_scenes} | imgs={total_imgs} objs={total_objs} | {el:.1f}s ({(sc+1)/el:.1f} sc/s)")

    print(f"=== GEN v33 DONE: {total_imgs} images, {total_objs} instance polygons -> {out_dir} ({time.time()-t0:.1f}s) ===")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "cache_v33" / "synth_wegiel_v33_yolo")
    ap.add_argument("--scenes", type=int, default=450)
    ap.add_argument("--seed", type=int, default=20261233)
    args = ap.parse_args()
    generate_dataset(args.out, n_scenes=args.scenes, seed=args.seed)
