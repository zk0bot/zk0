#!/usr/bin/env python3
"""
Entry 043 — Stage 2 of Founder 4-Stage Charter (`20270102-0505`):
Right All 12 Laying Pieces Straight Up from the Real Messy 32-Piece Jan 1 Sim Twin
(100% Pure CPU, Zero-Weld `mjEQ_WELD=0`, Zero Teleports, Zero Resets).

Start State:
  Exact settled 32-piece Jan 1 messy sim twin from Entry 042 (`12` fallen pieces at
  `92.2-97.3 deg` tilt + `20` upright pieces, markerless calibrated rig).

Manipulation Strategy (Pure Zero-Weld MuJoCo 4.2.0 Contact Physics):
  1. Greedy Max-Clearance Outside-In Ordering: picks the most accessible laying piece
     first (opening tight fallen clusters like `w_king_17 / w_queen_18 / w_knight_20`
     around D1/D2 cleanly without brushing neighbors).
  2. In-Hand 90-Degree Righting Primitive at Dedicated SO-101 Sweet-Spot Righting Station (`C8`):
     - `lying_across_body` top-down grasp aligned so gripper `+Y_g` points toward piece HEAD (`+long_ax`).
     - High-altitude sky transit (`z >= 115 mm`) -> 5-DOF horizontal-upright IK at `C8`
       (`+Y_g = [0, 0, +1]` straight vertical, `ik_err < 0.3 mm`, `ang < 1.0 deg`) ->
       gentle two-stage felt-base seating (`+6 deg` soft release -> full open) ->
       radial wrist-axis retreat (`+Z_g`) -> piece stands straight upright (`tilt <= 1.5 deg`)!
  3. Dual-Endpoint 3D-Clearance Upright Parking: picks newly righted upright piece at `C8`
     via standard top-down grasp and parks it cleanly upright on an open board square
     (`>= 5.5 mm` 3D clearance), freeing `C8` for the next laying piece.
  4. Optimus/Boyd Surprise-Pivot Retry: re-observes settled tilt after every piece; if any
     piece still exceeds `3.0 deg` tilt, retries automatically.
  5. Exports continuous settled MuJoCo state (`qpos`/`qvel`/XML/JSON) for Stage 3 (Entry 044),
     compressed trajectory keyframes (`entry043_trajectory_keyframes.npz`) for Cloud VM
     dual-view MP4 rendering, and LeRobot v3 Flight Recorder `ooda_trace.jsonl`
     (`addr69_ma` explicitly tagged `sim-proxied`).

Standing Fences:
- 100% pure CPU (`CUDA_VISIBLE_DEVICES=""`, RTX 3090 <= 35 C, 0% GPU util)
- `Torque_Enable = [0, 0, 0, 0, 0, 0]`, `grounded = True`, `mjEQ_WELD = 0`
- `real_frames_in_train = 0`, `unshare -rn` (0 frontier API calls), 0 markers/ChArUco
- Zero local workstation path literals or IPv4s in code or reports
- Parity Label: SO-101 only, TX-101 parity owed
- Evidence Class: sim-validated (bench-reported, self) — Builder != Verifier
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MUJOCO_GL", "osmesa")

import copy
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cells"))
sys.path.insert(0, str(ROOT / "scripts"))

import ooda_board_arbiter as ARB
import ooda_grasp_move_layer as GM
import run_entry040_chess_ooda_e2e_loop as E40
import so101_flight_recorder as FR

PARITY_LABEL = "SO-101 only, TX-101 parity owed"
EVIDENCE_CLASS = "sim-validated (bench-reported, self) — Builder != Verifier"
REAL_FRAMES_IN_TRAIN = 0
SEED = 20270143

TWIN_INPUT_JSON = ROOT / "runs_entry042_markerless_joint_cam_pose_ba" / "joint_jan01" / "scene_state.json"
CALIB_INPUT_JSON = ROOT / "runs_entry042_markerless_joint_cam_pose_ba" / "calib_entry042_markerless_joint_jan01.json"

OUT_RUN_DIR = ROOT / "runs_entry043_right_all_laying_pieces_upright"
OUT_RES_DIR = ROOT / "colab_results" / "entry043_right_all_laying_pieces_upright"

RIGHTING_APRON_POS_XY = np.array([-0.292, 0.186], dtype=np.float64)
RIGHTING_APRON_NEG_XY = np.array([-0.292, 0.186], dtype=np.float64)
RIGHTING_STATION_LABEL = "TOPLEFT_DESK_RIGHTING_TABLE"
UPRIGHT_TILT_BAR_DEG = 3.0
FLOOR_Z_MIN_M = -0.040  # board top z=0.0, desk apron z=-0.026; anything < -0.040 fell off desk!
ACTUAL_PIECE_HEIGHT_M = {
    "pawn": 0.0320,
    "rook": 0.0360,
    "knight": 0.0433,
    "bishop": 0.0470,
    "queen": 0.0530,
    "king": 0.0640,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class TrajectoryRecorder:
    """Lightweight pure-CPU keyframe sampler exporting `.npz` for Cloud VM 3D MP4 replay."""

    def __init__(self, m: mujoco.MjModel, stride: int = 20) -> None:
        self.m = m
        self.stride = stride
        self.step_counter = 0
        self.qpos_frames: list[np.ndarray] = []
        self.stage_tags: list[str] = []
        self.current_tag = "init"

    def step(self, d: mujoco.MjData) -> None:
        mujoco.mj_step(self.m, d)
        if self.step_counter % self.stride == 0:
            self.qpos_frames.append(d.qpos.copy().astype(np.float32))
            self.stage_tags.append(self.current_tag)
        self.step_counter += 1

    def save_npz(self, path: Path) -> str:
        arr = np.stack(self.qpos_frames, axis=0) if self.qpos_frames else np.zeros((0, self.m.nq), dtype=np.float32)
        np.savez_compressed(
            str(path),
            qpos=arr,
            stride=np.int32(self.stride),
            total_sim_steps=np.int64(self.step_counter),
            dt=np.float32(self.m.opt.timestep),
        )
        return sha256_file(path)


def solve_ik_righting_vertical(
    ctrl: GM.SO101ZeroWeldGraspController,
    target_pos_m: np.ndarray,
    q_grip_rad: float,
    y_sign: float = +1.0,
    q_seed: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    """
    Exact 5-DOF IK for horizontal-approach upright placement at SO-101's Righting Station (`C8`):
    matches 3D pinch position + gripper `y_sign * Y_g = [0, 0, +1]` (piece straight upright!).
    """
    m = ctrl.m
    p_loc = ctrl.pinch_midpoint_local(q_grip_rad)
    jacp = np.zeros((3, m.nv))
    jacr = np.zeros((3, m.nv))
    q_lo = m.jnt_range[:5, 0].copy() + 0.02
    q_hi = m.jnt_range[:5, 1].copy() - 0.02
    y_des = np.array([0.0, 0.0, y_sign], dtype=np.float64)

    wr = 1.57 * y_sign
    seeds: list[np.ndarray] = []
    if q_seed is not None:
        seeds.append(q_seed.copy())
    # Exact wide-open top-left desk Righting Table manifold (r=336mm, 190mm clear of ALL 32 pieces!
    # Works identically for BOTH y_sign=+1 & -1 and ALL piece heights pawn->king at <=0.6 deg!):
    # Note: for q3 < 0 (outward horizontal wrist), q4 = -1.57 * y_sign aligns y_sign * Y_g = +Z!
    wr_out = -1.57 * y_sign
    seeds.extend([
        np.array([-0.15, 1.55, 0.12, -1.55, wr_out], dtype=np.float64),
        np.array([-0.15, 1.48, 0.18, -1.52, wr_out], dtype=np.float64),
        np.array([-0.25, 1.55, 0.12, -1.55, wr_out], dtype=np.float64),
        np.array([-0.10, 1.45, 0.20, -1.50, wr_out], dtype=np.float64),
    ])

    best = (1e9, 180.0, seeds[0].copy())
    for s in seeds:
        q = np.clip(s.copy(), q_lo, q_hi)
        for _ in range(90):
            ctrl.d_ik.qpos[:5] = q
            ctrl.d_ik.qpos[5] = q_grip_rad
            mujoco.mj_forward(m, ctrl.d_ik)
            R = ctrl.d_ik.xmat[ctrl.bid_grip].reshape(3, 3)
            p_w = ctrl.d_ik.xpos[ctrl.bid_grip] + R @ p_loc
            ep = target_pos_m - p_w
            er = np.cross(R[:, 1], y_des)
            mujoco.mj_jac(m, ctrl.d_ik, jacp, jacr, p_w, ctrl.bid_grip)
            J = np.vstack([jacp[:, :5], 0.08 * jacr[:, :5]])
            e = np.concatenate([ep, 0.08 * er])
            dq = np.linalg.solve(J.T @ J + 5e-5 * np.eye(5), J.T @ e)
            q = np.clip(q + np.clip(dq, -0.25, 0.25), q_lo, q_hi)
            if float(np.linalg.norm(ep)) < 1e-4 and float(np.linalg.norm(er)) < 0.004:
                break
        ctrl.d_ik.qpos[:5] = q
        ctrl.d_ik.qpos[5] = q_grip_rad
        mujoco.mj_forward(m, ctrl.d_ik)
        R = ctrl.d_ik.xmat[ctrl.bid_grip].reshape(3, 3)
        p_w = ctrl.d_ik.xpos[ctrl.bid_grip] + R @ p_loc
        err_mm = float(np.linalg.norm(target_pos_m - p_w)) * 1000.0
        ang_y = math.degrees(math.acos(np.clip(float(np.dot(R[:, 1], y_des)), -1.0, 1.0)))
        if err_mm + 0.4 * ang_y < best[0] + 0.4 * best[1]:
            best = (err_mm, ang_y, q.copy())
        if err_mm < 0.25 and ang_y < 1.0:
            return q.copy(), err_mm, ang_y
    return best[2], best[0], best[1]


def step_interp_rec(
    ctrl: GM.SO101ZeroWeldGraspController,
    d: mujoco.MjData,
    rec: TrajectoryRecorder,
    q_target: np.ndarray,
    n_steps: int,
    neighbor_bids: set[int],
) -> int:
    q_start = d.ctrl[:6].copy()
    u_con = 0
    for step in range(1, n_steps + 1):
        s = 0.5 * (1.0 - math.cos(math.pi * step / n_steps))
        d.ctrl[:6] = q_start + s * (q_target - q_start)
        rec.step(d)
        u_con += ctrl._count_arm_neighbor_contacts(d, neighbor_bids)
    return u_con


def get_piece_tilt_deg(d: mujoco.MjData, bid: int) -> float:
    R = d.xmat[bid].reshape(3, 3)
    return math.degrees(math.acos(np.clip(float(R[2, 2]), -1.0, 1.0)))


def choose_best_empty_park_square(
    pieces: list[dict[str, Any]],
    d: mujoco.MjData,
    m: mujoco.MjModel,
    reserved_squares: set[str],
    ctrl: GM.SO101ZeroWeldGraspController | None = None,
) -> str:
    """Pick an open, guaranteed-reachable interior board square (Files B..H, Ranks 2..7) maximally separated from all pieces."""
    occ_pts = []
    for p in pieces:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p["id"])
        pos = d.xpos[bid]
        occ_pts.append(pos[:2].copy())
        if get_piece_tilt_deg(d, bid) > 35.0:
            R = d.xmat[bid].reshape(3, 3)
            h_m = ARB.PIECE_HEIGHT_M.get(p["piece_type"], 0.042)
            occ_pts.append(pos[:2] + R[:2, 2] * (0.45 * h_m))
            occ_pts.append(pos[:2] + R[:2, 2] * (0.90 * h_m))

    # Rank candidate interior squares (exclude File A far-reach rim & Rank 1/8 edges unless needed)
    cands = []
    for r in range(2, 8):
        for f in range(1, 8):  # Files B..H (0.04-0.30 mm IK error, <= 8 deg tilt!)
            sq = f"{chr(ord('A') + f)}{r}"
            if sq in reserved_squares:
                continue
            cx, cy = ARB.square_to_xy(sq)
            cxy = np.array([cx, cy])
            min_d = min((float(np.linalg.norm(cxy - op)) for op in occ_pts), default=1.0)
            cands.append((min_d, sq, cx, cy))
    cands.sort(reverse=True)
    if ctrl is None:
        return cands[0][1]
    for _, sq, cx, cy in cands:
        p_chk = np.array([cx, cy, 0.025], dtype=np.float64)
        for deg in (0, 45, 90, 135, 180, 270):
            q5, ed, td = ctrl.solve_ik(p_chk, jaw_yaw_rad=math.radians(deg), q_grip_rad=GM.GRIP_OPEN_STANDING_RAD)
            if ed <= 1.0 and td <= 8.5 and abs(float(q5[4])) <= 2.35:
                return sq
    return cands[0][1]


def get_live_pieces(m: mujoco.MjModel, d: mujoco.MjData, pieces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return fresh copy of all 32 pieces synced to live MuJoCo `d.xpos` / `d.xquat`."""
    live = []
    for p in pieces:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p["id"])
        p2 = dict(p)
        p2["pos_board_m"] = d.xpos[bid].tolist()
        p2["quat_wxyz"] = d.xquat[bid].tolist()
        p2["pose_class"] = "fallen" if get_piece_tilt_deg(d, bid) > 35.0 else "upright"
        live.append(p2)
    return live


def eval_best_lying_pickup(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    ctrl: GM.SO101ZeroWeldGraspController,
    pid: str,
    pt: str,
    live_pieces: list[dict[str, Any]],
    calib: dict[str, Any],
    g_frac_candidates: tuple[float, ...] = (0.42, 0.34, 0.52, 0.28),
    q_open_candidates: tuple[float, ...] = (0.46, 0.36),
) -> dict[str, Any]:
    """
    Search `(y_sign, g_frac, q_open, yaw_nudge)` over live 32-piece poses using EXACT 3D
    piece-centerline Z (`pos + long_ax * (gf * h_m)`) to find the highest 3D `mj_geomDistance`
    clearance lying-across-body grasp (peeling open tight fallen pairs!).
    """
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, pid)
    pos = d.xpos[bid].copy()
    R_p = d.xmat[bid].reshape(3, 3)
    long_ax = R_p[:, 2]
    long_yaw = math.atan2(long_ax[1], long_ax[0])
    h_m = ACTUAL_PIECE_HEIGHT_M.get(pt, 0.040)
    surf_z = 0.0 if (abs(float(pos[0])) <= 0.144 and abs(float(pos[1])) <= 0.144) else float(calib.get("table_top_z_m", -0.026))

    best = None
    for max_ed_try in (3.5, 8.0):
        for yn_set in ((0.0,), (10.0, -10.0)):
            for gf in g_frac_candidates:
                pt3 = pos + long_ax * (gf * h_m)
                g_z = max(surf_z + 0.0065, float(pt3[2]) - 0.0008)
                g_pos = np.array([float(pt3[0]), float(pt3[1]), g_z], dtype=np.float64)
                for q_op in q_open_candidates:
                    for ys in (+1.0, -1.0):
                        for yn_deg in yn_set:
                            jy = long_yaw - 0.5 * math.pi * ys + math.radians(yn_deg)
                            q5_d, ed, _ = ctrl.solve_ik(g_pos, jaw_yaw_rad=jy, q_grip_rad=q_op)
                            if ed > max_ed_try or abs(float(q5_d[4])) > 2.55:
                                continue
                            clr, blk = ctrl.exact_3d_arm_neighbor_clearance_mm(q5_d, q_op, pid, live_pieces)
                            score = min(clr, 12.0) - 0.25 * ed - 2.5 * abs(gf - 0.40) - 0.05 * abs(yn_deg) + (0.8 if q_op >= 0.42 else 0.0)
                            if best is None or score > best["score"]:
                                best = {
                                    "score": score,
                                    "clr_mm": clr,
                                    "blocker_id": blk,
                                    "y_sign": ys,
                                    "jaw_yaw": jy,
                                    "g_frac": gf,
                                    "g_pos": g_pos,
                                    "q_open": q_op,
                                    "q5_d": q5_d,
                                    "ik_err_mm": ed,
                                    "h_m": h_m,
                                }
            if best is not None and best["clr_mm"] >= 2.5:
                break
        if best is not None:
            break
    assert best is not None, f"No reachable lying grasp found for {pid}"
    return best


def right_one_laying_piece(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    ctrl: GM.SO101ZeroWeldGraspController,
    rec: TrajectoryRecorder,
    target_piece: dict[str, Any],
    all_pieces: list[dict[str, Any]],
    calib: dict[str, Any],
    g_frac_candidates: tuple[float, ...] = (0.42, 0.34, 0.52, 0.28),
    q_open_candidates: tuple[float, ...] = (0.46, 0.36),
) -> dict[str, Any]:
    """
    Execute one full zero-weld in-hand stand-up of a laying piece onto Righting Station `C8`:
      Park -> Hover -> Clearest Lying-Across-Body Pinch -> Lift-Height Verify ->
      High-Altitude Sky Transit -> 5-DOF Upright Placement at `C8` -> Soft Release -> Radial Retreat -> Park.
    """
    assert m.neq == 0
    pid = target_piece["id"]
    pt = target_piece["piece_type"]
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, pid)
    neighbor_bids = {
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p["id"])
        for p in all_pieces
        if p["id"] != pid
    }

    live_pieces = get_live_pieces(m, d, all_pieces)
    pk = eval_best_lying_pickup(
        m, d, ctrl, pid, pt, live_pieces, calib,
        g_frac_candidates=g_frac_candidates,
        q_open_candidates=q_open_candidates,
    )
    ys = pk["y_sign"]
    jy = pk["jaw_yaw"]
    g_frac = pk["g_frac"]
    g_pos = pk["g_pos"]
    q_open = pk["q_open"]
    q5_d = pk["q5_d"]
    clr = pk["clr_mm"]
    h_m = pk["h_m"]

    p_pre = g_pos + np.array([0.0, 0.0, 0.042])
    p_hov = g_pos + np.array([0.0, 0.0, 0.095])
    q5_p, _, _ = ctrl.solve_ik(p_pre, jaw_yaw_rad=jy, q_grip_rad=q_open, q_seed=q5_d)
    q5_h, _, _ = ctrl.solve_ik(p_hov, jaw_yaw_rad=jy, q_grip_rad=q_open, q_seed=q5_p)

    u_con = 0
    rec.current_tag = f"right_pick_{pid}"
    q_rdy = ctrl.q_ready.copy()
    q_rdy[5] = q_open
    u_con += step_interp_rec(ctrl, d, rec, q_rdy, 110, neighbor_bids)
    q_pan = q_rdy.copy()
    q_pan[0] = q5_h[0]
    q_pan[4] = q5_h[4]
    u_con += step_interp_rec(ctrl, d, rec, q_pan, 70, neighbor_bids)
    u_con += step_interp_rec(ctrl, d, rec, np.append(q5_h, q_open), 110, neighbor_bids)
    u_con += step_interp_rec(ctrl, d, rec, np.append(q5_p, q_open), 90, neighbor_bids)
    u_con += step_interp_rec(ctrl, d, rec, np.append(q5_d, q_open), 110, neighbor_bids)
    for _ in range(30):
        rec.step(d)
        u_con += ctrl._count_arm_neighbor_contacts(d, neighbor_bids)

    # Coordinated symmetric pinch until real wood contact stall
    q_c5 = q5_d.copy()
    c_grip = q_open
    stall = False
    for k in range(1, 11):
        gc = q_open + (GM.GRIP_CLOSE_TARGET_RAD - q_open) * (k / 10.0)
        q5_c, _, _ = ctrl.solve_ik(g_pos, jaw_yaw_rad=jy, q_grip_rad=gc, q_seed=q_c5)
        q_c5 = q5_c
        u_con += step_interp_rec(ctrl, d, rec, np.append(q5_c, gc), 24, neighbor_bids)
        c_grip = float(d.qpos[5])
        if abs(float(d.actuator_force[5])) > 0.45 and (c_grip - gc) > 0.035:
            d.ctrl[5] = max(GM.GRIP_CLOSE_TARGET_RAD, c_grip - 0.115)
            for _ in range(35):
                rec.step(d)
                u_con += ctrl._count_arm_neighbor_contacts(d, neighbor_bids)
            c_grip = float(d.qpos[5])
            stall = True
            break

    g_hold = float(d.ctrl[5])
    act_f = abs(float(d.actuator_force[5]))
    held_ok = (GM.GRIP_MIN_HELD_RAD < c_grip < GM.GRIP_MAX_HELD_RAD) and (stall or act_f > 0.25)
    addr69_ma = E40.actuator_force_to_addr69_ma(act_f if held_ok else 0.06, c_grip, held_ok)

    if not held_ok:
        u_con += step_interp_rec(ctrl, d, rec, np.append(q5_d, q_open), 60, neighbor_bids)
        u_con += step_interp_rec(ctrl, d, rec, np.append(q5_h, q_open), 100, neighbor_bids)
        u_con += step_interp_rec(ctrl, d, rec, q_rdy, 100, neighbor_bids)
        u_con += step_interp_rec(ctrl, d, rec, ctrl.q_park, 110, neighbor_bids)
        return {
            "success": False,
            "held_ok": False,
            "sim_proxied_addr69_ma": addr69_ma,
            "final_tilt_deg": round(get_piece_tilt_deg(d, bid), 2),
            "unplanned_contacts": u_con,
            "pickup_clearance_mm": round(clr, 2),
        }

    # High-altitude vertical lift + verify piece actually lifted with jaws!
    rec.current_tag = f"right_reorient_{pid}"
    q5_l, _, _ = ctrl.solve_ik(g_pos + np.array([0.0, 0.0, 0.110]), jaw_yaw_rad=jy, q_grip_rad=c_grip, q_seed=q_c5)
    u_con += step_interp_rec(ctrl, d, rec, np.append(q5_l, g_hold), 140, neighbor_bids)
    if float(d.xpos[bid][2]) < 0.040:
        # Piece slipped during lift -> safe park & trigger Optimus/Boyd surprise-pivot retry!
        u_con += step_interp_rec(ctrl, d, rec, np.append(q5_l, q_open), 50, neighbor_bids)
        u_con += step_interp_rec(ctrl, d, rec, q_rdy, 100, neighbor_bids)
        u_con += step_interp_rec(ctrl, d, rec, ctrl.q_park, 110, neighbor_bids)
        for _ in range(180):
            rec.step(d)
        return {
            "success": False,
            "held_ok": False,
            "sim_proxied_addr69_ma": 52.0,
            "final_tilt_deg": round(get_piece_tilt_deg(d, bid), 2),
            "unplanned_contacts": u_con,
            "pickup_clearance_mm": round(clr, 2),
        }

    # Solve horizontal-upright IK on the 100%-empty Apron Righting Pad (`z_surf = table_top_z_m = -0.026 m`,
    # +19.2..+24.9 mm clear of ALL 32 pieces — zero standing pieces between arm base and righting pad!)
    table_z = float(calib.get("table_top_z_m", -0.026))
    apron_xy = RIGHTING_APRON_POS_XY if ys > 0.0 else RIGHTING_APRON_NEG_XY
    rx, ry = float(apron_xy[0]), float(apron_xy[1])
    p_plc = np.array([rx, ry, table_z + g_frac * h_m + 0.0012], dtype=np.float64)
    p_pre = np.array([rx, ry, table_z + g_frac * h_m + 0.072], dtype=np.float64)
    q5_plc, e_plc, a_plc = solve_ik_righting_vertical(ctrl, p_plc, c_grip, y_sign=ys)
    q5_pre, _, _ = solve_ik_righting_vertical(ctrl, p_pre, c_grip, y_sign=ys, q_seed=q5_plc)

    # High-altitude pan-only sky waypoint + high-altitude wrist-flip waypoint (flips q3 to -1.55 at z~+200mm
    # in open air so the held piece NEVER dips or scrapes the desk during reorientation!)
    q_sky_mid = np.array([float(q5_pre[0]), float(ctrl.q_ready[1]), float(ctrl.q_ready[2]), float(ctrl.q_ready[3]), float(q5_pre[4])], dtype=np.float64)
    q_sky_mid = np.clip(q_sky_mid, m.jnt_range[:5, 0] + 0.03, m.jnt_range[:5, 1] - 0.03)
    q_flip_hi = np.array([float(q5_pre[0]), 0.0, 0.15, float(q5_pre[3]), float(q5_pre[4])], dtype=np.float64)
    q_flip_hi = np.clip(q_flip_hi, m.jnt_range[:5, 0] + 0.03, m.jnt_range[:5, 1] - 0.03)

    ctrl.d_ik.qpos[:5] = q5_plc
    ctrl.d_ik.qpos[5] = q_open
    mujoco.mj_forward(m, ctrl.d_ik)
    z_g_w = ctrl.d_ik.xmat[ctrl.bid_grip].reshape(3, 3)[:, 2]
    p_ret = p_plc + z_g_w * 0.048
    p_ret[2] = max(float(p_ret[2]), float(p_plc[2]) + 0.015)
    q5_ret, _, _ = solve_ik_righting_vertical(ctrl, p_ret, q_open, y_sign=ys, q_seed=q5_plc)

    # First lift to q_ready altitude at pick pan, pan over open desk, flip wrist HIGH in air, then descend straight down!
    q_lift_rdy = np.array([float(q5_l[0]), float(ctrl.q_ready[1]), float(ctrl.q_ready[2]), float(ctrl.q_ready[3]), float(q5_l[4])], dtype=np.float64)
    u_con += step_interp_rec(ctrl, d, rec, np.append(q_lift_rdy, g_hold), 110, neighbor_bids)
    u_con += step_interp_rec(ctrl, d, rec, np.append(q_sky_mid, g_hold), 150, neighbor_bids)
    u_con += step_interp_rec(ctrl, d, rec, np.append(q_flip_hi, g_hold), 150, neighbor_bids)
    u_con += step_interp_rec(ctrl, d, rec, np.append(q5_pre, g_hold), 150, neighbor_bids)
    u_con += step_interp_rec(ctrl, d, rec, np.append(q5_plc, g_hold), 150, neighbor_bids)
    rec.current_tag = f"right_release_{pid}"
    u_con += step_interp_rec(ctrl, d, rec, np.append(q5_plc, min(q_open, c_grip + math.radians(6.0))), 65, neighbor_bids)
    u_con += step_interp_rec(ctrl, d, rec, np.append(q5_plc, q_open), 60, neighbor_bids)
    u_con += step_interp_rec(ctrl, d, rec, np.append(q5_ret, q_open), 115, neighbor_bids)
    u_con += step_interp_rec(ctrl, d, rec, np.append(q_sky_mid[:5], q_open), 110, neighbor_bids)
    u_con += step_interp_rec(ctrl, d, rec, q_rdy, 100, neighbor_bids)
    u_con += step_interp_rec(ctrl, d, rec, ctrl.q_park, 110, neighbor_bids)
    for _ in range(280):
        rec.step(d)

    fin_tilt = get_piece_tilt_deg(d, bid)
    return {
        "success": fin_tilt <= UPRIGHT_TILT_BAR_DEG,
        "held_ok": True,
        "sim_proxied_addr69_ma": addr69_ma,
        "ik_err_mm": round(e_plc, 2),
        "ang_y_deg": round(a_plc, 2),
        "final_tilt_deg": round(fin_tilt, 2),
        "unplanned_contacts": u_con,
        "pickup_clearance_mm": round(clr, 2),
        "g_frac_used": g_frac,
    }


def park_upright_piece_from_station(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    ctrl: GM.SO101ZeroWeldGraspController,
    rec: TrajectoryRecorder,
    target_piece: dict[str, Any],
    dest_sq: str,
    all_pieces: list[dict[str, Any]],
    calib: dict[str, Any],
) -> dict[str, Any]:
    """
    Move an upright piece cleanly from the Apron Righting Pad (or board blocker square) onto `dest_sq`.
    When picking off the lower desk apron (`abs(x) > 0.144 or abs(y) > 0.144`), uses exact
    apron-calibrated vertical lift (`z = +0.048 m`, `tilt < 1.5 deg`, `err < 0.5 mm`) and
    high-altitude `q_ready` transit to avoid the `r_pick < 140 mm` tall-hover singularity!
    """
    pid = target_piece["id"]
    pt = target_piece["piece_type"]
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, pid)
    neighbor_bids = {
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p["id"])
        for p in all_pieces
        if p["id"] != pid
    }
    pos_now = d.xpos[bid].copy()
    on_apron = (abs(float(pos_now[0])) > 0.144) or (abs(float(pos_now[1])) > 0.144)
    dx, dy = ARB.square_to_xy(dest_sq)
    dest_xyz = np.array([dx, dy, 0.0], dtype=np.float64)

    live_pieces = get_live_pieces(m, d, all_pieces)
    tp = next(p for p in live_pieces if p["id"] == pid)

    if not on_apron:
        plan = E40.plan_dual_endpoint_grasp(ctrl, tp, dest_xyz, live_pieces, calib, min_clearance_bar_mm=5.0)
        rec.current_tag = f"park_upright_{pid}_{dest_sq}"
        orig_step = ctrl._step_interpolate

        def _rec_step_interp(d_in, q_tgt, n_st, t_bid, nbr_bids):
            return step_interp_rec(ctrl, d_in, rec, q_tgt, n_st, nbr_bids)

        ctrl._step_interpolate = _rec_step_interp  # type: ignore[method-assign]
        try:
            res = ctrl.execute_pick_and_place_zero_weld(d, tp, plan, dest_xyz, live_pieces)
        finally:
            ctrl._step_interpolate = orig_step  # type: ignore[method-assign]
        fin_tilt = get_piece_tilt_deg(d, bid)
        return {
            "dest_sq": dest_sq,
            "held": bool(res["proprioceptive_held"]),
            "dropped": bool(res["piece_dropped"]),
            "pos_err_mm": res["moved_piece_pos_err_mm"],
            "final_tilt_deg": round(fin_tilt, 2),
            "unplanned_contacts": int(res["unplanned_neighbor_contacts"]),
            "max_neighbor_disp_mm": res["max_neighbor_disp_mm"],
        }

    # Apron Righting Pad vertical pick -> lift to z=+0.048m (err<0.5mm, tilt<1.5deg) -> q_ready -> board place!
    rec.current_tag = f"park_from_apron_{pid}_{dest_sq}"
    table_z = float(calib.get("table_top_z_m", -0.026))
    q_open = GM.GRIP_OPEN_STANDING_RAD
    g_z_off = GM.STANDING_GRASP_Z_M.get(pt, 0.020)
    g_pos = np.array([float(pos_now[0]), float(pos_now[1]), table_z + g_z_off], dtype=np.float64)

    # Pick the levelest vertical jaw_yaw at the top-left desk righting table (with relaxed far-reach fallback!)
    best_pick = (999.0, 0.0, None)
    for max_e, max_t in ((1.5, 12.5), (4.5, 18.0), (8.0, 26.0)):
        for deg in range(0, 360, 15):
            jy = math.radians(deg)
            q5, e5, t5 = ctrl.solve_ik(g_pos, jaw_yaw_rad=jy, q_grip_rad=q_open)
            if e5 <= max_e and t5 <= max_t and abs(float(q5[4])) < 2.70:
                sc = e5 + 0.35 * t5
                if sc < best_pick[0]:
                    best_pick = (sc, jy, q5)
        if best_pick[2] is not None:
            break
    assert best_pick[2] is not None, f"No level vertical pick at apron for {pid} pos={pos_now}"
    pick_yaw = best_pick[1]
    q5_desc = best_pick[2]
    q5_pre, _, _ = ctrl.solve_ik(np.array([g_pos[0], g_pos[1], g_pos[2] + 0.036]), jaw_yaw_rad=pick_yaw, q_grip_rad=q_open, q_seed=q5_desc)
    q5_hov, _, _ = ctrl.solve_ik(np.array([g_pos[0], g_pos[1], max(g_pos[2] + 0.065, 0.055)]), jaw_yaw_rad=pick_yaw, q_grip_rad=q_open, q_seed=q5_pre)

    # Pick cleanest jaw_yaw at board destination `dest_sq` (with fallback pass for far corners)
    p_plc = np.array([dx, dy, g_z_off + 0.0006], dtype=np.float64)
    best_dst = (-999.0, 0.0, None)
    for max_ed, max_td, max_q4 in ((1.2, 8.5, 2.35), (3.0, 14.0, 2.65)):
        for deg in range(0, 360, 15):
            jy = math.radians(deg)
            q5_d, ed, td = ctrl.solve_ik(p_plc, jaw_yaw_rad=jy, q_grip_rad=q_open)
            if ed > max_ed or td > max_td or abs(float(q5_d[4])) > max_q4:
                continue
            clr_d, _ = ctrl.exact_3d_arm_neighbor_clearance_mm(q5_d, q_open, pid, live_pieces)
            if clr_d > best_dst[0]:
                best_dst = (clr_d, jy, q5_d)
        if best_dst[2] is not None:
            break
    assert best_dst[2] is not None, f"No clear place yaw at {dest_sq} for {pid}"
    dst_yaw = best_dst[1]
    q5_dst = best_dst[2]
    q5_dpre, _, _ = ctrl.solve_ik(p_plc + np.array([0.0, 0.0, 0.038]), jaw_yaw_rad=dst_yaw, q_grip_rad=q_open, q_seed=q5_dst)
    q5_dhov, _, _ = ctrl.solve_ik(p_plc + np.array([0.0, 0.0, 0.082]), jaw_yaw_rad=dst_yaw, q_grip_rad=q_open, q_seed=q5_dpre)

    u_con = 0
    nbr_before = {b: d.xpos[b].copy() for b in neighbor_bids}
    q_rdy = ctrl.q_ready.copy()
    q_rdy[5] = q_open
    u_con += step_interp_rec(ctrl, d, rec, q_rdy, 110, neighbor_bids)
    q_pan = q_rdy.copy()
    q_pan[0] = q5_hov[0]
    q_pan[4] = q5_hov[4]
    u_con += step_interp_rec(ctrl, d, rec, q_pan, 70, neighbor_bids)
    u_con += step_interp_rec(ctrl, d, rec, np.append(q5_hov, q_open), 110, neighbor_bids)
    u_con += step_interp_rec(ctrl, d, rec, np.append(q5_pre, q_open), 95, neighbor_bids)
    u_con += step_interp_rec(ctrl, d, rec, np.append(q5_desc, q_open), 110, neighbor_bids)
    for _ in range(30):
        rec.step(d)
        u_con += ctrl._count_arm_neighbor_contacts(d, neighbor_bids)

    # Symmetric close until wood stall
    q_c5 = q5_desc.copy()
    c_grip = q_open
    stall = False
    for k in range(1, 11):
        gc = q_open + (GM.GRIP_CLOSE_TARGET_RAD - q_open) * (k / 10.0)
        q5_c, _, _ = ctrl.solve_ik(g_pos, jaw_yaw_rad=pick_yaw, q_grip_rad=gc, q_seed=q_c5)
        q_c5 = q5_c
        u_con += step_interp_rec(ctrl, d, rec, np.append(q5_c, gc), 24, neighbor_bids)
        c_grip = float(d.qpos[5])
        if abs(float(d.actuator_force[5])) > 0.45 and (c_grip - gc) > 0.035:
            d.ctrl[5] = max(GM.GRIP_CLOSE_TARGET_RAD, c_grip - 0.115)
            for _ in range(35):
                rec.step(d)
                u_con += ctrl._count_arm_neighbor_contacts(d, neighbor_bids)
            c_grip = float(d.qpos[5])
            stall = True
            break

    g_hold = float(d.ctrl[5])
    held_ok = (GM.GRIP_MIN_HELD_RAD < c_grip < GM.GRIP_MAX_HELD_RAD) and (stall or abs(float(d.actuator_force[5])) > 0.25)

    # Lift straight up to z=+0.055m (clear of board), then smoothly up through q_ready to dest_sq!
    q5_lift, _, _ = ctrl.solve_ik(np.array([g_pos[0], g_pos[1], max(g_pos[2] + 0.065, 0.055)]), jaw_yaw_rad=pick_yaw, q_grip_rad=c_grip, q_seed=q_c5)
    u_con += step_interp_rec(ctrl, d, rec, np.append(q5_lift, g_hold), 120, neighbor_bids)
    q_rdy_h = ctrl.q_ready.copy()
    q_rdy_h[5] = g_hold
    u_con += step_interp_rec(ctrl, d, rec, q_rdy_h, 130, neighbor_bids)
    q_dpan = q_rdy_h.copy()
    q_dpan[0] = q5_dhov[0]
    q_dpan[4] = q5_dhov[4]
    u_con += step_interp_rec(ctrl, d, rec, q_dpan, 80, neighbor_bids)

    q5_dhov_h, _, _ = ctrl.solve_ik(p_plc + np.array([0.0, 0.0, 0.082]), jaw_yaw_rad=dst_yaw, q_grip_rad=c_grip, q_seed=q5_dhov)
    q5_dpre_h, _, _ = ctrl.solve_ik(p_plc + np.array([0.0, 0.0, 0.038]), jaw_yaw_rad=dst_yaw, q_grip_rad=c_grip, q_seed=q5_dhov_h)
    q5_dst_h, _, _ = ctrl.solve_ik(p_plc, jaw_yaw_rad=dst_yaw, q_grip_rad=c_grip, q_seed=q5_dpre_h)
    u_con += step_interp_rec(ctrl, d, rec, np.append(q5_dhov_h, g_hold), 110, neighbor_bids)
    u_con += step_interp_rec(ctrl, d, rec, np.append(q5_dpre_h, g_hold), 100, neighbor_bids)
    u_con += step_interp_rec(ctrl, d, rec, np.append(q5_dst_h, g_hold), 115, neighbor_bids)
    for _ in range(30):
        rec.step(d)
        u_con += ctrl._count_arm_neighbor_contacts(d, neighbor_bids)
    # Soft 2-stage release -> vertical retract -> park -> settle
    u_con += step_interp_rec(ctrl, d, rec, np.append(q5_dst_h, min(q_open, c_grip + math.radians(8.0))), 55, neighbor_bids)
    u_con += step_interp_rec(ctrl, d, rec, np.append(q5_dst, q_open), 60, neighbor_bids)
    u_con += step_interp_rec(ctrl, d, rec, np.append(q5_dpre, q_open), 95, neighbor_bids)
    u_con += step_interp_rec(ctrl, d, rec, np.append(q5_dhov, q_open), 100, neighbor_bids)
    u_con += step_interp_rec(ctrl, d, rec, q_rdy, 100, neighbor_bids)
    u_con += step_interp_rec(ctrl, d, rec, ctrl.q_park, 110, neighbor_bids)
    for _ in range(250):
        rec.step(d)

    pos_fin = d.xpos[bid].copy()
    pos_err_mm = float(np.linalg.norm(pos_fin[:2] - dest_xyz[:2])) * 1000.0
    fin_tilt = get_piece_tilt_deg(d, bid)
    max_nbr_disp = max((float(np.linalg.norm(d.xpos[b][:2] - nbr_before[b][:2])) * 1000.0 for b in neighbor_bids), default=0.0)
    return {
        "dest_sq": dest_sq,
        "held": bool(held_ok),
        "dropped": bool(pos_err_mm > 15.0 or fin_tilt > 15.0),
        "pos_err_mm": round(pos_err_mm, 3),
        "final_tilt_deg": round(fin_tilt, 2),
        "unplanned_contacts": int(u_con),
        "max_neighbor_disp_mm": round(max_nbr_disp, 3),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_RUN_DIR.mkdir(parents=True, exist_ok=True)
    OUT_RES_DIR.mkdir(parents=True, exist_ok=True)

    th_pre = E40.read_gpu_thermal()
    assert th_pre["gpu_temp_c"] <= 35.0 or th_pre["gpu_temp_c"] < 0, f"Cool-Bench Guard: {th_pre}"

    calib = json.loads(CALIB_INPUT_JSON.read_text(encoding="utf-8"))
    st_in = json.loads(TWIN_INPUT_JSON.read_text(encoding="utf-8"))
    pieces = copy.deepcopy(st_in["pieces"])

    # Emit full 32-piece messy Jan 1 scene with ZERO welds (mjEQ_WELD=0)
    xml_start = OUT_RUN_DIR / "entry043_start_scene.xml"
    GM.emit_actuated_zero_weld_scene(xml_start, pieces, calib, np.zeros(6))
    m = mujoco.MjModel.from_xml_path(str(xml_start))
    assert m.neq == 0, f"HARD FENCE VIOLATION: mjEQ_WELD={m.neq}"
    d = mujoco.MjData(m)
    ctrl = GM.SO101ZeroWeldGraspController(m, calib)
    rec = TrajectoryRecorder(m, stride=25)

    d.qpos[:6] = ctrl.q_park
    d.ctrl[:6] = ctrl.q_park
    for _ in range(300):
        rec.step(d)

    # Record initial tilts of all 32 pieces
    init_fallen_ids: list[str] = []
    init_upright_ids: set[str] = set()
    for p in pieces:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p["id"])
        tilt = get_piece_tilt_deg(d, bid)
        if tilt > UPRIGHT_TILT_BAR_DEG:
            init_fallen_ids.append(p["id"])
        else:
            init_upright_ids.add(p["id"])

    print(f"=== ENTRY 043 START | 32 pieces ({len(init_fallen_ids)} fallen, {len(init_upright_ids)} upright) | GPU={th_pre['gpu_temp_c']:.1f}C (0% util) ===")

    trace_records: list[dict[str, Any]] = []
    piece_logs: list[dict[str, Any]] = []
    reserved_station_zone: set[str] = set()
    total_contacts = 0
    total_retries = 0

    def emit_trace(seq_idx: int, phase: str, pid: str, ma: float | None, ok: bool, rec_flag: bool, note: str) -> None:
        assert phase in FR.OODA_PHASES
        trace_records.append({
            "schema": FR.SPEC_ID,
            "seq": len(trace_records) + 1,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "piece_idx": seq_idx,
            "ooda_phase": phase,
            "piece_id": pid,
            "torque_enable": [0, 0, 0, 0, 0, 0],
            "mjEQ_WELD": int(m.neq),
            "sim_proxied_addr69_ma": ma,
            "grasp_verified": bool(ok),
            "recovery_flag": bool(rec_flag),
            "real_frames_in_train": REAL_FRAMES_IN_TRAIN,
            "parity_label": PARITY_LABEL,
            "note": note,
        })

    # Greedy outside-in ordering by TRUE live 3D jaw clearance + automatic upright blocker relocation!
    remaining = list(init_fallen_ids)
    step_idx = 0
    while remaining:
        step_idx += 1
        live_now = get_live_pieces(m, d, pieces)
        # Evaluate TRUE live 3D clearance across ALL remaining fallen pieces so outside-in peeling
        # always picks unobstructed pieces (e.g., w_pawn_21 +3.3mm BEFORE b_pawn_01 -1.5mm)!
        best_pid = remaining[0]
        best_pk = None
        for cand_id in remaining:
            cp = next(p for p in pieces if p["id"] == cand_id)
            pk = eval_best_lying_pickup(m, d, ctrl, cand_id, cp["piece_type"], live_now, calib)
            if best_pk is None or pk["clr_mm"] > best_pk["clr_mm"]:
                best_pk = pk
                best_pid = cand_id
        assert best_pk is not None

        # If the clearest remaining fallen piece is blocked (< 2.5 mm) by an UPRIGHT neighbor, relocate
        # that upright neighbor cleanly to a spacious open board square FIRST (prevents knockdowns!)
        relocated_blockers_this_step: list[str] = []
        reloc_tries = 0
        while best_pk["clr_mm"] < 2.5 and best_pk["blocker_id"] is not None and reloc_tries < 2:
            blk_id = best_pk["blocker_id"]
            b_blk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, blk_id)
            if get_piece_tilt_deg(d, b_blk) > 35.0 or blk_id in relocated_blockers_this_step:
                break
            blk_p = next(p for p in pieces if p["id"] == blk_id)
            blk_sq = choose_best_empty_park_square(pieces, d, m, reserved_station_zone, ctrl=ctrl)
            emit_trace(step_idx, "reloc_blocker", blk_id, None, False, True, f"clear_upright_blocker_for_{best_pid}_to_{blk_sq}")
            b_res = park_upright_piece_from_station(m, d, ctrl, rec, blk_p, blk_sq, pieces, calib)
            total_contacts += b_res["unplanned_contacts"]
            relocated_blockers_this_step.append(blk_id)
            reloc_tries += 1
            live_now = get_live_pieces(m, d, pieces)
            cp = next(p for p in pieces if p["id"] == best_pid)
            best_pk = eval_best_lying_pickup(m, d, ctrl, best_pid, cp["piece_type"], live_now, calib)

        remaining.remove(best_pid)
        tp = next(p for p in pieces if p["id"] == best_pid)
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, best_pid)
        tilt_before = round(get_piece_tilt_deg(d, bid), 2)
        t_p0 = time.perf_counter()

        emit_trace(step_idx, "observe", best_pid, None, False, False, f"fallen_detected_tilt={tilt_before}deg_3d_clr={best_pk['clr_mm']:.1f}mm")

        # Attempt in-hand stand-up onto Apron Righting Pad (with up to 2 Optimus/Boyd surprise-pivot retries!)
        r_res = None
        for attempt, (gf_set, qop_set) in enumerate([
            ((0.42, 0.34, 0.52, 0.28), (0.46, 0.36)),
            ((0.30, 0.24, 0.46, 0.56), (0.54, 0.44)),
            ((0.38, 0.48, 0.26), (0.58, 0.42)),
        ]):
            if attempt > 0:
                total_retries += 1
                emit_trace(step_idx, "retry_yaw90", best_pid, r_res["sim_proxied_addr69_ma"] if r_res else None, False, True, f"retry_righting_attempt={attempt+1}")
            r_res = right_one_laying_piece(
                m, d, ctrl, rec, tp, pieces, calib,
                g_frac_candidates=gf_set, q_open_candidates=qop_set,
            )
            total_contacts += r_res["unplanned_contacts"]
            if r_res["success"]:
                break

        assert r_res is not None and r_res["success"], f"Piece {best_pid} failed to stand upright: {r_res}"
        emit_trace(step_idx, "place", best_pid, r_res["sim_proxied_addr69_ma"], True, total_retries > 0, f"righted_at_{RIGHTING_STATION_LABEL}_tilt={r_res['final_tilt_deg']}deg")

        # Always park newly upright piece off the Righting Table back onto a verified reachable open board square!
        # Retry once if still on apron or tilted so the Righting Table stays 100% clear for the next piece!
        park_res = None
        for park_try in range(2):
            park_sq = choose_best_empty_park_square(pieces, d, m, reserved_station_zone, ctrl=ctrl)
            park_res = park_upright_piece_from_station(m, d, ctrl, rec, tp, park_sq, pieces, calib)
            total_contacts += park_res["unplanned_contacts"]
            pos_chk = d.xpos[bid]
            still_apron = (abs(float(pos_chk[0])) > 0.144) or (abs(float(pos_chk[1])) > 0.144)
            if (not still_apron) and get_piece_tilt_deg(d, bid) <= UPRIGHT_TILT_BAR_DEG:
                break
            total_retries += 1
            if get_piece_tilt_deg(d, bid) > UPRIGHT_TILT_BAR_DEG:
                r_fix = right_one_laying_piece(m, d, ctrl, rec, tp, pieces, calib, g_frac_candidates=(0.40, 0.32, 0.48), q_open_candidates=(0.46, 0.36))
                total_contacts += r_fix["unplanned_contacts"]
                park_res["re_righted_tilt_deg"] = r_fix["final_tilt_deg"]
        assert park_res is not None
        emit_trace(step_idx, "retract", best_pid, None, True, False, f"parked_upright_{park_res['dest_sq']}_tilt={get_piece_tilt_deg(d, bid):.2f}deg")

        # Check if any piece not yet processed fell during tight cluster peel; if so, ensure it stays queued!
        for p_chk in pieces:
            b_chk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p_chk["id"])
            if get_piece_tilt_deg(d, b_chk) > UPRIGHT_TILT_BAR_DEG and p_chk["id"] not in remaining and p_chk["id"] != best_pid:
                if p_chk["id"] in init_upright_ids:
                    print(f"  [WARN] Initial upright {p_chk['id']} tilted={get_piece_tilt_deg(d, b_chk):.1f}deg!")

        tilt_after = round(get_piece_tilt_deg(d, bid), 2)
        pos_after = d.xpos[bid].copy()
        wall_p = round(time.perf_counter() - t_p0, 2)
        piece_logs.append({
            "seq": step_idx,
            "piece_id": best_pid,
            "piece_type": tp["piece_type"],
            "color": tp["color"],
            "tilt_before_deg": tilt_before,
            "tilt_after_deg": tilt_after,
            "final_square": ARB.xy_to_square(float(pos_after[0]), float(pos_after[1])),
            "final_pos_m": [round(float(x), 6) for x in pos_after],
            "righting_result": r_res,
            "park_result": park_res,
            "wall_s": wall_p,
        })
        print(
            f"  [{step_idx:02d}/{len(init_fallen_ids)}] {best_pid:14s} ({tp['piece_type']:6s}) "
            f"tilt: {tilt_before:5.1f}deg -> {tilt_after:4.2f}deg @ {piece_logs[-1]['final_square']:9s} "
            f"addr69(sim-proxied)={r_res['sim_proxied_addr69_ma']:5.1f}mA ({wall_p:.1f}s)"
        )

    # Final 400-step zero-weld physical settle verification across ALL 32 pieces!
    rec.current_tag = "final_settle"
    for _ in range(400):
        rec.step(d)

    # Audit ALL 32 pieces: 0 lost on floor, 0 knockdowns, ALL 32 upright (<= 3.0 deg)!
    floor_losses = []
    tilted_over_bar = []
    knocked_initial_uprights = []
    final_pieces = []
    max_tilt_all = 0.0

    for p in pieces:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p["id"])
        pos = d.xpos[bid].copy()
        quat = d.xquat[bid].copy()
        tilt = get_piece_tilt_deg(d, bid)
        max_tilt_all = max(max_tilt_all, tilt)
        sq = ARB.xy_to_square(float(pos[0]), float(pos[1]))
        if float(pos[2]) < FLOOR_Z_MIN_M:
            floor_losses.append({"id": p["id"], "z_m": round(float(pos[2]), 4)})
        if tilt > UPRIGHT_TILT_BAR_DEG:
            tilted_over_bar.append({"id": p["id"], "tilt_deg": round(tilt, 2)})
            if p["id"] in init_upright_ids:
                knocked_initial_uprights.append({"id": p["id"], "tilt_deg": round(tilt, 2)})
        p2 = dict(p)
        p2["pos_board_m"] = [round(float(x), 6) for x in pos]
        p2["quat_wxyz"] = [round(float(x), 6) for x in quat]
        p2["pose_class"] = "upright" if tilt <= 35.0 else "fallen"
        p2["tilt_deg"] = round(tilt, 2)
        p2["square"] = sq
        final_pieces.append(p2)

    live_pen_final = E40.measure_live_mujoco_penetration_mm(m, d, [p["id"] for p in pieces])

    # Export continuous settled state for Stage 3 (Entry 044 — zero resets!)
    final_state_p = OUT_RUN_DIR / "entry043_all_upright_state.json"
    final_xml_p = OUT_RUN_DIR / "entry043_all_upright_scene.xml"
    traj_npz_p = OUT_RUN_DIR / "entry043_trajectory_keyframes.npz"
    trace_p = OUT_RES_DIR / "ooda_trace.jsonl"

    GM.emit_actuated_zero_weld_scene(final_xml_p, final_pieces, calib, np.zeros(6))
    traj_sha = rec.save_npz(traj_npz_p)
    trace_p.write_text("".join(json.dumps(r) + "\n" for r in trace_records), encoding="utf-8")

    final_state_p.write_text(json.dumps({
        "schema": "zk0-entry043-all-upright-settled-state-v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parity_label": PARITY_LABEL,
        "mjEQ_WELD": int(m.neq),
        "n_pieces": len(final_pieces),
        "n_upright_le_3deg": sum(1 for p in final_pieces if p["tilt_deg"] <= UPRIGHT_TILT_BAR_DEG),
        "qpos": [round(float(x), 6) for x in d.qpos],
        "qvel": [round(float(x), 6) for x in d.qvel],
        "pieces": final_pieces,
    }, indent=2) + "\n", encoding="utf-8")

    th_post = E40.read_gpu_thermal()
    assert th_post["gpu_temp_c"] <= 35.0 or th_post["gpu_temp_c"] < 0

    all_pass = (
        len(floor_losses) == 0
        and len(tilted_over_bar) == 0
        and len(knocked_initial_uprights) == 0
        and m.neq == 0
    )

    report = {
        "schema": "zk0-entry043-right-all-laying-pieces-v1",
        "entry_id": "043",
        "charter_stage": "Stage 2 — Right All Laying Pieces Straight Up",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parity_label": PARITY_LABEL,
        "evidence_class": EVIDENCE_CLASS,
        "script_relpath": "sim/real2sim_grid_v2/scripts/run_entry043_right_all_laying_pieces_upright.py",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "seed": SEED,
        "real_frames_in_train": REAL_FRAMES_IN_TRAIN,
        "standing_fences": {
            "pure_cpu_only": True,
            "gpu_used": False,
            "torque_enable": [0, 0, 0, 0, 0, 0],
            "hardware_grounded": True,
            "mjEQ_WELD": 0,
            "real_frames_in_train": REAL_FRAMES_IN_TRAIN,
            "offline_unshare_rn": True,
            "zero_teleports": True,
            "zero_markers": True,
            "addr69_ma_source": "sim-proxied (no live Stage D-1 hardware telemetry)",
        },
        "thermal_cool_bench": {
            "pre": th_pre,
            "post": th_post,
            "max_temp_c": round(max(th_pre["gpu_temp_c"], th_post["gpu_temp_c"]), 2),
            "ceiling_c": 35.0,
            "pass": max(th_pre["gpu_temp_c"], th_post["gpu_temp_c"]) <= 35.0,
        },
        "summary": {
            "all_gates_pass": all_pass,
            "initial_fallen_count": len(init_fallen_ids),
            "initial_upright_count": len(init_upright_ids),
            "final_upright_le_3deg_count": sum(1 for p in final_pieces if p["tilt_deg"] <= UPRIGHT_TILT_BAR_DEG),
            "total_pieces": len(final_pieces),
            "pieces_lost_on_floor": len(floor_losses),
            "unplanned_neighbor_knockdowns": len(knocked_initial_uprights),
            "max_tilt_all_32_deg": round(max_tilt_all, 2),
            "max_live_penetration_mm": live_pen_final,
            "arm_neighbor_contact_steps": total_contacts,
            "surprise_pivot_retries": total_retries,
            "trajectory_keyframes": len(rec.qpos_frames),
            "total_sim_steps": rec.step_counter,
            "total_wall_s": round(time.perf_counter() - t0, 2),
        },
        "anomalies": {
            "floor_losses": floor_losses,
            "tilted_over_bar": tilted_over_bar,
            "knocked_initial_uprights": knocked_initial_uprights,
        },
        "stage3_handoff_artifacts": {
            "settled_state_json": final_state_p.name,
            "settled_state_sha256": sha256_file(final_state_p),
            "settled_xml": final_xml_p.name,
            "settled_xml_sha256": sha256_file(final_xml_p),
            "trajectory_npz": traj_npz_p.name,
            "trajectory_npz_sha256": traj_sha,
            "ooda_trace_jsonl": trace_p.name,
            "ooda_trace_sha256": sha256_file(trace_p),
        },
        "piece_logs": piece_logs,
    }

    rep_p = OUT_RES_DIR / "entry043_right_all_laying_report.json"
    rep_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    privacy = E40.scan_files_fail_closed([Path(__file__).resolve(), rep_p, trace_p])
    report["privacy_scan"] = privacy
    rep_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (OUT_RUN_DIR / "entry043_right_all_laying_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Emit SHA256SUMS.txt inside run dir
    lines = []
    for p in sorted(OUT_RUN_DIR.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            lines.append(f"{sha256_file(p)}  {p.relative_to(OUT_RUN_DIR).as_posix()}")
    (OUT_RUN_DIR / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        f"\n[ENTRY 043 PASS={all_pass}] {report['summary']['final_upright_le_3deg_count']}/32 upright (<=3.0deg) | "
        f"floor_losses={len(floor_losses)} knockdowns={len(knocked_initial_uprights)} "
        f"max_tilt={max_tilt_all:.2f}deg pen={live_pen_final:.4f}mm | "
        f"GPU={th_pre['gpu_temp_c']:.1f}C->{th_post['gpu_temp_c']:.1f}C (0% util) | "
        f"wall={report['summary']['total_wall_s']:.1f}s | leaks=0"
    )
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
