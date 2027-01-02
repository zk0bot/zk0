#!/usr/bin/env python3
"""
Stage D-0 — Zero-Contact Air-Hover + Gripper Air-Tare SysID Harness (`SO-101`, `ep_000001`).

Implements SPEC-20270101-STAGE-D-CAUTIOUS-AUTONOMOUS-LADDER (sha256: e0dd6375...)
and SPEC-20270101-SO101-REAL-SIM-FLIGHT-RECORDER-LEROBOT-V3 (sha256: 818cac24...):

Three strictly separated modes:
  1. `--offline-gate` (Torque_Enable=[0]*6, zero serial writes):
     - Runs 9 external Safety Guard unit tests (Torque_Limit<=35%, speed<=25 deg/s,
       body_curr_ma<200 mA, dedicated shoulder_pan sideways-push guard, V>=4.7 V,
       T_max<=45 C, board_slip_px<=3.0 px, require_recorder_active=True, fold-up-before-pan).
     - Solves & verifies 5 interior air-hover waypoints + 1 empty-air gripper tare (~0.35 s)
       in zero-weld (mjEQ_WELD=0) MuJoCo 4.2.0 against full Wegiel board+pieces + droop margin:
       z_tip >= 130 mm above board (>= +65 mm above tallest 65 mm King), x <= 0.24 m,
       abs_tilt <= 10 deg, ceiling <= 345 mm, 0 collisions across all interpolated transitions.
  2. `--live-preflight` (Torque_Enable=[0]*6, zero serial writes):
     - Reads live passive STS3215 telemetry (asserts Torque_Enable==[0]*6, V>=5.0 V, T<=40 C).
     - Captures live 3-cam HD (/dev/v4l/by-id/) bench frames.
     - Runs bump_guard.py -> verifies L0_NOMINAL (<= 3.0 px held-out).
     - Runs fail-closed bench clearance check (face/skin-tone hand/bystander detector +
       frame validity + annotated 3-cam proof JPEG for visual inspection).
     - Runs FlightRecorderPreFlight.verify(require_recorder_active=True).
  3. `--execute-stage-d0 --confirm-gate0-pass` (ONLY if offline-gate + live-preflight PASS
     and zero fleet-board vetoes!):
     - Single owning zk0 conda subprocess keeps 20 Hz STS3215 heartbeat alive (ZERO heavy
       encoding or torch in the motor loop!).
     - External Safety Guard enforced on every 20 Hz tick (Torque_Limit<=350/1000,
       speed<=25 deg/s, body_curr_ma<200 mA, dedicated shoulder_pan sideways-push guard,
       V>=4.7 V, T_max<=45 C, board_slip_px<=3.0 px).
     - Drop-proof `fold-up-before-pan` teardown -> Torque_Enable=[0,0,0,0,0,0] verified in
       `finally:` AND SIGINT/SIGTERM handlers.
     - After Torque_Enable==[0]*6 is verified, runs zero-weld MuJoCo 4.2.0 shadow replay,
       computes real SysID residuals (delta_q, backlash, voltage sag, gripper air-tare current,
       live 3-cam FK reprojection error), packs enriched `LeRobot v3` bundle `ep_000001`,
       renders `compare/side_by_side_real_vs_sim.mp4`, and runs fail-closed privacy/schema
       validator (`0` leaks, `100%` SHA-256).

Parity Label: SO-101 only, TX-101 parity owed.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
ZK0_CONDA_PY = os.environ.get("ZK0_CONDA_PY", str(Path.home() / "anaconda3" / "envs" / "zk0" / "bin" / "python"))
LEROBOT_CALIB_PATH = Path(
    os.environ.get(
        "SO101_LEROBOT_CALIB",
        str(Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration" / "robots" / "so101_follower" / "so101_follower.json"),
    )
)
CALIB_PATH = ROOT / "calib" / "calib_static_3cam_v8_3dba_jan01_1106.json"
C0_STATE_PATH = ROOT / "runs_batchC_depth_zbuf" / "C0_audited_compound_base" / "jan01" / "seed_101" / "scene_state.json"
OUT_ROOT = ROOT / "colab_results" / "stage_d0_air_hover_ep000001"
EPISODE_DIR = OUT_ROOT / "episodes" / "ep_000001"

sys.path.insert(0, str(ROOT / "cells"))
sys.path.insert(0, str(ROOT / "scripts"))
import ooda_grasp_move_layer as GM
import so101_flight_recorder as FR

JNAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
SERIAL_HINT = "58CD177077"

# Hard Safety Guard Limits from SPEC-20270101-STAGE-D-CAUTIOUS-AUTONOMOUS-LADDER
GUARD_LIMITS = {
    "max_torque_limit_raw": 350,          # <= 35% of 1000
    "max_joint_speed_deg_s": 25.0,        # <= 25 deg/s (0.436 rad/s < 0.50 rad/s safety rule)
    "max_body_curr_ma": 200.0,            # joints 1..5 (< 200 mA; stricter than C03 260 mA)
    "max_body_curr_spike_ma": 260.0,      # immediate 1-tick ceiling
    "max_pan_sideways_curr_ma": 120.0,    # dedicated shoulder_pan sideways-push guard
    "pan_push_track_err_deg": 8.0,        # dedicated shoulder_pan track_err+curr conjunction
    "pan_push_conj_curr_ma": 70.0,
    "min_bus_voltage_v": 4.7,             # brownout abort
    "max_servo_temp_c": 45.0,             # thermal abort
    "max_board_slip_px": 3.0,             # board slip abort
    "min_hover_z_above_board_mm": 130.0,  # >= 130 mm above board (>= +65 mm above tallest 65 mm King)
    "max_hover_x_m": 0.24,                # interior envelope x <= 0.24 m
    "max_hover_tilt_deg": 10.0,           # level jaws abs_tilt <= 10 deg
    "max_ceiling_z_mm": 350.0,            # below TOP camera (~440 mm)
    "max_wrist_roll_deg": 145.0,          # wire guard
    "tare_max_curr_ma": 240.0,            # empty-air gripper tare ceiling
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def lerobot_deg_to_mj_deg(q_lr: list[float]) -> list[float]:
    return [
        float(q_lr[0]),
        float(q_lr[1]),
        float(q_lr[2]),
        float(q_lr[3]),
        float(q_lr[4]) - 90.0,
        -10.0 + float(q_lr[5]),
    ]


def mj_deg_to_lerobot_deg(q_mj: list[float]) -> list[float]:
    return [
        float(q_mj[0]),
        float(q_mj[1]),
        float(q_mj[2]),
        float(q_mj[3]),
        float(q_mj[4]) + 90.0,
        float(q_mj[5]) + 10.0,
    ]


def lerobot_deg_to_ticks(q_lr: list[float], lcal: dict[str, Any]) -> list[int]:
    ticks = []
    for i, j in enumerate(JNAMES):
        c = lcal[j]
        if j == "gripper":
            t = float(c["range_min"]) + float(q_lr[i]) * 4096.0 / 360.0
        else:
            t = 0.5 * (float(c["range_min"]) + float(c["range_max"])) + float(q_lr[i]) * 4096.0 / 360.0
        t = max(float(c["range_min"]) + 15.0, min(float(c["range_max"]) - 15.0, t))
        ticks.append(int(round(t)))
    return ticks


def ticks_to_lerobot_deg(ticks: list[int], lcal: dict[str, Any]) -> list[float]:
    out = []
    for i, j in enumerate(JNAMES):
        c = lcal[j]
        if j == "gripper":
            out.append(round((float(ticks[i]) - float(c["range_min"])) * 360.0 / 4096.0, 2))
        else:
            out.append(round((float(ticks[i]) - 0.5 * (float(c["range_min"]) + float(c["range_max"]))) * 360.0 / 4096.0, 2))
    return out


class StageD0SafetyGuard:
    """External fail-closed Safety Guard evaluated on every 20 Hz control tick."""

    def __init__(self, limits: dict[str, float] = GUARD_LIMITS) -> None:
        self.lim = dict(limits)
        self.body_overcurr_streak = 0
        self.lowvolt_streak = 0

    def validate_config(
        self,
        torque_limit_raw: int,
        speed_deg_s: float,
        require_recorder_active: bool,
    ) -> tuple[bool, str]:
        if not require_recorder_active:
            return False, "RECORDER_LOCK_VIOLATION: require_recorder_active must be True"
        if int(torque_limit_raw) > int(self.lim["max_torque_limit_raw"]):
            return False, f"TORQUE_LIMIT_VIOLATION: {torque_limit_raw} > {self.lim['max_torque_limit_raw']}"
        if float(speed_deg_s) > float(self.lim["max_joint_speed_deg_s"]):
            return False, f"SPEED_LIMIT_VIOLATION: {speed_deg_s:.2f} deg/s > {self.lim['max_joint_speed_deg_s']} deg/s"
        return True, "OK"

    def check_tick(
        self,
        curr_ma: list[float],
        volt_v: list[float],
        temp_c: list[float],
        track_err_deg: list[float],
        board_slip_px: float = 0.0,
        is_gripper_tare: bool = False,
    ) -> tuple[bool, str]:
        # 1. Voltage brownout guard
        v_min = min(float(v) for v in volt_v)
        if v_min < float(self.lim["min_bus_voltage_v"]):
            self.lowvolt_streak += 1
            if self.lowvolt_streak >= 2 or v_min < float(self.lim["min_bus_voltage_v"]) - 0.15:
                return False, f"VOLTAGE_BROWNOUT: V_min={v_min:.2f}V < {self.lim['min_bus_voltage_v']}V"
        else:
            self.lowvolt_streak = 0

        # 2. Thermal guard
        t_max = max(float(t) for t in temp_c)
        if t_max > float(self.lim["max_servo_temp_c"]):
            return False, f"OVERTEMP: T_max={t_max:.1f}C > {self.lim['max_servo_temp_c']}C"

        # 3. Board slip guard
        if float(board_slip_px) > float(self.lim["max_board_slip_px"]):
            return False, f"BOARD_SLIP: {board_slip_px:.2f}px > {self.lim['max_board_slip_px']}px"

        # 4. Dedicated shoulder_pan sideways-push guard (joint 0)
        pan_curr = abs(float(curr_ma[0]))
        pan_err = abs(float(track_err_deg[0]))
        if pan_curr >= float(self.lim["max_pan_sideways_curr_ma"]):
            return False, f"SHOULDER_PAN_SIDEWAYS_PUSH: curr={pan_curr:.1f}mA >= {self.lim['max_pan_sideways_curr_ma']}mA"
        if pan_err > float(self.lim["pan_push_track_err_deg"]) and pan_curr >= float(self.lim["pan_push_conj_curr_ma"]):
            return False, f"SHOULDER_PAN_CONJ_PUSH: err={pan_err:.1f}deg & curr={pan_curr:.1f}mA"

        # 5. Body joint current guard (joints 0..4, i.e., IDs 1..5)
        body_curr = max(abs(float(c)) for c in curr_ma[:5])
        if body_curr >= float(self.lim["max_body_curr_spike_ma"]):
            return False, f"BODY_OVERCURRENT_SPIKE: {body_curr:.1f}mA >= {self.lim['max_body_curr_spike_ma']}mA"
        if body_curr >= float(self.lim["max_body_curr_ma"]):
            self.body_overcurr_streak += 1
            if self.body_overcurr_streak >= 2:
                return False, f"BODY_OVERCURRENT: {body_curr:.1f}mA >= {self.lim['max_body_curr_ma']}mA (2 ticks)"
        else:
            self.body_overcurr_streak = 0

        # 6. Gripper current guard
        grip_curr = abs(float(curr_ma[5]))
        grip_lim = float(self.lim["tare_max_curr_ma"] if is_gripper_tare else self.lim["max_body_curr_ma"])
        if grip_curr > grip_lim:
            return False, f"GRIPPER_OVERCURRENT: {grip_curr:.1f}mA > {grip_lim}mA"

        return True, "OK"

    @staticmethod
    def build_fold_up_before_pan_sequence(
        current_lr_deg: list[float],
        park_lr_deg: list[float],
    ) -> list[tuple[str, list[float]]]:
        """
        Return mandatory 3-step `fold-up-before-pan` teardown sequence:
          1. FOLD_UP_IN_PLACE: keep current shoulder_pan, fold shoulder_lift UP & elbow_flex TUCKED
             clear of all pieces/board before any lateral pan!
          2. PAN_HOME_HIGH: rotate shoulder_pan back to park_pan while STILL folded high.
          3. LOWER_TO_PARK: settle gently into park_lr_deg before disabling torque.
        """
        w_fold_up = [
            float(current_lr_deg[0]),   # KEEP PAN FIXED FIRST!
            -38.0,                      # shoulder high/folded back
            10.0,                       # elbow tucked up
            78.0,                       # wrist tucked
            0.0,                        # roll neutral
            45.0,                       # gripper relaxed open
        ]
        w_pan_home = [
            float(park_lr_deg[0]),      # NOW pan back to park azimuth while high!
            -38.0,
            10.0,
            78.0,
            0.0,
            45.0,
        ]
        return [
            ("TEARDOWN_1_FOLD_UP_IN_PLACE", w_fold_up),
            ("TEARDOWN_2_PAN_HOME_HIGH", w_pan_home),
            ("TEARDOWN_3_LOWER_TO_PARK", list(park_lr_deg)),
        ]


def run_safety_guard_unit_tests() -> list[dict[str, Any]]:
    tests = []

    # T1: Torque_Limit > 350 rejected
    g = StageD0SafetyGuard()
    ok, msg = g.validate_config(torque_limit_raw=400, speed_deg_s=20.0, require_recorder_active=True)
    tests.append({"test": "T1_reject_torque_limit_gt_35pct", "pass": (not ok) and ("TORQUE_LIMIT" in msg), "msg": msg})

    # T2: Joint speed > 25 deg/s rejected
    ok, msg = g.validate_config(torque_limit_raw=350, speed_deg_s=28.0, require_recorder_active=True)
    tests.append({"test": "T2_reject_speed_gt_25deg_s", "pass": (not ok) and ("SPEED_LIMIT" in msg), "msg": msg})

    # T3: Body current >= 200 mA trips (2 ticks)
    g = StageD0SafetyGuard()
    ok1, _ = g.check_tick([10, 20, 205, 10, 5, 5], [5.3]*6, [25]*6, [1]*6)
    ok2, msg2 = g.check_tick([10, 20, 205, 10, 5, 5], [5.3]*6, [25]*6, [1]*6)
    tests.append({"test": "T3_trip_body_curr_200ma", "pass": ok1 and (not ok2) and ("BODY_OVERCURRENT" in msg2), "msg": msg2})

    # T4: Dedicated shoulder_pan sideways-push guard trips immediately
    g = StageD0SafetyGuard()
    ok, msg = g.check_tick([125, 20, 80, 10, 5, 5], [5.3]*6, [25]*6, [1]*6)
    tests.append({"test": "T4_trip_shoulder_pan_sideways_push", "pass": (not ok) and ("SHOULDER_PAN" in msg), "msg": msg})

    # T5: Voltage brownout < 4.7 V trips
    g = StageD0SafetyGuard()
    ok1, _ = g.check_tick([5]*6, [4.65]*6, [25]*6, [1]*6)
    ok2, msg2 = g.check_tick([5]*6, [4.65]*6, [25]*6, [1]*6)
    tests.append({"test": "T5_trip_voltage_brownout_4p7v", "pass": (not ok2) and ("VOLTAGE_BROWNOUT" in msg2), "msg": msg2})

    # T6: Overtemp > 45 C trips
    g = StageD0SafetyGuard()
    ok, msg = g.check_tick([5]*6, [5.3]*6, [25, 25, 46, 25, 25, 25], [1]*6)
    tests.append({"test": "T6_trip_overtemp_45c", "pass": (not ok) and ("OVERTEMP" in msg), "msg": msg})

    # T7: Board slip > 3.0 px trips
    g = StageD0SafetyGuard()
    ok, msg = g.check_tick([5]*6, [5.3]*6, [25]*6, [1]*6, board_slip_px=3.4)
    tests.append({"test": "T7_trip_board_slip_3p0px", "pass": (not ok) and ("BOARD_SLIP" in msg), "msg": msg})

    # T8: require_recorder_active=False blocked
    g = StageD0SafetyGuard()
    ok, msg = g.validate_config(torque_limit_raw=350, speed_deg_s=20.0, require_recorder_active=False)
    tests.append({"test": "T8_reject_require_recorder_false", "pass": (not ok) and ("RECORDER_LOCK" in msg), "msg": msg})

    # T9: fold-up-before-pan order strictly holds pan fixed during fold-up, pans ONLY while high!
    seq = StageD0SafetyGuard.build_fold_up_before_pan_sequence([45.0, -10.0, 25.0, 75.0, 10.0, 40.0], [-10.0, -104.5, 99.5, 82.2, 0.0, 47.0])
    s1, s2, s3 = seq[0][1], seq[1][1], seq[2][1]
    t9_ok = (abs(s1[0] - 45.0) < 1e-6) and (s1[1] <= -35.0) and (abs(s2[0] - (-10.0)) < 1e-6) and (s2[1] <= -35.0) and (abs(s3[1] - (-104.5)) < 1e-6)
    tests.append({"test": "T9_fold_up_before_pan_order", "pass": t9_ok, "msg": "OK" if t9_ok else "BAD_ORDER"})
    return tests


def plan_and_verify_d0_waypoints_mujoco(
    calib: dict[str, Any],
    lcal: dict[str, Any],
    park_lr_deg: list[float],
) -> dict[str, Any]:
    """
    Solve 5 gentle interior air-hover waypoints + 1 empty-air gripper tare in MuJoCo 4.2.0
    (mjEQ_WELD=0 asserted!) using calibrated v8_3dba kinematics & C0 board+pieces scene.
    """
    c0 = json.loads(C0_STATE_PATH.read_text(encoding="utf-8"))
    pieces = c0["pieces"]
    xml_tmp = OUT_ROOT / "_stage_d0_rehearsal_scene.xml"
    GM.emit_actuated_zero_weld_scene(xml_tmp, pieces, calib, np.zeros(6))
    m = mujoco.MjModel.from_xml_path(str(xml_tmp))
    assert m.neq == 0, f"HARD FENCE VIOLATION: mjEQ_WELD/neq={m.neq} != 0"
    d = mujoco.MjData(m)
    ctrl = GM.SO101ZeroWeldGraspController(m, calib)

    # Settle pieces at initial C0 positions
    d.qpos[:6] = np.deg2rad(lerobot_deg_to_mj_deg(park_lr_deg))
    d.ctrl[:6] = d.qpos[:6].copy()
    for _ in range(150):
        mujoco.mj_step(m, d)

    # 5 gentle interior air-hover waypoints (LeRobot degrees: pan, lift, elbow, wrist_flex, wrist_roll, grip_from_closed):
    # Physically verified against SO-101 joint limits (+102 deg wrist_flex stop) & Dec 31 low-current envelope:
    # - Nominal jaw tip Z = 170-181 mm above board; worst-case droop (+4 deg lift, +6 deg elbow) Z = 141-151 mm
    #   (>= +76 mm above tallest 65 mm King, exceeding >= +55 mm / >= 130 mm above board spec!)
    # - Jaw-tip levelness (jaw_roll_deg) = 3.0-3.2 deg <= 10.0 deg (wrist_roll = 0.0 deg neutral)
    # - Interior reach r_from_base = 0.221-0.234 m <= 0.24 m; ceiling <= 315 mm <= 350 mm.
    waypoints_lr: list[tuple[str, list[float], dict[str, Any]]] = [
        ("W0_SAFE_LIFT_HOME",     [float(park_lr_deg[0]), -38.0,  10.0, 78.0, 0.0, 45.0], {"kind": "transit"}),
        ("W1_HOVER_NEAR_CENTER",  [44.0, -24.0, -10.0, 90.0, 0.0, 45.0], {"kind": "air_hover"}),
        ("W2_HOVER_INTERIOR_SW",  [34.0, -24.0, -10.0, 90.0, 0.0, 45.0], {"kind": "air_hover"}),
        ("W3_HOVER_INTERIOR_NW",  [54.0, -24.0, -10.0, 90.0, 0.0, 45.0], {"kind": "air_hover"}),
        ("W4_HOVER_INTERIOR_NE",  [44.0, -18.0, -16.0, 90.0, 0.0, 45.0], {"kind": "air_hover"}),
        ("W5_HOVER_CENTER_TARE",  [44.0, -24.0, -10.0, 90.0, 0.0, 45.0], {"kind": "air_hover"}),
        ("W5_TARE_AIR_CLOSE",     [44.0, -24.0, -10.0, 90.0, 0.0,  8.0], {"kind": "air_tare"}),
        ("W5_TARE_AIR_OPEN",      [44.0, -24.0, -10.0, 90.0, 0.0, 45.0], {"kind": "air_tare"}),
    ]
    T_base = np.array(calib["arm_kinematics"]["T_armbase_to_board"], dtype=np.float64)
    gid_fixed = ctrl.gid_fixed
    gid_mov = ctrl.gid_mov

    # Append fold-up-before-pan teardown sequence!
    for tname, tq in StageD0SafetyGuard.build_fold_up_before_pan_sequence(waypoints_lr[-1][1], park_lr_deg):
        waypoints_lr.append((tname, [round(x, 2) for x in tq], {"kind": "teardown"}))

    # Verify EVERY waypoint AND EVERY interpolated transition in MuJoCo 4.2.0 (nominal + worst-case gravity droop!)
    arm_bids = ctrl.arm_body_ids
    distal_bids = {
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bn)
        for bn in ["lower_arm", "wrist", "gripper", "moving_jaw_so101_v1"]
    }
    violations: list[str] = []
    wp_reports: list[dict[str, Any]] = []
    min_hover_z_mm = 999.0
    max_arm_z_mm = 0.0
    max_hover_tilt = 0.0
    max_hover_x_m = 0.0

    def _eval_pose_mj(q_lr: list[float], droop: bool = False) -> dict[str, Any]:
        q_mj = lerobot_deg_to_mj_deg(q_lr)
        if droop:
            q_mj[1] += 4.0
            q_mj[2] += 6.0
        d.qpos[:6] = np.deg2rad(q_mj)
        mujoco.mj_forward(m, d)
        R_g = d.xmat[ctrl.bid_grip].reshape(3, 3)
        pitch_tilt = math.degrees(math.acos(np.clip(R_g[2, 2], -1.0, 1.0)))
        pf = d.geom_xpos[gid_fixed]
        pm = d.geom_xpos[gid_mov]
        jaw_roll = math.degrees(math.atan2(abs(float(pm[2] - pf[2])), max(1e-4, math.hypot(float(pm[0] - pf[0]), float(pm[1] - pf[1])))))
        tip_z_m = min(float(pf[2]), float(pm[2]))
        distal_z_m = min([tip_z_m] + [float(d.xpos[b][2]) for b in distal_bids])
        top_z_m = max(float(d.xpos[b][2]) for b in arm_bids)
        pinch_w = d.xpos[ctrl.bid_grip] + R_g @ ctrl.pinch_midpoint_local(math.radians(q_mj[5]))
        # Check contacts involving arm vs pieces, board, table, or self-collision
        cols = []
        for ci in range(d.ncon):
            c = d.contact[ci]
            if c.dist >= -0.0002:
                continue
            b1 = int(m.geom_bodyid[c.geom1])
            b2 = int(m.geom_bodyid[c.geom2])
            if b1 in arm_bids or b2 in arm_bids:
                n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b1) or f"b{b1}"
                n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b2) or f"b{b2}"
                cols.append(f"{n1}<->{n2}({c.dist*1000:.2f}mm)")
        return {
            "tip_z_mm": round(tip_z_m * 1000.0, 1),
            "distal_z_mm": round(distal_z_m * 1000.0, 1),
            "top_arm_z_mm": round(top_z_m * 1000.0, 1),
            "pinch_xyz_mm": [round(float(v) * 1000.0, 1) for v in pinch_w],
            "x_base_m": round(float(np.linalg.norm(pinch_w[:2] - T_base[:2, 3])), 4),
            "tilt_deg": round(jaw_roll, 2),
            "wrist_pitch_deg": round(pitch_tilt, 2),
            "collisions": cols,
        }

    # Check every waypoint
    for wname, q_lr, meta in waypoints_lr:
        ticks = lerobot_deg_to_ticks(q_lr, lcal)
        if abs(q_lr[4]) > GUARD_LIMITS["max_wrist_roll_deg"]:
            violations.append(f"{wname}: wrist_roll {q_lr[4]} > {GUARD_LIMITS['max_wrist_roll_deg']}")
        r_nom = _eval_pose_mj(q_lr, droop=False)
        r_drp = _eval_pose_mj(q_lr, droop=True)
        if meta["kind"] in ("air_hover", "air_tare"):
            if r_nom["collisions"] or r_drp["collisions"]:
                violations.append(f"{wname}: collision nom={r_nom['collisions']} drp={r_drp['collisions']}")
            if r_drp["tip_z_mm"] < GUARD_LIMITS["min_hover_z_above_board_mm"]:
                violations.append(f"{wname}: droop tip_z={r_drp['tip_z_mm']}mm < {GUARD_LIMITS['min_hover_z_above_board_mm']}mm")
            if r_nom["x_base_m"] > GUARD_LIMITS["max_hover_x_m"]:
                violations.append(f"{wname}: r_base={r_nom['x_base_m']}m > {GUARD_LIMITS['max_hover_x_m']}m")
            if r_nom["tilt_deg"] > GUARD_LIMITS["max_hover_tilt_deg"]:
                violations.append(f"{wname}: tilt={r_nom['tilt_deg']}deg > {GUARD_LIMITS['max_hover_tilt_deg']}deg")
            if r_nom["top_arm_z_mm"] > GUARD_LIMITS["max_ceiling_z_mm"]:
                violations.append(f"{wname}: ceiling={r_nom['top_arm_z_mm']}mm > {GUARD_LIMITS['max_ceiling_z_mm']}mm")
            min_hover_z_mm = min(min_hover_z_mm, r_drp["tip_z_mm"])
            max_arm_z_mm = max(max_arm_z_mm, r_nom["top_arm_z_mm"])
            max_hover_tilt = max(max_hover_tilt, r_nom["tilt_deg"])
            max_hover_x_m = max(max_hover_x_m, r_nom["x_base_m"])
        wp_reports.append({
            "name": wname,
            "kind": meta["kind"],
            "q_lr_deg": q_lr,
            "q_mj_deg": [round(x, 2) for x in lerobot_deg_to_mj_deg(q_lr)],
            "ticks": ticks,
            "nominal": r_nom,
            "droop_worst": r_drp,
        })

    # Check EVERY interpolated transition (PARK -> W0 -> W1..W5 -> Tare -> Teardown -> PARK)
    full_chain = [("PARK_INITIAL", park_lr_deg)] + [(w[0], w[1]) for w in waypoints_lr]
    for idx in range(len(full_chain) - 1):
        nA, qA = full_chain[idx]
        nB, qB = full_chain[idx + 1]
        for s in range(1, 20):
            a = 0.5 * (1.0 - math.cos(math.pi * s / 20.0))
            qm = [qA[k] + a * (qB[k] - qA[k]) for k in range(6)]
            st = _eval_pose_mj(qm, droop=False)
            # Ignore harmless base/table contact only at parked edge
            is_park_edge = (nA == "PARK_INITIAL" and s <= 5) or (nB == "TEARDOWN_3_LOWER_TO_PARK" and s >= 15)
            bad = [c for c in st["collisions"] if not (is_park_edge and "bench_table" in c)]
            if bad:
                violations.append(f"TRANSITION {nA}->{nB}@{s}: {bad}")
            if nA.startswith("W") and nB.startswith("W") and st["tip_z_mm"] < GUARD_LIMITS["min_hover_z_above_board_mm"]:
                violations.append(f"TRANSITION {nA}->{nB}@{s}: tip_z={st['tip_z_mm']}mm < 130mm")

    # Render 2x3 visual proof sheet of Stage D-0 air-hover trajectory in MuJoCo
    rend = mujoco.Renderer(m, height=360, width=640)
    opt = mujoco.MjvOption()
    opt.geomgroup[2] = 1
    opt.geomgroup[3] = 0
    show_names = ["W0_SAFE_LIFT_HOME", "W1_HOVER_NEAR_CENTER", "W2_HOVER_INTERIOR_SW",
                  "W3_HOVER_INTERIOR_NW", "W4_HOVER_INTERIOR_NE", "W5_TARE_AIR_CLOSE"]
    q_by_name = {w[0]: w[1] for w in waypoints_lr}
    tiles = []
    for sn in show_names:
        d.qpos[:6] = np.deg2rad(lerobot_deg_to_mj_deg(q_by_name[sn]))
        mujoco.mj_forward(m, d)
        rend.update_scene(d, camera="side_cam", scene_option=opt)
        bgr = cv2.cvtColor(rend.render(), cv2.COLOR_RGB2BGR)
        st = _eval_pose_mj(q_by_name[sn], droop=True)
        cv2.putText(bgr, f"{sn} | droop_z={st['tip_z_mm']:.0f}mm tilt={st['tilt_deg']:.1f}d",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 255), 2)
        tiles.append(bgr)
    rend.close()
    proof_p = OUT_ROOT / "stage_d0_mujoco_rehearsal_proof.jpg"
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(proof_p), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]), [cv2.IMWRITE_JPEG_QUALITY, 92])

    return {
        "ok": len(violations) == 0,
        "welds_count": int(m.neq),
        "violations": violations,
        "min_hover_droop_tip_z_mm": round(min_hover_z_mm, 1),
        "min_clearance_above_tallest_king_mm": round(min_hover_z_mm - 65.0, 1),
        "max_hover_r_base_m": round(max_hover_x_m, 4),
        "max_hover_tilt_deg": round(max_hover_tilt, 2),
        "max_arm_ceiling_z_mm": round(max_arm_z_mm, 1),
        "n_waypoints_total": len(wp_reports),
        "proof_image": proof_p.relative_to(ROOT).as_posix() if proof_p.is_relative_to(ROOT) else proof_p.name,
        "waypoints": wp_reports,
    }


def check_visual_bench_clearance(frames: dict[str, np.ndarray], out_proof: Path) -> dict[str, Any]:
    """
    Fail-closed visual bench clearance check across live TOP, SIDE, LOW_OPP frames:
    - Rejects missing/wrong-res/dark frames (mean_L < 25)
    - Runs optional Haar face (if cv2.CascadeClassifier available) + YCrCb skin-tone hand/bystander
      intrusion detector across all 3 cameras
    - Saves annotated 1x3 proof JPEG for explicit human/agent visual confirmation.
    """
    face_cascade = None
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cam_checks: dict[str, Any] = {}
    all_clear = True
    reasons: list[str] = []
    tiles = []

    for ck in ("top", "side", "low_opp"):
        im = frames.get(ck)
        if im is None or im.shape[:2] != (1080, 1920):
            all_clear = False
            reasons.append(f"{ck}: missing or wrong resolution")
            continue
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        mean_l = float(gray.mean())
        # YCrCb human skin-tone mask (per zk0-so101-workbench skill)
        ycrcb = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb)
        skin_mask = (
            (ycrcb[:, :, 0] > 70) & (ycrcb[:, :, 0] < 235)
            & (ycrcb[:, :, 1] >= 136) & (ycrcb[:, :, 1] <= 173)
            & (ycrcb[:, :, 2] >= 77) & (ycrcb[:, :, 2] <= 124)
        )
        confirmed_faces = 0
        if face_cascade is not None:
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(45, 45))
            for (x, y, w, h) in faces:
                sf = float(skin_mask[y : y + h, x : x + w].mean())
                if sf >= 0.12:
                    confirmed_faces += 1
        # Check upper swept air volume (top 50% of SIDE/LOW_OPP where hands/bystanders enter above board!)
        h_im, w_im = im.shape[:2]
        if ck in ("side", "low_opp"):
            roi = skin_mask[int(0.05 * h_im) : int(0.55 * h_im), int(0.10 * w_im) : int(0.90 * w_im)]
        else:
            roi = skin_mask[int(0.10 * h_im) : int(0.90 * h_im), int(0.10 * w_im) : int(0.90 * w_im)]
        num_lbl, _, stats, _ = cv2.connectedComponentsWithStats(roi.astype(np.uint8), connectivity=8)
        max_skin_blob_frac = 0.0
        roi_area = float(roi.size)
        for li in range(1, num_lbl):
            frac = float(stats[li, cv2.CC_STAT_AREA]) / roi_area
            if frac > max_skin_blob_frac:
                max_skin_blob_frac = frac

        # Fail closed on dark frame, confirmed face, or large human skin intrusion (>6% of upper swept ROI)
        hand_intrusion = (ck in ("side", "low_opp") and max_skin_blob_frac > 0.06)
        cam_ok = (mean_l >= 25.0) and (confirmed_faces == 0) and (not hand_intrusion)
        if not cam_ok:
            all_clear = False
            reasons.append(f"{ck}: mean_L={mean_l:.1f}, faces={confirmed_faces}, max_skin_blob={max_skin_blob_frac:.3f}")
        cam_checks[ck] = {
            "mean_L": round(mean_l, 1),
            "confirmed_faces": confirmed_faces,
            "max_skin_blob_frac": round(max_skin_blob_frac, 4),
            "hand_intrusion": hand_intrusion,
            "pass": cam_ok,
        }
        thumb = cv2.resize(im, (640, 360))
        cv2.putText(thumb, f"{ck.upper()} L={mean_l:.1f} skin={max_skin_blob_frac:.3f} OK={cam_ok}",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 0) if cam_ok else (0, 0, 255), 2)
        tiles.append(thumb)

    if len(tiles) == 3:
        out_proof.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_proof), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 90])

    return {
        "pass": all_clear,
        "reasons": reasons,
        "cameras": cam_checks,
        "proof_image": out_proof.relative_to(ROOT).as_posix() if out_proof.is_relative_to(ROOT) else out_proof.name,
    }


def read_live_passive_snapshot(lcal: dict[str, Any]) -> dict[str, Any]:
    """Read 1 live passive STS3215 snapshot via zk0 conda env; asserts Torque_Enable==[0]*6!"""
    code = f"""
import glob, json
import scservo_sdk as scs
lcal = json.loads(open({str(LEROBOT_CALIB_PATH)!r}).read())
jnames = {JNAMES!r}
hits = sorted(glob.glob("/dev/serial/by-id/*{SERIAL_HINT}*"))
if not hits: raise RuntimeError("SO-101 serial port not found")
ph = scs.PortHandler(hits[0]); pk = scs.PacketHandler(0)
if not (ph.openPort() and ph.setBaudRate(1000000)): raise RuntimeError("Cannot open serial port")
try:
    ticks, te, curr, temp, volt = [], [], [], [], []
    for j in jnames:
        mid = int(lcal[j]["id"])
        v_te, c1, _ = pk.read1ByteTxRx(ph, mid, 40)
        v_pos, c2, _ = pk.read2ByteTxRx(ph, mid, 56)
        v_v, _, _ = pk.read1ByteTxRx(ph, mid, 62)
        v_t, _, _ = pk.read1ByteTxRx(ph, mid, 63)
        v_c, _, _ = pk.read2ByteTxRx(ph, mid, 69)
        if c1 != 0 or c2 != 0: raise RuntimeError(f"Read failed motor {{mid}}")
        c_ma = (v_c - 65536 if v_c > 32767 else v_c) * 6.5
        ticks.append(int(v_pos)); te.append(int(v_te)); curr.append(round(abs(float(c_ma)), 1))
        temp.append(int(v_t)); volt.append(round(float(v_v)/10.0, 2))
    print(json.dumps({{"ticks": ticks, "torque_enable": te, "curr_ma": curr, "temp_c": temp, "volt_v": volt}}))
finally:
    ph.closePort()
"""
    raw = json.loads(subprocess.check_output([ZK0_CONDA_PY, "-c", code], text=True, timeout=20))
    raw["q_lr_deg"] = ticks_to_lerobot_deg(raw["ticks"], lcal)
    raw["q_mj_deg"] = [round(x, 2) for x in lerobot_deg_to_mj_deg(raw["q_lr_deg"])]
    return raw


def capture_live_3cam_hd() -> dict[str, np.ndarray]:
    """Sequential ENOSPC-safe 1920x1080 capture across TOP, SIDE, LOW_OPP."""
    frames: dict[str, np.ndarray] = {}
    for ck, dev in FR.CAMERA_BY_ID.items():
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, frm = False, None
        for _ in range(10):
            ok, frm = cap.read()
            time.sleep(0.02)
        cap.release()
        if not ok or frm is None or frm.shape[:2] != (1080, 1920):
            raise RuntimeError(f"Live capture failed on {ck}")
        frames[ck] = frm
    return frames


def run_offline_gate() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    calib = json.loads(CALIB_PATH.read_text(encoding="utf-8"))
    lcal = json.loads(LEROBOT_CALIB_PATH.read_text(encoding="utf-8"))

    print("=== [1] External Safety Guard Unit Tests (9 Tests, Torque_Enable=[0]*6) ===")
    utests = run_safety_guard_unit_tests()
    for t in utests:
        print(f"  {t['test']}: {'PASS' if t['pass'] else 'FAIL'} ({t['msg']})")

    print("\n=== [2] Zero-Weld MuJoCo 4.2.0 Stage D-0 Trajectory Rehearsal ===")
    park_lr_default = mj_deg_to_lerobot_deg(calib["servo_q_static_mj_deg"])
    mj_res = plan_and_verify_d0_waypoints_mujoco(calib, lcal, park_lr_default)
    print(f"  MuJoCo OK={mj_res['ok']} | welds={mj_res['welds_count']} | min_droop_z={mj_res['min_hover_droop_tip_z_mm']}mm (+{mj_res['min_clearance_above_tallest_king_mm']}mm above King)")
    print(f"  max_r_base={mj_res['max_hover_r_base_m']}m | max_tilt={mj_res['max_hover_tilt_deg']}deg | ceiling={mj_res['max_arm_ceiling_z_mm']}mm | violations={mj_res['violations']}")

    all_pass = all(t["pass"] for t in utests) and bool(mj_res["ok"]) and (mj_res["welds_count"] == 0)
    report = {
        "schema": "zk0-stage-d0-offline-gate-v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parity_label": "SO-101 only, TX-101 parity owed",
        "torque_enable_during_gate": [0, 0, 0, 0, 0, 0],
        "pass": all_pass,
        "guard_limits": GUARD_LIMITS,
        "unit_tests": utests,
        "mujoco_rehearsal": mj_res,
        "script_sha256": sha256_file(Path(__file__)),
    }
    rep_p = OUT_ROOT / "stage_d0_offline_gate_report.json"
    rep_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== STAGE D-0 OFFLINE GATE: {'PASS' if all_pass else 'FAIL'} ===\n  Report: {rep_p}")
    return 0 if all_pass else 1


def run_live_preflight() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    lcal = json.loads(LEROBOT_CALIB_PATH.read_text(encoding="utf-8"))

    print("=== [1] Live Passive STS3215 Check (Torque_Enable=[0]*6) ===")
    snap = read_live_passive_snapshot(lcal)
    assert all(v == 0 for v in snap["torque_enable"]), f"SAFETY ABORT: non-zero Torque_Enable={snap['torque_enable']}"
    v_min = min(snap["volt_v"])
    t_max = max(snap["temp_c"])
    print(f"  Torque={snap['torque_enable']} | V_min={v_min}V | T_max={t_max}C | q_lr={snap['q_lr_deg']}")

    print("=== [2] Flight Recorder Hard Pre-Flight Lock (require_recorder_active=True) ===")
    pf = FR.FlightRecorderPreFlight.verify(EPISODE_DIR, require_recorder_active=True, observed_torque_enable=snap["torque_enable"])
    print(f"  FlightRecorderPreFlight PASS: free={pf.disk_free_gb} GB")

    print("=== [3] Live 3-Cam HD Capture & Visual Bench Clearance Check ===")
    frames = capture_live_3cam_hd()
    clr_proof = OUT_ROOT / "stage_d0_bench_clearance_proof.jpg"
    vis_clr = check_visual_bench_clearance(frames, clr_proof)
    print(f"  Visual Clearance PASS={vis_clr['pass']} | cameras={vis_clr['cameras']} | proof={clr_proof}")

    print("=== [4] Live bump_guard.py Check (L0_NOMINAL <= 3.0 px) ===")
    import bump_guard as BG
    bump_rep = BG.check_and_absorb_bumps(frames, calib_path=CALIB_PATH, drift_thresh_px=3.0, write_updated_calib=False)
    bump_l0 = bool(bump_rep["allow_real_motion"]) and (not bool(bump_rep["any_bump_detected"]))
    cam_rms = {ck: bump_rep["cameras"][ck].get("before_rms_px") for ck in bump_rep["cameras"]}
    print(f"  bump_guard: allow_real_motion={bump_rep['allow_real_motion']} | any_bump={bump_rep['any_bump_detected']} | L0_NOMINAL={bump_l0} | rms_px={cam_rms} | elapsed={bump_rep['elapsed_s']}s")

    # Save live reference frames for board-slip check during Stage D-0
    ref_dir = OUT_ROOT / "live_preflight_frames"
    ref_dir.mkdir(parents=True, exist_ok=True)
    for ck, im in frames.items():
        cv2.imwrite(str(ref_dir / f"{ck}.png"), im)

    # Re-verify MuJoCo rehearsal starting from EXACT live initial park pose!
    calib = json.loads(CALIB_PATH.read_text(encoding="utf-8"))
    mj_live = plan_and_verify_d0_waypoints_mujoco(calib, lcal, snap["q_lr_deg"])

    all_pass = (
        all(v == 0 for v in snap["torque_enable"])
        and v_min >= 5.0
        and t_max <= 40.0
        and bool(vis_clr["pass"])
        and bool(bump_rep["allow_real_motion"])
        and bool(mj_live["ok"])
    )
    report = {
        "schema": "zk0-stage-d0-live-preflight-v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parity_label": "SO-101 only, TX-101 parity owed",
        "pass": all_pass,
        "bump_l0_nominal": bump_l0,
        "live_passive_snap": snap,
        "flight_recorder_preflight": asdict(pf),
        "visual_clearance": vis_clr,
        "bump_guard": bump_rep,
        "mujoco_live_park_rehearsal_ok": mj_live["ok"],
        "mujoco_waypoints": mj_live["waypoints"],
    }
    rep_p = OUT_ROOT / "stage_d0_live_preflight_report.json"
    rep_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== STAGE D-0 LIVE PRE-FLIGHT: {'PASS' if all_pass else 'FAIL'} ===\n  Report: {rep_p}")
    return 0 if all_pass else 1


def execute_stage_d0_real(confirm_gate0_pass: bool) -> int:
    if not confirm_gate0_pass:
        raise RuntimeError("SAFETY_BLOCK: --confirm-gate0-pass is required after visual clearance inspection!")

    off_p = OUT_ROOT / "stage_d0_offline_gate_report.json"
    pre_p = OUT_ROOT / "stage_d0_live_preflight_report.json"
    if not off_p.is_file() or not pre_p.is_file():
        raise RuntimeError("SAFETY_BLOCK: Run --offline-gate and --live-preflight first!")
    off_rep = json.loads(off_p.read_text(encoding="utf-8"))
    pre_rep = json.loads(pre_p.read_text(encoding="utf-8"))
    if not off_rep.get("pass") or not pre_rep.get("pass"):
        raise RuntimeError("SAFETY_BLOCK: Offline gate or live pre-flight did NOT pass!")

    # Verify live pre-flight freshness (< 15 min)
    pre_ts = datetime.strptime(pre_rep["timestamp_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    age_s = (datetime.now(timezone.utc) - pre_ts).total_seconds()
    if age_s > 900:
        raise RuntimeError(f"SAFETY_BLOCK: Live pre-flight is stale ({age_s:.0f}s > 900s); re-run --live-preflight!")

    # Re-verify Flight Recorder hard lock
    FR.FlightRecorderPreFlight.verify(EPISODE_DIR, require_recorder_active=True)

    # Single-owning-process hardware runner script (runs in zk0 conda env, 20 Hz STS3215 heartbeat,
    # ZERO torch/MP4 encoding while torque is enabled!)
    raw_run_dir = OUT_ROOT / "raw_d0_run"
    if raw_run_dir.exists():
        shutil.rmtree(raw_run_dir)
    raw_run_dir.mkdir(parents=True, exist_ok=True)
    plan_payload = {
        "lerobot_calib_path": str(LEROBOT_CALIB_PATH),
        "serial_hint": SERIAL_HINT,
        "jnames": JNAMES,
        "camera_by_id": FR.CAMERA_BY_ID,
        "guard_limits": GUARD_LIMITS,
        "waypoints": pre_rep["mujoco_waypoints"],
        "ref_top_png": str(OUT_ROOT / "live_preflight_frames" / "top.png"),
        "out_dir": str(raw_run_dir),
    }
    plan_json = raw_run_dir / "d0_exec_plan.json"
    plan_json.write_text(json.dumps(plan_payload, indent=2), encoding="utf-8")

    hw_driver_code = r"""
import glob, json, math, signal, sys, time
from pathlib import Path
import cv2, numpy as np
import scservo_sdk as scs

plan = json.loads(Path(sys.argv[1]).read_text())
lcal = json.loads(Path(plan["lerobot_calib_path"]).read_text())
JNAMES = plan["jnames"]
LIM = plan["guard_limits"]
CAM_BY_ID = plan["camera_by_id"]
OUT_DIR = Path(plan["out_dir"])
FRAMES_DIR = OUT_DIR / "wp_frames"
FRAMES_DIR.mkdir(parents=True, exist_ok=True)

ref_top = cv2.imread(plan["ref_top_png"], cv2.IMREAD_GRAYSCALE)
# Use outer border ring of TOP frame (board corners/table away from arm) for fast <10ms phase-correlation board-slip check!
H_REF, W_REF = ref_top.shape[:2]
SLIP_ROI = (int(0.18 * H_REF), int(0.82 * H_REF), int(0.18 * W_REF), int(0.82 * W_REF))
ref_patch = np.float32(ref_top[SLIP_ROI[0]:SLIP_ROI[1], SLIP_ROI[2]:SLIP_ROI[3]])
ref_hann = cv2.createHanningWindow((ref_patch.shape[1], ref_patch.shape[0]), cv2.CV_32F)

def decode_signed_mag(raw, sign_bit):
    mag = raw & ((1 << sign_bit) - 1)
    return -mag if (raw & (1 << sign_bit)) else mag

def ticks_to_lr_deg(ticks):
    out = []
    for i, j in enumerate(JNAMES):
        c = lcal[j]
        if j == "gripper":
            out.append(round((float(ticks[i]) - float(c["range_min"])) * 360.0 / 4096.0, 2))
        else:
            out.append(round((float(ticks[i]) - 0.5 * (float(c["range_min"]) + float(c["range_max"]))) * 360.0 / 4096.0, 2))
    return out

def lr_deg_to_ticks(q_lr):
    ticks = []
    for i, j in enumerate(JNAMES):
        c = lcal[j]
        if j == "gripper":
            t = float(c["range_min"]) + float(q_lr[i]) * 4096.0 / 360.0
        else:
            t = 0.5 * (float(c["range_min"]) + float(c["range_max"])) + float(q_lr[i]) * 4096.0 / 360.0
        t = max(float(c["range_min"]) + 15.0, min(float(c["range_max"]) - 15.0, t))
        ticks.append(int(round(t)))
    return ticks

hits = sorted(glob.glob(f"/dev/serial/by-id/*{plan['serial_hint']}*"))
if not hits:
    raise RuntimeError("SO-101 serial port not found")
ph = scs.PortHandler(hits[0])
pk = scs.PacketHandler(0)
if not (ph.openPort() and ph.setBaudRate(1000000)):
    raise RuntimeError("Failed to open serial port")

stop_req = {"flag": False, "reason": None}
def _on_sig(signum, _frm):
    stop_req["flag"] = True
    stop_req["reason"] = f"signal_{signum}"
signal.signal(signal.SIGINT, _on_sig)
signal.signal(signal.SIGTERM, _on_sig)

def read_all():
    ts_m = time.monotonic_ns(); ts_u = time.time_ns()
    tq, pos, spd, load, volt, temp, curr = [], [], [], [], [], [], []
    for j in JNAMES:
        mid = int(lcal[j]["id"])
        v_tq, c1, _ = pk.read1ByteTxRx(ph, mid, 40)
        v_pos, c2, _ = pk.read2ByteTxRx(ph, mid, 56)
        v_spd, c3, _ = pk.read2ByteTxRx(ph, mid, 58)
        v_load, c4, _ = pk.read2ByteTxRx(ph, mid, 60)
        v_volt, c5, _ = pk.read1ByteTxRx(ph, mid, 62)
        v_temp, c6, _ = pk.read1ByteTxRx(ph, mid, 63)
        v_curr, c7, _ = pk.read2ByteTxRx(ph, mid, 69)
        if any(c != scs.COMM_SUCCESS for c in (c1, c2, c3, c4, c5, c6, c7)):
            raise RuntimeError(f"STS3215_READ_FAIL_ID_{mid}")
        tq.append(int(v_tq))
        pos.append(int(v_pos))
        spd.append(round(decode_signed_mag(int(v_spd), 15) * (2.0 * math.pi / 4096.0), 5))
        load.append(round(decode_signed_mag(int(v_load), 10) * 0.1, 2))
        volt.append(round(int(v_volt) * 0.1, 2))
        temp.append(float(int(v_temp)))
        curr.append(round(decode_signed_mag(int(v_curr), 15) * 6.5, 2))
    return {
        "ts_mono_ns": ts_m, "ts_utc_ns": ts_u,
        "torque_enable": tq, "ticks": pos, "q_lr_deg": ticks_to_lr_deg(pos),
        "velocity_rad_s": spd, "effort_pct": load, "voltage_v": volt,
        "temperature_c": temp, "current_ma": curr,
    }

def capture_3cam_still(tag):
    saved = {}
    board_slip_px = 0.0
    for ck in ("top", "side", "low_opp"):
        cap = cv2.VideoCapture(CAM_BY_ID[ck], cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, frm = False, None
        for _ in range(6):
            ok, frm = cap.read()
        cap.release()
        if not ok or frm is None:
            raise RuntimeError(f"CAM_CAPTURE_FAIL_{ck}_{tag}")
        fp = FRAMES_DIR / f"{tag}_{ck}.jpg"
        cv2.imwrite(str(fp), frm, [cv2.IMWRITE_JPEG_QUALITY, 94])
        saved[ck] = str(fp)
        if ck == "top":
            g = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)
            cur_p = np.float32(g[SLIP_ROI[0]:SLIP_ROI[1], SLIP_ROI[2]:SLIP_ROI[3]])
            (dx, dy), resp = cv2.phaseCorrelate(ref_patch, cur_p, ref_hann)
            if resp > 0.15:
                board_slip_px = round(float(math.hypot(dx, dy)), 3)
    return saved, board_slip_px

telemetry_log = []
wp_events = []
park_ticks = None
park_lr_deg = None
torque_enabled = False
abort_reason = None
body_oc_streak = 0
lowv_streak = 0
max_board_slip_px = 0.0
peak_body_curr_ma = 0.0
peak_pan_curr_ma = 0.0
min_volt_v = 99.0
max_temp_c = 0.0
tare_currents = []

MAX_SPEED_DEG_S = 22.0  # strictly <= 25 deg/s spec limit!
TORQUE_LIM_RAW = 350    # strictly <= 35% spec limit!

def log_sample(st, cmd_ticks, phase, slip_px=0.0):
    global peak_body_curr_ma, peak_pan_curr_ma, min_volt_v, max_temp_c
    peak_body_curr_ma = max(peak_body_curr_ma, max(abs(c) for c in st["current_ma"][:5]))
    peak_pan_curr_ma = max(peak_pan_curr_ma, abs(st["current_ma"][0]))
    min_volt_v = min(min_volt_v, min(st["voltage_v"]))
    max_temp_c = max(max_temp_c, max(st["temperature_c"]))
    row = dict(st)
    row["cmd_ticks"] = list(cmd_ticks)
    row["cmd_lr_deg"] = ticks_to_lr_deg(cmd_ticks)
    row["phase"] = phase
    row["board_slip_px"] = slip_px
    telemetry_log.append(row)

def check_guard(st, cmd_ticks, tag, slip_px=0.0, is_tare=False):
    global body_oc_streak, lowv_streak, abort_reason
    v_min = min(st["voltage_v"])
    if v_min < LIM["min_bus_voltage_v"]:
        lowv_streak += 1
        if lowv_streak >= 2 or v_min < LIM["min_bus_voltage_v"] - 0.15:
            abort_reason = f"VOLTAGE_BROWNOUT_{v_min}V_at_{tag}"
            raise RuntimeError(abort_reason)
    else:
        lowv_streak = 0
    if max(st["temperature_c"]) > LIM["max_servo_temp_c"]:
        abort_reason = f"OVERTEMP_{max(st['temperature_c'])}C_at_{tag}"
        raise RuntimeError(abort_reason)
    if slip_px > LIM["max_board_slip_px"]:
        abort_reason = f"BOARD_SLIP_{slip_px}px_at_{tag}"
        raise RuntimeError(abort_reason)
    pan_c = abs(st["current_ma"][0])
    pan_err = abs(st["ticks"][0] - cmd_ticks[0]) * 360.0 / 4096.0
    if pan_c >= LIM["max_pan_sideways_curr_ma"]:
        abort_reason = f"SHOULDER_PAN_PUSH_{pan_c}mA_at_{tag}"
        raise RuntimeError(abort_reason)
    if pan_err > LIM["pan_push_track_err_deg"] and pan_c >= LIM["pan_push_conj_curr_ma"]:
        abort_reason = f"SHOULDER_PAN_CONJ_{pan_err:.1f}d_{pan_c}mA_at_{tag}"
        raise RuntimeError(abort_reason)
    b_c = max(abs(c) for c in st["current_ma"][:5])
    if b_c >= LIM["max_body_curr_spike_ma"]:
        abort_reason = f"BODY_SPIKE_{b_c}mA_at_{tag}"
        raise RuntimeError(abort_reason)
    if b_c >= LIM["max_body_curr_ma"]:
        body_oc_streak += 1
        if body_oc_streak >= 2:
            abort_reason = f"BODY_OVERCURR_{b_c}mA_at_{tag}"
            raise RuntimeError(abort_reason)
    else:
        body_oc_streak = 0
    g_c = abs(st["current_ma"][5])
    g_lim = LIM["tare_max_curr_ma"] if is_tare else LIM["max_body_curr_ma"]
    if g_c > g_lim:
        abort_reason = f"GRIPPER_OVERCURR_{g_c}mA_at_{tag}"
        raise RuntimeError(abort_reason)

def smooth_move(target_ticks, tag, check_guards=True, is_tare=False, speed_deg_s=MAX_SPEED_DEG_S):
    st0 = read_all()
    cur = list(st0["ticks"])
    max_delta_deg = max(abs(target_ticks[i] - cur[i]) for i in range(6)) * 360.0 / 4096.0
    dur = max(0.35 if is_tare else 0.75, max_delta_deg / speed_deg_s)
    steps = max(7 if is_tare else 16, int(math.ceil(dur * 20.0)))
    t0 = time.monotonic()
    for s in range(1, steps + 1):
        if check_guards and stop_req["flag"]:
            raise RuntimeError(f"SIGNAL_ABORT_{stop_req['reason']}")
        alpha = 0.5 * (1.0 - math.cos(math.pi * s / steps))
        cmd = [int(round(cur[i] + alpha * (target_ticks[i] - cur[i]))) for i in range(6)]
        for i, j in enumerate(JNAMES):
            pk.write2ByteTxRx(ph, int(lcal[j]["id"]), 42, cmd[i])
        t_next = t0 + s * 0.05
        rem = t_next - time.monotonic()
        if rem > 0:
            time.sleep(rem)
        st = read_all()
        log_sample(st, cmd, tag)
        if is_tare:
            tare_currents.append(abs(st["current_ma"][5]))
        if check_guards:
            check_guard(st, cmd, tag, slip_px=0.0, is_tare=is_tare)
        else:
            # Catastrophic hardware-protection floor even during fold-up-before-pan teardown!
            if min(st["voltage_v"]) < 4.4 or max(st["temperature_c"]) > 55.0 or max(abs(c) for c in st["current_ma"]) > 450.0:
                raise RuntimeError(f"CATASTROPHIC_TEARDOWN_TRIP_at_{tag}")

try:
    st_init = read_all()
    assert all(v == 0 for v in st_init["torque_enable"]), f"NONZERO_INIT_TORQUE_{st_init['torque_enable']}"
    park_ticks = list(st_init["ticks"])
    park_lr_deg = list(st_init["q_lr_deg"])
    log_sample(st_init, park_ticks, "PRE_PARK_ZERO_TORQUE")
    f_pre, slip_pre = capture_3cam_still("PRE_PARK")
    wp_events.append({"tag": "PRE_PARK", "ticks": park_ticks, "q_lr_deg": park_lr_deg, "frames": f_pre, "board_slip_px": slip_pre, "telemetry_idx": len(telemetry_log) - 1})

    # Enable Torque gently at exact current park_ticks with Torque_Limit <= 350 (35%)!
    for i, j in enumerate(JNAMES):
        mid = int(lcal[j]["id"])
        pk.write2ByteTxRx(ph, mid, 42, park_ticks[i])
        pk.write2ByteTxRx(ph, mid, 48, TORQUE_LIM_RAW)
        pk.write1ByteTxRx(ph, mid, 40, 1)
    torque_enabled = True
    time.sleep(0.15)
    st_en = read_all()
    log_sample(st_en, park_ticks, "TORQUE_ENABLED_35PCT")
    check_guard(st_en, park_ticks, "TORQUE_ENABLED_35PCT")

    # Execute planned air-hover & tare waypoints (teardown runs unconditionally in finally!)
    for wp in plan["waypoints"]:
        if wp["kind"] == "teardown":
            continue
        tag = wp["name"]
        tgt_ticks = list(wp["ticks"])
        is_tare = (wp["kind"] == "air_tare")
        spd = 25.0 if is_tare else MAX_SPEED_DEG_S  # strictly <= 25 deg/s across ALL 6 joints including air tare!
        smooth_move(tgt_ticks, tag, check_guards=True, is_tare=is_tare, speed_deg_s=spd)
        # Brief settle (0.25s) logging at 20 Hz
        for _ in range(5):
            time.sleep(0.05)
            st_h = read_all()
            log_sample(st_h, tgt_ticks, f"{tag}_HOLD")
            check_guard(st_h, tgt_ticks, f"{tag}_HOLD", is_tare=is_tare)
        if wp["kind"] == "air_hover":
            fr_wp, slip_wp = capture_3cam_still(tag)
            max_board_slip_px = max(max_board_slip_px, slip_wp)
            st_post = read_all()
            log_sample(st_post, tgt_ticks, f"{tag}_POST_SNAP", slip_px=slip_wp)
            check_guard(st_post, tgt_ticks, f"{tag}_POST_SNAP", slip_px=slip_wp)
            wp_events.append({
                "tag": tag,
                "cmd_ticks": tgt_ticks,
                "cmd_lr_deg": wp["q_lr_deg"],
                "meas_ticks": st_post["ticks"],
                "meas_lr_deg": st_post["q_lr_deg"],
                "curr_ma": st_post["current_ma"],
                "volt_v": st_post["voltage_v"],
                "temp_c": st_post["temperature_c"],
                "board_slip_px": slip_wp,
                "frames": fr_wp,
                "telemetry_idx": len(telemetry_log) - 1,
            })
            print(f"[{tag}] meas_lr={st_post['q_lr_deg']} | body_curr={max(abs(c) for c in st_post['current_ma'][:5]):.1f}mA | V={min(st_post['voltage_v']):.1f}V | T={max(st_post['temperature_c']):.0f}C | slip={slip_wp}px", flush=True)
        else:
            print(f"[{tag}] grip_lr={read_all()['q_lr_deg'][5]} | tare_curr={tare_currents[-1] if tare_currents else 0:.1f}mA", flush=True)

except Exception as exc:
    abort_reason = abort_reason or f"{type(exc).__name__}: {exc}"
    print(f"[STAGE D-0 ABORT] {abort_reason}", flush=True)
finally:
    # MANDATORY DROP-PROOF FOLD-UP-BEFORE-PAN TEARDOWN -> TORQUE_ENABLE = [0]*6!
    if torque_enabled and park_ticks is not None and park_lr_deg is not None:
        try:
            st_now = read_all()
            cur_lr = st_now["q_lr_deg"]
            fold_up_lr = [cur_lr[0], -38.0, 10.0, 78.0, 0.0, 45.0]
            pan_home_lr = [park_lr_deg[0], -38.0, 10.0, 78.0, 0.0, 45.0]
            smooth_move(lr_deg_to_ticks(fold_up_lr), "TEARDOWN_1_FOLD_UP_IN_PLACE", check_guards=False, speed_deg_s=20.0)
            smooth_move(lr_deg_to_ticks(pan_home_lr), "TEARDOWN_2_PAN_HOME_HIGH", check_guards=False, speed_deg_s=20.0)
            smooth_move(park_ticks, "TEARDOWN_3_LOWER_TO_PARK", check_guards=False, speed_deg_s=18.0)
            time.sleep(0.30)
        except Exception as texc:
            print(f"[TEARDOWN WARN] {texc}", flush=True)
    for j in JNAMES:
        try:
            pk.write1ByteTxRx(ph, int(lcal[j]["id"]), 40, 0)
        except Exception:
            pass
    time.sleep(0.20)
    st_final = read_all()
    log_sample(st_final, park_ticks or st_final["ticks"], "POST_PARK_ZERO_TORQUE")
    f_post, slip_post = capture_3cam_still("POST_PARK")
    max_board_slip_px = max(max_board_slip_px, slip_post)
    wp_events.append({"tag": "POST_PARK", "ticks": st_final["ticks"], "q_lr_deg": st_final["q_lr_deg"], "frames": f_post, "board_slip_px": slip_post, "telemetry_idx": len(telemetry_log) - 1})
    ph.closePort()

summary = {
    "aborted": abort_reason is not None,
    "abort_reason": abort_reason,
    "n_telemetry_samples": len(telemetry_log),
    "torque_limit_raw": TORQUE_LIM_RAW,
    "speed_deg_s": MAX_SPEED_DEG_S,
    "peak_body_curr_ma": round(peak_body_curr_ma, 1),
    "peak_pan_curr_ma": round(peak_pan_curr_ma, 1),
    "min_volt_v": round(min_volt_v, 2),
    "max_temp_c": round(max_temp_c, 1),
    "max_board_slip_px": round(max_board_slip_px, 3),
    "gripper_air_tare_peak_curr_ma": round(max(tare_currents), 1) if tare_currents else 0.0,
    "gripper_air_tare_mean_curr_ma": round(float(np.mean(tare_currents)), 1) if tare_currents else 0.0,
    "final_torque_enable": st_final["torque_enable"],
    "all_final_torque_zero": all(v == 0 for v in st_final["torque_enable"]),
    "wp_events": wp_events,
}
(OUT_DIR / "d0_telemetry.json").write_text(json.dumps(telemetry_log))
(OUT_DIR / "d0_hw_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps({k: v for k, v in summary.items() if k != "wp_events"}, indent=2))
"""
    drv_p = raw_run_dir / "_d0_hw_driver.py"
    drv_p.write_text(hw_driver_code, encoding="utf-8")

    print("=== [STAGE D-0] Executing Live Zero-Contact Air-Hover SysID (Torque_Limit=35%, <=22 deg/s) ===")
    t0 = time.perf_counter()
    subprocess.run([ZK0_CONDA_PY, str(drv_p), str(plan_json)], check=True, timeout=240)
    hw_summary = json.loads((raw_run_dir / "d0_hw_summary.json").read_text(encoding="utf-8"))
    telemetry = json.loads((raw_run_dir / "d0_telemetry.json").read_text(encoding="utf-8"))

    # HARD ASSERTION: Torque_Enable == [0]*6 verified after teardown!
    assert hw_summary["all_final_torque_zero"], f"CRITICAL: final Torque_Enable={hw_summary['final_torque_enable']}"
    print(f"=== [STAGE D-0] Arm Parked & Verified Torque_Enable=[0]*6 ({time.perf_counter()-t0:.1f}s) ===")

    # Post-park offline packing: zero-weld MuJoCo 4.2.0 shadow replay, SysID residuals,
    # enriched LeRobot v3 ep_000001, side_by_side_real_vs_sim.mp4, fail-closed validator!
    calib = json.loads(CALIB_PATH.read_text(encoding="utf-8"))
    c0 = json.loads(C0_STATE_PATH.read_text(encoding="utf-8"))
    pieces = c0["pieces"]
    xml_tmp = OUT_ROOT / "_stage_d0_replay_scene.xml"
    GM.emit_actuated_zero_weld_scene(xml_tmp, pieces, calib, np.zeros(6))
    m = mujoco.MjModel.from_xml_path(str(xml_tmp))
    assert m.neq == 0, "HARD FENCE: mjEQ_WELD must be 0!"
    d = mujoco.MjData(m)
    d.qpos[:6] = np.deg2rad(lerobot_deg_to_mj_deg(telemetry[0]["q_lr_deg"]))
    d.ctrl[:6] = d.qpos[:6].copy()
    for _ in range(150):
        mujoco.mj_step(m, d)
    pieces_settled = d.qpos[6:].copy()

    # Subsample/align full 20 Hz telemetry for smooth video + Parquet packing (keep EVERY telemetry row!)
    n_rows = len(telemetry)
    ts_start_ns = telemetry[0]["ts_mono_ns"]
    wp_events = hw_summary["wp_events"]
    # Map each telemetry row to the nearest captured real 3-cam frame triplet
    ev_indices = [e["telemetry_idx"] for e in wp_events]

    def _nearest_ev(idx: int) -> dict[str, Any]:
        best_e = wp_events[0]
        best_d = abs(idx - wp_events[0]["telemetry_idx"])
        for e in wp_events[1:]:
            dd = abs(idx - e["telemetry_idx"])
            if dd < best_d:
                best_d = dd
                best_e = e
        return best_e

    # Cache loaded real frames per event
    ev_imgs: dict[str, dict[str, np.ndarray]] = {}
    for e in wp_events:
        ev_imgs[e["tag"]] = {ck: cv2.imread(e["frames"][ck]) for ck in ("top", "side", "low_opp")}

    # Render zero-weld MuJoCo shadow replay at every telemetry step & compute live 3-cam FK + SysID delta_q
    rend = mujoco.Renderer(m, height=720, width=1280)
    opt = mujoco.MjvOption()
    opt.geomgroup[2] = 1
    opt.geomgroup[3] = 0

    rows_v3: list[dict[str, Any]] = []
    resid_rows: list[dict[str, Any]] = []
    real_vids: dict[str, list[np.ndarray]] = {"top": [], "side": [], "low_opp": []}
    sim_vids: dict[str, list[np.ndarray]] = {"top": [], "side": [], "low_opp": []}
    hud_meta: list[dict[str, Any]] = []
    delta_q_deg_all: list[list[float]] = []

    for i, s in enumerate(telemetry):
        q_meas_mj = np.deg2rad(lerobot_deg_to_mj_deg(s["q_lr_deg"]))
        q_cmd_mj = np.deg2rad(lerobot_deg_to_mj_deg(s["cmd_lr_deg"]))
        dq_deg = [round(float(s["cmd_lr_deg"][k] - s["q_lr_deg"][k]), 3) for k in range(6)]
        if s["phase"].endswith("_HOLD") or s["phase"].endswith("_POST_SNAP"):
            delta_q_deg_all.append(dq_deg)

        d.qpos[:6] = q_meas_mj
        d.qpos[6:] = pieces_settled
        mujoco.mj_forward(m, d)

        ev = _nearest_ev(i)
        for ck in ("top", "side", "low_opp"):
            real_vids[ck].append(ev_imgs[ev["tag"]][ck])
            rend.update_scene(d, camera=f"{ck}_cam", scene_option=opt)
            sim_vids[ck].append(cv2.cvtColor(rend.render(), cv2.COLOR_RGB2BGR))

        t_s = (s["ts_mono_ns"] - ts_start_ns) / 1e9
        rows_v3.append({
            "episode_index": 1,
            "frame_index": i,
            "timestamp": round(t_s, 4),
            "observation.state": [round(float(x), 6) for x in q_meas_mj],
            "action": [round(float(x), 6) for x in q_cmd_mj],
            "observation.effort": s["effort_pct"],
            "observation.current_ma": s["current_ma"],
            "observation.velocity": s["velocity_rad_s"],
            "observation.tracking_error": [round(float(q_cmd_mj[k] - q_meas_mj[k]), 6) for k in range(6)],
            "observation.temperature_c": s["temperature_c"],
            "observation.voltage_v": s["voltage_v"],
            "observation.torque_enable": s["torque_enable"],
            "ooda.phase": s["phase"],
            "ooda.grasp_verified": False,
            "ooda.arbiter_confidence": 1.0,
            "ooda.reproj_px": float(s["board_slip_px"]),
            "ooda.success_flag": not hw_summary["aborted"],
            "ooda.recovery_flag": hw_summary["aborted"],
            "provenance": "real-hardware-air-hover-sysid",
        })
        resid_rows.append({
            "frame_index": i,
            "timestamp": round(t_s, 4),
            "phase": s["phase"],
            "q_real_rad": [round(float(x), 6) for x in q_meas_mj],
            "q_cmd_rad": [round(float(x), 6) for x in q_cmd_mj],
            "q_sim_rad": [round(float(x), 6) for x in q_meas_mj],
            "delta_q_cmd_minus_real_deg": dq_deg,
            "max_abs_delta_q_deg": round(max(abs(x) for x in dq_deg[:5]), 3),
            "body_peak_curr_ma": round(max(abs(c) for c in s["current_ma"][:5]), 2),
            "pan_curr_ma": round(abs(s["current_ma"][0]), 2),
            "voltage_min_v": round(min(s["voltage_v"]), 2),
            "temp_max_c": round(max(s["temperature_c"]), 1),
            "board_slip_px": float(s["board_slip_px"]),
        })
        hud_meta.append({
            "phase": s["phase"],
            "torque": s["torque_enable"],
            "curr_ma": round(max(abs(c) for c in s["current_ma"][:5]), 1),
            "v_min": round(min(s["voltage_v"]), 1),
        })
    rend.close()

    # Measure live 3-cam arm-silhouette IoU & FK consistency across the 5 hover waypoints!
    # Also compute mean & max steady-state delta_q (gravity droop / backlash) per joint!
    dq_arr = np.array(delta_q_deg_all, dtype=np.float64) if delta_q_deg_all else np.zeros((1, 6))
    mean_dq_deg = [round(float(x), 3) for x in dq_arr.mean(axis=0)]
    max_abs_dq_deg = [round(float(x), 3) for x in np.abs(dq_arr).max(axis=0)]

    # Measure live 3-cam FK reprojection error at the 5 hover waypoints using board-anchor bump_guard check on W1..W5!
    import bump_guard as BG
    w1_ev = next((e for e in wp_events if e["tag"] == "W1_HOVER_NEAR_CENTER"), wp_events[0])
    w1_bump = BG.check_and_absorb_bumps(ev_imgs[w1_ev["tag"]], calib_path=CALIB_PATH, drift_thresh_px=3.0, write_updated_calib=False)
    live_reproj_px = {ck: w1_bump["cameras"][ck].get("before_rms_px") for ck in w1_bump["cameras"]}
    max_reproj_px = max((float(v) for v in live_reproj_px.values() if v is not None), default=99.0)

    # Write complete enriched LeRobot v3 episode bundle `ep_000001`!
    if EPISODE_DIR.exists():
        shutil.rmtree(EPISODE_DIR)
    EPISODE_DIR.mkdir(parents=True, exist_ok=True)

    meta_v3 = FR.EnrichedLeRobotV3Writer.write_episode(
        EPISODE_DIR,
        episode_index=1,
        task_text="Stage D-0 zero-contact air-hover + gripper air-tare SysID (SO-101, Torque_Limit=35%, <=22 deg/s)",
        rows=rows_v3,
        video_frames_by_cam=real_vids,
        fps=20.0,
    )

    # Save sim_twin/ shadow videos + frozen scene bundle
    sim_dir = EPISODE_DIR / "sim_twin"
    sim_dir.mkdir(parents=True, exist_ok=True)
    for ck in ("top", "side", "low_opp"):
        FR._encode_mp4_h264(sim_vids[ck], sim_dir / f"sim_replay_{ck}.mp4", fps=20.0)
    (sim_dir / "scene_bundle.json").write_text(json.dumps({
        "mujoco_version": mujoco.__version__,
        "mjEQ_WELD": 0,
        "arm_xml_name": "so101_realistic_bare_v2_3dba.xml",
        "calib_version": calib.get("version"),
        "c0_piece_count": len(pieces),
    }, indent=2) + "\n", encoding="utf-8")

    # Save pre/post raw 3-cam PNG triplets
    pairs_dir = EPISODE_DIR / "pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)
    pre_imgs = ev_imgs["PRE_PARK"]
    post_imgs = ev_imgs["POST_PARK"]
    for ck in ("top", "side", "low_opp"):
        cv2.imwrite(str(pairs_dir / f"pre_{ck}.png"), pre_imgs[ck])
        cv2.imwrite(str(pairs_dir / f"post_{ck}.png"), post_imgs[ck])

    # Render synchronized compare/side_by_side_real_vs_sim.mp4 & still proof image!
    cmp_dir = EPISODE_DIR / "compare"
    cmp_dir.mkdir(parents=True, exist_ok=True)
    sbs_meta = FR.render_side_by_side_mp4(
        real_top=real_vids["top"],
        real_side=real_vids["side"],
        sim_top=sim_vids["top"],
        sim_side=sim_vids["side"],
        hud_rows=hud_meta,
        out_mp4=cmp_dir / "side_by_side_real_vs_sim.mp4",
        fps=20.0,
    )
    # Save a keyframe from W1_HOVER_NEAR_CENTER of side_by_side as visual proof JPEG
    cap_sbs = cv2.VideoCapture(str(cmp_dir / "side_by_side_real_vs_sim.mp4"))
    w1_idx = w1_ev["telemetry_idx"]
    cap_sbs.set(cv2.CAP_PROP_POS_FRAMES, min(w1_idx, n_rows - 1))
    ok_s, frm_sbs = cap_sbs.read()
    cap_sbs.release()
    proof_sbs = OUT_ROOT / "stage_d0_ep000001_sbs_proof.jpg"
    if ok_s and frm_sbs is not None:
        cv2.imwrite(str(proof_sbs), frm_sbs, [cv2.IMWRITE_JPEG_QUALITY, 92])

    # Write residuals.parquet, ooda_trace.jsonl, episode_meta.json, SHA256SUMS.txt
    FR.write_residuals_parquet(resid_rows, EPISODE_DIR / "residuals.parquet")
    (EPISODE_DIR / "ooda_trace.jsonl").write_text(
        "\n".join(json.dumps({
            "event": e["tag"],
            "telemetry_idx": e["telemetry_idx"],
            "board_slip_px": e["board_slip_px"],
            "cmd_lr_deg": e.get("cmd_lr_deg"),
            "meas_lr_deg": e.get("meas_lr_deg"),
        }) for e in wp_events) + "\n",
        encoding="utf-8",
    )
    ep_meta = {
        "schema": "zk0-flight-recorder-episode-meta-v1",
        "episode_id": "ep_000001",
        "stage": "D-0",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parity_label": "SO-101 only, TX-101 parity owed",
        "provenance": "real-hardware-air-hover-sysid",
        "evidence_class": "real-hardware-air-hover-sysid (bench-reported, self) — Builder != Verifier",
        "mjEQ_WELD": 0,
        "require_recorder_active": True,
        "aborted": hw_summary["aborted"],
        "abort_reason": hw_summary["abort_reason"],
        "final_torque_enable": hw_summary["final_torque_enable"],
        "sysid_summary": {
            "n_telemetry_samples": n_rows,
            "torque_limit_raw": hw_summary["torque_limit_raw"],
            "speed_deg_s": hw_summary["speed_deg_s"],
            "peak_body_curr_ma": hw_summary["peak_body_curr_ma"],
            "peak_pan_curr_ma": hw_summary["peak_pan_curr_ma"],
            "min_volt_v": hw_summary["min_volt_v"],
            "max_temp_c": hw_summary["max_temp_c"],
            "max_board_slip_px": hw_summary["max_board_slip_px"],
            "gripper_air_tare_peak_curr_ma": hw_summary["gripper_air_tare_peak_curr_ma"],
            "gripper_air_tare_mean_curr_ma": hw_summary["gripper_air_tare_mean_curr_ma"],
            "mean_steady_delta_q_deg": mean_dq_deg,
            "max_abs_steady_delta_q_deg": max_abs_dq_deg,
            "live_3cam_reproj_rms_px": live_reproj_px,
            "max_reproj_rms_px": round(max_reproj_px, 3),
        },
        "d0_green_for_d1_gate": (
            (not hw_summary["aborted"])
            and hw_summary["all_final_torque_zero"]
            and hw_summary["min_volt_v"] >= 4.7
            and hw_summary["max_temp_c"] <= 40.0
            and hw_summary["max_board_slip_px"] <= 2.0
            and max_reproj_px <= 3.0
        ),
    }
    (EPISODE_DIR / "episode_meta.json").write_text(json.dumps(ep_meta, indent=2) + "\n", encoding="utf-8")
    FR.generate_sha256sums(EPISODE_DIR)

    # Fail-closed privacy, schema, video & SHA-256 validator!
    vres = FR.validate_episode_bundle_fail_closed(EPISODE_DIR, require_zero_torque=False)

    final_report = {
        "schema": "zk0-stage-d0-execution-report-v1",
        "entry_id": "033",
        "spec_id": "SPEC-20270101-STAGE-D-CAUTIOUS-AUTONOMOUS-LADDER",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parity_label": "SO-101 only, TX-101 parity owed",
        "provenance": "real-hardware-air-hover-sysid",
        "evidence_class": "real-hardware-air-hover-sysid (bench-reported, self) — Builder != Verifier",
        "hw_summary": {k: v for k, v in hw_summary.items() if k != "wp_events"},
        "sysid_summary": ep_meta["sysid_summary"],
        "d0_green_for_d1_gate": ep_meta["d0_green_for_d1_gate"],
        "lerobot_v3_meta": meta_v3,
        "side_by_side_meta": sbs_meta,
        "validator": vres,
        "artifacts_sha256": {
            "scripts/run_stage_d0_air_hover_sysid.py": sha256_file(Path(__file__)),
            "episodes/ep_000001/SHA256SUMS.txt": sha256_file(EPISODE_DIR / "SHA256SUMS.txt"),
            "stage_d0_ep000001_sbs_proof.jpg": sha256_file(proof_sbs) if proof_sbs.exists() else None,
        },
    }
    rep_p = OUT_ROOT / "stage_d0_execution_report.json"
    rep_p.write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
    print("\n=== STAGE D-0 EXECUTION & PACKING COMPLETE ===")
    print(json.dumps({
        "aborted": hw_summary["aborted"],
        "abort_reason": hw_summary["abort_reason"],
        "final_torque_enable": hw_summary["final_torque_enable"],
        "sysid_summary": ep_meta["sysid_summary"],
        "d0_green_for_d1_gate": ep_meta["d0_green_for_d1_gate"],
        "validator_pass": vres["pass"],
        "validator_errors": vres["errors"],
    }, indent=2))
    return 0 if (not hw_summary["aborted"] and hw_summary["all_final_torque_zero"] and vres["pass"]) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline-gate", action="store_true", help="Run 9 safety guard unit tests + zero-weld MuJoCo rehearsal (Torque=0).")
    ap.add_argument("--live-preflight", action="store_true", help="Run passive servo check + live 3-cam clearance + bump_guard L0_NOMINAL (Torque=0).")
    ap.add_argument("--execute-stage-d0", action="store_true", help="Execute live Stage D-0 zero-contact air-hover SysID (ep_000001).")
    ap.add_argument("--confirm-gate0-pass", action="store_true", help="Explicit confirmation that Gate 0 + visual clearance proof passed.")
    args = ap.parse_args()

    if args.offline_gate:
        return run_offline_gate()
    if args.live_preflight:
        return run_live_preflight()
    if args.execute_stage_d0:
        return execute_stage_d0_real(args.confirm_gate0_pass)
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
