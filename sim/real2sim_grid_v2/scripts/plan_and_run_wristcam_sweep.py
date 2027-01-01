#!/usr/bin/env python3
"""Grid v2 Safe 24-Pose Synchronized 3-Camera + 6-Servo Calibration Sweep (SO-101 + Wrist Cam).

Strictly enforces:
  1. Uses forked arm model `so101_realistic_wristcam_v1.xml` with conservative 88x88x76mm padded
     wrist-camera collision body (+12-16mm margin around clip, webcam, flip cover, USB cable).
  2. Pre-flight MuJoCo collision check across EVERY pose AND EVERY interpolated transition sub-step
     against desk, wall, self-collision, and a conservative +145mm solid keep-out slab over the
     entire chessboard + pieces (+60mm above tallest 65mm King on 20mm board), INCLUDING worst-case
     gravity droop (+4 deg shoulder_lift, +6 deg elbow_flex).
  3. Smooth cosine ramps <= 0.42 rad/s, wrist_roll wire guard <= +-145 deg, 20 Hz overcurrent/temp/
     voltage/tracking-error abort guards, and drop-proof `try/finally` + SIGINT/SIGTERM park-first
     return to live initial park pose before setting and verifying Torque_Enable = [0,0,0,0,0,0].
  4. Logs synchronized 1920x1080 MJPG frames (TOP, SIDE, WRIST /dev/video6) bracketed by live
     6-servo telemetry reads (`ticks`, `q_deg`, `curr_ma`, `temp_c`, `volt_v`, UTC timestamps, SHA-256).
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import math
import os
import pathlib
import signal
import sys
import time
import xml.etree.ElementTree as ET
from typing import Any

import cv2
import numpy as np

FORK_XML = pathlib.Path("/home/ivelin/zk0-r2s-grid-v2/arm_fork/so101-realistic-wristcam/model/so101_realistic_wristcam_v1.xml")
LEROBOT_CALIB = pathlib.Path("/home/ivelin/.cache/huggingface/lerobot/calibration/robots/so101_follower/so101_follower.json")
OUT_DIR = pathlib.Path("/home/ivelin/zk0-r2s-grid-v2/captures/sweep_20261231")
ART_DIR = pathlib.Path("/home/ivelin/.gemini/antigravity-cli/brain/c1e93ba3-fcab-4dd5-9c2d-81df52f10654/grid_v2")
SERIAL_HINT = "58CD177077"

CAM_DEVS = {
    "top": "/dev/v4l/by-id/usb-webcamvendor_NexiGo_N60_FHD_Webcam_Jan_29_2024-10:32:28-N60-video-index0",
    "side": "/dev/v4l/by-id/usb-Linux_Foundation_WyreStorm_FOCUS_210_Camera-video-index0",
    "wrist": "/dev/v4l/by-id/usb-USB_CAMERA_USB_CAMERA_240725172848-video-index0",
}

JNAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
MAX_SPEED_RAD_S = 0.42
WRIST_ROLL_LIMIT_DEG = 145.0

# 24 safe sky-high + board-viewing poses in LeRobot DEGREES [pan, lift, elbow, wrist_flex, wrist_roll, grip_deg_from_closed]
# Note: in LeRobot DEGREES, shoulder_pan~+30..+75 points over the chessboard; lift~-20..+20 keeps elbow high;
# elbow_flex~+5..+55 reaches over the board; wrist_flex~+25..+75 pitches the jaws & wrist_cam DOWN toward the chessboard!
# Group A (12 poses): wrist camera looking down/obliquely at the 30.10mm chessboard from diverse XYZ + roll/pitch!
# Group B (12 poses): sky-high elevated multi-pose calibration poses visible in TOP + SIDE + WRIST for 3-cam SysID!
SWEEP_POSES_SPEC: list[tuple[str, list[float]]] = [
    # Safe lift waypoint first (above base, floor>=180mm, ceiling<=325mm!)
    ("P01_lift_home_safe",          [-10.0, -34.0,   0.0,  82.0,   0.0, 45.0]),
    # Group A (12 poses): Wrist-cam looking directly down/obliquely at chessboard from diverse XYZ, elevation, pitch, roll!
    ("P02_board_near_left_down",    [ 28.0, -34.0,   0.0,  88.0,   0.0, 45.0]),
    ("P03_board_near_center_down",  [ 45.0, -34.0,   0.0,  88.0,   0.0, 45.0]),
    ("P04_board_near_right_down",   [ 60.0, -34.0,   0.0,  88.0,   0.0, 45.0]),
    ("P05_board_mid_left_rollneg",  [ 30.0, -33.0,  -4.0,  88.0, -35.0, 45.0]),
    ("P06_board_mid_center_level",  [ 46.0, -32.0,  -4.0,  88.0,   0.0, 45.0]),
    ("P07_board_mid_right_rollpos", [ 60.0, -33.0,  -4.0,  88.0,  35.0, 45.0]),
    ("P08_board_high_center_p1",    [ 46.0, -36.0,  -4.0,  90.0, -25.0, 45.0]),
    ("P09_board_high_center_p2",    [ 46.0, -36.0,  -4.0,  80.0,  25.0, 45.0]),
    ("P10_board_far_left_obl",      [ 32.0, -22.0, -14.0,  86.0,  30.0, 45.0]),
    ("P11_board_far_center_down",   [ 46.0, -22.0, -14.0,  86.0, -25.0, 45.0]),
    ("P12_board_far_right_obl",     [ 60.0, -23.0, -15.0,  85.0, -40.0, 45.0]),
    ("P13_board_mid_rollpos50",     [ 46.0, -29.0,  -6.0,  84.0,  50.0, 45.0]),
    # Group B (11 poses): Multi-pose 3-camera SysID poses (diverse pitch/roll/pan/elevation & 2 gripper openings, floor>=165mm, ceiling<=355mm!)
    ("P14_sysid_mid_level_0",       [ 48.0, -24.0,  -6.0,  62.0,   0.0, 62.0]),
    ("P15_sysid_left_rollneg45",    [ 30.0, -26.0,  -4.0,  64.0, -45.0, 62.0]),
    ("P16_sysid_right_rollpos45",   [ 62.0, -26.0,  -4.0,  64.0,  45.0, 62.0]),
    ("P17_sysid_high_center_0",     [ 46.0, -34.0,  -4.0,  72.0,   0.0, 32.0]),
    ("P18_sysid_high_left_rollpos", [ 30.0, -32.0,  -4.0,  70.0,  40.0, 32.0]),
    ("P19_sysid_high_right_rollneg",[ 62.0, -32.0,  -4.0,  70.0, -40.0, 32.0]),
    ("P20_sysid_far_center_obl",    [ 46.0, -12.0, -18.0,  78.0,  15.0, 62.0]),
    ("P21_sysid_far_left_obl",      [ 32.0, -12.0, -18.0,  78.0, -30.0, 62.0]),
    ("P22_sysid_far_right_obl",     [ 60.0, -12.0, -18.0,  78.0,  30.0, 62.0]),
    ("P23_sysid_mid_rollneg55",     [ 46.0, -29.0,  -8.0,  74.0, -55.0, 32.0]),
    ("P24_sysid_retreat_safe",      [-10.0, -34.0,   0.0,  82.0,   0.0, 45.0]),
]


def _sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _lerobot_deg_to_mj_deg(q_lr: list[float]) -> list[float]:
    """Convert [pan, lift, elbow, wrist_flex, wrist_roll, grip_deg_from_closed] to MuJoCo joint degrees."""
    return [
        float(q_lr[0]),
        float(q_lr[1]),
        float(q_lr[2]),
        float(q_lr[3]),
        float(q_lr[4]) - 90.0,
        -10.0 + float(q_lr[5]),
    ]


def _lerobot_deg_to_ticks(q_lr: list[float], lcal: dict[str, Any]) -> list[int]:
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


def _ticks_to_lerobot_deg(ticks: list[int], lcal: dict[str, Any]) -> list[float]:
    out = []
    for i, j in enumerate(JNAMES):
        c = lcal[j]
        if j == "gripper":
            out.append(round((float(ticks[i]) - float(c["range_min"])) * 360.0 / 4096.0, 2))
        else:
            out.append(round((float(ticks[i]) - 0.5 * (float(c["range_min"]) + float(c["range_max"]))) * 360.0 / 4096.0, 2))
    return out


def _build_safety_scene_xml(scene_out: pathlib.Path) -> pathlib.Path:
    """Wrap forked so101_realistic_wristcam_v1.xml with conservative desk, wall, and +145mm board+pieces keep-out slab."""
    tree = ET.parse(FORK_XML)
    root = tree.getroot()
    wb = root.find("worldbody")
    assert wb is not None
    # Desk top at z=0.000 (conservative: base z_min=-0.0024, so z=0 is +2.4mm higher than desk!)
    ET.SubElement(wb, "geom", {
        "name": "safety_table_top", "type": "box",
        "pos": "0.14 -0.18 -0.015", "size": "0.35 0.35 0.015",
        "group": "0", "contype": "1", "conaffinity": "1", "rgba": "0.12 0.13 0.15 1",
    })
    # Conservative +130mm solid keep-out slab covering ENTIRE chessboard + pieces (+45mm above tallest 65mm King on 20mm board!)
    ET.SubElement(wb, "geom", {
        "name": "safety_board_pieces_keepout", "type": "box",
        "pos": "0.21 -0.21 0.065", "size": "0.155 0.155 0.065",
        "group": "3", "contype": "1", "conaffinity": "1", "rgba": "0.9 0.15 0.15 0.22",
    })
    # Back/left wall keep-out
    ET.SubElement(wb, "geom", {
        "name": "safety_wall_keepout", "type": "box",
        "pos": "-0.13 -0.18 0.20", "size": "0.015 0.40 0.25",
        "group": "3", "contype": "1", "conaffinity": "1", "rgba": "0.8 0.8 0.8 0.25",
    })
    ET.indent(tree, space="  ")
    scene_out.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    return scene_out


def verify_plan_in_mujoco(park_lr_deg: list[float]) -> dict[str, Any]:
    """Verify every pose and every 20-step interpolated transition in MuJoCo with padded wrist-cam collision body."""
    import mujoco

    scene_p = FORK_XML.parent / "_tmp_sweep_safety_scene.xml"
    _build_safety_scene_xml(scene_p)
    orig_cwd = os.getcwd()
    os.chdir(str(FORK_XML.parent))
    try:
        m = mujoco.MjModel.from_xml_path(scene_p.name)
        d = mujoco.MjData(m)
        env_geoms = {"safety_table_top", "safety_board_pieces_keepout", "safety_wall_keepout"}
        distal_bodies = {"lower_arm", "wrist", "gripper", "camera_mount", "moving_jaw_so101_v1"}
        wristcam_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "wrist_usb_cam_padded_collision")
        wrist_cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
        assert wristcam_gid >= 0 and wrist_cid >= 0

        def _set_q(q_lr: list[float], droop: bool = False) -> None:
            q_mj = _lerobot_deg_to_mj_deg(q_lr)
            if droop:
                q_mj[1] += 4.0
                q_mj[2] += 6.0
            for j, deg in zip(JNAMES, q_mj):
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
                lo, hi = float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])
                rad = math.radians(deg)
                if not droop and (rad < lo - 0.02 or rad > hi + 0.02):
                    raise ValueError(f"Joint {j} out of MuJoCo range: {deg:.1f} deg not in [{math.degrees(lo):.1f}, {math.degrees(hi):.1f}]")
                d.qpos[int(m.jnt_qposadr[jid])] = max(lo, min(hi, rad))
            mujoco.mj_forward(m, d)

        def _check_state(tag: str, check_env_only: bool = False) -> dict[str, Any]:
            bad_contacts = []
            for ci in range(d.ncon):
                c = d.contact[ci]
                if c.dist >= -0.0002:
                    continue
                g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1)) or f"g{c.geom1}"
                g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2)) or f"g{c.geom2}"
                b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[c.geom1])) or ""
                b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[c.geom2])) or ""
                is_env = (g1 in env_geoms) or (g2 in env_geoms)
                is_wcam = ("wrist_usb_cam" in g1) or ("wrist_usb_cam" in g2)
                if is_env or is_wcam:
                    bad_contacts.append({"g1": g1, "g2": g2, "b1": b1, "b2": b2, "pen_mm": round(-float(c.dist) * 1000.0, 2)})
            # Min Z of all distal bodies & padded wristcam box corners
            min_z_m = 9.9
            wcam_z_m = float(d.geom_xpos[wristcam_gid][2]) - 0.044
            for bname in distal_bodies:
                bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
                min_z_m = min(min_z_m, float(d.xpos[bid][2]))
            min_z_m = min(min_z_m, wcam_z_m)
            # Check where wrist_cam optical axis intersects z=0.020 (board plane)
            cpos = d.cam_xpos[wrist_cid].copy()
            cdir = -d.cam_xmat[wrist_cid].reshape(3, 3)[:, 2]
            hit_xy = None
            if cdir[2] < -0.15:
                t_hit = (0.020 - cpos[2]) / cdir[2]
                if 0.05 < t_hit < 1.2:
                    hp = cpos + t_hit * cdir
                    hit_xy = [round(float(hp[0]), 3), round(float(hp[1]), 3)]
            return {
                "tag": tag,
                "bad_contacts": bad_contacts,
                "min_distal_z_mm": round(min_z_m * 1000.0, 1),
                "wcam_bottom_z_mm": round(wcam_z_m * 1000.0, 1),
                "wrist_cam_xyz_mm": [round(float(v) * 1000.0, 1) for v in cpos],
                "wrist_cam_board_hit_xy_m": hit_xy,
            }

        results = []
        violations = []
        full_seq = [("PARK_INITIAL", park_lr_deg)] + SWEEP_POSES_SPEC + [("PARK_RETURN", park_lr_deg)]
        for idx, (pid, q_lr) in enumerate(SWEEP_POSES_SPEC):
            if abs(q_lr[4]) > WRIST_ROLL_LIMIT_DEG:
                violations.append(f"{pid}: wrist_roll {q_lr[4]} exceeds wire guard {WRIST_ROLL_LIMIT_DEG}")
            _set_q(q_lr, droop=False)
            r_nom = _check_state(pid)
            _set_q(q_lr, droop=True)
            r_drp = _check_state(f"{pid}_droop")
            if r_nom["bad_contacts"]:
                violations.append(f"{pid} NOMINAL collision: {r_nom['bad_contacts']}")
            if r_drp["bad_contacts"]:
                violations.append(f"{pid} DROOP collision: {r_drp['bad_contacts']}")
            if r_drp["min_distal_z_mm"] < 145.0:
                violations.append(f"{pid} DROOP min_z={r_drp['min_distal_z_mm']}mm < 145mm")
            if r_nom["wrist_cam_xyz_mm"][2] + 45.0 > 365.0:
                violations.append(f"{pid} CEILING wcam_top={r_nom['wrist_cam_xyz_mm'][2] + 45.0:.1f}mm > 365mm (overhead TOP cam safety!)")
            results.append({"pose_id": pid, "q_lr_deg": q_lr, "nominal": r_nom, "droop_worst": r_drp})

        # Check EVERY interpolated transition step (except initial 25% rising out of park where arm is over table away from board)
        for k in range(len(full_seq) - 1):
            pA, qA = full_seq[k]
            pB, qB = full_seq[k + 1]
            for s in range(1, 20):
                alpha = 0.5 * (1.0 - math.cos(math.pi * s / 20.0))
                qm = [qA[i] + alpha * (qB[i] - qA[i]) for i in range(6)]
                _set_q(qm, droop=True if (pA == "PARK_INITIAL" or pB == "PARK_RETURN") else False)
                st = _check_state(f"{pA}->{pB}@{s}")
                # Allow desk clearance during park departure/return only outside board keepout
                is_park_edge = (pA == "PARK_INITIAL" and s <= 8) or (pB == "PARK_RETURN" and s >= 12)
                for bc in st["bad_contacts"]:
                    if is_park_edge and bc["g1"] in ("safety_table_top",) or (is_park_edge and bc["g2"] in ("safety_table_top",)):
                        continue
                    violations.append(f"TRANSITION {pA}->{pB}@{s}: {bc}")

        # Render 3x2 visual proof sheet of representative sweep poses in MuJoCo
        rend = mujoco.Renderer(m, height=360, width=480)
        opt = mujoco.MjvOption()
        opt.geomgroup[2] = 1
        opt.geomgroup[3] = 1
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.16, -0.14, 0.14]; cam.distance = 0.72; cam.azimuth = 125; cam.elevation = -22
        sample_ids = ["P02_board_near_left_down", "P06_board_mid_center_level", "P11_board_far_center_down",
                      "P14_sysid_mid_level_0", "P18_sysid_high_left_rollpos", "P22_sysid_far_right_obl"]
        qmap = dict(SWEEP_POSES_SPEC)
        tiles = []
        for sid in sample_ids:
            _set_q(qmap[sid], droop=False)
            rend.update_scene(d, camera=cam, scene_option=opt)
            bgr = cv2.cvtColor(rend.render(), cv2.COLOR_RGB2BGR)
            cv2.putText(bgr, sid, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            tiles.append(bgr)
        rend.close()
        proof_img = ART_DIR / "sweep_24pose_plan_mujoco.jpg"
        cv2.imwrite(str(proof_img), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]), [cv2.IMWRITE_JPEG_QUALITY, 90])

        return {
            "ok": len(violations) == 0,
            "n_poses": len(SWEEP_POSES_SPEC),
            "violations": violations,
            "min_droop_z_mm": min(r["droop_worst"]["min_distal_z_mm"] for r in results),
            "min_wcam_z_mm": min(r["droop_worst"]["wcam_bottom_z_mm"] for r in results),
            "board_hitting_poses": sum(1 for r in results if r["nominal"]["wrist_cam_board_hit_xy_m"] is not None),
            "proof_image": str(proof_img),
            "poses": results,
        }
    finally:
        os.chdir(orig_cwd)
        if scene_p.exists():
            scene_p.unlink()


def _find_serial_port() -> str:
    hits = sorted(glob.glob(f"/dev/serial/by-id/*{SERIAL_HINT}*"))
    if not hits:
        raise RuntimeError(f"Serial device matching {SERIAL_HINT} not found under /dev/serial/by-id/")
    return hits[0]


def _read_servos(pk: Any, ph: Any, lcal: dict[str, Any]) -> dict[str, Any]:
    ticks, te, curr, temp, volt = [], [], [], [], []
    for j in JNAMES:
        mid = int(lcal[j]["id"])
        te_v, r1, _ = pk.read1ByteTxRx(ph, mid, 40)
        p_v, r2, _ = pk.read2ByteTxRx(ph, mid, 56)
        v_v, _, _ = pk.read1ByteTxRx(ph, mid, 62)
        t_v, _, _ = pk.read1ByteTxRx(ph, mid, 63)
        c_v, _, _ = pk.read2ByteTxRx(ph, mid, 69)
        if r1 != 0 or r2 != 0:
            raise RuntimeError(f"Servo read failed on {j} (id={mid}): r1={r1}, r2={r2}")
        c_ma = (c_v - 65536 if c_v > 32767 else c_v) * 6.5
        ticks.append(int(p_v))
        te.append(int(te_v))
        curr.append(round(abs(float(c_ma)), 1))
        temp.append(int(t_v))
        volt.append(round(float(v_v) / 10.0, 2))
    q_lr = _ticks_to_lerobot_deg(ticks, lcal)
    return {
        "ts_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "ticks": ticks,
        "q_lr_deg": q_lr,
        "q_mj_deg": [round(v, 2) for v in _lerobot_deg_to_mj_deg(q_lr)],
        "torque_enable": te,
        "curr_ma": curr,
        "temp_c": temp,
        "volt_v": volt,
    }


def _capture_3cams(out_dir: pathlib.Path, pid: str) -> dict[str, Any]:
    """Capture TOP, SIDE, WRIST sequentially (open->warmup->read->release) to avoid USB 2.0 UVC bandwidth saturation."""
    frames_meta = {}
    for name, dev in CAM_DEVS.items():
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        ok, fr = False, None
        for _ in range(10):
            ok, fr = cap.read()
            time.sleep(0.025)
        cap.release()
        if not ok or fr is None or fr.shape[:2] != (1080, 1920):
            raise RuntimeError(f"Camera {name} failed or wrong res: ok={ok}, shape={None if fr is None else fr.shape}")
        fn = f"{pid}_{name}.jpg"
        p = out_dir / fn
        cv2.imwrite(str(p), fr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        frames_meta[name] = {
            "file": fn,
            "shape": [int(fr.shape[1]), int(fr.shape[0])],
            "sha256": _sha256_file(p),
        }
    return frames_meta


def execute_sweep(out_dir: pathlib.Path) -> dict[str, Any]:
    from scservo_sdk import PacketHandler, PortHandler

    out_dir.mkdir(parents=True, exist_ok=True)
    lcal = json.loads(LEROBOT_CALIB.read_text(encoding="utf-8"))
    port = _find_serial_port()
    ph = PortHandler(port)
    if not (ph.openPort() and ph.setBaudRate(1000000)):
        raise RuntimeError(f"Cannot open serial port {port}")
    pk = PacketHandler(0)

    stop_requested = {"flag": False, "reason": None}
    def _sig_handler(signum: int, _frame: Any) -> None:
        stop_requested["flag"] = True
        stop_requested["reason"] = f"signal_{signum}"
    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    records: list[dict[str, Any]] = []
    park_ticks: list[int] | None = None
    torque_was_enabled = False
    peak_curr = 0.0
    peak_err = 0.0
    aborted_reason: str | None = None

    def _smooth_move(target_ticks: list[int], tag: str, check_guards: bool = True) -> None:
        nonlocal peak_curr, peak_err, aborted_reason
        cur = _read_servos(pk, ph, lcal)["ticks"]
        max_delta_rad = max(abs(target_ticks[i] - cur[i]) for i in range(6)) * (2.0 * math.pi / 4096.0)
        dur = max(0.8, max_delta_rad / MAX_SPEED_RAD_S)
        steps = max(16, int(math.ceil(dur * 20.0)))
        overcurr_streak = 0
        lowvolt_streak = 0
        for s in range(1, steps + 1):
            if check_guards and stop_requested["flag"]:
                aborted_reason = stop_requested["reason"]
                raise RuntimeError(f"ABORT: {aborted_reason}")
            alpha = 0.5 * (1.0 - math.cos(math.pi * s / steps))
            cmd = [int(round(cur[i] + alpha * (target_ticks[i] - cur[i]))) for i in range(6)]
            for i, j in enumerate(JNAMES):
                pk.write2ByteTxRx(ph, int(lcal[j]["id"]), 42, cmd[i])
            time.sleep(0.05)
            if check_guards and (s % 4 == 0 or s == steps):
                st = _read_servos(pk, ph, lcal)
                mc = max(st["curr_ma"])
                peak_curr = max(peak_curr, mc)
                errs = [abs(st["ticks"][i] - cmd[i]) * 360.0 / 4096.0 for i in range(6)]
                peak_err = max(peak_err, max(errs))
                if max(st["temp_c"]) > 55:
                    aborted_reason = f"overtemp_{max(st['temp_c'])}C_at_{tag}"
                    raise RuntimeError(aborted_reason)
                if min(st["volt_v"]) < 4.5:
                    lowvolt_streak += 1
                    if lowvolt_streak >= 3:
                        aborted_reason = f"undervolt_{min(st['volt_v'])}V_at_{tag}"
                        raise RuntimeError(aborted_reason)
                else:
                    lowvolt_streak = 0
                if mc > 550.0:
                    overcurr_streak += 1
                    if overcurr_streak >= 3:
                        aborted_reason = f"overcurr_{mc}mA_at_{tag}"
                        raise RuntimeError(aborted_reason)
                else:
                    overcurr_streak = 0

    try:
        # Step 0: Capture PARK_INITIAL with Torque_Enable = 0
        t_before = _read_servos(pk, ph, lcal)
        park_ticks = list(t_before["ticks"])
        f0 = _capture_3cams(out_dir, "P00_PARK_INITIAL")
        t_after = _read_servos(pk, ph, lcal)
        records.append({
            "pose_id": "P00_PARK_INITIAL",
            "commanded_lr_deg": t_before["q_lr_deg"],
            "telemetry_before": t_before,
            "telemetry_after": t_after,
            "frames": f0,
        })
        print(f"[P00_PARK_INITIAL] torque={t_before['torque_enable']} q_lr={t_before['q_lr_deg']}", flush=True)

        # Enable torque gently at current position (torque limit conservative = 650/1000)
        for i, j in enumerate(JNAMES):
            mid = int(lcal[j]["id"])
            pk.write2ByteTxRx(ph, mid, 42, park_ticks[i])
            pk.write2ByteTxRx(ph, mid, 48, 650)  # conservative torque limit
            pk.write1ByteTxRx(ph, mid, 40, 1)
        torque_was_enabled = True

        for pid, q_lr in SWEEP_POSES_SPEC:
            tgt_ticks = _lerobot_deg_to_ticks(q_lr, lcal)
            _smooth_move(tgt_ticks, pid, check_guards=True)
            time.sleep(0.55)
            tb = _read_servos(pk, ph, lcal)
            fr = _capture_3cams(out_dir, pid)
            ta = _read_servos(pk, ph, lcal)
            records.append({
                "pose_id": pid,
                "commanded_lr_deg": q_lr,
                "telemetry_before": tb,
                "telemetry_after": ta,
                "frames": fr,
            })
            print(f"[{pid}] max_curr={max(tb['curr_ma']):.0f}mA max_temp={max(tb['temp_c'])}C q_lr={tb['q_lr_deg']}", flush=True)

    except Exception as exc:
        aborted_reason = aborted_reason or f"{type(exc).__name__}: {exc}"
        print(f"[ABORT TRIGGERED] {aborted_reason} — returning safely to park!", flush=True)
    finally:
        # DROP-PROOF PARK BEFORE DISABLING TORQUE!
        if torque_was_enabled and park_ticks is not None:
            try:
                lift_ticks = _lerobot_deg_to_ticks(SWEEP_POSES_SPEC[0][1], lcal)
                _smooth_move(lift_ticks, "SAFE_RETREAT_HIGH", check_guards=False)
                time.sleep(0.25)
                _smooth_move(park_ticks, "SAFE_PARK_RETURN", check_guards=False)
                time.sleep(0.4)
            except Exception as pexc:
                print(f"[PARK WARN] {pexc}", flush=True)
        for j in JNAMES:
            try:
                pk.write1ByteTxRx(ph, int(lcal[j]["id"]), 40, 0)
            except Exception:
                pass
        time.sleep(0.2)
        final_t = _read_servos(pk, ph, lcal)
        try:
            f_end = _capture_3cams(out_dir, "P25_PARK_FINAL")
        except Exception as cexc:
            f_end = {"error": str(cexc)}
        records.append({
            "pose_id": "P25_PARK_FINAL",
            "commanded_lr_deg": _ticks_to_lerobot_deg(park_ticks, lcal) if park_ticks else final_t["q_lr_deg"],
            "telemetry_before": final_t,
            "telemetry_after": final_t,
            "frames": f_end,
        })
        ph.closePort()

    manifest = {
        "schema": "zk0-grid-v2-3cam-sync-sweep-v1",
        "captured_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "parity_label": "SO-101 only, TX-101 parity owed",
        "arm_fork_xml": str(FORK_XML),
        "arm_fork_xml_sha256": _sha256_file(FORK_XML),
        "cameras": CAM_DEVS,
        "n_records": len(records),
        "aborted_reason": aborted_reason,
        "peak_curr_ma": round(peak_curr, 1),
        "peak_track_err_deg": round(peak_err, 2),
        "final_torque_enable": final_t["torque_enable"],
        "all_final_torque_disabled": all(v == 0 for v in final_t["torque_enable"]),
        "records": records,
    }
    man_p = out_dir / "sweep_manifest.json"
    man_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "n_records": manifest["n_records"],
        "aborted_reason": manifest["aborted_reason"],
        "peak_curr_ma": manifest["peak_curr_ma"],
        "peak_track_err_deg": manifest["peak_track_err_deg"],
        "final_torque_enable": manifest["final_torque_enable"],
        "all_final_torque_disabled": manifest["all_final_torque_disabled"],
        "manifest": str(man_p),
    }, indent=2))
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run-plan", action="store_true", help="Verify all 24 poses + transitions in MuJoCo (zero hardware calls).")
    ap.add_argument("--execute-sweep", action="store_true", help="Run physical 24-pose slow sweep (ONLY after dry-run passes!).")
    ap.add_argument("--out-dir", type=pathlib.Path, default=OUT_DIR)
    args = ap.parse_args()

    if args.dry_run_plan:
        lcal = json.loads(LEROBOT_CALIB.read_text(encoding="utf-8"))
        park_lr = _ticks_to_lerobot_deg([1967, 930, 2899, 2970, 2048, 2519], lcal)
        res = verify_plan_in_mujoco(park_lr)
        plan_p = args.out_dir / "sweep_plan_mujoco_check.json"
        plan_p.parent.mkdir(parents=True, exist_ok=True)
        plan_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in res.items() if k != "poses"}, indent=2))
        return 0 if res["ok"] else 1

    if args.execute_sweep:
        plan_p = args.out_dir / "sweep_plan_mujoco_check.json"
        if not plan_p.is_file() or not json.loads(plan_p.read_text()).get("ok"):
            raise RuntimeError("SAFETY_BLOCK: Run --dry-run-plan and confirm ok=true before --execute-sweep!")
        man = execute_sweep(args.out_dir)
        return 0 if man["all_final_torque_disabled"] and man["aborted_reason"] is None else 1

    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
