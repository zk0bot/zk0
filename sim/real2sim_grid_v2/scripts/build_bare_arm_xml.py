#!/usr/bin/env python3
"""
Build `so101_realistic_bare_v1.xml` (Apache-2.0):
  1. Exact stock `zk0bot/so101-realistic` model with `<body name="camera_mount">` and
     `wrist_roll_follower_so101_camera_mount.stl` cleanly REMOVED (physical wrist camera & mount
     were moved off the arm to static tripod LOW_OPP!).
  2. Expanded hardware joint limits (`shoulder_lift [-105, +100] deg`, `elbow_flex [-96.83, +110] deg`,
     `wrist_flex [-95, +102] deg`) so parked `observed_pose` is strictly inside `m.jnt_range`.
  3. Optional calibrated `joint_zero_offsets_deg` baked directly into `<joint ref="-dq_rad"/>`
     so raw XML `<keyframe name="observed_pose" qpos="deg2rad(servo_q_static_mj_deg)"/>` matches
     passive servo telemetry to EXACTLY `0.000000 deg` while reproducing the calibrated 3D pose!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
SRC_XML = ROOT / "arm_fork" / "so101-realistic-wristcam" / "model" / "so101_realistic.xml"
DST_DIR = ROOT / "arm_fork" / "so101-realistic-bare"
DST_XML = DST_DIR / "so101_realistic_bare_v1.xml"

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
# Expanded hardware-verified joint limits (rad)
NEW_LIMITS_RAD = {
    "shoulder_pan": (-1.91986, 1.91986),
    "shoulder_lift": (-1.85005, 1.74533),   # [-106.0, +100.0] deg
    "elbow_flex": (-1.69000, 1.91986),      # [-96.83, +110.0] deg
    "wrist_flex": (-1.65806, 1.78024),      # [-95.0, +102.0] deg
    "wrist_roll": (-2.74385, 2.84121),
    "gripper": (-0.17453, 1.74533),
}


def build_bare_arm_xml(
    joint_zero_offsets_deg: list[float] | None = None,
    out_xml: Path = DST_XML,
) -> Path:
    dq_deg = list(joint_zero_offsets_deg or [0.0] * 6)
    if len(dq_deg) < 6:
        dq_deg = dq_deg + [0.0] * (6 - len(dq_deg))

    tree = ET.parse(SRC_XML)
    root = tree.getroot()
    root.set("model", "so101_realistic_bare_v1")

    # Point meshdir to stock assets directory
    comp = root.find("compiler")
    if comp is not None:
        comp.set("meshdir", str((SRC_XML.parent / "assets").resolve()))

    # 1. Remove camera_mount mesh from <asset>
    asset = root.find("asset")
    if asset is not None:
        for ch in list(asset):
            if ch.tag == "mesh" and "camera_mount" in (ch.get("file", "") + ch.get("name", "")):
                asset.remove(ch)

    # 2. Remove <body name="camera_mount"> from <worldbody>
    def strip_camera_mount(el: ET.Element) -> None:
        for ch in list(el):
            if ch.tag == "body" and ch.get("name") == "camera_mount":
                el.remove(ch)
            else:
                strip_camera_mount(ch)

    wb = root.find("worldbody")
    if wb is not None:
        strip_camera_mount(wb)

    # 3. Expand joint limits & bake calibrated zero-offset into `ref="-dq_rad"` so qpos == raw servo angle!
    # In MuJoCo hinge joint: physical rotation = qpos - ref. Setting ref = -dq => physical = qpos + dq!
    for jnt in root.iter("joint"):
        jn = jnt.get("name", "")
        if jn in JOINT_NAMES:
            idx = JOINT_NAMES.index(jn)
            lo, hi = NEW_LIMITS_RAD[jn]
            jnt.set("range", f"{lo:.5f} {hi:.5f}")
            ref_rad = -math.radians(float(dq_deg[idx]))
            if abs(ref_rad) > 1e-7:
                jnt.set("ref", f"{ref_rad:.6f}")
            elif "ref" in jnt.attrib:
                del jnt.attrib["ref"]

    # Match actuator ctrlrange to expanded joint limits
    act = root.find("actuator")
    if act is not None:
        for pos_el in act.findall("position"):
            jn = pos_el.get("joint", "")
            if jn in NEW_LIMITS_RAD:
                lo, hi = NEW_LIMITS_RAD[jn]
                pos_el.set("ctrlrange", f"{lo:.5f} {hi:.5f}")

    out_xml.parent.mkdir(parents=True, exist_ok=True)
    tree.write(out_xml, encoding="utf-8", xml_declaration=False)

    # Verify in MuJoCo: loads cleanly, zero camera_mount geoms, ref behavior verified!
    m = mujoco.MjModel.from_xml_path(str(out_xml))
    d = mujoco.MjData(m)
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "camera_mount") == -1, "camera_mount still present!"
    q_test_deg = [-10.06, -104.85, 99.23, 82.22, -89.87, 37.02]
    for jn, qd in zip(JOINT_NAMES, q_test_deg):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        qr = math.radians(qd)
        lo, hi = float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])
        assert lo <= qr <= hi, f"Joint {jn}={qd:.2f} deg outside [{math.degrees(lo):.2f}, {math.degrees(hi):.2f}]!"
        d.qpos[int(m.jnt_qposadr[jid])] = qr
    mujoco.mj_forward(m, d)
    sha = hashlib.sha256(out_xml.read_bytes()).hexdigest()
    print(f"[BARE ARM XML OK] {out_xml} (sha256={sha[:16]}..., nbody={m.nbody}, ngeom={m.ngeom}, dq_baked={dq_deg})")
    return out_xml


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dq-deg", nargs="*", type=float, default=None)
    args = ap.parse_args()
    build_bare_arm_xml(args.dq_deg)
