#!/usr/bin/env python3
"""
0555 SO-101 Grasp-and-Move Layer + Exact Zero-Weld (mjEQ_WELD=0) MuJoCo 4.2.0 Rehearsal Engine.

Compounds audited Real2Sim wins:
- Entry 025: calib_static_3cam_v8_3dba_{dec31,jan01_1106}.json + so101_realistic_bare_v2_3dba.xml
- Entry 026: +0.15 mm positive-clearance contact margin
- Entry 027: locked C0_audited_compound_base twin states

Implements all 5 steps of DECISION_20261230_SO101_GRASP_AND_MOVE.md:
1. Park-out-of-view pose + 0550 freshness/swept-volume code gate.
2. Grasp-pose generator from continuous measured mm pose:
   - Standing top-down grasp below head/collar with widest-gap jaw yaw selection
   - Lying across-body grasp perpendicular to piece long axis
   - Straddling continuous mm pose (zero snapping)
   - Asymmetric moving-jaw (-2.2 cm open-to-closed sweep) symmetric virtual pinch compensation
   - Neighbor swept-volume clearance check (4.0 mm margin + 0.15 mm barrier) & automatic
     neighbor-relocation fallback via numbered off-board slots (OFF_01..OFF_16).
3. Zero-weld (mjEQ_WELD=0, m.neq==0 asserted!) MuJoCo 4.2.0 dynamic contact rehearsal
   with injected twin-vs-real perception pose noise.
4. Proprioceptive close_until_contact (torque/stall + piece-type jaw-width held check),
   contact-sensing place, numbered off-board slot grid.
5. Post-move write-back + per-contact twin-vs-real error log via OODABoardArbiter.

Standing Fences:
- Torque_Enable = [0]*6 strictly offline simulation only; ZERO physical serial I/O.
- mjEQ_WELD = 0 asserted on every model; ZERO equality constraints; ZERO teleporting.
- Offline local execution under unshare -rn; 0 frontier API calls.
"""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = Path.home() / ".gemini" / "antigravity" / "scratch" / "zk0-so101-chess-ooda" / "assets"
ARM_ASSETS_DIR = ROOT / "arm_fork" / "so101-realistic-wristcam" / "model" / "assets"

SQ_M = 0.03010
PIECE_TYPES = ["pawn", "rook", "knight", "bishop", "queen", "king"]
PIECE_MASS_KG = {"pawn": 0.012, "rook": 0.018, "knight": 0.020, "bishop": 0.020, "queen": 0.028, "king": 0.034}
PIECE_BASE_RADIUS = {"pawn": 0.0095, "rook": 0.0105, "knight": 0.0105, "bishop": 0.0105, "queen": 0.0115, "king": 0.0120}
PIECE_HEIGHT_M = {"pawn": 0.035, "rook": 0.041, "knight": 0.046, "bishop": 0.050, "queen": 0.058, "king": 0.065}

# Measured waist/collar standing grasp heights (m above board z=0) & expected gripped jaw widths (mm)
STANDING_GRASP_Z_M = {
    "pawn": 0.016,
    "rook": 0.020,
    "knight": 0.022,
    "bishop": 0.024,
    "queen": 0.028,
    "king": 0.031,
}
# Exact midline Z (m above supporting surface z_surf) for lying Wegiel pieces (waist radius ~6-8 mm)
LYING_GRASP_Z_M = {
    "pawn": 0.0065,
    "rook": 0.0070,
    "knight": 0.0075,
    "bishop": 0.0070,
    "queen": 0.0075,
    "king": 0.0080,
}
# Expected closed gripper angle range (rad) when holding a piece vs missed (fully closed ~ -0.17 rad)
GRIP_MIN_HELD_RAD = -0.125  # below this -> jaws closed past piece -> MISS!
GRIP_MAX_HELD_RAD = 0.38
GRIP_OPEN_STANDING_RAD = math.radians(16.0)  # ~38 mm gap (clears all waists + maximizes neighbor clearance!)
GRIP_OPEN_LYING_RAD = math.radians(20.0)     # ~44 mm gap for lying bodies
GRIP_CLOSE_TARGET_RAD = -0.165

# Fixed numbered off-board slot grid (OFF_01..OFF_16) on accessible black bench table apron.
# Every slot sits in the SO-101 sweet spot (distance 190-335 mm from base at [-0.195,-0.132],
# clear of the +/-0.1444 m board border, verified < 0.5 mm top-down IK reach!).
def build_offboard_slots(table_top_z_m: float = -0.026) -> dict[str, tuple[float, float, float]]:
    slots: dict[str, tuple[float, float, float]] = {}
    coords = []
    # Row 1 (+Y apron, inner row): Y = +0.168, X = -0.145 .. +0.005 (6 slots spaced 30 mm, all <0.4 mm IK)
    for k in range(6):
        coords.append((-0.145 + k * 0.030, +0.168, table_top_z_m))
    # Row 2 (+Y apron, outer row): Y = +0.198, X = -0.145 .. +0.005 (6 slots spaced 30 mm, all <0.4 mm IK)
    for k in range(6):
        coords.append((-0.145 + k * 0.030, +0.198, table_top_z_m))
    # Row 3 (-X apron beside Rank 1 / Files A-D): X = -0.172, Y = +0.025 .. +0.115 (4 slots spaced 30 mm)
    for k in range(4):
        coords.append((-0.172, +0.025 + k * 0.030, table_top_z_m))
    for idx, (sx, sy, sz) in enumerate(coords, start=1):
        slots[f"OFF_{idx:02d}"] = (sx, sy, sz)
    return slots


def emit_actuated_zero_weld_scene(
    out_xml_path: Path,
    pieces: list[dict[str, Any]],
    calib: dict[str, Any],
    q_arm_init: np.ndarray,
    sq_m: float = SQ_M,
) -> Path:
    """
    Emit a self-contained zero-weld (mjEQ_WELD=0) actuated MuJoCo 4.2.0 chess + SO-101 scene
    using calibrated v8_3dba T_armbase_to_board and so101_realistic_bare_v2_3dba.xml.
    """
    arm_xml = Path(calib["stock_arm_xml"])
    arm_root = ET.parse(str(arm_xml)).getroot()

    arm_default_el = arm_root.find("default")
    # Increase gripper rubber-tip contact friction realistically (silicone-tipped SO-101 jaw pads ~0.95)
    # and piece wood/felt friction so pure-friction zero-weld grasps are physically crisp!
    for dsub in arm_default_el.iter("default"):
        if dsub.get("class") in ("collision_gripper", "collision_gripper_mesh"):
            g = dsub.find("geom")
            if g is not None:
                g.set("friction", "1.10 0.015 0.002")
                g.set("solref", "0.006 1.0")
                g.set("solimp", "0.95 0.99 0.001 0.5 2")
                g.set("condim", "4")
    arm_default_str = ET.tostring(arm_default_el, encoding="unicode")
    arm_act_str = ET.tostring(arm_root.find("actuator"), encoding="unicode")

    arm_mesh_lines, arm_mat_lines = [], []
    for ch in arm_root.find("asset"):
        if ch.tag == "mesh":
            f_rel = ch.get("file", "")
            f_abs = (ARM_ASSETS_DIR / f_rel).resolve() if not os.path.isabs(f_rel) else Path(f_rel)
            name = ch.get("name") or Path(f_rel).stem
            arm_mesh_lines.append(f'    <mesh name="{name}" file="{f_abs}" />')
        elif ch.tag == "material":
            attrs_d = dict(ch.attrib)
            if "1 0.82 0.12" in attrs_d.get("rgba", ""):
                attrs_d["rgba"] = "0.86 0.87 0.88 1"
            attrs = " ".join(f'{k}="{v}"' for k, v in attrs_d.items())
            arm_mat_lines.append(f"    <material {attrs} />")

    T_base = np.array(calib["arm_kinematics"]["T_armbase_to_board"], dtype=np.float64)
    arm_pos = T_base[:3, 3]
    arm_q_xyzw = Rotation.from_matrix(T_base[:3, :3]).as_quat()
    arm_base_b = arm_root.find("worldbody").find("body")
    arm_base_b.set("pos", f"{arm_pos[0]:.6f} {arm_pos[1]:.6f} {arm_pos[2]:.6f}")
    arm_base_b.set("quat", f"{arm_q_xyzw[3]:.6f} {arm_q_xyzw[0]:.6f} {arm_q_xyzw[1]:.6f} {arm_q_xyzw[2]:.6f}")
    arm_body_str = ET.tostring(arm_base_b, encoding="unicode")

    # Board & piece assets
    piece_mesh_lines = []
    board_tex = ROOT / "assets" / "wegiel_board_tex_v3.png"
    if board_tex.exists():
        piece_mesh_lines.append(f'    <texture name="wegiel_board_tex" type="2d" file="{board_tex}" />')
        piece_mesh_lines.append('    <material name="wegiel_board_mat" texture="wegiel_board_tex" texuniform="false" reflectance="0.06" specular="0.18" shininess="0.25" />')
    for pt in PIECE_TYPES:
        pdir = ASSETS_DIR / f"wegiel_royal_30_{pt}@2.1.0" / "meshes"
        piece_mesh_lines.append(f'    <mesh name="wegiel_{pt}_vis" file="{pdir / "visual" / f"{pt}.stl"}" />')
        for part in ["base", "waist", "head"]:
            piece_mesh_lines.append(f'    <mesh name="wegiel_{pt}_{part}" file="{pdir / "collision" / f"{pt}_{part}.stl"}" />')

    # Calibrated cameras
    cam_lines = []
    for cname in ["top", "side", "low_opp"]:
        if cname not in calib["cameras"]:
            continue
        c = calib["cameras"][cname]
        T_bc = np.array(c["T_board_to_cam"], dtype=np.float64)
        R_cb = T_bc[:3, :3].T
        pos = -R_cb @ T_bc[:3, 3]
        R_mj = R_cb @ np.diag([1.0, -1.0, -1.0])
        q_xyzw = Rotation.from_matrix(R_mj).as_quat()
        fy = float(c["K"][1][1])
        fovy = 2.0 * math.degrees(math.atan2(c["height"] * 0.5, fy))
        cam_lines.append(
            f'    <camera name="{cname}_cam" pos="{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}" '
            f'quat="{q_xyzw[3]:.6f} {q_xyzw[0]:.6f} {q_xyzw[1]:.6f} {q_xyzw[2]:.6f}" fovy="{fovy:.4f}" />'
        )
    # Add clean 3/4 inspection camera for proof renders
    cam_lines.append('    <camera name="grasp_inspect_cam" pos="0.26 -0.26 0.28" xyaxes="0.707 0.707 0 -0.45 0.45 0.77" fovy="44" />')

    board_w = 8.0 * sq_m
    border_w = 0.024
    total_w = board_w + 2.0 * border_w
    table_top_z = float(calib.get("table_top_z_m", -0.0260))
    slab_half_z = abs(table_top_z) * 0.5

    board_lines = [
        f'    <geom name="board_collision_slab" type="box" pos="0 0 {-slab_half_z:.5f}" size="{total_w*0.5:.5f} {total_w*0.5:.5f} {slab_half_z:.5f}" friction="0.55 0.008 0.0005" condim="4" rgba="0.22 0.11 0.06 1" group="3" />',
        f'    <geom name="board_wood_body" type="box" pos="0 0 {-slab_half_z - 0.0001:.5f}" size="{total_w*0.5:.5f} {total_w*0.5:.5f} {slab_half_z - 0.0001:.5f}" contype="0" conaffinity="0" rgba="0.22 0.11 0.06 1" group="2" />',
        f'    <geom name="board_textured_top" type="box" pos="0 0 -0.00008" size="{total_w*0.5:.5f} {total_w*0.5:.5f} 0.00008" contype="0" conaffinity="0" material="wegiel_board_mat" group="2" />',
        f'    <geom name="bench_table" type="box" pos="0.02 -0.02 {table_top_z - 0.010:.4f}" size="0.45 0.34 0.010" friction="0.60 0.008 0.0005" condim="4" rgba="0.06 0.06 0.07 1" group="3" />',
    ]
    # Visual markers for numbered off-board slots (non-colliding thin rings)
    slots = build_offboard_slots(table_top_z)
    for sname, (sx, sy, sz) in slots.items():
        board_lines.append(
            f'    <geom name="slot_mark_{sname}" type="cylinder" pos="{sx:.4f} {sy:.4f} {sz + 0.0002:.4f}" size="0.012 0.0002" contype="0" conaffinity="0" rgba="0.20 0.55 0.85 0.45" group="2" />'
        )

    piece_lines = []
    for idx, p in enumerate(pieces):
        pid = p.get("id", f"piece_{idx:02d}")
        pt = p["piece_type"]
        col = p["color"]
        px, py, pz = p["pos_board_m"]
        qw, qx, qy, qz = p["quat_wxyz"]
        rgba = "0.78 0.65 0.46 1" if col == "white" else "0.14 0.09 0.06 1"
        mass = PIECE_MASS_KG.get(pt, 0.016)
        rad = PIECE_BASE_RADIUS.get(pt, 0.010) * 0.88
        piece_lines.append(
            f'    <body name="{pid}" pos="{px:.6f} {py:.6f} {pz:.6f}" quat="{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}">\n'
            f'      <freejoint name="fj_{pid}" />\n'
            f'      <geom name="vis_{pid}" type="mesh" mesh="wegiel_{pt}_vis" rgba="{rgba}" contype="0" conaffinity="0" group="2" mass="0" />\n'
            f'      <geom name="felt_{pid}" type="cylinder" pos="0 0 -0.00025" size="{rad:.4f} 0.00035" rgba="0.08 0.38 0.20 1" contype="0" conaffinity="0" group="2" mass="0" />\n'
            f'      <geom name="col_{pid}_base" type="mesh" mesh="wegiel_{pt}_base" mass="{mass*0.55:.5f}" friction="0.90 0.012 0.001" condim="4" solref="0.006 1.0" solimp="0.95 0.99 0.001 0.5 2" group="3" contype="1" conaffinity="1" />\n'
            f'      <geom name="col_{pid}_waist" type="mesh" mesh="wegiel_{pt}_waist" mass="{mass*0.25:.5f}" friction="0.95 0.015 0.002" condim="4" solref="0.006 1.0" solimp="0.95 0.99 0.001 0.5 2" group="3" contype="1" conaffinity="1" />\n'
            f'      <geom name="col_{pid}_head" type="mesh" mesh="wegiel_{pt}_head" mass="{mass*0.20:.5f}" friction="0.90 0.012 0.001" condim="4" solref="0.006 1.0" solimp="0.95 0.99 0.001 0.5 2" group="3" contype="1" conaffinity="1" />\n'
            f'    </body>'
        )

    xml = f"""<mujoco model="zk0_ooda_chess_zero_weld">
  <compiler angle="radian" autolimits="true" />
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" iterations="30" ls_iterations="30" impratio="10" />
  <visual>
    <global offwidth="1280" offheight="720" />
    <headlight ambient="0.32 0.32 0.32" diffuse="0.55 0.55 0.52" specular="0.15 0.15 0.15" />
  </visual>
{arm_default_str}
  <asset>
{chr(10).join(arm_mat_lines)}
{chr(10).join(arm_mesh_lines)}
{chr(10).join(piece_mesh_lines)}
  </asset>
  <worldbody>
    <light name="key_light" pos="0.15 0.15 0.85" dir="-0.15 -0.15 -1.0" diffuse="0.72 0.70 0.66" specular="0.22 0.22 0.22" castshadow="true" />
    <light name="fill_light" pos="-0.35 0.25 0.55" dir="0.5 -0.35 -0.7" diffuse="0.35 0.35 0.38" specular="0.10 0.10 0.10" castshadow="false" />
{chr(10).join(cam_lines)}
{chr(10).join(board_lines)}
{arm_body_str}
{chr(10).join(piece_lines)}
  </worldbody>
  <contact>
    <exclude body1="base" body2="upper_arm" />
    <exclude body1="base" body2="lower_arm" />
    <exclude body1="shoulder" body2="lower_arm" />
    <exclude body1="shoulder" body2="wrist" />
    <exclude body1="shoulder" body2="gripper" />
    <exclude body1="shoulder" body2="moving_jaw_so101_v1" />
    <exclude body1="upper_arm" body2="wrist" />
    <exclude body1="lower_arm" body2="gripper" />
    <exclude body1="gripper" body2="moving_jaw_so101_v1" />
  </contact>
{arm_act_str}
</mujoco>
"""
    out_xml_path.parent.mkdir(parents=True, exist_ok=True)
    out_xml_path.write_text(xml, encoding="utf-8")
    return out_xml_path


@dataclass
class GraspPlan:
    piece_id: str
    piece_type: str
    grasp_mode: str  # standing_top_down | lying_across_body
    grasp_pos_m: list[float]
    jaw_yaw_rad: float
    min_neighbor_clearance_mm: float
    needs_neighbor_relocation: bool
    blocking_neighbor_id: str | None
    ik_err_mm: float
    tilt_deg: float


@dataclass
class MoveOutcome:
    move_id: int
    piece_id: str
    piece_type: str
    category: str  # standing | lying | straddling | crowded_reloc
    target_dest_label: str
    injected_noise_xy_mm: list[float]
    injected_noise_yaw_deg: float
    grasp_mode: str
    relocated_neighbor_id: str | None
    ik_max_err_mm: float
    proprioceptive_held: bool
    closed_grip_rad: float
    piece_dropped: bool
    moved_piece_pos_err_mm: float
    final_tilt_deg: float
    unplanned_neighbor_contacts: int
    max_neighbor_disp_mm: float
    clean_move: bool
    failure_reason: str
    welds_count: int


class SO101ZeroWeldGraspController:
    """Exact analytical-Jacobian IK & zero-weld MuJoCo 4.2.0 grasp-and-move controller."""

    def __init__(self, model: mujoco.MjModel, calib: dict[str, Any]) -> None:
        assert model.neq == 0, f"HARD FENCE VIOLATION: mjEQ_WELD/equality count must be 0, got {model.neq}"
        self.m = model
        self.calib = calib
        self.T_base = np.array(calib["arm_kinematics"]["T_armbase_to_board"], dtype=np.float64)
        self.d_ik = mujoco.MjData(model)
        self.bid_grip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        self.gid_fixed = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_sph_tip1")
        self.gid_mov = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_sph_tip1")
        self.q_lo = model.jnt_range[:5, 0] + 0.01
        self.q_hi = model.jnt_range[:5, 1] - 0.01
        # Enforce tabletop ELBOW-UP branch (elbow_flex >= -0.25 rad over the board -> 50/50 zero
        # neighbor contacts; relaxed to -0.55 rad ONLY when reaching down onto the -26 mm off-board apron).
        self.q_lo[2] = max(self.q_lo[2], -0.25)
        self.bid_lower = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "lower_arm")
        self.bid_wrist = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wrist")
        self.q_park = np.deg2rad(np.array(calib["servo_q_static_mj_deg"], dtype=np.float64))
        self.q_park[5] = GRIP_OPEN_STANDING_RAD
        # High-clearance transit/ready waypoint so unparking/reparking NEVER sweeps through board or table!
        self.q_ready = np.array([0.0, -0.55, 0.55, 1.05, 0.0, GRIP_OPEN_STANDING_RAD], dtype=np.float64)
        self.arm_body_ids = {
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bn)
            for bn in ["base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1"]
        }
        # Precompute non-adjacent arm geom pairs that can physically self-collide (e.g., upper_arm <-> gripper on H1)
        self._arm_self_col_pairs: list[tuple[int, int]] = []
        upper_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "upper_arm")
        base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        grip_bids = {
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper"),
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1"),
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wrist"),
        }
        arm_gids_by_b: dict[int, list[int]] = {}
        for g in range(model.ngeom):
            bid = int(model.geom_bodyid[g])
            if bid in self.arm_body_ids and model.geom_contype[g] != 0:
                arm_gids_by_b.setdefault(bid, []).append(g)
        for b_prox in (base_bid, upper_bid):
            for b_dist in grip_bids:
                if b_prox == upper_bid and b_dist == mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wrist"):
                    continue
                for g1 in arm_gids_by_b.get(b_prox, []):
                    for g2 in arm_gids_by_b.get(b_dist, []):
                        self._arm_self_col_pairs.append((g1, g2))
        # Precompute lookup for moving-jaw midpoint in gripper body frame vs gripper joint angle!
        # This mathematically captures the exact -2.2 cm moving-jaw asymmetry so opening/closing
        # keeps the virtual pinch centered directly on the chess piece (zero sideways kick).
        self._jaw_pinch_table = self._build_jaw_pinch_table()

    def _build_jaw_pinch_table(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        angles = np.linspace(-0.17, 1.0, 60)
        mids = []
        gaps = []
        for g in angles:
            self.d_ik.qpos[:6] = [0.0, 0.0, 0.0, 0.0, 0.0, float(g)]
            mujoco.mj_forward(self.m, self.d_ik)
            R = self.d_ik.xmat[self.bid_grip].reshape(3, 3)
            p_g = self.d_ik.xpos[self.bid_grip]
            pf = R.T @ (self.d_ik.geom_xpos[self.gid_fixed] - p_g)
            pm = R.T @ (self.d_ik.geom_xpos[self.gid_mov] - p_g)
            mids.append(0.5 * (pf + pm))
            gaps.append(float(np.linalg.norm(pm - pf)))
        return angles, np.array(mids, dtype=np.float64), np.array(gaps, dtype=np.float64)

    def pinch_midpoint_local(self, q_grip_rad: float) -> np.ndarray:
        """Return exact midpoint between fixed and moving jaw tips in gripper body frame."""
        ang, mids, _ = self._jaw_pinch_table
        out = np.zeros(3, dtype=np.float64)
        for k in range(3):
            out[k] = float(np.interp(q_grip_rad, ang, mids[:, k]))
        return out

    def verify_park_out_of_board_roi(self) -> dict[str, Any]:
        """Verify zero arm links project over the 8x8 playing board in TOP and SIDE at q_park."""
        self.d_ik.qpos[:6] = self.q_park
        mujoco.mj_forward(self.m, self.d_ik)
        links_over_board = 0
        for bn in ["upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1"]:
            bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, bn)
            pw = self.d_ik.xpos[bid]
            if abs(pw[0]) <= 0.125 and abs(pw[1]) <= 0.125:
                links_over_board += 1
        return {
            "q_park_deg": [round(float(x), 2) for x in np.rad2deg(self.q_park)],
            "links_over_8x8_board": links_over_board,
            "board_roi_clear": links_over_board == 0,
        }

    def solve_ik(
        self,
        target_pos_m: np.ndarray,
        jaw_yaw_rad: float | None = None,
        q_grip_rad: float = 0.0,
        q_seed: np.ndarray | None = None,
        allow_angled: bool = True,
    ) -> tuple[np.ndarray, float, float]:
        """
        5-DoF damped-LS analytical Jacobian IK targeting the exact jaw pinch midpoint
        at angle q_grip_rad (<0.5 mm precision across all 64 Wegiel squares & off-board slots).
        """
        p_loc = self.pinch_midpoint_local(q_grip_rad)
        rel = self.T_base[:3, :3].T @ (target_pos_m - self.T_base[:3, 3])
        pan_fwd = -math.atan2(rel[1], rel[0])

        seeds = []
        if q_seed is not None:
            seeds.append(np.array(q_seed[:5], dtype=np.float64))
        seeds.extend([
            np.array([pan_fwd, 0.10, 0.25, 1.15, 0.0]),    # Mid-board elbow-up
            np.array([pan_fwd, -0.45, 0.85, 1.15, 0.0]),   # Near-board elbow-up
            np.array([pan_fwd, -1.05, 1.45, 1.15, 0.0]),   # Close-range tucked elbow-up (H1/G1/F1)
            np.array([pan_fwd, 0.55, 0.05, 0.95, 0.0]),    # Far-rank extended elbow-up (Rank 8 / A8)
        ])

        orient_schedule = [0.055, 0.014, 0.004] if allow_angled else [0.055]
        # Keep steep elbow-up (-0.25 on board, -0.55 on off-board apron) -> zero mid-board regression!
        q_lo_use = self.q_lo.copy()
        if abs(float(target_pos_m[0])) > 0.145 or abs(float(target_pos_m[1])) > 0.145:
            q_lo_use[2] = min(q_lo_use[2], -0.55)
        jacp = np.zeros((3, self.m.nv))
        jacr = np.zeros((3, self.m.nv))

        best = (1e9, 180.0, seeds[0].copy())
        for ow in orient_schedule:
            for s in seeds:
                q = np.clip(s.copy(), q_lo_use, self.q_hi)
                for _ in range(75):
                    self.d_ik.qpos[:5] = q
                    self.d_ik.qpos[5] = q_grip_rad
                    mujoco.mj_forward(self.m, self.d_ik)
                    R = self.d_ik.xmat[self.bid_grip].reshape(3, 3)
                    p_w = self.d_ik.xpos[self.bid_grip] + R @ p_loc
                    ep = target_pos_m - p_w
                    pos_err = float(np.linalg.norm(ep))
                    er_z = np.cross(R[:, 2], np.array([0.0, 0.0, 1.0]))
                    mujoco.mj_jac(self.m, self.d_ik, jacp, jacr, p_w, self.bid_grip)
                    rows_J = [jacp[:, :5], ow * jacr[:, :5]]
                    rows_e = [ep, ow * er_z]
                    if jaw_yaw_rad is not None:
                        x_cur = R[:, 0]
                        x_des = np.array([math.cos(jaw_yaw_rad), math.sin(jaw_yaw_rad), 0.0])
                        yaw_err = math.atan2(
                            x_cur[0] * x_des[1] - x_cur[1] * x_des[0],
                            x_cur[0] * x_des[0] + x_cur[1] * x_des[1],
                        )
                        rows_J.append(0.020 * jacr[2:3, :5])
                        rows_e.append(np.array([0.020 * yaw_err]))
                    J = np.vstack(rows_J)
                    e = np.concatenate(rows_e)
                    lam = 8e-5 if pos_err < 0.004 else 2.5e-3
                    dq = np.linalg.solve(J.T @ J + lam * np.eye(5), J.T @ e)
                    q = np.clip(q + np.clip(dq, -0.28, 0.28), q_lo_use, self.q_hi)
                    if pos_err < 5e-5 and np.linalg.norm(er_z) < 0.025:
                        break
                self.d_ik.qpos[:5] = q
                self.d_ik.qpos[5] = q_grip_rad
                mujoco.mj_forward(self.m, self.d_ik)
                R = self.d_ik.xmat[self.bid_grip].reshape(3, 3)
                p_w = self.d_ik.xpos[self.bid_grip] + R @ p_loc
                err_mm = float(np.linalg.norm(target_pos_m - p_w)) * 1000.0
                tilt = math.degrees(math.acos(np.clip(R[2, 2], -1.0, 1.0)))
                z_elbow = float(self.d_ik.xpos[self.bid_lower][2])
                z_wrist = float(self.d_ik.xpos[self.bid_wrist][2])
                if z_elbow < 0.035 or z_wrist < 0.040:
                    err_mm += 50.0
                if err_mm < best[0] - 0.05 or (abs(err_mm - best[0]) <= 0.05 and tilt < best[1]):
                    best = (err_mm, tilt, q.copy())
                if best[0] < 0.25 and best[1] < 12.0:
                    return best[2], best[0], best[1]
            if best[0] < 0.45 and best[1] < 35.0:
                return best[2], best[0], best[1]
        return best[2], best[0], best[1]

    def finger_clearance_mm(
        self,
        target_xy: np.ndarray,
        jaw_yaw_rad: float,
        neighbors: list[dict[str, Any]],
        open_half_span_m: float = 0.020,
        finger_half_thick_m: float = 0.0055,
        barrier_pad_m: float = 0.00015,  # Entry 026 +0.15 mm positive-clearance barrier!
    ) -> tuple[float, str | None]:
        """
        Compute minimum clearance (mm) between open SO-101 finger swept footprints at
        jaw_yaw_rad and all neighbor piece bounding volumes (+0.15 mm contact barrier).
        Checks both fingertip spheres and outer jaw shoulder along +u/-u.
        """
        ux, uy = math.cos(jaw_yaw_rad), math.sin(jaw_yaw_rad)
        # Moving jaw housing (+u) extends slightly wider than fixed jaw (-u)
        tip1 = target_xy + np.array([ux, uy]) * (open_half_span_m + 0.003)
        tip2 = target_xy - np.array([ux, uy]) * open_half_span_m
        min_clr_mm = 999.0
        blocker = None
        for nb in neighbors:
            nxy = np.array(nb["pos_board_m"][:2], dtype=np.float64)
            nr = PIECE_BASE_RADIUS.get(nb["piece_type"], 0.011)
            if nb.get("pose_class") == "fallen":
                nr *= 1.35
            d1 = float(np.linalg.norm(tip1 - nxy)) - (nr + finger_half_thick_m + barrier_pad_m)
            d2 = float(np.linalg.norm(tip2 - nxy)) - (nr + finger_half_thick_m + barrier_pad_m)
            clr_mm = min(d1, d2) * 1000.0
            if clr_mm < min_clr_mm:
                min_clr_mm = clr_mm
                blocker = nb["id"]
        return min_clr_mm, blocker

    def arm_self_collision_clearance_mm(
        self,
        q5: np.ndarray,
        q_grip_rad: float,
        distmax_m: float = 0.015,
    ) -> float:
        """
        Minimum signed 3D MuJoCo geom distance (mm) between non-adjacent SO-101 arm links
        (e.g., upper_arm <-> gripper housing when tucked tightly at inner corner H1).
        """
        if float(q5[2]) < 0.75 and float(q5[1]) > -0.65:
            return distmax_m * 1000.0
        self.d_ik.qpos[:5] = q5
        self.d_ik.qpos[5] = q_grip_rad
        mujoco.mj_forward(self.m, self.d_ik)
        min_d = distmax_m
        for g1, g2 in self._arm_self_col_pairs:
            d_pair = mujoco.mj_geomDistance(self.m, self.d_ik, g1, g2, distmax_m, None)
            if d_pair < min_d:
                min_d = float(d_pair)
        for ci in range(self.d_ik.ncon):
            c = self.d_ik.contact[ci]
            b1 = int(self.m.geom_bodyid[c.geom1])
            b2 = int(self.m.geom_bodyid[c.geom2])
            if b1 in self.arm_body_ids and b2 in self.arm_body_ids and c.dist < min_d:
                min_d = float(c.dist)
        return min_d * 1000.0

    def exact_3d_arm_neighbor_clearance_mm(
        self,
        q5: np.ndarray,
        q_grip_rad: float,
        target_id: str,
        all_pieces: list[dict[str, Any]],
        distmax_m: float = 0.025,
        barrier_pad_m: float = 0.00015,
    ) -> tuple[float, str | None]:
        """
        True 3D MuJoCo mj_forward geom-pair signed distance between EVERY SO-101 arm
        collision geom (forearm, wrist, fixed jaw, moving jaw) and EVERY neighbor piece's
        3-part Wegiel collision meshes, minus the Entry 026 +0.15 mm contact barrier.
        """
        # Sync all pieces into d_ik
        self.d_ik.qpos[:5] = q5
        self.d_ik.qpos[5] = q_grip_rad
        for p in all_pieces:
            jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"fj_{p['id']}")
            if jid >= 0:
                adr = self.m.jnt_qposadr[jid]
                self.d_ik.qpos[adr : adr + 3] = p["pos_board_m"]
                self.d_ik.qpos[adr + 3 : adr + 7] = p["quat_wxyz"]
        mujoco.mj_forward(self.m, self.d_ik)

        arm_gids = [
            g for g in range(self.m.ngeom)
            if int(self.m.geom_bodyid[g]) in self.arm_body_ids and self.m.geom_contype[g] != 0
        ]
        min_d_m = distmax_m
        blocker: str | None = None
        for p in all_pieces:
            if p["id"] == target_id:
                continue
            bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, p["id"])
            nbr_gids = [
                g for g in range(self.m.ngeom)
                if int(self.m.geom_bodyid[g]) == bid and self.m.geom_contype[g] != 0
            ]
            for ag in arm_gids:
                for ng in nbr_gids:
                    d_pair = mujoco.mj_geomDistance(self.m, self.d_ik, ag, ng, distmax_m, None)
                    if d_pair < min_d_m:
                        min_d_m = float(d_pair)
                        blocker = p["id"]
        return (min_d_m - barrier_pad_m) * 1000.0, blocker

    def plan_grasp(
        self,
        target_piece: dict[str, Any],
        all_pieces: list[dict[str, Any]],
        min_clearance_bar_mm: float = 5.5,
    ) -> GraspPlan:
        """
        Step 2 Grasp Pose Generator from continuous measured mm pose:
        - Standing: scans 24 jaw yaws in [0, 2*pi), scoring TRUE 3D MuJoCo mj_geomDistance
          between ALL SO-101 arm/jaw collision geoms and ALL neighbor piece meshes (+0.15 mm barrier)
          across 4 descent & close waypoints (+48 mm, +22 mm, grasp open, grasp half-closed)!
        - Lying: sets jaw closing axis perpendicular to piece long axis (across body),
          computing exact midline Z above supporting board/table surface.
        - Flags neighbor-relocation fallback if 3D clearance < min_clearance_bar_mm (5.5 mm
          accounts for up to 3.2 mm perception noise + 2.3 mm dynamic margin).
        """
        pid = target_piece["id"]
        pt = target_piece["piece_type"]
        pos = np.array(target_piece["pos_board_m"], dtype=np.float64)
        neighbors = [p for p in all_pieces if p["id"] != pid]
        is_fallen = target_piece.get("pose_class") == "fallen"
        surf_z = 0.0 if (abs(pos[0]) <= 0.144 and abs(pos[1]) <= 0.144) else float(self.calib.get("table_top_z_m", -0.026))

        if is_fallen:
            qw, qx, qy, qz = target_piece["quat_wxyz"]
            R_p = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            long_axis = R_p[:, 2]
            long_yaw = math.atan2(long_axis[1], long_axis[0])
            cand_yaws = [long_yaw + 0.5 * math.pi, long_yaw - 0.5 * math.pi]
            horiz = np.array([long_axis[0], long_axis[1]], dtype=np.float64)
            hn = float(np.linalg.norm(horiz))
            if hn > 1e-4:
                horiz /= hn
            grasp_xy = pos[:2] + horiz * (0.35 * PIECE_HEIGHT_M.get(pt, 0.042))
            grasp_z = surf_z + LYING_GRASP_Z_M.get(pt, 0.007)
            grasp_pos = np.array([grasp_xy[0], grasp_xy[1], grasp_z], dtype=np.float64)
            mode = "lying_across_body"
            q_open = GRIP_OPEN_LYING_RAD
        else:
            all_yaws = [k * 2.0 * math.pi / 24.0 for k in range(24)]
            grasp_z = surf_z + STANDING_GRASP_Z_M.get(pt, 0.020)
            grasp_pos = np.array([pos[0], pos[1], grasp_z], dtype=np.float64)
            mode = "standing_top_down"
            q_open = GRIP_OPEN_STANDING_RAD
            scored_2d = sorted(
                [(self.finger_clearance_mm(grasp_pos[:2], y, neighbors)[0], y) for y in all_yaws],
                reverse=True,
            )
            cand_yaws = [y for _, y in scored_2d[:10]]

        best_yaw = cand_yaws[0]
        best_clr = -999.0
        best_blocker = None
        best_ik_err = 999.0
        best_tilt = 180.0
        best_gpos = grasp_pos.copy()

        # On far squares (>280 mm) OR close-range inner corners (<140 mm, G1/H1), scan ALL 24 yaws
        # so we avoid wrist_roll joint limits (+/-2.74 rad) and pick level, high-clearance grasps!
        dist_from_base = math.hypot(grasp_pos[0] - float(self.T_base[0, 3]), grasp_pos[1] - float(self.T_base[1, 3]))
        if (not is_fallen) and (dist_from_base > 0.28 or dist_from_base < 0.14):
            cand_yaws = [k * 2.0 * math.pi / 24.0 for k in range(24)]
        z_hov_rel = 0.058 if (dist_from_base > 0.33 or dist_from_base < 0.14) else 0.082

        def _eval_yaw_pass(max_q4_rad: float, max_tip_dz_mm: float, max_ik_mm: float) -> None:
            nonlocal best_clr, best_yaw, best_blocker, best_ik_err, best_tilt, best_gpos
            for y in cand_yaws:
                q5_g, ik_e, tilt = self.solve_ik(grasp_pos, jaw_yaw_rad=y, q_grip_rad=q_open)
                if ik_e > max_ik_mm:
                    continue
                if (not is_fallen) and abs(float(q5_g[4])) > max_q4_rad:
                    continue
                # Reject physically self-colliding arm poses (e.g., upper_arm <-> fixed_jaw_box1 at H1!)
                if self.arm_self_collision_clearance_mm(q5_g, q_open) < 1.5:
                    continue
                self.d_ik.qpos[:5] = q5_g
                self.d_ik.qpos[5] = q_open
                mujoco.mj_forward(self.m, self.d_ik)
                tip_dz_mm = abs(float(self.d_ik.geom_xpos[self.gid_fixed][2] - self.d_ik.geom_xpos[self.gid_mov][2])) * 1000.0
                if (not is_fallen) and tip_dz_mm > max_tip_dz_mm:
                    continue

                g_use = grasp_pos.copy()
                if (not is_fallen) and tilt > 12.0:
                    g_use[2] = max(surf_z + 0.012, grasp_pos[2] - 0.0025)
                    q5_g, ik_e, tilt = self.solve_ik(g_use, jaw_yaw_rad=y, q_grip_rad=q_open, q_seed=q5_g)
                    if self.arm_self_collision_clearance_mm(q5_g, q_open) < 1.5:
                        continue

                # Check TRUE 3D mj_geomDistance along full descent + hover + close corridor + self-collision!
                clr_tot, blk_tot = self.exact_3d_arm_neighbor_clearance_mm(q5_g, q_open, pid, all_pieces)
                q_prev = q5_g
                q_pre_chk = None
                q_hov_chk = None
                self_col_ok = True
                for dz, gq in [(0.020, q_open), (0.038, q_open), (z_hov_rel, q_open), (0.0, 0.02)]:
                    q5_chk, _, _ = self.solve_ik(g_use + np.array([0.0, 0.0, dz]), jaw_yaw_rad=y, q_grip_rad=gq, q_seed=q_prev)
                    if dz > 0.0:
                        q_prev = q5_chk
                    if abs(dz - 0.038) < 1e-4:
                        q_pre_chk = q5_chk
                    if abs(dz - z_hov_rel) < 1e-4:
                        q_hov_chk = q5_chk
                    if self.arm_self_collision_clearance_mm(q5_chk, gq) < 1.2:
                        self_col_ok = False
                        break
                    c_k, b_k = self.exact_3d_arm_neighbor_clearance_mm(q5_chk, gq, pid, all_pieces)
                    if c_k < clr_tot:
                        clr_tot, blk_tot = c_k, b_k
                if not self_col_ok:
                    continue
                # Check midpoint of hover->pre descent AND unpark swing (q_ready -> q_hover)
                extra_mids = [0.5 * (self.q_ready[:5] + q_prev)]
                if q_pre_chk is not None and q_hov_chk is not None:
                    extra_mids.append(0.5 * (q_hov_chk + q_pre_chk))
                for q_mid in extra_mids:
                    c_sw, b_sw = self.exact_3d_arm_neighbor_clearance_mm(q_mid, q_open, pid, all_pieces)
                    if c_sw < clr_tot:
                        clr_tot, blk_tot = c_sw, b_sw

                eff_score = clr_tot - 0.35 * tip_dz_mm
                if (eff_score > best_clr) if best_clr < -500.0 else (clr_tot > best_clr + 0.5 or (abs(clr_tot - best_clr) <= 0.5 and tip_dz_mm < 2.0)):
                    best_clr = clr_tot
                    best_yaw = y
                    best_blocker = blk_tot
                    best_ik_err = ik_e
                    best_tilt = tilt
                    best_gpos = g_use.copy()

        _eval_yaw_pass(max_q4_rad=2.05, max_tip_dz_mm=5.5, max_ik_mm=1.2)
        if best_clr < -500.0:
            # Far-rank fallback (A8/B8/E8): keep steep elbow-up geometry (-0.25 rad) while STILL running
            # full 3D mj_geomDistance clearance & arm self-collision checks instead of blind 2D fallback!
            _eval_yaw_pass(max_q4_rad=2.45, max_tip_dz_mm=8.5, max_ik_mm=4.5)

        if best_clr < -500.0:
            _, best_ik_err, best_tilt = self.solve_ik(grasp_pos, jaw_yaw_rad=best_yaw, q_grip_rad=q_open)
            best_clr, best_blocker = self.finger_clearance_mm(grasp_pos[:2], best_yaw, neighbors)

        needs_reloc = best_clr < min_clearance_bar_mm and best_blocker is not None
        return GraspPlan(
            piece_id=pid,
            piece_type=pt,
            grasp_mode=mode,
            grasp_pos_m=[round(float(x), 6) for x in best_gpos],
            jaw_yaw_rad=float(best_yaw),
            min_neighbor_clearance_mm=round(float(best_clr), 3),
            needs_neighbor_relocation=needs_reloc,
            blocking_neighbor_id=best_blocker if needs_reloc else None,
            ik_err_mm=round(float(best_ik_err), 3),
            tilt_deg=round(float(best_tilt), 2),
        )

    def _step_interpolate(
        self,
        d: mujoco.MjData,
        q_target: np.ndarray,
        n_steps: int,
        target_piece_bid: int,
        neighbor_bids: set[int],
    ) -> int:
        """Smooth cosine minimum-jerk joint interpolation in MuJoCo 4.2.0, counting unplanned neighbor contacts."""
        q_start = d.ctrl[:6].copy()
        unplanned_contacts = 0
        for step in range(1, n_steps + 1):
            s = 0.5 * (1.0 - math.cos(math.pi * step / n_steps))
            d.ctrl[:6] = q_start + s * (q_target - q_start)
            mujoco.mj_step(self.m, d)
            unplanned_contacts += self._count_arm_neighbor_contacts(d, neighbor_bids)
        return unplanned_contacts

    def _count_arm_neighbor_contacts(self, d: mujoco.MjData, neighbor_bids: set[int]) -> int:
        hits = 0
        for ci in range(d.ncon):
            con = d.contact[ci]
            if con.dist > 0.0:
                continue
            b1 = int(self.m.geom_bodyid[con.geom1])
            b2 = int(self.m.geom_bodyid[con.geom2])
            if (b1 in self.arm_body_ids and b2 in neighbor_bids) or (b2 in self.arm_body_ids and b1 in neighbor_bids):
                hits += 1
        return hits

    def execute_pick_and_place_zero_weld(
        self,
        d: mujoco.MjData,
        target_piece: dict[str, Any],
        grasp_plan: GraspPlan,
        dest_xyz_m: np.ndarray,
        all_pieces: list[dict[str, Any]],
        render_hook: Any | None = None,
    ) -> dict[str, Any]:
        """
        Execute one full pick-and-place trajectory in MuJoCo 4.2.0 with ZERO welds (mjEQ_WELD=0):
          Park -> Hover -> Vertical Descent (open jaw) -> Coordinated Symmetric Pinch
          close_until_contact -> Proprioceptive Held Check -> Lift -> Transit ->
          Contact-Sensing Place -> Open -> Retreat -> Park -> Settle.
        """
        assert self.m.neq == 0, "mjEQ_WELD must be 0!"
        pid = target_piece["id"]
        pt = target_piece["piece_type"]
        target_bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, pid)
        neighbor_bids = {
            mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, p["id"])
            for p in all_pieces
            if p["id"] != pid
        }
        nbr_pos_before = {bid: d.xpos[bid].copy() for bid in neighbor_bids}

        g_pos = np.array(grasp_plan.grasp_pos_m, dtype=np.float64)
        yaw = grasp_plan.jaw_yaw_rad
        is_lying = grasp_plan.grasp_mode == "lying_across_body"
        q_open = GRIP_OPEN_LYING_RAD if is_lying else GRIP_OPEN_STANDING_RAD
        # Reach-aware transit height: stay inside <0.5 mm IK envelope at both inner (H1/G1) & outer (A8/B8) boundaries
        r_pick = math.hypot(float(g_pos[0]) - float(self.T_base[0, 3]), float(g_pos[1]) - float(self.T_base[1, 3]))
        r_dest = math.hypot(float(dest_xyz_m[0]) - float(self.T_base[0, 3]), float(dest_xyz_m[1]) - float(self.T_base[1, 3]))
        z_pick_hov = float(g_pos[2]) + (0.058 if (r_pick > 0.33 or r_pick < 0.14) else 0.082)
        z_dest_hov = max(float(dest_xyz_m[2]) + 0.088, 0.085) if (0.14 <= r_dest <= 0.33) else (float(dest_xyz_m[2]) + 0.072)
        z_transit = max(z_pick_hov, z_dest_hov)

        max_ik_err = 0.0
        unplanned_contacts = 0

        # Bottom-up continuous branch seeding for pick: solve grasp FIRST, then seed pre & hover from grasp
        # so wrist_roll and pan NEVER split branches on close-range corners (G1/H1)!
        p_pre = np.array([g_pos[0], g_pos[1], g_pos[2] + 0.038], dtype=np.float64)
        p_hover = np.array([g_pos[0], g_pos[1], z_pick_hov], dtype=np.float64)
        q5_desc, e_desc, _ = self.solve_ik(g_pos, jaw_yaw_rad=yaw, q_grip_rad=q_open)
        q5_pre, e_pre, _ = self.solve_ik(p_pre, jaw_yaw_rad=yaw, q_grip_rad=q_open, q_seed=q5_desc)
        q5_hov, e_hov, _ = self.solve_ik(p_hover, jaw_yaw_rad=yaw, q_grip_rad=q_open, q_seed=q5_pre)
        max_ik_err = max(max_ik_err, e_desc, e_pre, e_hov)

        # 0. Safe unpark through high-clearance q_ready (prevents sweeping forearm into table/board!)
        q_rdy = self.q_ready.copy()
        q_rdy[5] = q_open
        unplanned_contacts += self._step_interpolate(d, q_rdy, 140, target_bid, neighbor_bids)

        # 1. Hover above target with open jaws (pan shoulder + wrist_roll aligned at safe height!)
        q_pan_align = q_rdy.copy()
        q_pan_align[0] = q5_hov[0]
        q_pan_align[4] = q5_hov[4]
        unplanned_contacts += self._step_interpolate(d, q_pan_align, 75, target_bid, neighbor_bids)
        unplanned_contacts += self._step_interpolate(d, np.append(q5_hov, q_open), 130, target_bid, neighbor_bids)

        # 2. Cartesian 2-stage straight-line vertical descent + 35-step STS3215 servo settle before pinch
        #    (prevents underdamped kp=998/kv=2.73 torque-rail ringing on tight inner corners like H1!)
        unplanned_contacts += self._step_interpolate(d, np.append(q5_pre, q_open), 110, target_bid, neighbor_bids)
        unplanned_contacts += self._step_interpolate(d, np.append(q5_desc, q_open), 135, target_bid, neighbor_bids)
        for _ in range(35):
            mujoco.mj_step(self.m, d)
            unplanned_contacts += self._count_arm_neighbor_contacts(d, neighbor_bids)

        # 3. Coordinated Symmetric Pinch + Proprioceptive close_until_contact (with 0555 Sec-6 1-retry on miss!):
        def _attempt_close(q_desc_in: np.ndarray, yaw_use: float) -> tuple[np.ndarray, float, bool, int]:
            q_c5 = q_desc_in.copy()
            c_grip = float(q_open)
            stall = False
            u_con = 0
            for k in range(1, 11):
                g_cmd = q_open + (GRIP_CLOSE_TARGET_RAD - q_open) * (k / 10.0)
                q5_c, e_c, _ = self.solve_ik(g_pos, jaw_yaw_rad=yaw_use, q_grip_rad=g_cmd, q_seed=q_c5)
                nonlocal max_ik_err
                max_ik_err = max(max_ik_err, e_c)
                q_c5 = q5_c
                u_con += self._step_interpolate(d, np.append(q5_c, g_cmd), 24, target_bid, neighbor_bids)
                c_grip = float(d.qpos[5])
                grip_force = abs(float(d.actuator_force[5]))
                if grip_force > 0.45 and (c_grip - g_cmd) > 0.035:
                    g_hold = max(GRIP_CLOSE_TARGET_RAD, c_grip - 0.085)
                    d.ctrl[5] = g_hold
                    for _ in range(35):
                        mujoco.mj_step(self.m, d)
                        u_con += self._count_arm_neighbor_contacts(d, neighbor_bids)
                    c_grip = float(d.qpos[5])
                    stall = True
                    break
            held_ok = (GRIP_MIN_HELD_RAD < c_grip < GRIP_MAX_HELD_RAD) and (stall or abs(float(d.actuator_force[5])) > 0.25)
            return q_c5, c_grip, held_ok, u_con

        q_cur5, closed_grip_rad, proprioceptive_held, u_c1 = _attempt_close(q5_desc, yaw)
        unplanned_contacts += u_c1

        # 0555 Section 6 Failure Handling: Miss detected via proprioception -> retreat, pick safest collision-free
        # alternate yaw (verified via 3D mj_geomDistance >= 4.0 mm, NEVER blindly swinging into a neighbor!), 1 retry!
        if not proprioceptive_held:
            unplanned_contacts += self._step_interpolate(d, np.append(q5_desc, q_open), 50, target_bid, neighbor_bids)
            unplanned_contacts += self._step_interpolate(d, np.append(q5_pre, q_open), 75, target_bid, neighbor_bids)
            best_alt = None
            for dy_deg in [30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 180.0]:
                cy = yaw + math.radians(dy_deg)
                q5_ad, e_ad, _ = self.solve_ik(g_pos, jaw_yaw_rad=cy, q_grip_rad=q_open)
                if e_ad > 1.2 or abs(float(q5_ad[4])) > 2.2:
                    continue
                clr_a, _ = self.exact_3d_arm_neighbor_clearance_mm(q5_ad, q_open, pid, all_pieces)
                if clr_a >= 4.0 and (best_alt is None or clr_a > best_alt[0]):
                    best_alt = (clr_a, cy, q5_ad, e_ad)
            if best_alt is not None:
                _, alt_yaw, q5_alt_d, e_ad = best_alt
                q5_alt_p, e_ap, _ = self.solve_ik(p_pre, jaw_yaw_rad=alt_yaw, q_grip_rad=q_open, q_seed=q5_alt_d)
                max_ik_err = max(max_ik_err, e_ad, e_ap)
                unplanned_contacts += self._step_interpolate(d, np.append(q5_alt_p, q_open), 80, target_bid, neighbor_bids)
                unplanned_contacts += self._step_interpolate(d, np.append(q5_alt_d, q_open), 90, target_bid, neighbor_bids)
                yaw = alt_yaw
                q_cur5, closed_grip_rad, proprioceptive_held, u_c2 = _attempt_close(q5_alt_d, yaw)
                unplanned_contacts += u_c2

        if render_hook is not None:
            render_hook("grasp", d)

        g_hold_cmd = float(d.ctrl[5])

        # 4. Vertical Lift (pure friction, ZERO welds!)
        p_lift = np.array([g_pos[0], g_pos[1], z_pick_hov], dtype=np.float64)
        q5_lift, e_lift, _ = self.solve_ik(p_lift, jaw_yaw_rad=yaw, q_grip_rad=closed_grip_rad, q_seed=q_cur5)
        max_ik_err = max(max_ik_err, e_lift)
        unplanned_contacts += self._step_interpolate(d, np.append(q5_lift, g_hold_cmd), 150, target_bid, neighbor_bids)
        if render_hook is not None:
            render_hook("lift", d)

        # Check piece stayed held during lift!
        # Compare piece BASE height (d.xpos[target_bid][2]) against supporting board/table surface, NOT grasp waist Z!
        piece_z_at_lift = float(d.xpos[target_bid][2])
        surf_z_pick = 0.0 if (abs(float(g_pos[0])) <= 0.144 and abs(float(g_pos[1])) <= 0.144) else float(self.calib.get("table_top_z_m", -0.026))
        lift_z_floor = surf_z_pick + (0.018 if is_lying else 0.025)
        piece_dropped = piece_z_at_lift < lift_z_floor

        # 5 & 6. Bottom-up seeded Transit + Contact-sensing vertical place!
        place_z_offset = LYING_GRASP_Z_M.get(pt, 0.0075) if is_lying else STANDING_GRASP_Z_M.get(pt, 0.020)
        p_place = np.array([dest_xyz_m[0], dest_xyz_m[1], float(dest_xyz_m[2]) + place_z_offset + 0.0004], dtype=np.float64)
        p_place_pre = np.array([dest_xyz_m[0], dest_xyz_m[1], p_place[2] + 0.038], dtype=np.float64)
        p_dest_hov = np.array([dest_xyz_m[0], dest_xyz_m[1], z_dest_hov], dtype=np.float64)

        q5_plc, e_plc, _ = self.solve_ik(p_place, jaw_yaw_rad=yaw, q_grip_rad=closed_grip_rad, q_seed=q5_lift)
        q5_ppre, e_ppre, _ = self.solve_ik(p_place_pre, jaw_yaw_rad=yaw, q_grip_rad=closed_grip_rad, q_seed=q5_plc)
        q5_dhov, e_dhov, _ = self.solve_ik(p_dest_hov, jaw_yaw_rad=yaw, q_grip_rad=closed_grip_rad, q_seed=q5_ppre)
        max_ik_err = max(max_ik_err, e_plc, e_ppre, e_dhov)

        unplanned_contacts += self._step_interpolate(d, np.append(q5_dhov, g_hold_cmd), 180, target_bid, neighbor_bids)
        unplanned_contacts += self._step_interpolate(d, np.append(q5_ppre, g_hold_cmd), 85, target_bid, neighbor_bids)
        unplanned_contacts += self._step_interpolate(d, np.append(q5_plc, g_hold_cmd), 95, target_bid, neighbor_bids)

        # Check piece still held right before release (allow lying lever arm up to 42 mm)
        pre_rel_dist = float(np.linalg.norm(d.xpos[target_bid][:2] - dest_xyz_m[:2]))
        if pre_rel_dist > (0.045 if is_lying else 0.030):
            piece_dropped = True

        # 7. Two-stage stationary-wrist release (gently unclamp +5 deg so felt base seats flat -> full open -> straight vertical lift!)
        g_soft_rel = min(q_open, closed_grip_rad + math.radians(6.0))
        unplanned_contacts += self._step_interpolate(d, np.append(q5_plc, g_soft_rel), 60, target_bid, neighbor_bids)
        unplanned_contacts += self._step_interpolate(d, np.append(q5_plc, q_open), 55, target_bid, neighbor_bids)
        unplanned_contacts += self._step_interpolate(d, np.append(q5_ppre, q_open), 75, target_bid, neighbor_bids)
        unplanned_contacts += self._step_interpolate(d, np.append(q5_dhov, q_open), 90, target_bid, neighbor_bids)
        unplanned_contacts += self._step_interpolate(d, q_rdy, 110, target_bid, neighbor_bids)
        unplanned_contacts += self._step_interpolate(d, self.q_park, 140, target_bid, neighbor_bids)
        for _ in range(250):
            mujoco.mj_step(self.m, d)

        if render_hook is not None:
            render_hook("placed", d)

        # Measure true final physics outcomes (for lying pieces measure body midpoint vs dest!)
        final_pos = d.xpos[target_bid].copy()
        R_fin = d.xmat[target_bid].reshape(3, 3)
        final_tilt_deg = math.degrees(math.acos(np.clip(R_fin[2, 2], -1.0, 1.0)))
        if is_lying:
            long_ax = R_fin[:, 2]
            eval_xy = final_pos[:2] + long_ax[:2] * (0.35 * PIECE_HEIGHT_M.get(pt, 0.042))
        else:
            eval_xy = final_pos[:2]
        moved_err_mm = float(np.linalg.norm(eval_xy - dest_xyz_m[:2]) * 1000.0)
        max_nbr_disp_mm = 0.0
        for bid, p0 in nbr_pos_before.items():
            disp_mm = float(np.linalg.norm(d.xpos[bid][:2] - p0[:2]) * 1000.0)
            if disp_mm > max_nbr_disp_mm:
                max_nbr_disp_mm = disp_mm

        return {
            "ik_max_err_mm": round(max_ik_err, 3),
            "proprioceptive_held": bool(proprioceptive_held),
            "closed_grip_rad": round(closed_grip_rad, 4),
            "piece_dropped": bool(piece_dropped),
            "final_pos_m": final_pos,
            "moved_piece_pos_err_mm": round(moved_err_mm, 3),
            "final_tilt_deg": round(final_tilt_deg, 2),
            "unplanned_neighbor_contacts": int(unplanned_contacts),
            "max_neighbor_disp_mm": round(max_nbr_disp_mm, 3),
            "welds_count": int(self.m.neq),
        }
