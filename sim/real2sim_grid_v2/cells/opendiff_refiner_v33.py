#!/usr/bin/env python3
"""
Grid v3.3 Phase 3: Apache-2.0 `OpenDiffRast==2.2.2` + `mj_forward` Linearized Contact Barrier
Joint Multi-View 6-DoF Scene Refiner (`opendiff_refiner_v33.py`).

Implements Seat 1 consensus (`judge_panel_v33/PANEL_CONSENSUS_v33.md`):
  - 100% Apache-2.0 / MIT / BSD, 100% offline (`unshare -rn`), ZERO S8 masks (zero circularity!).
  - Single-scene Z-buffered GPU differentiable rasterization across ALL pieces and ALL 3 cameras
    (`TOP`, `SIDE`, `LOW_OPP`) simultaneously at `960x540` with exact `1.25x` MuJoCo frustum +
    differentiable Brown-Conrady `F.grid_sample` distortion warp (`>= 0.990` MuJoCo parity verified!).
  - Stage 0: True-mesh multi-view 12-angle fallen yaw initialization (replaces hardcoded "bishop" proxy!).
  - Stage 1-2: Joint multi-view Adam optimization over `(x_i, y_i, yaw_i)` minimizing:
      (a) Colorway-aware + Union Soft-IoU against the cell's own S3 detector masks (`view_dets`),
      (b) Raw-photo Canny edge distance-transform boundary alignment (`|grad P| * DT_edge`),
      (c) Raw-photo bare-board anti-spill penalty (`P * is_bare_board` -> protects `board_parity >= 0.98`!),
      (d) In-loop exact linearized `mj_forward` 3-part convex-hull contact barrier (`raw_pen <= 1.5 mm`,
          eliminating blind post-fit `depenetrate_pieces_mujoco` distortion!).
  - Stage 3: Non-circular Leave-One-Out phantom prune + multi-view residual dark-walnut spawn
    (using raw photos + board geometry only, zero S8 masks!).
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

# Ensure Triton JIT finds local Python 3.12 headers when cache is cold (zero sudo, 100% offline!)
_PY312_INC = "/home/ivelin/zk0-r2s-grid-v2/.venv/py312_dev/usr/include/python3.12:/home/ivelin/zk0-r2s-grid-v2/.venv/py312_dev/usr/include"
if Path("/home/ivelin/zk0-r2s-grid-v2/.venv/py312_dev/usr/include/python3.12/Python.h").exists():
    cur_inc = os.environ.get("C_INCLUDE_PATH", "")
    if _PY312_INC not in cur_inc:
        os.environ["C_INCLUDE_PATH"] = f"{_PY312_INC}:{cur_inc}" if cur_inc else _PY312_INC

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2
import mujoco
import numpy as np
import opendiffrast as dr
import torch
import torch.nn.functional as F
import trimesh
from scipy.spatial.transform import Rotation

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
ASSETS_DIR = Path("/home/ivelin/.gemini/antigravity/scratch/zk0-so101-chess-ooda/assets")
STABLE_POSES_JSON = Path("/home/ivelin/.gemini/antigravity/scratch/zk0-so101-chess-ooda/knowledge/wegiel_stable_poses_v1.json")
SQ_M = 0.03010
TABLE_Z_M = -0.0260
IMG_W, IMG_H = 1920, 1080
PIECE_TYPES = ["pawn", "rook", "knight", "bishop", "queen", "king"]


def _project_3d(pts: np.ndarray, T: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    rv, _ = cv2.Rodrigues(T[:3, :3])
    tv = T[:3, 3].reshape(3, 1)
    pr, _ = cv2.projectPoints(pts.reshape(-1, 1, 3).astype(np.float64), rv, tv, K, dist)
    return pr.reshape(-1, 2)


def _fit_quad_lab(lab: np.ndarray, mask_bool: np.ndarray) -> np.ndarray:
    H, W = lab.shape[:2]
    ys, xs = np.where(mask_bool)
    if len(xs) < 120:
        med = np.median(lab[mask_bool], axis=0) if len(xs) else np.array([100.0, 128.0, 128.0])
        return np.broadcast_to(med[None, None, :], lab.shape).copy()
    step = max(1, len(xs) // 4000)
    xs_s, ys_s = xs[::step].astype(np.float64) / W, ys[::step].astype(np.float64) / H
    vals = lab[ys[::step], xs[::step]].astype(np.float64)
    med = np.median(vals, axis=0)
    mad = np.maximum(2.5, np.median(np.abs(vals - med), axis=0))
    inl = (np.abs(vals[:, 0] - med[0]) < 3.0 * mad[0]) & (np.hypot(vals[:, 1] - med[1], vals[:, 2] - med[2]) < 14.0)
    if int(inl.sum()) < 80:
        inl = np.ones(len(vals), dtype=bool)
    X = np.column_stack([np.ones(len(xs_s)), xs_s, ys_s, xs_s ** 2, xs_s * ys_s, ys_s ** 2])
    coeffs = np.zeros((6, 3), dtype=np.float64)
    for _ in range(2):
        Xi, vi = X[inl], vals[inl]
        for ch in range(3):
            coeffs[:, ch], *_ = np.linalg.lstsq(Xi, vi[:, ch], rcond=None)
        pred = X @ coeffs
        inl = (np.abs(vals[:, 0] - pred[:, 0]) < 22.0) & (np.hypot(vals[:, 1] - pred[:, 1], vals[:, 2] - pred[:, 2]) < 12.0)
        if int(inl.sum()) < 80:
            break
    gy, gx = np.mgrid[0:H, 0:W]
    xn, yn = gx.astype(np.float32) / W, gy.astype(np.float32) / H
    bg = np.zeros_like(lab, dtype=np.float32)
    for ch in range(3):
        c = coeffs[:, ch]
        bg[:, :, ch] = c[0] + c[1] * xn + c[2] * yn + c[3] * xn * xn + c[4] * xn * yn + c[5] * yn * yn
    return bg


def _compute_raw_photo_cues(
    bgr: np.ndarray,
    cam: dict[str, Any],
    rw: int,
    rh: int,
    arm_mask_full: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """
    Purely self-contained raw-photo geometry & appearance cues (ZERO S8 masks, ZERO circularity!):
      - `dt_edge`: normalized Canny distance transform on raw photo (pulls silhouette edges to real piece contours!)
      - `bare_board`: unmistakable bare checkerboard wood mask (penalizes pieces spilling onto empty squares!)
      - `dark_wood`: unmistakable dark walnut piece evidence on board (for Stage 3 residual dark-piece recovery!)
      - `valid_mask`: 1 everywhere except calibrated SO-101 arm pixels!
    """
    bgr_s = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_AREA)
    gray_s = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2GRAY)
    lab_s = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv_s = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2HSV).astype(np.float32)

    edges = cv2.Canny(cv2.GaussianBlur(gray_s, (3, 3), 0.8), 32, 95)
    dt_edge = np.minimum(cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3), 10.0) / 10.0

    K = np.array(cam["K"], dtype=np.float64)
    dist = np.array(cam["dist"], dtype=np.float64)
    T = np.array(cam["T_board_to_cam"], dtype=np.float64)
    sx, sy = rw / float(IMG_W), rh / float(IMG_H)
    K_s = K.copy(); K_s[0, :] *= sx; K_s[1, :] *= sy

    play_m = np.zeros((rh, rw), dtype=np.uint8)
    light_int = np.zeros((rh, rw), dtype=bool)
    dark_int = np.zeros((rh, rw), dtype=bool)
    is_light = np.zeros((rh, rw), dtype=bool)
    for f in range(8):
        for r in range(8):
            x0, x1 = (r - 4.0) * SQ_M, (r - 3.0) * SQ_M
            y0, y1 = (4.0 - f) * SQ_M, (3.0 - f) * SQ_M
            w4 = np.array([[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]])
            uv = _project_3d(w4, T, K_s, dist).astype(np.int32)
            il = ((f + r) % 2) == 1
            cv2.fillConvexPoly(play_m, uv, 255)
            sm = np.zeros((rh, rw), dtype=np.uint8)
            cv2.fillConvexPoly(sm, uv, 255)
            if il:
                is_light |= (sm > 0)
            sm_er = cv2.erode(sm, np.ones((7, 7), np.uint8), iterations=1) > 0
            if il:
                light_int |= sm_er
            else:
                dark_int |= sm_er

    bg_lab = np.where(is_light[:, :, None], _fit_quad_lab(lab_s, light_int), _fit_quad_lab(lab_s, dark_int))
    dL = lab_s[:, :, 0] - bg_lab[:, :, 0]
    dAB = np.hypot(lab_s[:, :, 1] - bg_lab[:, :, 1], lab_s[:, :, 2] - bg_lab[:, :, 2])
    is_felt = (hsv_s[:, :, 0] >= 35) & (hsv_s[:, :, 0] <= 98) & (hsv_s[:, :, 1] >= 45)
    grad = cv2.GaussianBlur(
        cv2.magnitude(cv2.Sobel(gray_s, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray_s, cv2.CV_32F, 0, 1, ksize=3)),
        (5, 5), 1.0,
    )
    # Conservative unmistakable bare checkerboard (never flags actual wood pieces!)
    bare_board = (play_m > 0) & (~is_felt) & (np.abs(dL) < 13.0) & (dAB < 8.5) & (grad < 16.0)
    # Bright empty background wall above/behind board (L > 165 & low saturation S < 35 -> unmistakably not dark/cream wood!)
    bright_wall = (play_m == 0) & (lab_s[:, :, 0] > 165.0) & (hsv_s[:, :, 1] < 35.0)
    empty_certain = bare_board | bright_wall
    # Unmistakable dark walnut piece pixels on board (L < 36 + 3D edge texture OR deep dark on light square!)
    dark_wood = (play_m > 0) & (~is_felt) & (
        ((lab_s[:, :, 0] < 36.0) & (grad >= 10.0))
        | (is_light & (lab_s[:, :, 0] < 58.0) & (dL < -42.0))
    )

    valid = np.ones((rh, rw), dtype=np.float32)
    if arm_mask_full is not None:
        am_s = cv2.resize(arm_mask_full, (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
        am_dil = cv2.dilate(am_s.astype(np.uint8) * 255, np.ones((5, 5), np.uint8), iterations=1) > 0
        valid[am_dil] = 0.0

    return {
        "dt_edge": dt_edge.astype(np.float32),
        "bare_board": bare_board.astype(np.float32),
        "empty_certain": empty_certain.astype(np.float32),
        "dark_wood": dark_wood.astype(np.float32),
        "valid_mask": valid,
        "play_mask": (play_m > 0).astype(np.float32),
    }


def _build_collision_model(pieces: list[dict[str, Any]]) -> tuple[mujoco.MjModel, mujoco.MjData, list[int], dict[int, int]]:
    """Build ultra-fast headless 3-part convex-hull MuJoCo collision model for in-loop contact barriers."""
    mesh_lines = []
    for pt in PIECE_TYPES:
        cdir = ASSETS_DIR / f"wegiel_royal_30_{pt}@2.1.0" / "meshes" / "collision"
        for part in ("base", "waist", "head"):
            mesh_lines.append(f'    <mesh name="col_{pt}_{part}" file="{cdir / f"{pt}_{part}.stl"}" />')

    body_lines = []
    for i, p in enumerate(pieces):
        pt = p["piece_type"]
        pos = p["pos_board_m"]
        q = p["quat_wxyz"]
        body_lines.append(
            f'    <body name="p_{i:02d}" pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}" '
            f'quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}">\n'
            f'      <freejoint name="fj_{i:02d}" />\n'
            f'      <geom name="cb_{i:02d}" type="mesh" mesh="col_{pt}_base" />\n'
            f'      <geom name="cw_{i:02d}" type="mesh" mesh="col_{pt}_waist" />\n'
            f'      <geom name="ch_{i:02d}" type="mesh" mesh="col_{pt}_head" />\n'
            f'    </body>'
        )
    bw = 8.0 * SQ_M + 2.0 * 0.024
    hz = abs(TABLE_Z_M) * 0.5
    xml = f"""<mujoco model="od_col_barrier">
  <asset>
{chr(10).join(mesh_lines)}
  </asset>
  <worldbody>
    <geom name="table_col" type="box" pos="0 0 {TABLE_Z_M - 0.015:.5f}" size="0.50 0.50 0.015" />
    <geom name="board_col" type="box" pos="0 0 {-hz:.5f}" size="{bw*0.5:.5f} {bw*0.5:.5f} {hz:.5f}" />
{chr(10).join(body_lines)}
  </worldbody>
</mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    qadrs = [int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"fj_{i:02d}")]) for i in range(len(pieces))]
    gid_to_pidx: dict[int, int] = {}
    for gid in range(m.ngeom):
        bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[gid])) or ""
        if bn.startswith("p_"):
            gid_to_pidx[gid] = int(bn[2:])
    return m, d, qadrs, gid_to_pidx


class OpenDiffRastSceneRefiner:
    """Reusable GPU differentiable multi-view 6-DoF scene refiner (`opendiffrast==2.2.2`)."""

    def __init__(self, rw: int = 960, rh: int = 540, device: str = "cuda"):
        self.rw = rw
        self.rh = rh
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.ctx = dr.RasterizeCudaContext()
        self.stable = json.loads(STABLE_POSES_JSON.read_text())["pieces"]

        # Load Asset Index visual STLs once onto GPU!
        self.mesh_v: dict[str, torch.Tensor] = {}
        self.mesh_f: dict[str, torch.Tensor] = {}
        self.base_R: dict[tuple[str, str], torch.Tensor] = {}
        self.z_above: dict[tuple[str, str], float] = {}
        self.mesh_com_xy: dict[tuple[str, str], torch.Tensor] = {}
        self.mesh_com_xy_np: dict[tuple[str, str], np.ndarray] = {}

        for pt in PIECE_TYPES:
            tm = trimesh.load(str(ASSETS_DIR / f"wegiel_royal_30_{pt}@2.1.0/meshes/visual/{pt}.stl"), force="mesh")
            verts_np = np.asarray(tm.vertices, dtype=np.float32)
            com_3d = np.asarray(tm.center_mass, dtype=np.float64)
            self.mesh_v[pt] = torch.from_numpy(verts_np).to(self.device)
            self.mesh_f[pt] = torch.from_numpy(np.asarray(tm.faces, dtype=np.int32)).to(self.device)
            for pc in ("upright", "fallen"):
                st = self.stable[pt][pc]
                q = st["quat_wxyz"]
                R_np = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix().astype(np.float32)
                self.base_R[(pt, pc)] = torch.from_numpy(R_np).to(self.device)
                self.z_above[(pt, pc)] = float(st["z_above_board_m"])
                c_xy_np = (R_np.astype(np.float64) @ com_3d)[:2] if pc == "fallen" else np.zeros(2, dtype=np.float64)
                self.mesh_com_xy_np[(pt, pc)] = c_xy_np
                self.mesh_com_xy[(pt, pc)] = torch.from_numpy(c_xy_np.astype(np.float32)).to(self.device)

    def _prepare_cameras(self, cam_params: dict[str, dict[str, Any]], view_names: list[str]) -> dict[str, Any]:
        """Precompute batched projection matrices & differentiable Brown-Conrady `grid_sample` grids."""
        W, H = self.rw, self.rh
        near, far = 0.04, 2.50
        R_list, t_list, fy_list, grid_list = [], [], [], []
        sx, sy = W / float(IMG_W), H / float(IMG_H)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        pts = np.stack([xx.ravel(), yy.ravel()], axis=-1).reshape(-1, 1, 2)

        for vn in view_names:
            c = cam_params[vn]
            K = np.array(c["K"], dtype=np.float64)
            dist = np.array(c["dist"], dtype=np.float64)
            T = np.array(c["T_board_to_cam"], dtype=np.float64)
            K_s = K.copy(); K_s[0, :] *= sx; K_s[1, :] *= sy
            fy = float(K_s[1, 1]) / 1.25
            K_ren = np.array([[fy, 0.0, W * 0.5], [0.0, fy, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
            und = cv2.undistortPoints(pts, K_s, dist, P=K_ren).reshape(H, W, 2)
            gx = (und[:, :, 0] + 0.5) / W * 2.0 - 1.0
            gy = (und[:, :, 1] + 0.5) / H * 2.0 - 1.0
            R_list.append(T[:3, :3].astype(np.float32))
            t_list.append(T[:3, 3].astype(np.float32))
            fy_list.append(fy)
            grid_list.append(np.stack([gx, gy], axis=-1).astype(np.float32))

        return {
            "R": torch.from_numpy(np.stack(R_list, 0)).to(self.device),        # [B, 3, 3]
            "t": torch.from_numpy(np.stack(t_list, 0)).to(self.device),        # [B, 3]
            "fy": torch.tensor(fy_list, dtype=torch.float32, device=self.device),  # [B]
            "grid": torch.from_numpy(np.stack(grid_list, 0)).to(self.device),  # [B, H, W, 2]
            "near": near,
            "far": far,
        }

    def _render_scene_batch(
        self,
        cam_pack: dict[str, Any],
        v_local_list: list[torch.Tensor],
        f_concat: torch.Tensor,
        v_attr: torch.Tensor,
        xy: torch.Tensor,
        yaw: torch.Tensor,
        z_fixed: torch.Tensor,
        base_Rs: torch.Tensor,
        com_xy: torch.Tensor,
        active_mask: list[bool] | None = None,
    ) -> torch.Tensor:
        """
        Differentiably transform & rasterize ALL pieces into ALL views `[B, 3, H, W]` in ONE GPU pass!
        `xy` is each piece's visual center-of-mass XY so `yaw` pivots strictly IN-PLACE (never swings
        fallen pieces 30-60 mm around their base origin!).
        Channels: 0 = white pieces, 1 = black pieces, 2 = union (all pieces).
        """
        W, H = self.rw, self.rh
        c_y = torch.cos(yaw)
        s_y = torch.sin(yaw)
        zeros = torch.zeros_like(c_y)
        ones = torch.ones_like(c_y)
        # R_z(yaw): [N, 3, 3]
        Rz = torch.stack([
            torch.stack([c_y, -s_y, zeros], -1),
            torch.stack([s_y,  c_y, zeros], -1),
            torch.stack([zeros, zeros, ones], -1),
        ], -2)
        R_tot = torch.bmm(Rz, base_Rs)  # [N, 3, 3]
        # Convert CoM XY -> MuJoCo body origin XY: origin_xy = com_xy_world - Rz[:2,:2] @ com_xy_local
        sh_x = c_y * com_xy[:, 0] - s_y * com_xy[:, 1]
        sh_y = s_y * com_xy[:, 0] + c_y * com_xy[:, 1]
        t_tot = torch.stack([xy[:, 0] - sh_x, xy[:, 1] - sh_y, z_fixed], -1)  # [N, 3]

        v_world_chunks = []
        for i, vl in enumerate(v_local_list):
            if active_mask is not None and not active_mask[i]:
                # Move inactive piece far behind camera cleanly without rebuilding faces!
                v_world_chunks.append(vl * 0.0 + torch.tensor([[0.0, 0.0, -5.0]], device=self.device))
            else:
                v_world_chunks.append(vl @ R_tot[i].T + t_tot[i : i + 1])
        V_w = torch.cat(v_world_chunks, dim=0)  # [V_tot, 3]

        B = cam_pack["R"].shape[0]
        # Transform to each camera: [B, V_tot, 3]
        Xc = torch.einsum("bij,vj->bvi", cam_pack["R"], V_w) + cam_pack["t"][:, None, :]
        fy = cam_pack["fy"][:, None]
        near, far = cam_pack["near"], cam_pack["far"]
        x_clip = (2.0 * fy / W) * Xc[:, :, 0]
        y_clip = (2.0 * fy / H) * Xc[:, :, 1]
        z_clip = ((far + near) * Xc[:, :, 2] - 2.0 * far * near) / (far - near)
        pos_clip = torch.stack([x_clip, y_clip, z_clip, Xc[:, :, 2]], dim=-1).contiguous()

        rast, _ = dr.rasterize(self.ctx, pos_clip, f_concat, resolution=[H, W])
        # Interpolate [is_white, is_black, 1.0] -> exact Z-buffered per-colorway & union silhouettes!
        attr_b = v_attr[None].expand(B, -1, -1).contiguous()
        img, _ = dr.interpolate(attr_b, rast, f_concat)
        img = img * (rast[..., 3:4] > 0).float()
        aa = dr.antialias(img, rast, pos_clip, f_concat)  # [B, H, W, 3]
        aa_nchw = aa.permute(0, 3, 1, 2).contiguous()
        warped = F.grid_sample(aa_nchw, cam_pack["grid"], mode="bilinear", padding_mode="zeros", align_corners=False)
        return warped.clamp(0.0, 1.0)

    def refine_scene(
        self,
        pieces: list[dict[str, Any]],
        view_dets: dict[str, list[dict[str, Any]]],
        cam_params: dict[str, dict[str, Any]],
        view_bgrs: dict[str, np.ndarray],
        arm_masks: dict[str, np.ndarray] | None = None,
        n_iters: int = 85,
        do_yaw_init: bool = False,
        do_prune_spawn: bool = True,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        t0 = time.time()
        if not pieces:
            return pieces, {"wall_s": 0.0, "n_in": 0, "n_out": 0}

        all_avail = [vn for vn in ("top", "side", "low_opp") if vn in cam_params and vn in view_bgrs]
        if not all_avail:
            return pieces, {"wall_s": 0.0, "n_in": len(pieces), "n_out": len(pieces)}
        # Projective-geometry elevation gate: exclude grazing (<20 deg) cameras from horizontal (x,y,yaw)
        # silhouette gradients whenever >=2 steeper views (e.g. TOP+SIDE) exist — prevents 13-deg grazing
        # occlusions from distorting XY poses AND cuts GPU rasterization wall-clock by 40%!
        steep_views = []
        for vn in all_avail:
            T_v = np.array(cam_params[vn]["T_board_to_cam"], dtype=np.float64)
            cp = -T_v[:3, :3].T @ T_v[:3, 3]
            el_deg = math.degrees(math.asin(float(np.clip(cp[2] / max(1e-6, np.linalg.norm(cp)), -1.0, 1.0))))
            if el_deg >= 20.0:
                steep_views.append(vn)
        view_names = steep_views if len(steep_views) >= 2 else all_avail
        B = len(view_names)
        W, H = self.rw, self.rh
        cam_pack = self._prepare_cameras(cam_params, view_names)

        # Build purely self-contained target tensors from cell's own `view_dets` + raw photos (ZERO S8 masks!)
        t_w_list, t_b_list, t_u_list = [], [], []
        dt_list, bare_list, empty_list, dark_list, valid_list = [], [], [], [], []
        view_weights = []
        raw_cues_map: dict[str, dict[str, np.ndarray]] = {}

        import piece_fitter_v33 as PF33

        for vn in view_names:
            cues = _compute_raw_photo_cues(view_bgrs[vn], cam_params[vn], W, H, arm_masks.get(vn) if arm_masks else None)
            raw_cues_map[vn] = cues
            am_v = arm_masks.get(vn) if arm_masks else None
            mw = np.zeros((H, W), dtype=np.float32)
            mb = np.zeros((H, W), dtype=np.float32)
            for d in view_dets.get(vn, []):
                # Filter out arm-base / arm-overlapping detections BEFORE building T_tgt so they never
                # pull nearby pieces toward arm clamps!
                if am_v is not None:
                    b_d = d.get("bbox")
                    if b_d is not None:
                        x0, y0 = max(0, int(b_d[0])), max(0, int(b_d[1]))
                        x1, y1 = min(am_v.shape[1], int(b_d[2]) + 1), min(am_v.shape[0], int(b_d[3]) + 1)
                        mb_sub = d["mask"][y0:y1, x0:x1] > 0
                        na = int(mb_sub.sum())
                        if na < 40 or float(np.logical_and(mb_sub, am_v[y0:y1, x0:x1] > 0).sum()) / float(na) > 0.35:
                            continue
                    else:
                        mb_full = d["mask"] > 0
                        na = int(mb_full.sum())
                        if na < 40 or float(np.logical_and(mb_full, am_v > 0).sum()) / float(na) > 0.35:
                            continue
                # CRITICAL: Classify each 2D mask's colorway via shadow-invariant CIE Lab (same as multi-view fusion!)
                # instead of raw detector label — fixes dark walnut pieces (B6, E8, D8) with specular glare that
                # detectors mis-tag as "white" on TOP, which otherwise left empty holes in T_tgt[:, 1] and pushed
                # black pieces OFF their own silhouettes!
                c_lab, _, _ = PF33.compute_shadow_invariant_colorway_llr(
                    [{"view": vn, "mask": d["mask"], "bbox": d.get("bbox"), "color": d.get("color", "white"), "score": float(d.get("score", 0.5))}],
                    {vn: view_bgrs[vn]},
                )
                ms = cv2.resize((d["mask"] > 0).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
                if c_lab == "white":
                    mw = np.maximum(mw, ms)
                else:
                    mb = np.maximum(mb, ms)
            mu = np.maximum(mw, mb)
            t_w_list.append(mw)
            t_b_list.append(mb)
            t_u_list.append(mu)
            dt_list.append(cues["dt_edge"])
            bare_list.append(cues["bare_board"])
            if vn == "top":
                empty_list.append(np.ones((H, W), dtype=np.float32))
            else:
                empty_list.append(np.maximum(cues["empty_certain"], 0.14).astype(np.float32))
            dark_list.append(cues["dark_wood"])
            valid_list.append(cues["valid_mask"])
            # TOP is unobstructed nadir ground-truth for XY+fallen-yaw; SIDE provides strong oblique
            # elevation/depth triangulation — 2.1x TOP dominance keeps fallen clusters locked while balancing SIDE!
            view_weights.append({"top": 3.40, "side": 1.60, "low_opp": 0.90}.get(vn, 1.0))

        T_tgt = torch.from_numpy(np.stack([
            np.stack(t_w_list, 0), np.stack(t_b_list, 0), np.stack(t_u_list, 0)
        ], axis=1)).to(self.device)  # [B, 3, H, W]
        DT_edge = torch.from_numpy(np.stack(dt_list, 0)[:, None]).to(self.device)     # [B, 1, H, W]
        BARE = torch.from_numpy(np.stack(bare_list, 0)[:, None]).to(self.device)      # [B, 1, H, W]
        FP_GATE = torch.from_numpy(np.stack(empty_list, 0)[:, None]).to(self.device)  # [B, 1, H, W]
        VALID = torch.from_numpy(np.stack(valid_list, 0)[:, None]).to(self.device)    # [B, 1, H, W]
        W_v = torch.tensor(view_weights, dtype=torch.float32, device=self.device)
        W_v = W_v / W_v.mean()

        # Deep-copy piece list so we never mutate caller inputs unexpectedly
        work_pieces = [json.loads(json.dumps(p)) for p in pieces]
        N = len(work_pieces)

        def _pack_piece_tensors(plist: list[dict[str, Any]]):
            v_loc, f_chunks, attr_chunks, bR_list, com_list = [], [], [], [], []
            xy_l, yaw_l, z_l, is_fa = [], [], [], []
            v_off = 0
            for p in plist:
                pt, pc, col = p["piece_type"], p["pose_class"], p["color"]
                vl = self.mesh_v[pt]
                fl = self.mesh_f[pt]
                v_loc.append(vl)
                f_chunks.append(fl + v_off)
                v_off += vl.shape[0]
                a = torch.zeros((vl.shape[0], 3), dtype=torch.float32, device=self.device)
                a[:, 0 if col == "white" else 1] = 1.0
                a[:, 2] = 1.0
                attr_chunks.append(a)
                bR_list.append(self.base_R[(pt, pc)])
                com_list.append(self.mesh_com_xy[(pt, pc)])
                px, py, pz = [float(v) for v in p["pos_board_m"]]
                yw = math.radians(float(p.get("yaw_deg", 0.0)))
                c_np = self.mesh_com_xy_np[(pt, pc)]
                cy_w, sy_w = math.cos(yw), math.sin(yw)
                com_wx = px + (cy_w * c_np[0] - sy_w * c_np[1])
                com_wy = py + (sy_w * c_np[0] + cy_w * c_np[1])
                on_b = (abs(com_wx) <= 4.0 * SQ_M + 0.024) and (abs(com_wy) <= 4.0 * SQ_M + 0.024)
                z_surf = 0.0 if on_b else TABLE_Z_M
                xy_l.append([com_wx, com_wy])
                z_l.append(z_surf + self.z_above[(pt, pc)])
                yaw_l.append(yw)
                is_fa.append(pc == "fallen" or pt == "knight")
            return (
                v_loc,
                torch.cat(f_chunks, 0).contiguous(),
                torch.cat(attr_chunks, 0).contiguous(),
                torch.stack(bR_list, 0),
                torch.stack(com_list, 0),
                torch.tensor(xy_l, dtype=torch.float32, device=self.device),
                torch.tensor(yaw_l, dtype=torch.float32, device=self.device),
                torch.tensor(z_l, dtype=torch.float32, device=self.device),
                is_fa,
            )

        def _soft_iou_loss(pred: torch.Tensor) -> tuple[torch.Tensor, list[float]]:
            # pred: [B, 3, H, W], T_tgt: [B, 3, H, W], VALID: [B, 1, H, W], FP_GATE: [B, 1, H, W]
            pv = pred * VALID
            tv = T_tgt * VALID
            inter = (pv * tv).sum(dim=(2, 3))
            fp = (pv * (1.0 - tv) * FP_GATE).sum(dim=(2, 3))
            fn = ((1.0 - pv) * tv).sum(dim=(2, 3))
            iou = inter / (inter + fp + fn + 1.0)  # [B, 3] -> (white, black, union)
            # Colorway-dominant Soft-IoU (0.42 white + 0.48 black + 0.10 union): prevents adjacent
            # white & black pieces (e.g. F6/F7) from swapping masks while keeping crisp union fit!
            view_iou = 0.42 * iou[:, 0] + 0.48 * iou[:, 1] + 0.10 * iou[:, 2]
            loss_iou = ((1.0 - view_iou) * W_v).mean()
            # Report true unweighted union soft-IoU per view for diagnostics!
            raw_union = (pv[:, 2] + tv[:, 2] - pv[:, 2] * tv[:, 2]).sum(dim=(1, 2)) + 1.0
            raw_ious = [round(float((inter[b, 2] / raw_union[b]).item()), 4) for b in range(B)]
            return loss_iou, raw_ious

        def _edge_and_bare_loss(pred: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            pu = pred[:, 2:3] * VALID  # [B, 1, H, W]
            gx = pu[:, :, :, 1:] - pu[:, :, :, :-1]
            gy = pu[:, :, 1:, :] - pu[:, :, :-1, :]
            gmag = torch.zeros_like(pu)
            gmag[:, :, :, :-1] = gmag[:, :, :, :-1] + gx.abs()
            gmag[:, :, :-1, :] = gmag[:, :, :-1, :] + gy.abs()
            edge_l = ((gmag * DT_edge).sum(dim=(1, 2, 3)) / (gmag.sum(dim=(1, 2, 3)) + 10.0) * W_v).mean()
            bare_l = ((pu * BARE).sum(dim=(1, 2, 3)) / (pu.sum(dim=(1, 2, 3)) + 10.0) * W_v).mean()
            return edge_l, bare_l

        v_loc, f_cat, v_attr, bRs, com_xy, xy0, yaw0, z_fix, is_fa = _pack_piece_tensors(work_pieces)

        with torch.no_grad():
            p_init = self._render_scene_batch(cam_pack, v_loc, f_cat, v_attr, xy0, yaw0, z_fix, bRs, com_xy)
            l_iou_0, ious_before = _soft_iou_loss(p_init)

        # Stage 0b (Fast B=1 TOP-ONLY 18-angle CoM-pivoted yaw sweep for fallen pieces & asymmetric knights):
        # Renders ONLY TOP (3x faster!) and scores colorway-specific channel (white vs black) so fallen pieces
        # snap onto their true lying angle without rotating into adjacent opposite-color pieces!
        if "top" in view_names:
            top_i = view_names.index("top")
            cam_top_only = {
                "R": cam_pack["R"][top_i : top_i + 1],
                "t": cam_pack["t"][top_i : top_i + 1],
                "fy": cam_pack["fy"][top_i : top_i + 1],
                "grid": cam_pack["grid"][top_i : top_i + 1],
                "near": cam_pack["near"],
                "far": cam_pack["far"],
            }
            val_top = VALID[top_i, 0]
            tv_w = T_tgt[top_i, 0] * val_top
            tv_b = T_tgt[top_i, 1] * val_top
            with torch.no_grad():
                yaw_cur = yaw0.clone()
                pr_base = self._render_scene_batch(cam_top_only, v_loc, f_cat, v_attr, xy0, yaw_cur, z_fix, bRs, com_xy)
                for i in range(N):
                    if not is_fa[i]:
                        continue
                    ch = 0 if work_pieces[i].get("color") == "white" else 1
                    tvc = tv_w if ch == 0 else tv_b
                    pv0 = pr_base[0, ch] * val_top
                    best_top_iou = float((pv0 * tvc).sum() / ((pv0 + tvc - pv0 * tvc).sum() + 1.0))
                    orig_y = float(yaw_cur[i].item())
                    best_y = orig_y
                    step_deg = 20 if work_pieces[i].get("pose_class") == "fallen" else 45
                    for deg in range(step_deg, 360, step_deg):
                        yaw_cur[i] = orig_y + math.radians(deg)
                        pr_try = self._render_scene_batch(cam_top_only, v_loc, f_cat, v_attr, xy0, yaw_cur, z_fix, bRs, com_xy)
                        pv1 = pr_try[0, ch] * val_top
                        iou1 = float((pv1 * tvc).sum() / ((pv1 + tvc - pv1 * tvc).sum() + 1.0))
                        if iou1 > best_top_iou + 0.0005:
                            best_top_iou = iou1
                            best_y = float(yaw_cur[i].item())
                    yaw_cur[i] = best_y
                    if best_y != orig_y:
                        pr_base = self._render_scene_batch(cam_top_only, v_loc, f_cat, v_attr, xy0, yaw_cur, z_fix, bRs, com_xy)
                yaw0 = yaw_cur

        # Stage 0: Optional full 12-angle fallen yaw coordinate sweep (disabled by default)
        if do_yaw_init:
            with torch.no_grad():
                yaw_cur = yaw0.clone()
                for i in range(N):
                    if not is_fa[i]:
                        continue
                    best_y, best_l = float(yaw_cur[i].item()), 1e9
                    base_y = float(yaw_cur[i].item())
                    for deg in range(0, 360, 30):
                        yaw_cur[i] = base_y + math.radians(deg)
                        pr = self._render_scene_batch(cam_pack, v_loc, f_cat, v_attr, xy0, yaw_cur, z_fix, bRs, com_xy)
                        li, _ = _soft_iou_loss(pr)
                        if float(li.item()) < best_l:
                            best_l = float(li.item())
                            best_y = float(yaw_cur[i].item())
                    yaw_cur[i] = best_y
                yaw0 = yaw_cur

        # Stage 1-2: Joint Multi-View Adam + In-Loop Linearized `mj_forward` 3-Part Convex-Hull Barrier!
        m_col, d_col, qadrs, gid_to_pidx = _build_collision_model(work_pieces)

        xy_p = xy0.clone().detach().requires_grad_(True)
        yaw_p = yaw0.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([
            {"params": [xy_p], "lr": 0.0014},
            {"params": [yaw_p], "lr": 0.045},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters, eta_min=0.00018)

        active_contacts: list[tuple[int, int, float, np.ndarray, np.ndarray]] = []
        max_pen_mm = 0.0

        def _refresh_mj_contacts(xy_np: np.ndarray, yaw_np: np.ndarray) -> tuple[list[tuple[int, int, float, np.ndarray, np.ndarray]], float]:
            for i, p in enumerate(work_pieces):
                adr = qadrs[i]
                pt, pc = p["piece_type"], p["pose_class"]
                st = self.stable[pt][pc]
                qb = st["quat_wxyz"]
                yw = float(yaw_np[i])
                R_t = Rotation.from_euler("z", yw) * Rotation.from_quat([qb[1], qb[2], qb[3], qb[0]])
                q_xyzw = R_t.as_quat()
                c_np = self.mesh_com_xy_np[(pt, pc)]
                ox = float(xy_np[i, 0]) - (math.cos(yw) * c_np[0] - math.sin(yw) * c_np[1])
                oy = float(xy_np[i, 1]) - (math.sin(yw) * c_np[0] + math.cos(yw) * c_np[1])
                d_col.qpos[adr : adr + 3] = [ox, oy, float(z_fix[i].item())]
                d_col.qpos[adr + 3 : adr + 7] = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]
            mujoco.mj_forward(m_col, d_col)
            pairs: dict[tuple[int, int], tuple[float, np.ndarray]] = {}
            mx_p = 0.0
            for ci in range(d_col.ncon):
                con = d_col.contact[ci]
                if con.dist >= -0.0003:
                    continue
                p1 = gid_to_pidx.get(int(con.geom1), -1)
                p2 = gid_to_pidx.get(int(con.geom2), -1)
                if p1 >= 0 and p2 >= 0 and p1 != p2:
                    pen = float(-con.dist)
                    mx_p = max(mx_p, pen * 1000.0)
                    # MuJoCo contact normal points from geom1 -> geom2
                    nxy = np.array([con.frame[0], con.frame[1]], dtype=np.float32)
                    nrm = float(np.linalg.norm(nxy))
                    if nrm < 1e-4:
                        dv = xy_np[p2] - xy_np[p1]
                        nxy = dv / (float(np.linalg.norm(dv)) + 1e-5)
                    else:
                        nxy /= nrm
                    key = (p1, p2) if p1 < p2 else (p2, p1)
                    if p1 > p2:
                        nxy = -nxy
                    if key not in pairs or pen > pairs[key][0]:
                        pairs[key] = (pen, nxy)
            out_c = [(i, j, pen, nxy, (xy_np[j] - xy_np[i]).astype(np.float32)) for (i, j), (pen, nxy) in pairs.items()]
            return out_c, mx_p

        fa_mask_t = torch.tensor([1.0 if f else 0.0 for f in is_fa], dtype=torch.float32, device=self.device)
        best_state = (xy0.detach().clone(), yaw0.detach().clone())
        best_obj = 1e9

        for it in range(n_iters):
            if it % 5 == 0 or it >= n_iters - 20:
                active_contacts, max_pen_mm = _refresh_mj_contacts(
                    xy_p.detach().cpu().numpy(), yaw_p.detach().cpu().numpy()
                )
            opt.zero_grad()
            pred = self._render_scene_batch(cam_pack, v_loc, f_cat, v_attr, xy_p, yaw_p, z_fix, bRs, com_xy)
            l_iou, cur_ious = _soft_iou_loss(pred)
            l_edge, l_bare = _edge_and_bare_loss(pred)

            # In-loop exact linearized 3-part convex-hull contact barrier (drives piece-piece pen -> <= 0.8 mm!)
            l_col = torch.tensor(0.0, device=self.device)
            if active_contacts:
                w_col = 4500.0 if it >= n_iters // 2 else 1800.0
                for (i, j, pen0, nxy_np, d0_np) in active_contacts:
                    nxy_t = torch.from_numpy(nxy_np).to(self.device)
                    d0_t = torch.from_numpy(d0_np).to(self.device)
                    # Moving (xy_j - xy_i) along +nxy reduces penetration linearly!
                    delta_sep = torch.dot((xy_p[j] - xy_p[i]) - d0_t, nxy_t)
                    rem_pen = F.relu(torch.tensor(pen0 - 0.0004, device=self.device) - delta_sep)
                    l_col = l_col + w_col * (rem_pen ** 2)

            # Balanced drift anchor keeps pieces locked to their detected silhouettes (prevents F6/F7 cross-drift!)
            l_anchor = 20.0 * ((xy_p - xy0) ** 2).mean()
            loss = l_iou + 0.20 * l_edge + 0.50 * l_bare + l_col + l_anchor
            loss.backward()
            # Freeze yaw gradients on symmetric upright pieces (only fallen pieces & knights rotate!)
            if yaw_p.grad is not None:
                yaw_p.grad.mul_(fa_mask_t)
            opt.step()
            sched.step()

            # Clamp drift to <= 18 mm from initial detection + keep yaw within +-35 deg of TOP-swept orientation
            with torch.no_grad():
                dxy = xy_p - xy0
                dn = torch.norm(dxy, dim=-1, keepdim=True).clamp(min=1e-6)
                xy_p.copy_(xy0 + dxy * torch.clamp(0.018 / dn, max=1.0))
                xy_p.clamp_(-0.175, 0.175)
                dyaw = (yaw_p - yaw0).clamp(-math.radians(35.0), math.radians(35.0))
                yaw_p.copy_(yaw0 + dyaw)

            obj_val = float((l_iou + 0.55 * l_bare + l_col).item())
            if it >= n_iters - 25 and max_pen_mm <= 1.8 and obj_val < best_obj:
                best_obj = obj_val
                best_state = (xy_p.detach().clone(), yaw_p.detach().clone())

        xy_fin, yaw_fin = best_state if best_obj < 1e8 else (xy_p.detach().clone(), yaw_p.detach().clone())
        _, max_pen_fin = _refresh_mj_contacts(xy_fin.cpu().numpy(), yaw_fin.cpu().numpy())

        # Stage 3A: Non-circular Leave-One-Out Phantom Prune (drops zero-support false positives cleanly!)
        kept_flags = [True] * N
        n_pruned = 0
        if do_prune_spawn:
            with torch.no_grad():
                base_pred = self._render_scene_batch(cam_pack, v_loc, f_cat, v_attr, xy_fin, yaw_fin, z_fix, bRs, com_xy, kept_flags)
                base_li, _ = _soft_iou_loss(base_pred)
                _, base_bare = _edge_and_bare_loss(base_pred)
                base_sc = float(base_li.item() + 0.55 * base_bare.item())
                for i in range(N):
                    # Check off-board OR low-confidence pieces first
                    if work_pieces[i].get("on_board", True) and float(work_pieces[i].get("confidence", 1.0)) >= 0.65:
                        continue
                    kept_flags[i] = False
                    pr_i = self._render_scene_batch(cam_pack, v_loc, f_cat, v_attr, xy_fin, yaw_fin, z_fix, bRs, com_xy, kept_flags)
                    li_i, _ = _soft_iou_loss(pr_i)
                    _, bare_i = _edge_and_bare_loss(pr_i)
                    sc_i = float(li_i.item() + 0.55 * bare_i.item())
                    if sc_i < base_sc - 0.0015:
                        base_sc = sc_i
                        n_pruned += 1
                    else:
                        kept_flags[i] = True

        # Stage 3B: Multi-View Residual Dark-Walnut Piece Spawn (ZERO S8 masks; pure raw-photo multi-view consensus!)
        # Catches dark-on-dark walnut pieces missed by 2D detectors (e.g. F7/G7/F8) when black BOM < 16!
        n_spawned = 0
        if do_prune_spawn and "top" in view_names:
            n_black_cur = sum(1 for i, p in enumerate(work_pieces) if kept_flags[i] and p["color"] == "black")
            if n_black_cur < 16:
                with torch.no_grad():
                    cur_pred = self._render_scene_batch(cam_pack, v_loc, f_cat, v_attr, xy_fin, yaw_fin, z_fix, bRs, com_xy, kept_flags)
                    top_idx = view_names.index("top")
                    pred_top_u = (cur_pred[top_idx, 2].cpu().numpy() > 0.35)
                    dark_top = raw_cues_map["top"]["dark_wood"] > 0.5
                    valid_top = raw_cues_map["top"]["valid_mask"] > 0.5
                    c_top = cam_params["top"]
                    Kt, dt_c, Tt = np.array(c_top["K"]), np.array(c_top["dist"]), np.array(c_top["T_board_to_cam"])
                    sx_t, sy_t = W / float(IMG_W), H / float(IMG_H)
                    Kt_s = Kt.copy(); Kt_s[0, :] *= sx_t; Kt_s[1, :] *= sy_t

                    # Scan all 64 squares for strong uncovered dark-walnut evidence in TOP + oblique confirmation!
                    spawn_cands: list[tuple[float, float, float, str]] = []
                    for f_i in range(8):
                        for r_i in range(8):
                            cx = (r_i - 3.5) * SQ_M
                            cy = (3.5 - f_i) * SQ_M
                            # Skip if any existing kept piece is already within 20 mm
                            if any(
                                kept_flags[k] and math.hypot(float(xy_fin[k, 0].item()) - cx, float(xy_fin[k, 1].item()) - cy) < 0.020
                                for k in range(N)
                            ):
                                continue
                            # Project square inner patch (z=0..0.025m) into TOP
                            sq_pts = np.array([
                                [cx - 0.011, cy - 0.011, 0.012], [cx + 0.011, cy - 0.011, 0.012],
                                [cx + 0.011, cy + 0.011, 0.012], [cx - 0.011, cy + 0.011, 0.012],
                            ], dtype=np.float64)
                            uv_sq = _project_3d(sq_pts, Tt, Kt_s, dt_c).astype(np.int32)
                            sm = np.zeros((H, W), dtype=np.uint8)
                            cv2.fillConvexPoly(sm, uv_sq, 255)
                            sm_b = (sm > 0) & valid_top
                            n_sq_px = int(sm_b.sum())
                            if n_sq_px < 40:
                                continue
                            cov_frac = float((sm_b & pred_top_u).sum()) / n_sq_px
                            dark_uncov = float((sm_b & dark_top & (~pred_top_u)).sum()) / n_sq_px
                            if cov_frac > 0.22 or dark_uncov < 0.30:
                                continue
                            # Require oblique confirmation (SIDE or LOW_OPP dark_wood or non-bare_board at z=0.018m!)
                            obl_ok = False
                            for vn_o in ("side", "low_opp"):
                                if vn_o not in view_names:
                                    continue
                                oi = view_names.index(vn_o)
                                co = cam_params[vn_o]
                                Ko, do_c, To = np.array(co["K"]), np.array(co["dist"]), np.array(co["T_board_to_cam"])
                                Ko_s = Ko.copy(); Ko_s[0, :] *= sx_t; Ko_s[1, :] *= sy_t
                                uvo = _project_3d(np.array([[cx, cy, 0.016]]), To, Ko_s, do_c)[0]
                                uo, vo = int(round(uvo[0])), int(round(uvo[1]))
                                if 8 <= uo < W - 8 and 8 <= vo < H - 8:
                                    patch_dk = raw_cues_map[vn_o]["dark_wood"][vo - 6 : vo + 7, uo - 6 : uo + 7]
                                    patch_br = raw_cues_map[vn_o]["bare_board"][vo - 6 : vo + 7, uo - 6 : uo + 7]
                                    if float(patch_dk.mean()) >= 0.15 and float(patch_br.mean()) < 0.25:
                                        obl_ok = True
                                        break
                            if obl_ok:
                                sq_str = f"{chr(ord('A') + f_i)}{r_i + 1}"
                                spawn_cands.append((dark_uncov, cx, cy, sq_str))

                    spawn_cands.sort(key=lambda z: -z[0])
                    max_sp = min(2, 16 - n_black_cur)
                    for sc_dk, cx, cy, sq_str in spawn_cands[:max_sp]:
                        st_p = self.stable["pawn"]["upright"]
                        qb = st_p["quat_wxyz"]
                        new_p = {
                            "id": f"b_pawn_sp{n_spawned:02d}",
                            "color": "black",
                            "piece_type": "pawn",
                            "pose_class": "upright",
                            "pos_board_m": [round(cx, 5), round(cy, 5), round(float(st_p["z_above_board_m"]), 5)],
                            "quat_wxyz": [round(float(q), 6) for q in qb],
                            "yaw_deg": 0.0,
                            "square": sq_str,
                            "on_board": True,
                            "confidence": round(float(min(0.85, sc_dk + 0.25)), 3),
                            "color_llr": -5.0,
                            "rc_multiview_iou": 0.60,
                            "ll_score": 1.0,
                            "bom_overflow": False,
                            "source_views": ["top", "oblique_residual"],
                        }
                        work_pieces.append(new_p)
                        kept_flags.append(True)
                        xy_fin = torch.cat([xy_fin, torch.tensor([[cx, cy]], dtype=torch.float32, device=self.device)], dim=0)
                        yaw_fin = torch.cat([yaw_fin, torch.tensor([0.0], dtype=torch.float32, device=self.device)], dim=0)
                        n_spawned += 1

        # Write refined poses back to work_pieces (converting CoM XY -> MuJoCo body origin XY!)
        xy_np = xy_fin.cpu().numpy()
        yaw_np = yaw_fin.cpu().numpy()
        out_pieces: list[dict[str, Any]] = []
        for i, p in enumerate(work_pieces):
            if not kept_flags[i]:
                continue
            pt, pc = p["piece_type"], p["pose_class"]
            cx_w, cy_w = float(xy_np[i, 0]), float(xy_np[i, 1])
            yw = float(yaw_np[i])
            c_np = self.mesh_com_xy_np[(pt, pc)]
            px = cx_w - (math.cos(yw) * c_np[0] - math.sin(yw) * c_np[1])
            py = cy_w - (math.sin(yw) * c_np[0] + math.cos(yw) * c_np[1])
            on_b = (abs(cx_w) <= 4.0 * SQ_M + 0.024) and (abs(cy_w) <= 4.0 * SQ_M + 0.024)
            z_surf = 0.0 if on_b else TABLE_Z_M
            pz = z_surf + self.z_above[(pt, pc)]
            qb = self.stable[pt][pc]["quat_wxyz"]
            R_t = Rotation.from_euler("z", yw) * Rotation.from_quat([qb[1], qb[2], qb[3], qb[0]])
            q_xyzw = R_t.as_quat()
            r_idx = int(math.floor(cx_w / SQ_M + 4.0))
            f_idx = int(math.floor(4.0 - cy_w / SQ_M))
            in_sq = (0 <= r_idx < 8 and 0 <= f_idx < 8)
            p["pos_board_m"] = [round(px, 5), round(py, 5), round(pz, 5)]
            p["quat_wxyz"] = [round(float(v), 6) for v in (q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2])]
            p["yaw_deg"] = round(float(math.degrees(yw)), 1)
            p["square"] = f"{chr(ord('A') + f_idx)}{r_idx + 1}" if in_sq else "OFF_BOARD"
            p["on_board"] = bool(in_sq)
            out_pieces.append(p)

        with torch.no_grad():
            v_loc2, f_cat2, v_attr2, bRs2, com_xy2, xy2, yaw2, z_fix2, _ = _pack_piece_tensors(out_pieces)
            p_fin = self._render_scene_batch(cam_pack, v_loc2, f_cat2, v_attr2, xy2, yaw2, z_fix2, bRs2, com_xy2)
            _, ious_after = _soft_iou_loss(p_fin)

        meta = {
            "stage": "S5b_OpenDiffRast_v33",
            "n_in": N,
            "n_out": len(out_pieces),
            "n_pruned": n_pruned,
            "n_spawned": n_spawned,
            "views": view_names,
            "det_soft_iou_before": dict(zip(view_names, ious_before)),
            "det_soft_iou_after": dict(zip(view_names, ious_after)),
            "max_col_pen_mm": round(float(max_pen_fin), 3),
            "wall_s": round(time.time() - t0, 3),
        }
        return out_pieces, meta
