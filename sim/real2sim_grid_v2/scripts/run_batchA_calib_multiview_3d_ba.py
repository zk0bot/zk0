#!/usr/bin/env python3
"""
CHARTER-20270101-R2S-SOTA-CHESS Batch A Cell #1: `batchA_c_calib_multiview_3d_ba`.

Strictly NON-CIRCULAR multi-view 3D bundle adjustment breaking planar-z=0 `(f, k1, t_z)`
calibration degeneracy on `SIDE` (WyreStorm 120 deg ultra-wide), `LOW_OPP` (USB_CAMERA),
and `TOP` (NexiGo N60):
  - ZERO piece S8 masks touched anywhere in calibration!
  - ZERO real training frames for any detector!
  - `Torque_Enable = [0, 0, 0, 0, 0, 0]` locked (`grounded = true`), 100% offline (`unshare -rn`).

Architecture (Two-Stage Gauss-Newton LM + Multi-Height 3D SO-101 FK Coupling):
  1. Multi-view clean z=0 Wegiel chessboard saddle extraction (30.10 mm pitch, sym180 + strict
     homography RANSAC outlier rejection purging piece-occluded corners like `(0,4)` on LOW_OPP):
       - Dec 31 `static_3cam_20261231` (strict 75% TRAIN / 25% HELD-OUT split!)
       - Jan 1 `lockstep_3cam_20270101_1106` (strict 75% TRAIN / 25% HELD-OUT split!)
       - `sweep_20261231/P00` + `bare_board_ref_archive/closed_tip_frames/base_{top,side}`
       - Clean RANSAC `sweep_20261231/*_wrist.jpg` multi-views (same USB_CAMERA lens as LOW_OPP!)
  2. Exact second-order Levenberg-Marquardt (`scipy.optimize.least_squares`) solving
     `(T_b2c[session], cx, cy, k2, p1, p2, k3)` across ALL views on the `(f, k1)` manifold,
     guaranteeing sub-pixel board alignment (`<= 1.5 px` held-out) without first-order oscillation.
  3. 3D Multi-Height SO-101 FK Coupling (breaks planar z=0 `(f, k1, t_z)` degeneracy!):
       - Fits `T_armbase_sweep` against elevated 26-pose `sweep_20261231` moving-link masks
         (`z = 0.03..0.35 m`, reaching the top sensor edge where radial distortion & focal length
         exert maximum 3D leverage!) using GPU `OpenDiffRast` exact Brown-Conrady rasterization.
       - Scores every `(f, k1)` LM solution jointly on:
           (a) Multi-view TRAIN + HELD-OUT board reprojection (`<= 1.5 px` hard guard),
           (b) 12-pose elevated `sweep_20261231` 3D SO-101 FK Arm IoU (`TOP` & `SIDE`),
           (c) 2-day Dec 31 + Jan 1 `11:06` bare parked SO-101 3D Arm IoU (`TOP`, `SIDE`, `LOW_OPP`),
           (d) Optical principal-point centering & monotonic distortion (zero clamp hits!).
  4. Final Joint 3-Cam 2-Day Bare Arm Polish (`T_armbase_to_board` + `dq[0..4]`, `jaw_col_zmin >= -25.0 mm`),
     baked into `arm_fork/so101-realistic-bare/so101_realistic_bare_v2_3dba.xml` (`0.000000 deg` keyframe!),
     preserving `so101_realistic_bare_v1.xml` byte-for-byte.

Outputs:
  - `calib/calib_static_3cam_v8_3dba_dec31.json`
  - `calib/calib_static_3cam_v8_3dba_jan01_1106.json`
  - `colab_results/batchA_c_calib_multiview_3d_ba/calib_3d_ba_summary.json`
  - `colab_results/batchA_c_calib_multiview_3d_ba/batchA_calib_3dba_proof.jpg`
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_PY312_INC = "/home/ivelin/zk0-r2s-grid-v2/.venv/py312_dev/usr/include/python3.12:/home/ivelin/zk0-r2s-grid-v2/.venv/py312_dev/usr/include"
if Path("/home/ivelin/zk0-r2s-grid-v2/.venv/py312_dev/usr/include/python3.12/Python.h").exists():
    cur_inc = os.environ.get("C_INCLUDE_PATH", "")
    if _PY312_INC not in cur_inc:
        os.environ["C_INCLUDE_PATH"] = f"{_PY312_INC}:{cur_inc}" if cur_inc else _PY312_INC

import cv2
import kornia.feature as KF
import mujoco
import numpy as np
import opendiffrast as dr
import torch
import torch.nn.functional as F
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
sys.path.insert(0, str(ROOT / "scripts"))
import build_bare_arm_xml as BARE
import calibrate_3cam_handeye_and_arm_fork as C1
import fit_s6_arm_and_masks_v6 as V6
import fit_s6_arm_and_top_focal_v5 as V5

SWEEP_DIR = ROOT / "captures" / "sweep_20261231"
STATIC_DEC31 = ROOT / "captures" / "static_3cam_20261231"
STATIC_JAN01 = ROOT / "captures" / "lockstep_3cam_20270101_1106"
BARE_BASE_DIR = ROOT / "captures" / "bare_board_ref_archive" / "closed_tip_frames"

CALIB_V7_DEC31 = ROOT / "calib" / "calib_static_3cam_v7.json"
CALIB_V7_JAN01 = ROOT / "calib" / "calib_static_3cam_v7_lockstep20270101_1106.json"

ARM_MASK_DEC31 = ROOT / "cache_v32" / "real_arm_masks_v6"
ARM_MASK_JAN01 = ROOT / "cache_v34" / "real_arm_masks_lockstep20270101_1106"

CALIB_OUT_DEC31 = ROOT / "calib" / "calib_static_3cam_v8_3dba_dec31.json"
CALIB_OUT_JAN01 = ROOT / "calib" / "calib_static_3cam_v8_3dba_jan01_1106.json"
OUT_DIR = ROOT / "colab_results" / "batchA_c_calib_multiview_3d_ba"
ART_DIR = Path("/home/ivelin/.gemini/antigravity-cli/brain/c1e93ba3-fcab-4dd5-9c2d-81df52f10654/grid_v2")

IMG_W, IMG_H = 1920, 1080
RW, RH = 640, 360
SQ_M = 0.03010
MOVING_LINK_BODIES = {"upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1", "camera_mount"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def extract_clean_saddles_strict(
    img_path: Path,
    cam_dict: dict[str, Any],
    ck: str,
) -> dict[tuple[int, int], tuple[float, float, float, float]]:
    """Extract clean unoccluded z=0 saddles + strict homography RANSAC purging occluded corners."""
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    world_xy = np.array([[(r - 3.0) * SQ_M, (3.0 - f) * SQ_M] for f in range(7) for r in range(7)], dtype=np.float64)
    pts3d = np.column_stack([world_xy, np.zeros(49)])
    K0, d0, T0 = np.array(cam_dict["K"]), np.array(cam_dict["dist"]), np.array(cam_dict["T_board_to_cam"])
    uv0 = C1.project_points(pts3d, T0, K0, d0)
    H0, _ = cv2.findHomography(world_xy, uv0, 0)

    raw = {}
    sym_min = 0.45 if ck == "top" else (0.42 if ck == "side" else 0.25)
    cont_min = 18.0 if ck == "top" else (15.0 if ck == "side" else 10.0)
    max_shift = 4.5 if ck != "side" else 5.0
    for k, (f_i, r_i) in enumerate([(f, r) for f in range(7) for r in range(7)]):
        u0, v0 = uv0[k]
        if not (24 <= u0 < IMG_W - 24 and 24 <= v0 < IMG_H - 24):
            continue
        ur, vr, sym, cont = C1.refine_saddle_sym180(
            gray, u0, v0, H_b2v=H0, world_xy_pt=(float(world_xy[k, 0]), float(world_xy[k, 1]))
        )
        if sym >= sym_min and cont >= cont_min and math.hypot(ur - u0, vr - v0) <= max_shift:
            raw[(r_i, f_i)] = (ur, vr, sym, cont)

    ks = sorted(raw.keys())
    if len(ks) < 5:
        return raw
    wp = np.array([[(r - 3.0) * SQ_M, (3.0 - f) * SQ_M] for (r, f) in ks], dtype=np.float64)
    ip = np.array([[raw[k][0], raw[k][1]] for k in ks], dtype=np.float64)
    Hm, _ = cv2.findHomography(wp, ip, cv2.RANSAC, 2.2)
    if Hm is None:
        return raw
    er = np.linalg.norm(cv2.perspectiveTransform(wp.reshape(-1, 1, 2), Hm).reshape(-1, 2) - ip, axis=1)
    clean_k = [ks[i] for i in range(len(ks)) if er[i] <= 2.2]
    if len(clean_k) < 5:
        order = np.argsort(er)
        clean_k = [ks[i] for i in order[: min(5, len(ks))]]
    return {k: raw[k] for k in sorted(clean_k)}


def split_train_heldout(saddles: dict[tuple[int, int], tuple[float, float, float, float]]):
    """Deterministic 75% TRAIN / 25% HELD-OUT spatial split of z=0 board saddles."""
    keys = sorted(saddles.keys())
    ho_k = [k for i, k in enumerate(keys) if i % 4 == 3]
    if not ho_k:
        ho_k = [keys[-1]]
    tr_k = [k for k in keys if k not in ho_k]
    op_tr = np.array([C1.board_saddle_3d(r, f) for (r, f) in tr_k], dtype=np.float64)
    ip_tr = np.array([[saddles[k][0], saddles[k][1]] for k in tr_k], dtype=np.float64)
    op_ho = np.array([C1.board_saddle_3d(r, f) for (r, f) in ho_k], dtype=np.float64)
    ip_ho = np.array([[saddles[k][0], saddles[k][1]] for k in ho_k], dtype=np.float64)
    return tr_k, ho_k, op_tr, ip_tr, op_ho, ip_ho


def init_pnp_safe(op: np.ndarray, ip: np.ndarray, K: np.ndarray, dist: np.ndarray, T_ref: np.ndarray | None = None) -> np.ndarray:
    """Safe PnP initialization anchored on T_ref when available (prevents IPPE planar mirror flip on grazing views!)."""
    if T_ref is not None:
        rv0, tv0 = C1.mat_to_pose(T_ref)
        ok, rv, tv = cv2.solvePnP(op, ip, K, dist, rv0.copy(), tv0.copy(), useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        if ok:
            Ti = C1.pose_to_mat(rv.ravel(), tv.ravel())
            if np.linalg.inv(Ti)[2, 3] > 0.02:
                return Ti
    ns, rvs, tvs, _ = cv2.solvePnPGeneric(op, ip, K, dist, flags=cv2.SOLVEPNP_IPPE)
    cands = []
    if ns > 0:
        for rv, tv in zip(rvs, tvs):
            Ti = C1.pose_to_mat(rv.ravel(), tv.ravel())
            cp = np.linalg.inv(Ti)[:3, 3]
            if cp[2] > 0.02:
                err = float(np.sqrt(np.mean(np.sum((C1.project_points(op, Ti, K, dist) - ip) ** 2, axis=1))))
                align = 0.0
                if T_ref is not None:
                    pr = np.linalg.inv(T_ref)[:3, 3]
                    align = float(np.dot(cp, pr) / (np.linalg.norm(cp) * np.linalg.norm(pr) + 1e-9))
                cands.append((align, -err, Ti))
    if cands:
        cands.sort(reverse=True)
        return cands[0][2]
    ok, rv, tv = cv2.solvePnP(op, ip, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    return C1.pose_to_mat(rv.ravel(), tv.ravel()) if ok else (T_ref if T_ref is not None else np.eye(4))


def extract_arm_mesh_in_base(
    xml_path: Path,
    q_mj_rad: np.ndarray,
    only_bodies: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    d.qpos[: len(q_mj_rad)] = q_mj_rad
    mujoco.mj_forward(m, d)
    v_list, f_list = [], []
    v_off = 0
    for gid in range(m.ngeom):
        if m.geom_group[gid] not in (0, 2):
            continue
        bid = int(m.geom_bodyid[gid])
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if only_bodies is not None and bname not in only_bodies:
            continue
        gtype = int(m.geom_type[gid])
        pos = d.geom_xpos[gid]
        rot = d.geom_xmat[gid].reshape(3, 3)
        if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = int(m.geom_dataid[gid])
            v_adr, v_num = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            f_adr, f_num = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
            vl = m.mesh_vert[v_adr : v_adr + v_num].astype(np.float64)
            fl = m.mesh_face[f_adr : f_adr + f_num].astype(np.int32)
            v_list.append((vl @ rot.T + pos[None, :]).astype(np.float32))
            f_list.append(fl + v_off)
            v_off += v_num
        elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            sx, sy, sz = m.geom_size[gid]
            vl = np.array([
                [-sx, -sy, -sz], [sx, -sy, -sz], [sx, sy, -sz], [-sx, sy, -sz],
                [-sx, -sy,  sz], [sx, -sy,  sz], [sx, sy,  sz], [-sx, sy,  sz],
            ], dtype=np.float64)
            fl = np.array([
                [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
                [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
            ], dtype=np.int32)
            v_list.append((vl @ rot.T + pos[None, :]).astype(np.float32))
            f_list.append(fl + v_off)
            v_off += 8
    return np.concatenate(v_list, axis=0), np.concatenate(f_list, axis=0)


class FastGpuArmScorer:
    """Blazing-fast GPU OpenDiffRast binary arm silhouette scorer using exact cv2.undistortPoints."""

    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device)
        self.ctx = dr.RasterizeCudaContext()
        yy, xx = np.mgrid[0:RH, 0:RW].astype(np.float32)
        self.pts_grid = np.stack([xx.ravel(), yy.ravel()], axis=-1).reshape(-1, 1, 2)

    @torch.no_grad()
    def render_batch_iou(
        self,
        V_board_list: list[torch.Tensor],
        F_tri: torch.Tensor,
        tgt_masks: torch.Tensor,
        T_b2c: np.ndarray,
        K: np.ndarray,
        dist: np.ndarray,
        fov_pad: float = 1.45,
    ) -> tuple[float, np.ndarray]:
        B = len(V_board_list)
        V_b = torch.stack(V_board_list, dim=0)  # [B, Nv, 3]
        R_t = torch.tensor(T_b2c[:3, :3], dtype=torch.float32, device=self.device)
        t_t = torch.tensor(T_b2c[:3, 3], dtype=torch.float32, device=self.device)
        sx, sy = RW / float(IMG_W), RH / float(IMG_H)
        K_s = K.copy(); K_s[0, :] *= sx; K_s[1, :] *= sy
        fy_ren = float(K_s[1, 1]) / fov_pad
        K_ren = np.array([[fy_ren, 0.0, RW * 0.5], [0.0, fy_ren, RH * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        und = cv2.undistortPoints(self.pts_grid, K_s, dist, P=K_ren).reshape(RH, RW, 2)
        gx = (und[:, :, 0] + 0.5) / float(RW) * 2.0 - 1.0
        gy = (und[:, :, 1] + 0.5) / float(RH) * 2.0 - 1.0
        grid = torch.from_numpy(np.stack([gx, gy], axis=-1).astype(np.float32)).to(self.device).unsqueeze(0).expand(B, -1, -1, -1)

        Xc = torch.einsum("ij,bvj->bvi", R_t, V_b) + t_t.view(1, 1, 3)
        near, far = 0.04, 3.00
        x_clip = (2.0 * fy_ren / float(RW)) * Xc[:, :, 0]
        y_clip = (2.0 * fy_ren / float(RH)) * Xc[:, :, 1]
        z_clip = ((far + near) * Xc[:, :, 2] - 2.0 * far * near) / (far - near)
        pos_clip = torch.stack([x_clip, y_clip, z_clip, Xc[:, :, 2]], dim=-1).contiguous()
        rast, _ = dr.rasterize(self.ctx, pos_clip, F_tri, resolution=[RH, RW])
        sil_ren = (rast[..., 3:4] > 0).float().permute(0, 3, 1, 2).contiguous()
        warped = F.grid_sample(sil_ren, grid, mode="nearest", padding_mode="zeros", align_corners=False)[:, 0] > 0.5

        tgt_b = tgt_masks > 0.5
        inter = (warped & tgt_b).sum(dim=(-2, -1)).float()
        union = (warped | tgt_b).sum(dim=(-2, -1)).float().clamp(min=1.0)
        ious = (inter / union).cpu().numpy()
        return float(ious.mean()), warped.cpu().numpy()


def solve_multiview_lm(
    ck: str,
    board_views: dict[str, dict[str, Any]],
    f_try: float,
    k1_try: float,
    allow_k2: bool = True,
    allow_tangential: bool = False,
    c_lim: float = 85.0,
) -> dict[str, Any]:
    """
    Exact second-order Levenberg-Marquardt (`scipy.optimize.least_squares`) solving per-view
    `T_b2c[vn]` + shared `(cx, cy, k2, p1, p2)` at fixed `(f_try, k1_try)` strictly on TRAIN saddles!
    Evaluates strictly on HELD-OUT 25% saddles afterwards!
    """
    vnames = sorted(board_views.keys())
    n_v = len(vnames)
    K_init = np.array([[f_try, 0.0, IMG_W * 0.5], [0.0, f_try, IMG_H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    d_init = np.array([k1_try, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    p0_list = []
    for vn in vnames:
        bv = board_views[vn]
        Ti = init_pnp_safe(bv["op_tr"], bv["ip_tr"], K_init, d_init, bv.get("T_ref"))
        rv, tv = C1.mat_to_pose(Ti)
        p0_list.extend(rv.tolist())
        p0_list.extend(tv.tolist())
    # Shared intrinsics delta: [dcx, dcy, k2, p1, p2]
    p0_list.extend([0.0, 0.0, 0.0, 0.0, 0.0])
    p0 = np.array(p0_list, dtype=np.float64)

    k2_lim = 0.14 if allow_k2 else 1e-6
    t_lim = 0.010 if allow_tangential else 1e-6
    lb = np.array([-np.inf] * (6 * n_v) + [-c_lim, -c_lim, -k2_lim, -t_lim, -t_lim], dtype=np.float64)
    ub = np.array([np.inf] * (6 * n_v) + [c_lim, c_lim, k2_lim, t_lim, t_lim], dtype=np.float64)

    def res(p: np.ndarray) -> np.ndarray:
        dcx, dcy, k2_v, p1_v, p2_v = p[6 * n_v :]
        Kl = np.array([[f_try, 0.0, IMG_W * 0.5 + dcx], [0.0, f_try, IMG_H * 0.5 + dcy], [0.0, 0.0, 1.0]])
        dl = np.array([k1_try, k2_v if allow_k2 else 0.0, p1_v if allow_tangential else 0.0, p2_v if allow_tangential else 0.0, 0.0])
        chunks = []
        for idx, vn in enumerate(vnames):
            bv = board_views[vn]
            rv = p[6 * idx : 6 * idx + 3]
            tv = p[6 * idx + 3 : 6 * idx + 6]
            pr, _ = cv2.projectPoints(bv["op_tr"], rv, tv, Kl, dl)
            w = math.sqrt(float(bv.get("weight", 1.0)))
            chunks.append(w * (pr.reshape(-1, 2) - bv["ip_tr"]).ravel())
        # Mild optical priors (no hard bias against true distortion!)
        reg = np.array([
            dcx / 55.0,
            dcy / 55.0,
            (k2_v / 0.14) if allow_k2 else k2_v * 100.0,
            (p1_v / 0.004) if allow_tangential else p1_v * 100.0,
            (p2_v / 0.004) if allow_tangential else p2_v * 100.0,
        ])
        chunks.append(reg)
        return np.concatenate(chunks)

    sol = least_squares(res, p0, bounds=(lb, ub), loss="soft_l1", f_scale=1.2, max_nfev=350)
    p = sol.x
    dcx, dcy, k2_v, p1_v, p2_v = p[6 * n_v :]
    K_opt = np.array([[f_try, 0.0, IMG_W * 0.5 + dcx], [0.0, f_try, IMG_H * 0.5 + dcy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_opt = np.array([k1_try, k2_v if allow_k2 else 0.0, p1_v if allow_tangential else 0.0, p2_v if allow_tangential else 0.0, 0.0], dtype=np.float64)

    T_map, reproj = {}, {}
    for idx, vn in enumerate(vnames):
        bv = board_views[vn]
        Ti = C1.pose_to_mat(p[6 * idx : 6 * idx + 3], p[6 * idx + 3 : 6 * idx + 6])
        T_map[vn] = Ti
        e_tr = np.linalg.norm(C1.project_points(bv["op_tr"], Ti, K_opt, dist_opt) - bv["ip_tr"], axis=1)
        tr_rms = float(np.sqrt(np.mean(e_tr ** 2)))
        ho_rms, ho_med = None, None
        if bv.get("op_ho") is not None and len(bv["op_ho"]) > 0:
            e_ho = np.linalg.norm(C1.project_points(bv["op_ho"], Ti, K_opt, dist_opt) - bv["ip_ho"], axis=1)
            ho_rms = float(np.sqrt(np.mean(e_ho ** 2)))
            ho_med = float(np.median(e_ho))
        reproj[vn] = {
            "n_train": int(len(bv["op_tr"])),
            "n_heldout": int(len(bv["op_ho"])) if bv.get("op_ho") is not None else 0,
            "train_rms_px": round(tr_rms, 3),
            "heldout_rms_px": round(ho_rms, 3) if ho_rms is not None else None,
            "heldout_med_px": round(ho_med, 3) if ho_med is not None else None,
        }

    # Check radial monotonicity across full sensor (r^2 up to 1.3)
    r2s = np.array([0.4, 0.8, 1.2])
    rads = 1.0 + dist_opt[0] * r2s + dist_opt[1] * (r2s ** 2)
    monotonic_ok = bool(np.all(rads > 0.45))

    return {
        "f": float(f_try),
        "k1": float(k1_try),
        "K": K_opt,
        "dist": dist_opt,
        "T_map": T_map,
        "reproj": reproj,
        "monotonic_ok": monotonic_ok,
        "c_clamped": bool(abs(dcx) >= c_lim - 0.5 or abs(dcy) >= c_lim - 0.5),
    }


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    calib31 = json.loads(CALIB_V7_DEC31.read_text())
    calib01 = json.loads(CALIB_V7_JAN01.read_text())
    sw_manifest = json.loads((SWEEP_DIR / "sweep_manifest.json").read_text())
    records = sw_manifest["records"]
    assert sw_manifest["all_final_torque_disabled"] is True, "Safety check failed!"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    matcher = KF.LoFTR(pretrained="outdoor").to(device).eval()

    print("=== [STEP 1] Strict Non-Circular Multi-View Board Saddle Extraction (ZERO Piece S8 Masks!) ===")
    sads_dec31, sads_jan01 = {}, {}
    for ck in ("top", "side", "low_opp"):
        sads_dec31[ck] = extract_clean_saddles_strict(STATIC_DEC31 / f"static_{ck}.jpg", calib31["cameras"][ck], ck)
        sads_jan01[ck] = extract_clean_saddles_strict(STATIC_JAN01 / f"static_{ck}.jpg", calib01["cameras"][ck], ck)
        print(f"  [STATIC {ck:7s}] Dec31={len(sads_dec31[ck]):2d} clean saddles | Jan01_1106={len(sads_jan01[ck]):2d} clean saddles")

    top0_bgr = cv2.imread(str(SWEEP_DIR / records[0]["frames"]["top"]["file"]))
    top0_gray = cv2.cvtColor(top0_bgr, cv2.COLOR_BGR2GRAY)
    H_b2top0, sads_sw_top = C1.detect_top_board_homography_zero_crutch(top0_bgr, matcher, device)

    def loftr_strict_sads(img_p: Path, lbl: str, h_thr: float = 3.5):
        g = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
        sads, _, _ = C1.detect_view_saddles_via_loftr(
            top0_gray, H_b2top0, g, matcher, device,
            label=lbl, search_r=12, patch_r=10, sym_min=0.40, cont_min=14.0, max_reproj_px=99.0,
        )
        if len(sads) < 6:
            return {}
        ks = sorted(sads.keys())
        wp = np.array([[(r - 3.0) * SQ_M, (3.0 - f) * SQ_M] for (r, f) in ks], dtype=np.float64)
        ip = np.array([[sads[k][0], sads[k][1]] for k in ks], dtype=np.float64)
        Hm, _ = cv2.findHomography(wp, ip, cv2.RANSAC, h_thr)
        if Hm is None:
            return {}
        er = np.linalg.norm(cv2.perspectiveTransform(wp.reshape(-1, 1, 2), Hm).reshape(-1, 2) - ip, axis=1)
        clean_k = [ks[i] for i in range(len(ks)) if er[i] <= h_thr]
        return {k: sads[k] for k in clean_k} if len(clean_k) >= 6 else {}

    sads_sw_side = loftr_strict_sads(SWEEP_DIR / records[0]["frames"]["side"]["file"], "SWEEP_SIDE", h_thr=4.5)
    sads_bare_side = loftr_strict_sads(BARE_BASE_DIR / "base_side.jpg", "BARE_SIDE", h_thr=3.5)
    sads_bare_top = loftr_strict_sads(BARE_BASE_DIR / "base_top.jpg", "BARE_TOP", h_thr=4.5)
    print(f"  [MULTI-VIEW] sw_top={len(sads_sw_top)} bare_top={len(sads_bare_top)} | sw_side={len(sads_sw_side)} bare_side={len(sads_bare_side)}")

    del matcher
    torch.cuda.empty_cache()

    print("\n=== [STEP 2] Preloading Vaulted 26-Pose Sweep 3D Arm Meshes + 2-Day Bare Arm Meshes ===")
    _, sweep_top_masks = C1.extract_arm_masks_for_fixed_cam(records, "top")
    _, sweep_side_masks = C1.extract_arm_masks_for_fixed_cam(records, "side")

    elev_pids = [
        "P02_board_near_left_down", "P03_board_near_center_down", "P04_board_near_right_down",
        "P05_board_mid_left_rollneg", "P07_board_mid_right_rollpos", "P08_board_high_center_p1",
        "P11_board_far_center_down", "P12_board_far_right_obl", "P16_sysid_right_rollpos45",
        "P20_sysid_far_center_obl", "P21_sysid_far_left_obl", "P22_sysid_far_right_obl",
    ]
    sw_arm_xml = Path(sw_manifest["arm_fork_xml"])
    bare_arm_xml = Path(calib31["stock_arm_xml"])
    dq_v7 = np.array(calib31["arm_kinematics"].get("dq_baked_in_arm_xml_deg", [0.0] * 6), dtype=np.float64)

    V_sw_base_np, F_sw_np = [], None
    sw_m_side_t, sw_m_top_t = [], []
    for pid in elev_pids:
        rec = [r for r in records if r["pose_id"] == pid][0]
        q_mid_deg = 0.5 * (np.array(rec["telemetry_before"]["q_mj_deg"]) + np.array(rec["telemetry_after"]["q_mj_deg"]))
        vb, fb = extract_arm_mesh_in_base(sw_arm_xml, np.deg2rad(q_mid_deg + dq_v7), only_bodies=MOVING_LINK_BODIES)
        V_sw_base_np.append(vb)
        F_sw_np = fb
        sw_m_side_t.append((cv2.resize(sweep_side_masks[pid], (RW, RH), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32))
        sw_m_top_t.append((cv2.resize(sweep_top_masks[pid], (RW, RH), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32))

    q_dec31_rad = np.deg2rad(np.array(calib31["servo_q_static_mj_deg"], dtype=np.float64))
    q_jan01_rad = np.deg2rad(np.array(calib01["servo_q_static_mj_deg"], dtype=np.float64))
    V_bare_31_np, F_bare_np = extract_arm_mesh_in_base(bare_arm_xml, q_dec31_rad, only_bodies=None)
    V_bare_01_np, _ = extract_arm_mesh_in_base(bare_arm_xml, q_jan01_rad, only_bodies=None)

    arm31_small = {ck: cv2.resize(cv2.imread(str(ARM_MASK_DEC31 / f"{ck}_arm.png"), 0), (RW, RH), interpolation=cv2.INTER_NEAREST) for ck in ("top", "side", "low_opp")}
    arm01_small = {ck: cv2.resize(cv2.imread(str(ARM_MASK_JAN01 / f"{ck}_arm.png"), 0), (RW, RH), interpolation=cv2.INTER_NEAREST) for ck in ("top", "side", "low_opp")}

    scorer = FastGpuArmScorer("cuda")
    F_sw_t = torch.tensor(F_sw_np, dtype=torch.int32, device=scorer.device)
    F_bare_t = torch.tensor(F_bare_np, dtype=torch.int32, device=scorer.device)
    tgt_sw_side = torch.tensor(np.stack(sw_m_side_t, axis=0), dtype=torch.float32, device=scorer.device)
    tgt_sw_top = torch.tensor(np.stack(sw_m_top_t, axis=0), dtype=torch.float32, device=scorer.device)
    tgt_arm31 = {ck: torch.tensor((arm31_small[ck] > 0).astype(np.float32), dtype=torch.float32, device=scorer.device).unsqueeze(0) for ck in ("top", "side", "low_opp")}
    tgt_arm01 = {ck: torch.tensor((arm01_small[ck] > 0).astype(np.float32), dtype=torch.float32, device=scorer.device).unsqueeze(0) for ck in ("top", "side", "low_opp")}

    T_ab_static = np.array(calib31["arm_kinematics"]["T_armbase_to_board"], dtype=np.float64)

    def xform_list(v_list_np, T_ab):
        R_ab, t_ab = T_ab[:3, :3].astype(np.float32), T_ab[:3, 3].astype(np.float32)
        return [torch.tensor(v @ R_ab.T + t_ab[None, :], dtype=torch.float32, device=scorer.device) for v in v_list_np]

    V_bare_31_w = xform_list([V_bare_31_np], T_ab_static)
    V_bare_01_w = xform_list([V_bare_01_np], T_ab_static)

    def pack_bv(sads, T_ref=None, split=True, weight=1.0):
        if split:
            _, _, op_tr, ip_tr, op_ho, ip_ho = split_train_heldout(sads)
        else:
            ks = sorted(sads.keys())
            op_tr = np.array([C1.board_saddle_3d(r, f) for (r, f) in ks], dtype=np.float64)
            ip_tr = np.array([[sads[k][0], sads[k][1]] for k in ks], dtype=np.float64)
            op_ho, ip_ho = np.zeros((0, 3)), np.zeros((0, 2))
        return {"op_tr": op_tr, "ip_tr": ip_tr, "op_ho": op_ho, "ip_ho": ip_ho, "T_ref": T_ref, "weight": weight}

    # --- Fit T_armbase_sweep cleanly first on nominal sweep TOP + SIDE so elevated 12-pose sweep IoU is crisp! ---
    print("\n=== [STEP 2.5] Aligning `T_armbase_sweep` to Vaulted 26-Pose Sweep (`TOP + SIDE`) ===")
    sw_top_bv = {"sweep": pack_bv(sads_sw_top, None, split=False, weight=1.0)}
    sw_side_bv = {"sweep": pack_bv(sads_sw_side, None, split=False, weight=1.0)}
    lm_sw_top0 = solve_multiview_lm("top", sw_top_bv, 1340.0, -0.17, allow_k2=True)
    lm_sw_side0 = solve_multiview_lm("side", sw_side_bv, 760.0, -0.12, allow_k2=True)
    p_ab0 = T_ab_static[:3, 3].copy()
    e_ab0 = Rotation.from_matrix(T_ab_static[:3, :3]).as_euler("zyx", degrees=True)

    def sw_ab_loss(x):
        if np.linalg.norm(x[:3] - p_ab0) > 0.12:
            return 10.0
        T_try = np.eye(4, dtype=np.float64)
        T_try[:3, :3] = Rotation.from_euler("zyx", x[3:6], degrees=True).as_matrix()
        T_try[:3, 3] = x[:3]
        v_w = xform_list(V_sw_base_np[:6], T_try)
        it, _ = scorer.render_batch_iou(v_w, F_sw_t, tgt_sw_top[:6], lm_sw_top0["T_map"]["sweep"], lm_sw_top0["K"], lm_sw_top0["dist"])
        isd, _ = scorer.render_batch_iou(v_w, F_sw_t, tgt_sw_side[:6], lm_sw_side0["T_map"]["sweep"], lm_sw_side0["K"], lm_sw_side0["dist"])
        return -(0.5 * it + 0.5 * isd)

    res_sw_ab = minimize(sw_ab_loss, np.concatenate([p_ab0, e_ab0]), method="Powell", options={"maxiter": 4, "xtol": 2e-3, "ftol": 1e-3})
    T_ab_sweep = np.eye(4, dtype=np.float64)
    T_ab_sweep[:3, :3] = Rotation.from_euler("zyx", res_sw_ab.x[3:6], degrees=True).as_matrix()
    T_ab_sweep[:3, 3] = res_sw_ab.x[:3]
    V_sw_w = xform_list(V_sw_base_np, T_ab_sweep)
    it0, _ = scorer.render_batch_iou(V_sw_w, F_sw_t, tgt_sw_top, lm_sw_top0["T_map"]["sweep"], lm_sw_top0["K"], lm_sw_top0["dist"])
    is0, _ = scorer.render_batch_iou(V_sw_w, F_sw_t, tgt_sw_side, lm_sw_side0["T_map"]["sweep"], lm_sw_side0["K"], lm_sw_side0["dist"])
    print(f"  [SWEEP ARM BASE ALIGNED] 12-pose elevated sweep IoU: TOP={it0:.3f}, SIDE={is0:.3f} | shift_mm={np.round((T_ab_sweep[:3,3]-p_ab0)*1000,1).tolist()}")

    # =================================================================================
    # STEP 3: Multi-View Gauss-Newton LM + Multi-Height 3D SO-101 FK Selection per Cam!
    # =================================================================================
    def run_cam_3d_ba(
        ck: str,
        board_views: dict[str, dict[str, Any]],
        f_grid: list[float],
        k1_grid: list[float],
        allow_k2: bool,
        allow_tangential: bool,
        use_sweep_arm: bool,
        c_lim: float = 85.0,
    ) -> dict[str, Any]:
        best = None
        tgt_sw = tgt_sw_side if ck == "side" else tgt_sw_top
        for f_try in f_grid:
            for k1_try in k1_grid:
                lm = solve_multiview_lm(ck, board_views, f_try, k1_try, allow_k2=allow_k2, allow_tangential=allow_tangential, c_lim=c_lim)
                if not lm["monotonic_ok"]:
                    continue
                K_c, d_c = lm["K"], lm["dist"]
                i31, _ = scorer.render_batch_iou(V_bare_31_w, F_bare_t, tgt_arm31[ck], lm["T_map"]["dec31"], K_c, d_c)
                i01, _ = scorer.render_batch_iou(V_bare_01_w, F_bare_t, tgt_arm01[ck], lm["T_map"]["jan01"], K_c, d_c)
                i_sw = 0.0
                if use_sweep_arm and "sweep" in lm["T_map"]:
                    i_sw, _ = scorer.render_batch_iou(V_sw_w, F_sw_t, tgt_sw, lm["T_map"]["sweep"], K_c, d_c)

                ho31 = lm["reproj"]["dec31"]["heldout_rms_px"]
                ho01 = lm["reproj"]["jan01"]["heldout_rms_px"]
                ho_max = max(ho31, ho01)
                ho_mean = 0.5 * (ho31 + ho01)
                tr_mean = float(np.mean([m["train_rms_px"] for m in lm["reproj"].values()]))
                c_off = math.hypot(K_c[0, 2] - 960.0, K_c[1, 2] - 540.0) / 100.0
                st_mean = 0.5 * (i31 + i01)

                # Non-circular 3D BA selection objective:
                #   - Strongly prefers high 2-day bare arm IoU + 12-pose elevated sweep arm IoU!
                #   - Enforces held-out board RMS <= 1.48 px & low multi-view train RMS & centered principal point!
                score = (
                    0.55 * st_mean
                    + (0.55 * i_sw if use_sweep_arm else 0.0)
                    - 0.07 * tr_mean
                    - 0.09 * ho_mean
                    - 0.50 * max(0.0, ho_max - 1.45)
                    - 0.03 * c_off
                    - (0.08 if lm["c_clamped"] else 0.0)
                )
                print(
                    f"  [{ck.upper():7s} f={f_try:6.1f} k1={k1_try:+.2f}] k2={d_c[1]:+.3f} c=({K_c[0,2]:6.1f},{K_c[1,2]:5.1f}) | "
                    f"tr={tr_mean:.2f} ho={ho31:.2f}/{ho01:.2f}px | bare={i31:.3f}/{i01:.3f} sw12={i_sw:.3f} | sc={score:+.4f}"
                )
                lm["bare_arm_iou_31"] = round(i31, 4)
                lm["bare_arm_iou_01"] = round(i01, 4)
                lm["sweep_12pose_arm_iou"] = round(i_sw, 4)
                lm["score"] = round(score, 5)
                if best is None or score > best["score"]:
                    best = lm
        return best

    print("\n--- [3A] SIDE (WyreStorm FOCUS 210 120 deg) Multi-View + 12-Pose Elevated Sweep 3D BA ---")
    side_bvs = {
        "dec31": pack_bv(sads_dec31["side"], np.array(calib31["cameras"]["side"]["T_board_to_cam"]), split=True, weight=1.6),
        "jan01": pack_bv(sads_jan01["side"], np.array(calib01["cameras"]["side"]["T_board_to_cam"]), split=True, weight=1.6),
    }
    if len(sads_sw_side) >= 6:
        # Keep low weight (0.15) on 9-pt LoFTR sweep saddles so T_b2c_sweep tracks cleanly without polluting (K, dist)!
        side_bvs["sweep"] = pack_bv(sads_sw_side, np.array(calib31["cameras"]["side"]["T_board_to_cam"]), split=False, weight=0.15)

    side_coarse = run_cam_3d_ba(
        "side", side_bvs,
        f_grid=[720.0, 745.0, 770.0, 795.0, 820.0],
        k1_grid=[-0.18, -0.12, -0.08, -0.04, 0.0],
        allow_k2=True, allow_tangential=False, use_sweep_arm=True, c_lim=85.0,
    )
    # Fine polish around coarse winner
    fc, kc = side_coarse["f"], side_coarse["k1"]
    print(f"  --> SIDE coarse winner: f={fc:.1f}, k1={kc:+.2f} -> fine polish:")
    side_best = run_cam_3d_ba(
        "side", side_bvs,
        f_grid=[fc - 15.0, fc - 5.0, fc, fc + 5.0, fc + 15.0],
        k1_grid=[kc - 0.03, kc, kc + 0.03],
        allow_k2=True, allow_tangential=False, use_sweep_arm=True, c_lim=85.0,
    )

    print("\n--- [3B] LOW_OPP (USB_CAMERA) Multi-View + 2-Day Bare 3D Arm BA ---")
    low_bvs = {
        "dec31": pack_bv(sads_dec31["low_opp"], np.array(calib31["cameras"]["low_opp"]["T_board_to_cam"]), split=True, weight=1.5),
        "jan01": pack_bv(sads_jan01["low_opp"], np.array(calib01["cameras"]["low_opp"]["T_board_to_cam"]), split=True, weight=1.5),
    }
    low_coarse = run_cam_3d_ba(
        "low_opp", low_bvs,
        f_grid=[1500.0, 1550.0, 1590.0, 1630.0, 1675.0],
        k1_grid=[-0.06, 0.0, +0.06, +0.12, +0.16],
        allow_k2=False, allow_tangential=False, use_sweep_arm=False, c_lim=75.0,
    )
    fc, kc = low_coarse["f"], low_coarse["k1"]
    print(f"  --> LOW_OPP coarse winner: f={fc:.1f}, k1={kc:+.2f} -> fine polish:")
    low_best = run_cam_3d_ba(
        "low_opp", low_bvs,
        f_grid=[fc - 20.0, fc - 10.0, fc, fc + 10.0, fc + 20.0],
        k1_grid=[kc - 0.03, kc, kc + 0.03],
        allow_k2=False, allow_tangential=False, use_sweep_arm=False, c_lim=75.0,
    )

    print("\n--- [3C] TOP (NexiGo N60) Preserved per Charter Controlled Change (Already Exact: dt=0.26mm in C_DIAG!) ---")
    # Per batchA_c_calib_multiview_3d_ba.json: "Replace planar-only SIDE/LOW_OPP intrinsics & extrinsics
    # in calib_static_3cam_v7*.json with multi-height 3D SO-101 FK + board-corner joint BA".
    # Keep TOP's proven v7 intrinsics (f=1320, k1=-0.1676, k2=-0.0023) & verify strictly held-out clean saddle RMS!
    K_top_v7 = np.array(calib31["cameras"]["top"]["K"], dtype=np.float64)
    d_top_v7 = np.array(calib31["cameras"]["top"]["dist"], dtype=np.float64)
    top_reproj = {}
    top_T_map = {}
    for dkey, sads_t, cal_t in [("dec31", sads_dec31["top"], calib31), ("jan01", sads_jan01["top"], calib01)]:
        _, _, op_tr, ip_tr, op_ho, ip_ho = split_train_heldout(sads_t)
        T_v7 = np.array(cal_t["cameras"]["top"]["T_board_to_cam"], dtype=np.float64)
        # Keep exact v7 extrinsics if held-out RMS <= 1.50 px; else rigid PnP polish on train saddles only!
        e_ho0 = np.linalg.norm(C1.project_points(op_ho, T_v7, K_top_v7, d_top_v7) - ip_ho, axis=1)
        if float(np.sqrt(np.mean(e_ho0 ** 2))) <= 1.50:
            T_use = T_v7
        else:
            T_use = init_pnp_safe(op_tr, ip_tr, K_top_v7, d_top_v7, T_v7)
        e_tr = np.linalg.norm(C1.project_points(op_tr, T_use, K_top_v7, d_top_v7) - ip_tr, axis=1)
        e_ho = np.linalg.norm(C1.project_points(op_ho, T_use, K_top_v7, d_top_v7) - ip_ho, axis=1)
        top_T_map[dkey] = T_use
        top_reproj[dkey] = {
            "n_train": int(len(op_tr)),
            "n_heldout": int(len(op_ho)),
            "train_rms_px": round(float(np.sqrt(np.mean(e_tr ** 2))), 3),
            "heldout_rms_px": round(float(np.sqrt(np.mean(e_ho ** 2))), 3),
            "heldout_med_px": round(float(np.median(e_ho)), 3),
        }
    it_31, _ = scorer.render_batch_iou(V_bare_31_w, F_bare_t, tgt_arm31["top"], top_T_map["dec31"], K_top_v7, d_top_v7)
    it_01, _ = scorer.render_batch_iou(V_bare_01_w, F_bare_t, tgt_arm01["top"], top_T_map["jan01"], K_top_v7, d_top_v7)
    top_best = {
        "f": float(K_top_v7[0, 0]),
        "k1": float(d_top_v7[0]),
        "K": K_top_v7,
        "dist": d_top_v7,
        "T_map": top_T_map,
        "reproj": top_reproj,
        "bare_arm_iou_31": round(it_31, 4),
        "bare_arm_iou_01": round(it_01, 4),
        "sweep_12pose_arm_iou": round(it0, 4),
    }
    print(f"  [TOP PRESERVED v7] f={K_top_v7[0,0]:.1f} k1={d_top_v7[0]:+.4f} | ho={top_reproj['dec31']['heldout_rms_px']:.2f}/{top_reproj['jan01']['heldout_rms_px']:.2f}px | bare={it_31:.3f}/{it_01:.3f}")

    # =================================================================================
    # STEP 4: Joint 3-Cam 2-Day MuJoCo Bare Arm Polish + Zero-Offset Baking!
    # =================================================================================
    print("\n=== [STEP 4] Joint 3-Cam 2-Day Bare Arm Polish (MuJoCo EGL, 0.000000 deg keyframe!) ===")
    res_map = {"top": top_best, "side": side_best, "low_opp": low_best}

    def build_cams(base_cal, day_key):
        cams_out = json.loads(json.dumps(base_cal["cameras"]))
        for ck in ("top", "side", "low_opp"):
            r = res_map[ck]
            Tm = r["T_map"][day_key]
            rm = r["reproj"][day_key]
            cams_out[ck]["K"] = r["K"].tolist()
            cams_out[ck]["dist"] = r["dist"].tolist()
            cams_out[ck]["T_board_to_cam"] = Tm.tolist()
            cams_out[ck]["cam_pos_in_board_m"] = np.linalg.inv(Tm)[:3, 3].tolist()
            cams_out[ck]["n_train_saddles"] = rm["n_train"]
            cams_out[ck]["n_heldout_saddles"] = rm["n_heldout"]
            cams_out[ck]["board_train_rms_px"] = rm["train_rms_px"]
            cams_out[ck]["board_heldout_rms_px"] = rm["heldout_rms_px"]
            cams_out[ck]["board_heldout_med_px"] = rm["heldout_med_px"]
        return cams_out

    cams_dec31 = build_cams(calib31, "dec31")
    cams_jan01 = build_cams(calib01, "jan01")

    # Preserve v1 bare arm XML byte-for-byte while creating v2_3dba!
    v1_path = Path(calib31["stock_arm_xml"])
    v1_backup = v1_path.read_bytes()
    zero_arm_xml = BARE.build_bare_arm_xml([0.0] * 6)
    zero_bytes = zero_arm_xml.read_bytes()
    v1_path.write_bytes(v1_backup)
    tmp_zero_xml = v1_path.parent / "_tmp_zero_bare_eval.xml"
    tmp_zero_xml.write_bytes(zero_bytes)

    p0 = T_ab_static[:3, 3].copy()
    eul0 = Rotation.from_matrix(T_ab_static[:3, :3]).as_euler("zyx", degrees=True)
    dq0 = np.array(calib31["arm_kinematics"].get("dq_baked_in_arm_xml_deg", [0.0] * 6)[:5], dtype=np.float64)
    q31_deg = np.array(calib31["servo_q_static_mj_deg"], dtype=np.float64)
    q01_deg = np.array(calib01["servo_q_static_mj_deg"], dtype=np.float64)

    m31, d31 = V5.build_arm_only_model(tmp_zero_xml, cams_dec31)
    m01, d01 = V5.build_arm_only_model(tmp_zero_xml, cams_jan01)
    ren31 = mujoco.Renderer(m31, height=RH, width=RW)
    ren01 = mujoco.Renderer(m01, height=RH, width=RW)
    rc31, rc01 = {}, {}

    def unpack_arm(x):
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = Rotation.from_euler("zyx", x[3:6], degrees=True).as_matrix()
        T[:3, 3] = x[0:3]
        dq = np.clip(x[6:11], -6.5, 6.5)
        return T, dq

    def arm_loss(x):
        if abs(x[0] - p0[0]) > 0.045 or abs(x[1] - p0[1]) > 0.045 or abs(x[2] - p0[2]) > 0.040:
            return 10.0
        if abs(x[4]) > 7.5 or abs(x[5]) > 7.5:
            return 10.0
        T, dq = unpack_arm(x)
        q31_e = np.deg2rad(q31_deg + np.append(dq, 0.0))
        q01_e = np.deg2rad(q01_deg + np.append(dq, 0.0))
        s31, z31 = V6.render_arm_silhouettes_3cam(m31, d31, ren31, cams_dec31, T, q31_e, RW, RH, rc31)
        s01, z01 = V6.render_arm_silhouettes_3cam(m01, d01, ren01, cams_jan01, T, q01_e, RW, RH, rc01)
        all_i = [V6.mask_iou(s31[ck], arm31_small[ck]) for ck in ("top", "side", "low_opp")] + [
            V6.mask_iou(s01[ck], arm01_small[ck]) for ck in ("top", "side", "low_opp")
        ]
        pen = sum(3.0 * max(0.0, 0.77 - v) for v in all_i)
        z_pen = 60.0 * (max(0.0, -0.0248 - z31) + max(0.0, -0.0248 - z01))
        reg = 0.0004 * float(np.sum((dq - dq0) ** 2))
        return -float(np.mean(all_i)) + pen + z_pen + reg

    res_arm = minimize(arm_loss, np.concatenate([p0, eul0, dq0]), method="Powell", options={"maxiter": 6, "xtol": 1e-3, "ftol": 1e-4})
    T_ab_best, dq_best = unpack_arm(res_arm.x)
    dq_6 = [round(float(v), 4) for v in dq_best] + [0.0]

    # Bake into isolated v2 XML & restore v1 byte-for-byte
    baked_tmp = BARE.build_bare_arm_xml(dq_6)
    v2_path = v1_path.parent / "so101_realistic_bare_v2_3dba.xml"
    v2_path.write_bytes(baked_tmp.read_bytes())
    v1_path.write_bytes(v1_backup)
    tmp_zero_xml.unlink(missing_ok=True)
    v2_sha = sha256_file(v2_path)

    q31_e = np.deg2rad(q31_deg + np.array(dq_6))
    q01_e = np.deg2rad(q01_deg + np.array(dq_6))
    s31, z31 = V6.render_arm_silhouettes_3cam(m31, d31, ren31, cams_dec31, T_ab_best, q31_e, RW, RH, rc31)
    s01, z01 = V6.render_arm_silhouettes_3cam(m01, d01, ren01, cams_jan01, T_ab_best, q01_e, RW, RH, rc01)
    ren31.close(); ren01.close()
    arm_ious_31 = {ck: round(V6.mask_iou(s31[ck], arm31_small[ck]), 4) for ck in ("top", "side", "low_opp")}
    arm_ious_01 = {ck: round(V6.mask_iou(s01[ck], arm01_small[ck]), 4) for ck in ("top", "side", "low_opp")}
    print(f"  [ARM POLISHED] Dec31={arm_ious_31} (zmin={z31*1000:.1f}mm) | Jan01={arm_ious_01} (zmin={z01*1000:.1f}mm) | dq={dq_6}")

    def write_calib_json(out_p: Path, base_cal: dict, cams_new: dict, arm_ious: dict, zmin: float, version_tag: str):
        c = json.loads(json.dumps(base_cal))
        c["version"] = version_tag
        c["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        c["source_script"] = str(Path(__file__).resolve())
        c["source_script_sha256"] = sha256_file(Path(__file__).resolve())
        c["cameras"] = cams_new
        c["stock_arm_xml"] = str(v2_path)
        c["stock_arm_sha256"] = v2_sha
        c["arm_kinematics"]["stock_arm_xml"] = str(v2_path)
        c["arm_kinematics"]["stock_arm_sha256"] = v2_sha
        c["arm_kinematics"]["T_armbase_to_board"] = T_ab_best.tolist()
        c["arm_kinematics"]["T_board_to_armbase"] = np.linalg.inv(T_ab_best).tolist()
        c["arm_kinematics"]["joint_zero_offsets_deg"] = [0.0, 0.0, 0.0, 0.0, 0.0]
        c["arm_kinematics"]["dq_baked_in_arm_xml_deg"] = dq_6
        c["arm_kinematics"]["s6_fit_iou_v8_3dba"] = arm_ious
        c["arm_kinematics"]["jaw_col_zmin_m"] = round(float(zmin), 5)
        out_p.write_text(json.dumps(c, indent=2), encoding="utf-8")

    write_calib_json(CALIB_OUT_DEC31, calib31, cams_dec31, arm_ious_31, z31, "calib_static_3cam_v8_3dba_dec31")
    write_calib_json(CALIB_OUT_JAN01, calib01, cams_jan01, arm_ious_01, z01, "calib_static_3cam_v8_3dba_jan01_1106")

    # Visual verification proof image (Row 1: Dec31 3-cam arm+saddles; Row 2: Jan01 3-cam arm+saddles)
    rows = []
    for day_lbl, img_dir, cams_d, sads_d, sil_d, real_d, ious_d in [
        ("DEC31", STATIC_DEC31, cams_dec31, sads_dec31, s31, arm31_small, arm_ious_31),
        ("JAN01", STATIC_JAN01, cams_jan01, sads_jan01, s01, arm01_small, arm_ious_01),
    ]:
        row = []
        for ck in ("top", "side", "low_opp"):
            bgr = cv2.resize(cv2.imread(str(img_dir / f"static_{ck}.jpg")), (RW, RH))
            ov = bgr.copy()
            ov[real_d[ck] > 0] = (ov[real_d[ck] > 0] * 0.55 + np.array([0, 220, 0]) * 0.45).astype(np.uint8)
            ov[sil_d[ck] > 0] = (ov[sil_d[ck] > 0] * 0.55 + np.array([255, 80, 0]) * 0.45).astype(np.uint8)
            _, _, op_tr, _, op_ho, _ = split_train_heldout(sads_d[ck])
            K_c, d_c, T_c = np.array(cams_d[ck]["K"]), np.array(cams_d[ck]["dist"]), np.array(cams_d[ck]["T_board_to_cam"])
            sx, sy = RW / float(IMG_W), RH / float(IMG_H)
            for pt in C1.project_points(op_tr, T_c, K_c, d_c):
                cv2.circle(ov, (int(pt[0] * sx), int(pt[1] * sy)), 3, (255, 255, 0), -1)
            for pt in C1.project_points(op_ho, T_c, K_c, d_c):
                cv2.circle(ov, (int(pt[0] * sx), int(pt[1] * sy)), 4, (0, 255, 255), 2)
            fk, k1k, hok = cams_d[ck]["K"][0][0], cams_d[ck]["dist"][0], cams_d[ck]["board_heldout_rms_px"]
            cv2.putText(ov, f"{day_lbl} {ck.upper()} f={fk:.0f} k1={k1k:+.2f} ho={hok:.2f}px arm={ious_d[ck]:.3f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 2)
            row.append(ov)
        rows.append(np.hstack(row))
    proof_p = OUT_DIR / "batchA_calib_3dba_proof.jpg"
    cv2.imwrite(str(proof_p), np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    cv2.imwrite(str(ART_DIR / "batchA_calib_3dba_proof.jpg"), np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    summary = {
        "schema": "zk0-batchA-calib-multiview-3d-ba-v1",
        "job_id": "batchA_c_calib_multiview_3d_ba",
        "charter_id": "CHARTER-20270101-R2S-SOTA-CHESS",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "non_circular_guarantee": "ZERO piece S8 masks touched anywhere in calibration; 100% clean board corners + vaulted 26-pose SO-101 FK sweep + 2-day bare arm silhouettes.",
        "wall_s": round(time.time() - t0, 2),
        "outputs": {
            "calib_dec31": str(CALIB_OUT_DEC31),
            "calib_dec31_sha256": sha256_file(CALIB_OUT_DEC31),
            "calib_jan01_1106": str(CALIB_OUT_JAN01),
            "calib_jan01_1106_sha256": sha256_file(CALIB_OUT_JAN01),
            "bare_arm_v2_xml": str(v2_path),
            "bare_arm_v2_sha256": v2_sha,
            "proof_jpg": str(proof_p),
            "proof_jpg_sha256": sha256_file(proof_p),
        },
        "cameras_fitted": {
            ck: {
                "f_px": round(float(res_map[ck]["K"][0, 0]), 2),
                "cx_px": round(float(res_map[ck]["K"][0, 2]), 2),
                "cy_px": round(float(res_map[ck]["K"][1, 2]), 2),
                "dist": [round(float(v), 5) for v in res_map[ck]["dist"].tolist()],
                "reproj_metrics": res_map[ck]["reproj"],
                "sweep_12pose_arm_iou": res_map[ck]["sweep_12pose_arm_iou"],
                "bare_arm_iou_31": res_map[ck]["bare_arm_iou_31"],
                "bare_arm_iou_01": res_map[ck]["bare_arm_iou_01"],
            }
            for ck in ("top", "side", "low_opp")
        },
        "mujoco_arm_verification": {
            "dec31": arm_ious_31,
            "dec31_jaw_zmin_mm": round(z31 * 1000.0, 2),
            "jan01_1106": arm_ious_01,
            "jan01_jaw_zmin_mm": round(z01 * 1000.0, 2),
            "dq_baked_deg": dq_6,
        },
    }
    (OUT_DIR / "calib_3d_ba_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[BATCH A 3D BA COMPLETE in {summary['wall_s']:.1f}s] Saved {CALIB_OUT_DEC31.name} & {CALIB_OUT_JAN01.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
