#!/usr/bin/env python3
"""
CHARTER-20270101-R2S-SOTA-CHESS Cell #1: `C_DIAG_CALIB_MESH` — Fast Multi-Day Calibration & STL Scale Ceiling Test.

Separates calibration/distortion/STL-scale error from perception/pose error on BOTH frozen multi-day captures:
  - Day 1: Dec 31 lamp-on (`calib_static_3cam_v7.json` + `runs_v34/V34_C1_elev_gated_flagship` + frozen `s8_real_masks_v33`)
  - Day 2: Jan 1 11:06 CT lamp-off zero-drift lockstep (`calib_static_3cam_v7_lockstep20270101_1106.json` +
           `runs_v34_lockstep_1106/V34_C1_light_dr_1280_ae` + `s8_real_masks_lockstep20270101_1106`)

Decomposes residual IoU error into 4 exact orthogonal factors using GPU differentiable Z-buffered `OpenDiffRast`:
  0. `baseline`: frozen pieces + frozen calib + nominal 1.000x Wegiel STL scale.
  1. `factor_a_stl_scale`: sweep uniform & anisotropic `(s_xy, s_z)` in `[0.97..1.03]` (pieces & calib frozen).
  2. `factor_b_calib_oracle`: optimize camera `(d_rot, d_trans, d_focal, d_k1)` directly against 3-cam S8 masks (pieces frozen).
  3. `factor_c_pose_oracle`: optimize ALL 32 piece `(x, y, yaw)` directly against 3-cam S8 masks (calib & STL frozen) -> isolates pure perception/pose gap!
  4. `factor_d_joint_oracle`: optimize `(T_pieces + T_b2c + STL_scale)` jointly -> absolute geometric upper bound!

Pre-registered Charter Decision Rule (CHARTER-20270101-R2S-SOTA-CHESS §3):
  - POSITIVE (lock corrected calib/STL base): max(delta_stl, delta_calib) >= +0.025 IoU
  - FALSIFIED (focus 100% on perception/pose): max(delta_stl, delta_calib) < +0.015 IoU
  - INCONCLUSIVE: 0.015 <= max(delta_stl, delta_calib) < 0.025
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
import numpy as np
import opendiffrast as dr
import torch
import torch.nn.functional as F
import trimesh
from scipy.spatial.transform import Rotation

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
sys.path.insert(0, str(ROOT / "cells"))
sys.path.insert(0, str(ROOT / "scripts"))
import piece_fitter_v33 as PF33

ASSETS_DIR = Path("/home/ivelin/.gemini/antigravity/scratch/zk0-so101-chess-ooda/sim_twin/assets_index")
if not ASSETS_DIR.exists():
    ASSETS_DIR = ROOT / "assets_index"
STABLE_POSES_JSON = PF33.STABLE_POSES_JSON
SQ_M = PF33.SQ_M
TABLE_Z_M = PF33.TABLE_Z_M
IMG_W, IMG_H = 1920, 1080
RW, RH = 960, 540


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def rodrigues_batch(w: torch.Tensor) -> torch.Tensor:
    """Differentiable SO(3) exponential map for small axis-angle vectors `w: [B, 3]` -> `[B, 3, 3]`."""
    theta = torch.linalg.norm(w, dim=-1, keepdim=True).clamp(min=1e-8)
    k = w / theta
    K = torch.zeros((w.shape[0], 3, 3), dtype=w.dtype, device=w.device)
    K[:, 0, 1] = -k[:, 2]; K[:, 0, 2] = k[:, 1]
    K[:, 1, 0] = k[:, 2];  K[:, 1, 2] = -k[:, 0]
    K[:, 2, 0] = -k[:, 1]; K[:, 2, 1] = k[:, 0]
    I = torch.eye(3, dtype=w.dtype, device=w.device).unsqueeze(0)
    s = torch.sin(theta).unsqueeze(-1)
    c = (1.0 - torch.cos(theta)).unsqueeze(-1)
    return I + s * K + c * torch.bmm(K, K)


class CalibMeshCeilingProbe:
    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device)
        self.ctx = dr.RasterizeCudaContext()
        with open(STABLE_POSES_JSON) as f:
            self.stable = json.load(f)["pieces"]
        self.mesh_v, self.mesh_f, self.base_R, self.z_above, self.com_xy = {}, {}, {}, {}, {}
        for pt in PF33.PIECE_TYPES:
            stl = PF33.ASSETS_DIR / f"wegiel_royal_30_{pt}@2.1.0" / "meshes" / "visual" / f"{pt}.stl"
            tm = trimesh.load(str(stl), force="mesh")
            self.mesh_v[pt] = torch.from_numpy(np.asarray(tm.vertices, dtype=np.float32)).to(self.device)
            self.mesh_f[pt] = torch.from_numpy(np.asarray(tm.faces, dtype=np.int32)).to(self.device)
            com3 = np.asarray(tm.center_mass, dtype=np.float64)
            for pc in ("upright", "fallen"):
                st = self.stable[pt][pc]
                q = st["quat_wxyz"]
                R_np = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix().astype(np.float32)
                self.base_R[(pt, pc)] = torch.from_numpy(R_np).to(self.device)
                self.z_above[(pt, pc)] = float(st["z_above_board_m"])
                c_xy = (R_np.astype(np.float64) @ com3)[:2] if pc == "fallen" else np.zeros(2, dtype=np.float64)
                self.com_xy[(pt, pc)] = torch.from_numpy(c_xy.astype(np.float32)).to(self.device)

    def _pack_scene(self, pieces: list[dict[str, Any]]):
        v_loc, f_chunks, bR_list, com_list = [], [], [], []
        xy_l, yaw_l, z_base_l, z_abv_l = [], [], [], []
        v_off = 0
        for p in pieces:
            pt, pc = p["piece_type"], p["pose_class"]
            vl = self.mesh_v[pt]
            v_loc.append(vl)
            f_chunks.append(self.mesh_f[pt] + v_off)
            v_off += vl.shape[0]
            bR_list.append(self.base_R[(pt, pc)])
            com_list.append(self.com_xy[(pt, pc)])
            px, py, _ = [float(v) for v in p["pos_board_m"]]
            yw = math.radians(float(p.get("yaw_deg", 0.0)))
            c_np = self.com_xy[(pt, pc)].cpu().numpy()
            cy, sy = math.cos(yw), math.sin(yw)
            com_wx = px + (cy * c_np[0] - sy * c_np[1])
            com_wy = py + (sy * c_np[0] + cy * c_np[1])
            on_b = (abs(com_wx) <= 4.0 * SQ_M + 0.024) and (abs(com_wy) <= 4.0 * SQ_M + 0.024)
            z_surf = 0.0 if on_b else TABLE_Z_M
            xy_l.append([com_wx, com_wy])
            yaw_l.append(yw)
            z_base_l.append(z_surf)
            z_abv_l.append(self.z_above[(pt, pc)])
        f_cat = torch.cat(f_chunks, 0).contiguous()
        v_attr = torch.ones((v_off, 1), dtype=torch.float32, device=self.device)
        return (
            v_loc, f_cat, v_attr,
            torch.stack(bR_list, 0), torch.stack(com_list, 0),
            torch.tensor(xy_l, dtype=torch.float32, device=self.device),
            torch.tensor(yaw_l, dtype=torch.float32, device=self.device),
            torch.tensor(z_base_l, dtype=torch.float32, device=self.device),
            torch.tensor(z_abv_l, dtype=torch.float32, device=self.device),
        )

    def _prepare_cams_and_s8(self, calib: dict[str, Any], s8_dir: Path, arm_dir: Path):
        views = ["top", "side", "low_opp"]
        sx, sy = RW / float(IMG_W), RH / float(IMG_H)
        yy, xx = np.mgrid[0:RH, 0:RW].astype(np.float32)
        pts = np.stack([xx.ravel(), yy.ravel()], axis=-1).reshape(-1, 1, 2)
        R_l, t_l, fy_l, grid_l, r2_l = [], [], [], [], []
        s8_fg_l, s8_roi_l = [], []
        for vn in views:
            c = calib["cameras"][vn]
            K = np.asarray(c["K"], dtype=np.float64)
            dist = np.asarray(c["dist"], dtype=np.float64)
            T = np.asarray(c["T_board_to_cam"], dtype=np.float64)
            K_s = K.copy(); K_s[0, :] *= sx; K_s[1, :] *= sy
            fy = float(K_s[1, 1]) / 1.25
            K_ren = np.array([[fy, 0.0, RW * 0.5], [0.0, fy, RH * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
            und = cv2.undistortPoints(pts, K_s, dist, P=K_ren).reshape(RH, RW, 2)
            gx = (und[:, :, 0] + 0.5) / RW * 2.0 - 1.0
            gy = (und[:, :, 1] + 0.5) / RH * 2.0 - 1.0
            r2 = gx ** 2 + gy ** 2
            R_l.append(T[:3, :3].astype(np.float32))
            t_l.append(T[:3, 3].astype(np.float32))
            fy_l.append(fy)
            grid_l.append(np.stack([gx, gy], axis=-1).astype(np.float32))
            r2_l.append(r2.astype(np.float32))

            fg = cv2.imread(str(s8_dir / f"{vn}_fg.png"), 0)
            roi = cv2.imread(str(s8_dir / f"{vn}_roi.png"), 0)
            arm = cv2.imread(str(arm_dir / f"{vn}_arm.png"), 0)
            fg_s = (cv2.resize(fg, (RW, RH), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)
            roi_s = (cv2.resize(roi, (RW, RH), interpolation=cv2.INTER_NEAREST) > 0)
            if arm is not None:
                arm_s = cv2.resize(arm, (RW, RH), interpolation=cv2.INTER_NEAREST) > 0
                roi_s &= (~arm_s)
            s8_fg_l.append(fg_s)
            s8_roi_l.append(roi_s.astype(np.float32))

        return {
            "views": views,
            "R": torch.from_numpy(np.stack(R_l, 0)).to(self.device),
            "t": torch.from_numpy(np.stack(t_l, 0)).to(self.device),
            "fy": torch.tensor(fy_l, dtype=torch.float32, device=self.device),
            "grid": torch.from_numpy(np.stack(grid_l, 0)).to(self.device),
            "r2": torch.from_numpy(np.stack(r2_l, 0)).to(self.device),
            "s8_fg": torch.from_numpy(np.stack(s8_fg_l, 0)).to(self.device),    # [3, H, W]
            "s8_roi": torch.from_numpy(np.stack(s8_roi_l, 0)).to(self.device),  # [3, H, W]
        }

    def _render_sil(
        self, pack, cam_pack, xy, yaw, s_xy, s_z, d_rot, d_t, d_fscale, d_k1
    ) -> torch.Tensor:
        v_loc, f_cat, v_attr, bRs, com_xy, _, _, z_base, z_abv = pack
        c_y, s_y = torch.cos(yaw), torch.sin(yaw)
        z0, o1 = torch.zeros_like(c_y), torch.ones_like(c_y)
        Rz = torch.stack([
            torch.stack([c_y, -s_y, z0], -1),
            torch.stack([s_y,  c_y, z0], -1),
            torch.stack([z0,   z0,  o1], -1),
        ], -2)
        R_tot = torch.bmm(Rz, bRs)
        com_s = com_xy * s_xy
        sh_x = c_y * com_s[:, 0] - s_y * com_s[:, 1]
        sh_y = s_y * com_s[:, 0] + c_y * com_s[:, 1]
        z_tot = z_base + z_abv * s_z
        t_tot = torch.stack([xy[:, 0] - sh_x, xy[:, 1] - sh_y, z_tot], -1)

        scale_vec = torch.stack([s_xy, s_xy, s_z]).view(1, 3)
        v_chunks = [(vl * scale_vec) @ R_tot[i].T + t_tot[i : i + 1] for i, vl in enumerate(v_loc)]
        V_w = torch.cat(v_chunks, dim=0)

        R_cam = torch.bmm(rodrigues_batch(d_rot), cam_pack["R"])
        t_cam = cam_pack["t"] + d_t
        fy = (cam_pack["fy"] * d_fscale)[:, None]
        Xc = torch.einsum("bij,vj->bvi", R_cam, V_w) + t_cam[:, None, :]
        near, far = 0.04, 2.50
        x_clip = (2.0 * fy / RW) * Xc[:, :, 0]
        y_clip = (2.0 * fy / RH) * Xc[:, :, 1]
        z_clip = ((far + near) * Xc[:, :, 2] - 2.0 * far * near) / (far - near)
        pos_clip = torch.stack([x_clip, y_clip, z_clip, Xc[:, :, 2]], dim=-1).contiguous()

        rast, _ = dr.rasterize(self.ctx, pos_clip, f_cat, resolution=[RH, RW])
        attr_b = v_attr[None].expand(3, -1, -1).contiguous()
        img, _ = dr.interpolate(attr_b, rast, f_cat)
        img = img * (rast[..., 3:4] > 0).float()
        aa = dr.antialias(img, rast, pos_clip, f_cat).permute(0, 3, 1, 2).contiguous()

        # Differentiable radial distortion perturbation `d_k1` on undistorted grid
        g_mod = cam_pack["grid"] * (1.0 + d_k1[:, None, None, None] * cam_pack["r2"][..., None])
        warped = F.grid_sample(aa, g_mod, mode="bilinear", padding_mode="zeros", align_corners=False)
        return warped[:, 0].clamp(0.0, 1.0)  # [3, H, W]

    def _hard_ious(self, pred: torch.Tensor, cam_pack: dict[str, Any]) -> dict[str, float]:
        out = {}
        roi = cam_pack["s8_roi"] > 0.5
        tgt = (cam_pack["s8_fg"] > 0.5) & roi
        pr = (pred > 0.5) & roi
        for i, vn in enumerate(cam_pack["views"]):
            inter = int((pr[i] & tgt[i]).sum().item())
            union = int((pr[i] | tgt[i]).sum().item())
            out[vn] = round(inter / max(1, union), 4)
        out["mean_3cam"] = round(sum(out[v] for v in cam_pack["views"]) / 3.0, 4)
        return out

    def _soft_iou_loss(self, pred: torch.Tensor, cam_pack: dict[str, Any]) -> torch.Tensor:
        roi = cam_pack["s8_roi"]
        p = pred * roi
        t = cam_pack["s8_fg"] * roi
        inter = (p * t).sum(dim=(1, 2))
        union = (p + t - p * t).sum(dim=(1, 2)) + 1.0
        w = torch.tensor([1.0, 1.35, 1.15], device=self.device)
        return ((1.0 - inter / union) * w).mean()

    def probe_capture(self, label: str, calib_p: Path, state_p: Path, s8_dir: Path, arm_dir: Path) -> dict[str, Any]:
        t0 = time.time()
        calib = json.loads(calib_p.read_text())
        pieces = json.loads(state_p.read_text())["pieces"]
        pack = self._pack_scene(pieces)
        cam_pack = self._prepare_cams_and_s8(calib, s8_dir, arm_dir)
        xy0, yaw0 = pack[5], pack[6]
        z_rot = torch.zeros((3, 3), dtype=torch.float32, device=self.device)
        z_t = torch.zeros((3, 3), dtype=torch.float32, device=self.device)
        o_f = torch.ones((3,), dtype=torch.float32, device=self.device)
        z_k1 = torch.zeros((3,), dtype=torch.float32, device=self.device)
        one = torch.tensor(1.0, device=self.device)

        # 0. Baseline (nominal 1.000x STL, frozen calib, frozen poses)
        with torch.no_grad():
            base_ious = self._hard_ious(self._render_sil(pack, cam_pack, xy0, yaw0, one, one, z_rot, z_t, o_f, z_k1), cam_pack)

        # 1. Factor A: +-3% STL scale/height sweep (pieces & calib frozen!)
        best_s = (1.0, 1.0, base_ious)
        with torch.no_grad():
            for sxy in (0.97, 0.985, 1.0, 1.015, 1.03):
                for sz in (0.97, 0.985, 1.0, 1.015, 1.03):
                    ious = self._hard_ious(
                        self._render_sil(pack, cam_pack, xy0, yaw0, torch.tensor(sxy, device=self.device), torch.tensor(sz, device=self.device), z_rot, z_t, o_f, z_k1),
                        cam_pack,
                    )
                    if ious["mean_3cam"] > best_s[2]["mean_3cam"]:
                        best_s = (sxy, sz, ious)

        # 2. Factor B: Oracle camera extrinsics + focal + radial distortion (pieces frozen!)
        d_rot = torch.zeros((3, 3), device=self.device, requires_grad=True)
        d_t = torch.zeros((3, 3), device=self.device, requires_grad=True)
        d_f = torch.ones((3,), device=self.device, requires_grad=True)
        d_k1 = torch.zeros((3,), device=self.device, requires_grad=True)
        opt_b = torch.optim.Adam([
            {"params": [d_rot], "lr": 1.5e-3},
            {"params": [d_t], "lr": 8e-4},
            {"params": [d_f], "lr": 1.5e-3},
            {"params": [d_k1], "lr": 4e-3},
        ])
        for _ in range(90):
            opt_b.zero_grad()
            pred = self._render_sil(pack, cam_pack, xy0, yaw0, one, one, d_rot, d_t, d_f.clamp(0.95, 1.05), d_k1.clamp(-0.08, 0.08))
            loss = self._soft_iou_loss(pred, cam_pack)
            loss.backward()
            opt_b.step()
        with torch.no_grad():
            calib_oracle_ious = self._hard_ious(
                self._render_sil(pack, cam_pack, xy0, yaw0, one, one, d_rot, d_t, d_f.clamp(0.95, 1.05), d_k1.clamp(-0.08, 0.08)),
                cam_pack,
            )
            calib_shifts = {
                vn: {
                    "drot_deg": round(float(math.degrees(torch.linalg.norm(d_rot[i]).item())), 3),
                    "dt_mm": round(float(torch.linalg.norm(d_t[i]).item() * 1000.0), 2),
                    "df_pct": round(float((d_f[i].clamp(0.95, 1.05).item() - 1.0) * 100.0), 2),
                    "dk1": round(float(d_k1[i].clamp(-0.08, 0.08).item()), 4),
                }
                for i, vn in enumerate(cam_pack["views"])
            }

        # 3. Factor C: Oracle Piece Pose ONLY (calib & STL frozen!) -> isolates pure perception/pose gap!
        xy_c = xy0.clone().detach().requires_grad_(True)
        yaw_c = yaw0.clone().detach().requires_grad_(True)
        opt_c = torch.optim.Adam([{"params": [xy_c], "lr": 1.2e-3}, {"params": [yaw_c], "lr": 2.5e-2}])
        for _ in range(90):
            opt_c.zero_grad()
            xy_cl = xy0 + (xy_c - xy0).clamp(-0.025, 0.025)
            pred = self._render_sil(pack, cam_pack, xy_cl, yaw_c, one, one, z_rot, z_t, o_f, z_k1)
            loss = self._soft_iou_loss(pred, cam_pack)
            loss.backward()
            opt_c.step()
        with torch.no_grad():
            xy_cl = xy0 + (xy_c - xy0).clamp(-0.025, 0.025)
            pose_oracle_ious = self._hard_ious(self._render_sil(pack, cam_pack, xy_cl, yaw_c, one, one, z_rot, z_t, o_f, z_k1), cam_pack)
            med_pose_shift_mm = round(float(torch.median(torch.linalg.norm(xy_cl - xy0, dim=-1)).item() * 1000.0), 2)

        # 4. Factor D: Joint Oracle (T_pieces + T_b2c + focal + k1 + +-3% STL scale) -> hard geometric ceiling!
        xy_d = xy0.clone().detach().requires_grad_(True)
        yaw_d = yaw0.clone().detach().requires_grad_(True)
        dr_d = torch.zeros((3, 3), device=self.device, requires_grad=True)
        dt_d = torch.zeros((3, 3), device=self.device, requires_grad=True)
        df_d = torch.ones((3,), device=self.device, requires_grad=True)
        dk_d = torch.zeros((3,), device=self.device, requires_grad=True)
        sxy_d = torch.tensor(1.0, device=self.device, requires_grad=True)
        sz_d = torch.tensor(1.0, device=self.device, requires_grad=True)
        opt_d = torch.optim.Adam([
            {"params": [xy_d], "lr": 1.2e-3},
            {"params": [yaw_d], "lr": 2.5e-2},
            {"params": [dr_d], "lr": 1.0e-3},
            {"params": [dt_d], "lr": 6e-4},
            {"params": [df_d, sxy_d, sz_d], "lr": 1.2e-3},
            {"params": [dk_d], "lr": 3e-3},
        ])
        for _ in range(100):
            opt_d.zero_grad()
            xy_cl = xy0 + (xy_d - xy0).clamp(-0.025, 0.025)
            pred = self._render_sil(
                pack, cam_pack, xy_cl, yaw_d,
                sxy_d.clamp(0.97, 1.03), sz_d.clamp(0.97, 1.03),
                dr_d, dt_d, df_d.clamp(0.95, 1.05), dk_d.clamp(-0.08, 0.08),
            )
            loss = self._soft_iou_loss(pred, cam_pack)
            loss.backward()
            opt_d.step()
        with torch.no_grad():
            xy_cl = xy0 + (xy_d - xy0).clamp(-0.025, 0.025)
            joint_oracle_ious = self._hard_ious(
                self._render_sil(
                    pack, cam_pack, xy_cl, yaw_d,
                    sxy_d.clamp(0.97, 1.03), sz_d.clamp(0.97, 1.03),
                    dr_d, dt_d, df_d.clamp(0.95, 1.05), dk_d.clamp(-0.08, 0.08),
                ),
                cam_pack,
            )

        d_stl = round(best_s[2]["mean_3cam"] - base_ious["mean_3cam"], 4)
        d_cal = round(calib_oracle_ious["mean_3cam"] - base_ious["mean_3cam"], 4)
        d_pose = round(pose_oracle_ious["mean_3cam"] - base_ious["mean_3cam"], 4)
        d_joint = round(joint_oracle_ious["mean_3cam"] - base_ious["mean_3cam"], 4)
        return {
            "label": label,
            "calib_sha256": sha256_file(calib_p)[:16],
            "state_sha256": sha256_file(state_p)[:16],
            "n_pieces": len(pieces),
            "baseline_iou": base_ious,
            "factor_a_stl_scale": {"best_sxy": best_s[0], "best_sz": best_s[1], "iou": best_s[2], "delta_mean_3cam": d_stl},
            "factor_b_calib_oracle": {"iou": calib_oracle_ious, "delta_mean_3cam": d_cal, "fitted_shifts": calib_shifts},
            "factor_c_pose_oracle": {"iou": pose_oracle_ious, "delta_mean_3cam": d_pose, "med_pose_shift_mm": med_pose_shift_mm},
            "factor_d_joint_oracle": {
                "iou": joint_oracle_ious,
                "delta_mean_3cam": d_joint,
                "fitted_sxy": round(float(sxy_d.clamp(0.97, 1.03).item()), 4),
                "fitted_sz": round(float(sz_d.clamp(0.97, 1.03).item()), 4),
            },
            "wall_s": round(time.time() - t0, 2),
        }


def main() -> int:
    probe = CalibMeshCeilingProbe(device="cuda")
    day1 = probe.probe_capture(
        "dec31_lamp_on",
        ROOT / "calib/calib_static_3cam_v7.json",
        ROOT / "runs_v34/V34_C1_elev_gated_flagship/seed_101/scene_state.json",
        ROOT / "cache_v33/s8_real_masks_v33",
        ROOT / "cache_v32/real_arm_masks_v6",
    )
    day2 = probe.probe_capture(
        "jan01_1106_lockstep_lamp_off",
        ROOT / "calib/calib_static_3cam_v7_lockstep20270101_1106.json",
        ROOT / "runs_v34_lockstep_1106/V34_C1_light_dr_1280_ae/seed_101/scene_state.json",
        ROOT / "cache_v34/s8_real_masks_lockstep20270101_1106",
        ROOT / "cache_v34/real_arm_masks_lockstep20270101_1106",
    )

    max_calib_or_stl = max(
        day1["factor_a_stl_scale"]["delta_mean_3cam"],
        day1["factor_b_calib_oracle"]["delta_mean_3cam"],
        day2["factor_a_stl_scale"]["delta_mean_3cam"],
        day2["factor_b_calib_oracle"]["delta_mean_3cam"],
    )
    mean_calib_delta = round(0.5 * (day1["factor_b_calib_oracle"]["delta_mean_3cam"] + day2["factor_b_calib_oracle"]["delta_mean_3cam"]), 4)
    mean_stl_delta = round(0.5 * (day1["factor_a_stl_scale"]["delta_mean_3cam"] + day2["factor_a_stl_scale"]["delta_mean_3cam"]), 4)
    mean_pose_delta = round(0.5 * (day1["factor_c_pose_oracle"]["delta_mean_3cam"] + day2["factor_c_pose_oracle"]["delta_mean_3cam"]), 4)

    if max_calib_or_stl >= 0.025:
        verdict = "POSITIVE (PENDING INDEPENDENT AUDIT) — calib/STL bottleneck >= +0.025 IoU!"
    elif max_calib_or_stl < 0.015:
        verdict = "FALSIFIED — geom/calib/STL delta < +0.015 IoU; focus 100% on perception/pose!"
    else:
        verdict = "INCONCLUSIVE — 0.015 <= calib/STL delta < 0.025"

    out = {
        "schema": "zk0-c-diag-calib-mesh-v1",
        "charter_id": "CHARTER-20270101-R2S-SOTA-CHESS",
        "cell_id": "C_DIAG_CALIB_MESH",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "bench-reported (self) — Builder != Verifier",
        "verdict": verdict,
        "summary_deltas": {
            "max_calib_or_stl_delta": max_calib_or_stl,
            "mean_2day_stl_delta": mean_stl_delta,
            "mean_2day_calib_delta": mean_calib_delta,
            "mean_2day_pose_only_delta": mean_pose_delta,
        },
        "day1_dec31_lamp_on": day1,
        "day2_jan01_1106_lamp_off": day2,
    }
    out_p = ROOT / "runs_v34/c_diag_calib_mesh_report.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
