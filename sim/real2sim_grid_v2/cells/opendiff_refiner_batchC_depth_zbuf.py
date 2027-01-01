#!/usr/bin/env python3
"""
CHARTER-20270101-R2S-SOTA-CHESS Batch C Cell #1: `opendiff_refiner_batchC_depth_zbuf.py`.

Compounded directly on the audited internal grid base (`v8_3dba` SIDE + tightened `+0.15 mm`
positive-clearance `mj_forward` contact barrier; flat clay Sobel+DINOv2 dropped per Entry 026 audit):
  - 100% permissive licenses: `facebook/map-anything-apache` (Apache-2.0) + `Ruicheng/moge-vitl r=9` (MIT)
    + `opendiffrast==2.2.2` (Apache-2.0). Explicitly excludes MoGe-2 (CC-BY-NC-SA) and VGGT (CC-BY-NC).
  - ZERO S8 masks touched; ZERO real training frames; 100% offline (`unshare -rn`).
  - Adds soft Z-buffer metric depth consistency loss (`w_depth_zbuf`) between single-pass
    `OpenDiffRast` Z-buffered camera depth `Z_pred(u, v)` and confidence-weighted fused
    `MapAnything-Apache + MoGe-1 r=9` metric depth `Z_fused(u, v)` (gated by `conf_quantile_min=0.50`
    and cross-model agreement `|Z_ma - Z_moge| <= 45 mm`).
  - Reports explicit `depth_swap_errors` count (pairs with >25 mm front-to-back ordering mismatch
    against high-confidence metric depth).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

_PY312_INC = "/home/ivelin/zk0-r2s-grid-v2/.venv/py312_dev/usr/include/python3.12:/home/ivelin/zk0-r2s-grid-v2/.venv/py312_dev/usr/include"
if Path("/home/ivelin/zk0-r2s-grid-v2/.venv/py312_dev/usr/include/python3.12/Python.h").exists():
    cur_inc = os.environ.get("C_INCLUDE_PATH", "")
    if _PY312_INC not in cur_inc:
        os.environ["C_INCLUDE_PATH"] = f"{_PY312_INC}:{cur_inc}" if cur_inc else _PY312_INC

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import mujoco
import numpy as np
import opendiffrast as dr
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
sys.path.insert(0, str(ROOT / "cells"))
import opendiff_refiner_v33 as ODR_BASE
import piece_fitter_v33 as PF33
import run_cell_v21 as RC_V21

SQ_M = ODR_BASE.SQ_M
TABLE_Z_M = ODR_BASE.TABLE_Z_M
IMG_W, IMG_H = ODR_BASE.IMG_W, ODR_BASE.IMG_H


def extract_fused_multiview_metric_depth(
    view_bgrs: dict[str, np.ndarray],
    cam_params: dict[str, dict[str, Any]],
    device: torch.device,
    cache_dir: Path,
    calib_hash: str,
    rw: int = 960,
    rh: int = 540,
    conf_quantile_min: float = 0.50,
    agree_thresh_m: float = 0.045,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """
    Compute & cache per-view confidence-weighted fused metric depth (`Z_fused` in camera meters,
    `W_depth` in `[0, 1]`) from:
      1. `Ruicheng/moge-vitl` (MIT, `resolution_level=9`, anchored to calibrated `z=0` board plane)
      2. `facebook/map-anything-apache` (Apache-2.0, posed 3-view inference, SO(3) Umeyama aligned)
    Strictly offline (`local_files_only=True`), zero non-commercial weights.
    """
    vnames = [k for k in ("top", "side", "low_opp") if k in view_bgrs and k in cam_params]
    ckey = RC_V21.sha256_str(f"batchC_zbuf_depth_v1|{calib_hash}|{rw}x{rh}|{conf_quantile_min}|{agree_thresh_m}|{','.join(vnames)}")
    cdir = cache_dir / "batchC_zbuf_depth" / ckey
    npz_p = cdir / "fused_depth_maps.npz"
    meta_p = cdir / "meta.json"
    if npz_p.exists() and meta_p.exists():
        arr = np.load(npz_p)
        meta = json.loads(meta_p.read_text())
        meta["cache_hit"] = True
        z_map = {vn: arr[f"z_{vn}"].astype(np.float32) for vn in vnames}
        w_map = {vn: arr[f"w_{vn}"].astype(np.float32) for vn in vnames}
        return z_map, w_map, meta

    t0 = time.time()
    # --- 1. MoGe-1 r=9 (MIT) per-view metric depth (anchored to calibrated z=0 board plane!) ---
    from moge.model.v1 import MoGeModel

    t_moge0 = time.time()
    moge = MoGeModel.from_pretrained("Ruicheng/moge-vitl", local_files_only=True).to(device).eval()
    moge_z, moge_c = {}, {}
    for vn in vnames:
        bgr = view_bgrs[vn]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ten = torch.tensor(rgb / 255.0, dtype=torch.float32, device=device).permute(2, 0, 1)
        K = np.array(cam_params[vn]["K"], dtype=np.float64)
        fov_x = float(2.0 * np.degrees(np.arctan2(bgr.shape[1] * 0.5, K[0, 0])))
        with torch.no_grad():
            out = moge.infer(ten, fov_x=fov_x, resolution_level=9)
        pm = out["points"].cpu().numpy()  # (H, W, 3)
        vmask = out["mask"].cpu().numpy().astype(bool)
        z = pm[:, :, 2]
        dz_x = np.abs(np.gradient(z, axis=1))
        dz_y = np.abs(np.gradient(z, axis=0))
        grad_z = np.sqrt(dz_x ** 2 + dz_y ** 2)
        c_real = np.exp(-grad_z / (0.015 * np.maximum(0.2, z)))
        c_real = np.where(vmask & np.isfinite(z) & (z > 0.08) & (z < 2.5), c_real, 0.0)

        # Anchor scale cleanly using calibrated board plane z=0 inside board ROI!
        T_b2c = np.array(cam_params[vn]["T_board_to_cam"], dtype=np.float64)
        n_c = T_b2c[:3, 2]
        d_c = float(-np.dot(n_c, T_b2c[:3, 3]))
        ys, xs = np.mgrid[0 : pm.shape[0] : 8, 0 : pm.shape[1] : 8]
        p_sub = pm[ys, xs].reshape(-1, 3)
        c_sub = c_real[ys, xs].reshape(-1)
        ok = (c_sub > 0.25) & np.all(np.isfinite(p_sub), axis=1)
        denom = p_sub[ok] @ n_c
        vs = np.abs(denom) > 0.05
        s_est = float(np.median(-d_c / denom[vs])) if vs.any() else 1.0
        s_est = float(np.clip(s_est, 0.3, 3.0))

        z_scaled = (z * s_est).astype(np.float32)
        z_rs = cv2.resize(z_scaled, (rw, rh), interpolation=cv2.INTER_LINEAR)
        c_rs = cv2.resize(c_real.astype(np.float32), (rw, rh), interpolation=cv2.INTER_LINEAR)
        moge_z[vn] = z_rs
        moge_c[vn] = c_rs

    del moge
    torch.cuda.empty_cache()
    moge_wall_s = round(time.time() - t_moge0, 2)

    # --- 2. MapAnything-Apache (Apache-2.0) posed 3-view metric depth ---
    from mapanything.models import MapAnything
    from mapanything.utils.image import preprocess_inputs

    t_ma0 = time.time()
    ma = MapAnything.from_pretrained("facebook/map-anything-apache", local_files_only=True).to(device).eval()
    raw_views = []
    for vn in vnames:
        rgb = cv2.cvtColor(view_bgrs[vn], cv2.COLOR_BGR2RGB)
        K = np.array(cam_params[vn]["K"], dtype=np.float32)
        T_b2c = np.array(cam_params[vn]["T_board_to_cam"], dtype=np.float64)
        c2w = np.linalg.inv(T_b2c).astype(np.float32)
        raw_views.append({
            "img": Image.fromarray(rgb),
            "intrinsics": torch.from_numpy(K),
            "camera_poses": torch.from_numpy(c2w),
            "is_metric_scale": True,
        })
    views_in = preprocess_inputs(raw_views)
    with torch.no_grad():
        preds = ma.infer(views_in, memory_efficient_inference=True, use_amp=True, amp_dtype="bf16")

    # Align MapAnything View-0 scene frame -> calibrated board world frame via strict SO(3) Umeyama
    per_v_ma = {}
    cam_poses_ma = {}
    for vn, pr in zip(vnames, preds):
        pts3d = pr["pts3d"][0].detach().float().cpu().numpy()
        mask_v = pr["mask"][0, :, :, 0].detach().cpu().numpy() > 0.5
        conf_v = pr["conf"][0].detach().float().cpu().numpy() if "conf" in pr else np.ones(pts3d.shape[:2], dtype=np.float32)
        per_v_ma[vn] = (pts3d, mask_v, conf_v)
        cam_poses_ma[vn] = pr["camera_poses"][0].detach().float().cpu().numpy()

    pts_top, mask_top, _ = per_v_ma["top"]
    hm, wm = pts_top.shape[:2]
    K_t = np.array(cam_params["top"]["K"], dtype=np.float64)
    d_t = np.array(cam_params["top"]["dist"], dtype=np.float64)
    T_t = np.array(cam_params["top"]["T_board_to_cam"], dtype=np.float64)
    src_ma, dst_w = [], []
    for f in range(7):
        for r in range(7):
            p_w = np.array([(r - 3.0) * SQ_M, (3.0 - f) * SQ_M, 0.0])
            uv = ODR_BASE._project_3d(p_w, T_t, K_t, d_t)[0]
            um, vm = int(round(uv[0] * wm / IMG_W)), int(round(uv[1] * hm / IMG_H))
            if 2 <= um < wm - 2 and 2 <= vm < hm - 2 and mask_top[vm, um]:
                p_ma = np.median(pts_top[vm - 1 : vm + 2, um - 1 : um + 2].reshape(-1, 3), axis=0)
                if np.all(np.isfinite(p_ma)):
                    src_ma.append(p_ma)
                    dst_w.append(p_w)
    scale_al, R_al, t_al = RC_V21.strict_so3_umeyama(np.array(src_ma, dtype=np.float64), np.array(dst_w, dtype=np.float64), cam_poses_ma["top"][:3, 3])

    ma_z, ma_c = {}, {}
    for vn in vnames:
        pts_v, mask_v, conf_v = per_v_ma[vn]
        # Transform MapAnything scene points -> board world -> view camera frame Z!
        p_w = (scale_al * (pts_v.reshape(-1, 3) @ R_al.T)) + t_al[None, :]
        T_b2c = np.array(cam_params[vn]["T_board_to_cam"], dtype=np.float64)
        p_c = (p_w @ T_b2c[:3, :3].T) + T_b2c[:3, 3][None, :]
        z_v = p_c[:, 2].reshape(pts_v.shape[:2]).astype(np.float32)
        c_norm = conf_v.astype(np.float32)
        c_p95 = float(np.percentile(c_norm[mask_v], 95)) if mask_v.any() else 1.0
        c_norm = np.clip(c_norm / max(1e-4, c_p95), 0.0, 1.0)
        c_norm = np.where(mask_v & np.isfinite(z_v) & (z_v > 0.08) & (z_v < 2.5), c_norm, 0.0)
        ma_z[vn] = cv2.resize(z_v, (rw, rh), interpolation=cv2.INTER_LINEAR)
        ma_c[vn] = cv2.resize(c_norm, (rw, rh), interpolation=cv2.INTER_LINEAR)

    del ma
    torch.cuda.empty_cache()
    ma_wall_s = round(time.time() - t_ma0, 2)

    # --- 3. Fuse MapAnything-Apache + MoGe-1 r=9 with quantile & cross-model agreement gate ---
    z_fused_map, w_depth_map = {}, {}
    diag = {}
    for vn in vnames:
        zm, cm = moge_z[vn], moge_c[vn]
        za, ca = ma_z[vn], ma_c[vn]
        diff = np.abs(za - zm)
        # Re-anchor global MoGe residual bias to MapAnything over mutually valid pixels if needed
        both_ok = (cm > 0.25) & (ca > 0.25) & np.isfinite(zm) & np.isfinite(za)
        med_diff_mm = float(np.median(diff[both_ok]) * 1000.0) if both_ok.any() else 999.0
        # Weighted fusion favoring MapAnything (posed multi-view metric) + MoGe-1 (sharp local relief)
        w_a = 1.35 * ca
        w_m = 0.85 * cm
        z_f = (w_a * za + w_m * zm) / (w_a + w_m + 1e-6)
        c_comb = np.sqrt(np.maximum(0.0, ca * cm))
        # Quantile confidence gate (>= conf_quantile_min) + cross-model agreement gate!
        q_thr = float(np.quantile(c_comb[both_ok], conf_quantile_min)) if both_ok.any() else 0.5
        agree_w = np.exp(-np.maximum(0.0, diff - 0.012) / max(0.010, agree_thresh_m))
        w_final = np.where((c_comb >= q_thr) & (diff <= agree_thresh_m) & both_ok, c_comb * agree_w, 0.0).astype(np.float32)
        z_fused_map[vn] = z_f.astype(np.float32)
        w_depth_map[vn] = w_final
        diag[vn] = {
            "med_ma_moge_diff_mm": round(med_diff_mm, 2),
            "q50_conf_thr": round(q_thr, 3),
            "valid_depth_frac": round(float((w_final > 0.05).mean()), 3),
        }

    cdir.mkdir(parents=True, exist_ok=True)
    save_kw = {}
    for vn in vnames:
        save_kw[f"z_{vn}"] = z_fused_map[vn]
        save_kw[f"w_{vn}"] = w_depth_map[vn]
    np.savez_compressed(npz_p, **save_kw)
    meta = {
        "schema": "zk0-batchC-multiview-fused-depth-v1",
        "models": ["facebook/map-anything-apache (Apache-2.0)", "Ruicheng/moge-vitl r=9 (MIT)"],
        "ma_scale_align": round(float(scale_al), 4),
        "moge_wall_s": moge_wall_s,
        "mapanything_wall_s": ma_wall_s,
        "total_wall_s": round(time.time() - t0, 2),
        "cache_hit": False,
        "per_view_diag": diag,
    }
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return z_fused_map, w_depth_map, meta


class OpenDiffRastDepthZBufRefiner(ODR_BASE.OpenDiffRastSceneRefiner):
    """
    Batch C Cell #1 refiner compounded on audited base (`v8_3dba` SIDE + `+0.15 mm` contact barrier),
    adding confidence-weighted soft Z-buffer depth consistency (`MapAnything-Apache + MoGe-1 r=9`).
    """

    def _render_scene_with_depth(
        self,
        cam_pack: dict[str, Any],
        v_local_list: list[torch.Tensor],
        f_concat: torch.Tensor,
        v_col_attr: torch.Tensor,
        xy: torch.Tensor,
        yaw: torch.Tensor,
        z_fixed: torch.Tensor,
        base_Rs: torch.Tensor,
        com_xy: torch.Tensor,
        active_mask: list[bool] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-pass OpenDiffRast returning `(sil [B,3,H,W], z_cam_m [B,1,H,W])`."""
        W, H = self.rw, self.rh
        c_y, s_y = torch.cos(yaw), torch.sin(yaw)
        zeros, ones = torch.zeros_like(c_y), torch.ones_like(c_y)
        Rz = torch.stack([
            torch.stack([c_y, -s_y, zeros], -1),
            torch.stack([s_y,  c_y, zeros], -1),
            torch.stack([zeros, zeros, ones], -1),
        ], -2)
        R_tot = torch.bmm(Rz, base_Rs)
        sh_x = c_y * com_xy[:, 0] - s_y * com_xy[:, 1]
        sh_y = s_y * com_xy[:, 0] + c_y * com_xy[:, 1]
        t_tot = torch.stack([xy[:, 0] - sh_x, xy[:, 1] - sh_y, z_fixed], -1)

        v_chunks = []
        for i, vl in enumerate(v_local_list):
            if active_mask is not None and not active_mask[i]:
                v_chunks.append(vl * 0.0 + torch.tensor([[0.0, 0.0, -5.0]], device=self.device))
            else:
                v_chunks.append(vl @ R_tot[i].T + t_tot[i : i + 1])
        V_w = torch.cat(v_chunks, dim=0)

        B = cam_pack["R"].shape[0]
        Xc = torch.einsum("bij,vj->bvi", cam_pack["R"], V_w) + cam_pack["t"][:, None, :]
        fy = cam_pack["fy"][:, None]
        near, far = cam_pack["near"], cam_pack["far"]
        x_clip = (2.0 * fy / W) * Xc[:, :, 0]
        y_clip = (2.0 * fy / H) * Xc[:, :, 1]
        z_clip = ((far + near) * Xc[:, :, 2] - 2.0 * far * near) / (far - near)
        pos_clip = torch.stack([x_clip, y_clip, z_clip, Xc[:, :, 2]], dim=-1).contiguous()

        z_v = Xc[:, :, 2:3].clamp(min=0.05, max=2.50)  # [B, V_tot, 1]
        attr_b = torch.cat([v_col_attr[None].expand(B, -1, -1), z_v], dim=-1).contiguous()  # [B, V_tot, 4]

        rast, _ = dr.rasterize(self.ctx, pos_clip, f_concat, resolution=[H, W])
        img, _ = dr.interpolate(attr_b, rast, f_concat)
        img = img * (rast[..., 3:4] > 0).float()
        aa = dr.antialias(img, rast, pos_clip, f_concat)  # [B, H, W, 4]
        warped = F.grid_sample(aa.permute(0, 3, 1, 2).contiguous(), cam_pack["grid"], mode="bilinear", padding_mode="zeros", align_corners=False)
        sil = warped[:, 0:3].clamp(0.0, 1.0)
        z_cam = warped[:, 3:4].clamp(0.0, 2.50)
        return sil, z_cam

    def refine_scene_depth_zbuf(
        self,
        pieces: list[dict[str, Any]],
        view_dets: dict[str, list[dict[str, Any]]],
        cam_params: dict[str, dict[str, Any]],
        view_bgrs: dict[str, np.ndarray],
        z_fused_map: dict[str, np.ndarray],
        w_depth_map: dict[str, np.ndarray],
        arm_masks: dict[str, np.ndarray] | None = None,
        n_iters: int = 85,
        w_depth_zbuf: float = 0.15,
        include_low_opp_depth: bool = False,
        do_prune_spawn: bool = True,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        t0 = time.time()
        if not pieces:
            return pieces, {"wall_s": 0.0, "n_in": 0, "n_out": 0, "depth_swap_errors": 0}

        all_avail = [vn for vn in ("top", "side", "low_opp") if vn in cam_params and vn in view_bgrs]
        if include_low_opp_depth:
            view_names = all_avail
        else:
            steep = []
            for vn in all_avail:
                T_v = np.array(cam_params[vn]["T_board_to_cam"], dtype=np.float64)
                cp = -T_v[:3, :3].T @ T_v[:3, 3]
                if math.degrees(math.asin(float(np.clip(cp[2] / max(1e-6, np.linalg.norm(cp)), -1.0, 1.0)))) >= 20.0:
                    steep.append(vn)
            view_names = steep if len(steep) >= 2 else all_avail

        B = len(view_names)
        W, H = self.rw, self.rh
        cam_pack = self._prepare_cameras(cam_params, view_names)

        t_w_list, t_b_list, t_u_list = [], [], []
        dt_list, bare_list, empty_list, valid_list = [], [], [], []
        zf_list, wd_list = [], []
        sil_weights, depth_weights = [], []

        for vn in view_names:
            cues = ODR_BASE._compute_raw_photo_cues(view_bgrs[vn], cam_params[vn], W, H, arm_masks.get(vn) if arm_masks else None)
            am_v = arm_masks.get(vn) if arm_masks else None
            mw = np.zeros((H, W), dtype=np.float32)
            mb = np.zeros((H, W), dtype=np.float32)
            for d in view_dets.get(vn, []):
                if am_v is not None and d.get("bbox") is not None:
                    b_d = d["bbox"]
                    x0, y0 = max(0, int(b_d[0])), max(0, int(b_d[1]))
                    x1, y1 = min(am_v.shape[1], int(b_d[2]) + 1), min(am_v.shape[0], int(b_d[3]) + 1)
                    mb_sub = d["mask"][y0:y1, x0:x1] > 0
                    na = int(mb_sub.sum())
                    if na < 40 or float(np.logical_and(mb_sub, am_v[y0:y1, x0:x1] > 0).sum()) / float(na) > 0.35:
                        continue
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
            t_w_list.append(mw); t_b_list.append(mb); t_u_list.append(mu)
            dt_list.append(cues["dt_edge"])
            bare_list.append(cues["bare_board"])
            empty_list.append(np.ones((H, W), dtype=np.float32) if vn == "top" else np.maximum(cues["empty_certain"], 0.14).astype(np.float32))
            valid_list.append(cues["valid_mask"])
            zf_list.append(z_fused_map[vn])
            wd_list.append(w_depth_map[vn])
            sil_weights.append({"top": 3.40, "side": 1.60, "low_opp": 0.00 if include_low_opp_depth else 0.90}.get(vn, 1.0))
            # Depth Z-buffering is strongest on oblique SIDE & grazing LOW_OPP (front-to-back disambiguation!)
            depth_weights.append({"top": 0.30, "side": 1.40, "low_opp": 1.10}.get(vn, 1.0))

        T_tgt = torch.from_numpy(np.stack([np.stack(t_w_list, 0), np.stack(t_b_list, 0), np.stack(t_u_list, 0)], axis=1)).to(self.device)
        DT_edge = torch.from_numpy(np.stack(dt_list, 0)[:, None]).to(self.device)
        BARE = torch.from_numpy(np.stack(bare_list, 0)[:, None]).to(self.device)
        FP_GATE = torch.from_numpy(np.stack(empty_list, 0)[:, None]).to(self.device)
        VALID = torch.from_numpy(np.stack(valid_list, 0)[:, None]).to(self.device)
        Z_FUSED = torch.from_numpy(np.stack(zf_list, 0)[:, None]).to(self.device)
        W_DEPTH = torch.from_numpy(np.stack(wd_list, 0)[:, None]).to(self.device) * VALID

        W_sil = torch.tensor(sil_weights, dtype=torch.float32, device=self.device)
        W_sil = W_sil / max(1e-6, float(W_sil.sum().item())) * float((W_sil > 0).sum().item())
        W_dep = torch.tensor(depth_weights, dtype=torch.float32, device=self.device)
        W_dep = W_dep / W_dep.mean()

        work_pieces = [json.loads(json.dumps(p)) for p in pieces]
        N = len(work_pieces)

        def _pack(plist):
            v_loc, f_chunks, attr_chunks, bR_list, com_list = [], [], [], [], []
            xy_l, yaw_l, z_l, is_fa = [], [], [], []
            v_off = 0
            for p in plist:
                pt, pc, col = p["piece_type"], p["pose_class"], p["color"]
                vl, fl = self.mesh_v[pt], self.mesh_f[pt]
                v_loc.append(vl)
                f_chunks.append(fl + v_off)
                v_off += vl.shape[0]
                a = torch.zeros((vl.shape[0], 3), dtype=torch.float32, device=self.device)
                a[:, 0 if col == "white" else 1] = 1.0
                a[:, 2] = 1.0
                attr_chunks.append(a)
                bR_list.append(self.base_R[(pt, pc)])
                com_list.append(self.mesh_com_xy[(pt, pc)])
                px, py, _ = [float(v) for v in p["pos_board_m"]]
                yw = math.radians(float(p.get("yaw_deg", 0.0)))
                c_np = self.mesh_com_xy_np[(pt, pc)]
                com_wx = px + (math.cos(yw) * c_np[0] - math.sin(yw) * c_np[1])
                com_wy = py + (math.sin(yw) * c_np[0] + math.cos(yw) * c_np[1])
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

        def _soft_iou_loss(sil: torch.Tensor) -> tuple[torch.Tensor, list[float]]:
            pv = sil * VALID
            tv = T_tgt * VALID
            inter = (pv * tv).sum(dim=(2, 3))
            fp = (pv * (1.0 - tv) * FP_GATE).sum(dim=(2, 3))
            fn = ((1.0 - pv) * tv).sum(dim=(2, 3))
            iou = inter / (inter + fp + fn + 1.0)
            view_iou = 0.42 * iou[:, 0] + 0.48 * iou[:, 1] + 0.10 * iou[:, 2]
            loss_iou = ((1.0 - view_iou) * W_sil).sum() / max(1e-6, float(W_sil.sum().item()))
            raw_union = (pv[:, 2] + tv[:, 2] - pv[:, 2] * tv[:, 2]).sum(dim=(1, 2)) + 1.0
            raw_ious = [round(float((inter[b, 2] / raw_union[b]).item()), 4) for b in range(B)]
            return loss_iou, raw_ious

        def _edge_bare_loss(sil: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            pu = sil[:, 2:3] * VALID
            gx = pu[:, :, :, 1:] - pu[:, :, :, :-1]
            gy = pu[:, :, 1:, :] - pu[:, :, :-1, :]
            gmag = torch.zeros_like(pu)
            gmag[:, :, :, :-1] = gmag[:, :, :, :-1] + gx.abs()
            gmag[:, :, :-1, :] = gmag[:, :, :-1, :] + gy.abs()
            edge_l = ((gmag * DT_edge).sum(dim=(1, 2, 3)) / (gmag.sum(dim=(1, 2, 3)) + 10.0) * W_sil).sum() / max(1e-6, float(W_sil.sum().item()))
            bare_l = ((pu * BARE).sum(dim=(1, 2, 3)) / (pu.sum(dim=(1, 2, 3)) + 10.0) * W_sil).sum() / max(1e-6, float(W_sil.sum().item()))
            return edge_l, bare_l

        def _depth_zbuf_loss(sil: torch.Tensor, z_pred: torch.Tensor) -> torch.Tensor:
            # Differentiable soft Z-buffer depth consistency strictly inside solid rendered piece silhouettes!
            alpha = sil[:, 2:3]
            fg_w = (alpha > 0.55).float() * alpha * W_DEPTH
            # Normalize depth error by 30.1 mm (1 chessboard square) with Huber beta=0.5 (15 mm)
            z_err_norm = (z_pred - Z_FUSED) / 0.0301
            hub = F.smooth_l1_loss(z_err_norm, torch.zeros_like(z_err_norm), beta=0.5, reduction="none")
            per_v = (hub * fg_w).sum(dim=(1, 2, 3)) / (fg_w.sum(dim=(1, 2, 3)) + 25.0)
            return (per_v * W_dep).mean()

        v_loc, f_cat, v_attr, bRs, com_xy, xy0, yaw0, z_fix, is_fa = _pack(work_pieces)

        with torch.no_grad():
            s0, _ = self._render_scene_with_depth(cam_pack, v_loc, f_cat, v_attr, xy0, yaw0, z_fix, bRs, com_xy)
            _, ious_before = _soft_iou_loss(s0)

        # Stage 0b: Identical TOP-only 18-angle CoM-pivoted yaw sweep
        if "top" in view_names:
            top_i = view_names.index("top")
            cam_top = {k: (v[top_i : top_i + 1] if isinstance(v, torch.Tensor) else v) for k, v in cam_pack.items()}
            val_top = VALID[top_i, 0]
            tv_w, tv_b = T_tgt[top_i, 0] * val_top, T_tgt[top_i, 1] * val_top
            with torch.no_grad():
                yaw_cur = yaw0.clone()
                pr_base = self._render_scene_batch(cam_top, v_loc, f_cat, v_attr, xy0, yaw_cur, z_fix, bRs, com_xy)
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
                        pr_try = self._render_scene_batch(cam_top, v_loc, f_cat, v_attr, xy0, yaw_cur, z_fix, bRs, com_xy)
                        pv1 = pr_try[0, ch] * val_top
                        iou1 = float((pv1 * tvc).sum() / ((pv1 + tvc - pv1 * tvc).sum() + 1.0))
                        if iou1 > best_top_iou + 0.0005:
                            best_top_iou = iou1
                            best_y = float(yaw_cur[i].item())
                    yaw_cur[i] = best_y
                    if best_y != orig_y:
                        pr_base = self._render_scene_batch(cam_top, v_loc, f_cat, v_attr, xy0, yaw_cur, z_fix, bRs, com_xy)
                yaw0 = yaw_cur

        # Stage 1-2: Audited +0.15 mm positive-clearance mj_forward barrier + Soft Z-Buffer Metric Depth!
        m_col, d_col, qadrs, gid_to_pidx = ODR_BASE._build_collision_model(work_pieces)
        xy_p = xy0.clone().detach().requires_grad_(True)
        yaw_p = yaw0.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([
            {"params": [xy_p], "lr": 0.0014},
            {"params": [yaw_p], "lr": 0.045},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters, eta_min=0.00018)

        active_contacts: list[tuple[int, int, float, np.ndarray, np.ndarray]] = []
        max_pen_mm = 0.0

        def _refresh_contacts(xy_np: np.ndarray, yaw_np: np.ndarray):
            for i, p in enumerate(work_pieces):
                adr = qadrs[i]
                pt, pc = p["piece_type"], p["pose_class"]
                qb = self.stable[pt][pc]["quat_wxyz"]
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
                if con.dist >= -0.00015:
                    continue
                p1, p2 = gid_to_pidx.get(int(con.geom1), -1), gid_to_pidx.get(int(con.geom2), -1)
                if p1 >= 0 and p2 >= 0 and p1 != p2:
                    pen = float(-con.dist)
                    mx_p = max(mx_p, pen * 1000.0)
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
            return [(i, j, pen, nxy, (xy_np[j] - xy_np[i]).astype(np.float32)) for (i, j), (pen, nxy) in pairs.items()], mx_p

        fa_mask_t = torch.tensor([1.0 if f else 0.0 for f in is_fa], dtype=torch.float32, device=self.device)
        best_state = (xy0.detach().clone(), yaw0.detach().clone())
        best_obj = 1e9
        last_depth_l = 0.0

        for it in range(n_iters):
            if it % 4 == 0 or it >= n_iters - 20:
                active_contacts, max_pen_mm = _refresh_contacts(xy_p.detach().cpu().numpy(), yaw_p.detach().cpu().numpy())
            opt.zero_grad()
            sil, z_pred = self._render_scene_with_depth(cam_pack, v_loc, f_cat, v_attr, xy_p, yaw_p, z_fix, bRs, com_xy)
            l_iou, _ = _soft_iou_loss(sil)
            l_edge, l_bare = _edge_bare_loss(sil)
            l_dep = _depth_zbuf_loss(sil, z_pred) if w_depth_zbuf > 0.0 else torch.tensor(0.0, device=self.device)
            last_depth_l = float(l_dep.item())

            # Audited +0.15 mm positive-clearance exact contact barrier (Entry 026 promoted base!)
            l_col = torch.tensor(0.0, device=self.device)
            if active_contacts:
                w_col = 7500.0 if it >= n_iters // 2 else 2500.0
                for (i, j, pen0, nxy_np, d0_np) in active_contacts:
                    nxy_t = torch.from_numpy(nxy_np).to(self.device)
                    d0_t = torch.from_numpy(d0_np).to(self.device)
                    delta_sep = torch.dot((xy_p[j] - xy_p[i]) - d0_t, nxy_t)
                    rem_pen = F.relu(torch.tensor(pen0 + 0.00015, device=self.device) - delta_sep)
                    l_col = l_col + w_col * (rem_pen ** 2)

            l_anchor = 20.0 * ((xy_p - xy0) ** 2).mean()
            loss = l_iou + 0.20 * l_edge + 0.50 * l_bare + w_depth_zbuf * l_dep + l_col + l_anchor
            loss.backward()
            if yaw_p.grad is not None:
                yaw_p.grad.mul_(fa_mask_t)
            opt.step()
            sched.step()

            with torch.no_grad():
                dxy = xy_p - xy0
                dn = torch.norm(dxy, dim=-1, keepdim=True).clamp(min=1e-6)
                xy_p.copy_(xy0 + dxy * torch.clamp(0.018 / dn, max=1.0))
                xy_p.clamp_(-0.175, 0.175)
                dyaw = (yaw_p - yaw0).clamp(-math.radians(35.0), math.radians(35.0))
                yaw_p.copy_(yaw0 + dyaw)

            obj_val = float((l_iou + 0.55 * l_bare + w_depth_zbuf * l_dep + l_col).item())
            if it >= n_iters - 25 and max_pen_mm <= 0.55 and obj_val < best_obj:
                best_obj = obj_val
                best_state = (xy_p.detach().clone(), yaw_p.detach().clone())

        xy_fin, yaw_fin = best_state if best_obj < 1e8 else (xy_p.detach().clone(), yaw_p.detach().clone())
        _, max_pen_fin = _refresh_contacts(xy_fin.cpu().numpy(), yaw_fin.cpu().numpy())

        # Stage 3A: Identical Leave-One-Out phantom prune
        kept_flags = [True] * N
        n_pruned = 0
        if do_prune_spawn:
            with torch.no_grad():
                s_b, _ = self._render_scene_with_depth(cam_pack, v_loc, f_cat, v_attr, xy_fin, yaw_fin, z_fix, bRs, com_xy, kept_flags)
                li_b, _ = _soft_iou_loss(s_b)
                _, bare_b = _edge_bare_loss(s_b)
                base_sc = float(li_b.item() + 0.55 * bare_b.item())
                for i in range(N):
                    if work_pieces[i].get("on_board", True) and float(work_pieces[i].get("confidence", 1.0)) >= 0.65:
                        continue
                    kept_flags[i] = False
                    s_i, _ = self._render_scene_with_depth(cam_pack, v_loc, f_cat, v_attr, xy_fin, yaw_fin, z_fix, bRs, com_xy, kept_flags)
                    li_i, _ = _soft_iou_loss(s_i)
                    _, bare_i = _edge_bare_loss(s_i)
                    sc_i = float(li_i.item() + 0.55 * bare_i.item())
                    if sc_i < base_sc - 0.0015:
                        base_sc = sc_i
                        n_pruned += 1
                    else:
                        kept_flags[i] = True

        # Measure explicit front-to-back depth_swap_errors against high-confidence metric depth on SIDE!
        depth_swap_errors = 0
        xy_np = xy_fin.cpu().numpy()
        yaw_np = yaw_fin.cpu().numpy()
        if "side" in view_names:
            c_s = cam_params["side"]
            Ks, ds, Ts = np.array(c_s["K"], dtype=np.float64), np.array(c_s["dist"], dtype=np.float64), np.array(c_s["T_board_to_cam"], dtype=np.float64)
            sx, sy = W / float(IMG_W), H / float(IMG_H)
            Ks_s = Ks.copy(); Ks_s[0, :] *= sx; Ks_s[1, :] *= sy
            z_obs_s = z_fused_map["side"]
            w_obs_s = w_depth_map["side"]
            # Check pieces whose projected center lies on high-confidence SIDE metric depth
            piece_depths = []
            for i, p in enumerate(work_pieces):
                if not kept_flags[i]:
                    continue
                pw = np.array([xy_np[i, 0], xy_np[i, 1], float(z_fix[i].item()) + 0.015], dtype=np.float64)
                pc = Ts[:3, :3] @ pw + Ts[:3, 3]
                uv = ODR_BASE._project_3d(pw, Ts, Ks_s, ds)[0]
                u, v = int(round(uv[0])), int(round(uv[1]))
                if 4 <= u < W - 4 and 4 <= v < H - 4:
                    patch_w = w_obs_s[v - 2 : v + 3, u - 2 : u + 3]
                    if float(patch_w.mean()) > 0.25:
                        z_m = float(np.median(z_obs_s[v - 2 : v + 3, u - 2 : u + 3][patch_w > 0.1]))
                        piece_depths.append((i, u, v, float(pc[2]), z_m))
            for a_idx in range(len(piece_depths)):
                for b_idx in range(a_idx + 1, len(piece_depths)):
                    _, u1, v1, zp1, zm1 = piece_depths[a_idx]
                    _, u2, v2, zp2, zm2 = piece_depths[b_idx]
                    # Adjacent/overlapping in image (< 28 px) AND clear metric depth separation (> 35 mm) with opposite rendered ordering (> 25 mm)!
                    if math.hypot(u1 - u2, v1 - v2) < 28.0 and abs(zm1 - zm2) > 0.035 and abs(zp1 - zp2) > 0.025:
                        if (zm1 - zm2) * (zp1 - zp2) < 0.0:
                            depth_swap_errors += 1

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
            v2, f2, a2, bR2, c2, xy2, yw2, z2, _ = _pack(out_pieces)
            s_fin, _ = self._render_scene_with_depth(cam_pack, v2, f2, a2, xy2, yw2, z2, bR2, c2)
            _, ious_after = _soft_iou_loss(s_fin)

        meta = {
            "stage": "S5b_OpenDiffRast_BatchC_DepthZBuf",
            "n_in": N,
            "n_out": len(out_pieces),
            "n_pruned": n_pruned,
            "views": view_names,
            "w_depth_zbuf": w_depth_zbuf,
            "include_low_opp_depth": include_low_opp_depth,
            "final_depth_loss": round(last_depth_l, 4),
            "depth_swap_errors": int(depth_swap_errors),
            "det_soft_iou_before": dict(zip(view_names, ious_before)),
            "det_soft_iou_after": dict(zip(view_names, ious_after)),
            "max_col_pen_mm": round(float(max_pen_fin), 3),
            "wall_s": round(time.time() - t0, 3),
        }
        return out_pieces, meta
