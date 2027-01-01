#!/usr/bin/env python3
"""
CHARTER-20270101-R2S-SOTA-CHESS Batch B Cell #2: `opendiff_refiner_batchB_edge_dino.py`.

Isolated Apache-2.0 / MIT extension of `cells/opendiff_refiner_v33.py` (frozen baseline untouched!):
  - Single-pass Z-buffered `OpenDiffRast==2.2.2` rendering of:
      [is_white, is_black, alpha, shaded_R, shaded_G, shaded_B, inv_depth]
    using exact Wegiel STL vertex normals + Lambertian directional shading, composited cleanly
    over each view's quadratic piece-free board background `BG_rgb` (zero real-piece leakage!).
  - Adds two illumination-invariant interior-boundary losses (ZERO S8 masks, ZERO real training frames!):
      1. Differentiable Sobel gradient-magnitude cosine + DT alignment (`w_sobel_edge`) on shaded
         luminance + inverse-depth discontinuities -> resolves touching piece-to-piece boundaries!
      2. Frozen Apache-2.0 `facebook/dinov2-small` masked spatial patch-cosine loss (`w_dinov2_patch_cos`)
         over tight board+pieces crops (`224x224`, 16x16 patches) -> semantic crown & rank alignment!
  - Tightens in-loop linearized `mj_forward` 3-part convex-hull contact barrier to target
    `raw_and_settle_pen_mm <= 0.55 mm` while preserving `cold_wall_s <= 15.0 s`.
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
import trimesh
from scipy.spatial.transform import Rotation
from transformers import AutoModel

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
sys.path.insert(0, str(ROOT / "cells"))
import opendiff_refiner_v33 as ODR_BASE
import piece_fitter_v33 as PF33

SQ_M = ODR_BASE.SQ_M
TABLE_Z_M = ODR_BASE.TABLE_Z_M
IMG_W, IMG_H = ODR_BASE.IMG_W, ODR_BASE.IMG_H
PIECE_TYPES = ODR_BASE.PIECE_TYPES


def _compute_piece_free_board_bg_rgb(bgr: np.ndarray, cam: dict[str, Any], rw: int, rh: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """
    Estimate a clean piece-free board background RGB (`[H, W, 3]` in `[0, 1]`) by fitting
    separate quadratic Lab surfaces to light and dark chessboard squares (zero real-piece leakage!),
    plus tight board+pieces crop box `(x0, y0, x1, y1)` for DINOv2 patch-cosine evaluation.
    """
    bgr_s = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_AREA)
    lab_s = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2LAB).astype(np.float32)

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
            uv = ODR_BASE._project_3d(w4, T, K_s, dist).astype(np.int32)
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

    bg_lab = np.where(
        is_light[:, :, None],
        ODR_BASE._fit_quad_lab(lab_s, light_int),
        ODR_BASE._fit_quad_lab(lab_s, dark_int),
    )
    bg_bgr = cv2.cvtColor(np.clip(bg_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    # Outside board, use heavily blurred background (zero sharp piece contours)
    blur_bgr = cv2.GaussianBlur(bgr_s, (31, 31), 9.0)
    out_bgr = np.where(play_m[:, :, None] > 0, bg_bgr, blur_bgr)
    out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # Tight bounding box covering board + elevated piece crowns (z = 0..0.08 m)
    b3d = np.array([
        [-4.5 * SQ_M, -4.5 * SQ_M, 0.0], [4.5 * SQ_M, -4.5 * SQ_M, 0.0],
        [4.5 * SQ_M, 4.5 * SQ_M, 0.0], [-4.5 * SQ_M, 4.5 * SQ_M, 0.0],
        [-4.2 * SQ_M, -4.2 * SQ_M, 0.085], [4.2 * SQ_M, -4.2 * SQ_M, 0.085],
        [4.2 * SQ_M, 4.2 * SQ_M, 0.085], [-4.2 * SQ_M, 4.2 * SQ_M, 0.085],
    ], dtype=np.float64)
    uv_b = ODR_BASE._project_3d(b3d, T, K_s, dist)
    x0 = max(0, int(np.floor(uv_b[:, 0].min())) - 8)
    y0 = max(0, int(np.floor(uv_b[:, 1].min())) - 8)
    x1 = min(rw, int(np.ceil(uv_b[:, 0].max())) + 8)
    y1 = min(rh, int(np.ceil(uv_b[:, 1].max())) + 8)
    if x1 - x0 < 64 or y1 - y0 < 64:
        x0, y0, x1, y1 = 0, 0, rw, rh
    return out_rgb, (x0, y0, x1, y1)


class OpenDiffRastEdgeDinoRefiner(ODR_BASE.OpenDiffRastSceneRefiner):
    """
    Batch B Cell #2 refiner extending `OpenDiffRastSceneRefiner` with:
      - Differentiable Lambertian shaded RGB + inverse-depth rendering
      - Differentiable Sobel interior+exterior gradient-magnitude cosine loss
      - Frozen Apache-2.0 `facebook/dinov2-small` masked spatial patch-cosine loss
      - Tightened exact `mj_forward` 3-part convex-hull contact barrier (`<= 0.55 mm`)
    """

    def __init__(
        self,
        rw: int = 960,
        rh: int = 540,
        device: str = "cuda",
        dino_model: torch.nn.Module | None = None,
    ):
        super().__init__(rw=rw, rh=rh, device=device)
        # Preload exact STL vertex normals onto GPU for Lambertian 3D shading!
        self.mesh_n: dict[str, torch.Tensor] = {}
        for pt in PIECE_TYPES:
            tm = trimesh.load(str(ODR_BASE.ASSETS_DIR / f"wegiel_royal_30_{pt}@2.1.0/meshes/visual/{pt}.stl"), force="mesh")
            vn = np.asarray(tm.vertex_normals, dtype=np.float32)
            vn = vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-8)
            self.mesh_n[pt] = torch.from_numpy(vn).to(self.device)

        # Differentiable 3x3 Sobel kernels
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32, device=self.device) / 4.0
        ky = kx.T.contiguous()
        self.sobel_kx = kx.view(1, 1, 3, 3)
        self.sobel_ky = ky.view(1, 1, 3, 3)

        # Overhead directional light + ImageNet normalization for frozen DINOv2-small
        ldir = torch.tensor([0.18, -0.14, 0.97], dtype=torch.float32, device=self.device)
        self.light_dir = ldir / torch.linalg.norm(ldir)
        self.im_mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.im_std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

        # Frozen Apache-2.0 DINOv2-small (shared with fitter when provided -> 0 MB extra VRAM!)
        if dino_model is not None:
            self.dino_model = dino_model.to(self.device).eval()
        else:
            self.dino_model = AutoModel.from_pretrained("facebook/dinov2-small", local_files_only=True, use_kernels=False).to(self.device).eval()
        for p in self.dino_model.parameters():
            p.requires_grad_(False)

    def _sobel_mag(self, img_1ch: torch.Tensor) -> torch.Tensor:
        """Differentiable 3x3 Sobel gradient magnitude `[B, 1, H, W] -> [B, 1, H, W]`."""
        gx = F.conv2d(img_1ch, self.sobel_kx, padding=1)
        gy = F.conv2d(img_1ch, self.sobel_ky, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def _dino_patch_tokens(self, rgb_b3hw: torch.Tensor, size: int = 224) -> torch.Tensor:
        """Differentiable frozen DINOv2-small L2-normalized spatial patch tokens `[B, (size/14)^2, 384]`."""
        x = F.interpolate(rgb_b3hw, size=(size, size), mode="bilinear", align_corners=False)
        x = (x - self.im_mean) / self.im_std
        out = self.dino_model(pixel_values=x).last_hidden_state[:, 1:, :]  # drop CLS token -> [B, Np, 384]
        return F.normalize(out, dim=-1)

    def _render_scene_shaded_batch(
        self,
        cam_pack: dict[str, Any],
        v_local_list: list[torch.Tensor],
        n_local_list: list[torch.Tensor],
        f_concat: torch.Tensor,
        v_col_attr: torch.Tensor,
        v_albedo: torch.Tensor,
        xy: torch.Tensor,
        yaw: torch.Tensor,
        z_fixed: torch.Tensor,
        base_Rs: torch.Tensor,
        com_xy: torch.Tensor,
        active_mask: list[bool] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Single-pass Z-buffered OpenDiffRast returning:
          - `sil`: `[B, 3, H, W]` (white, black, union alpha)
          - `rgb`: `[B, 3, H, W]` (Lambertian-shaded piece RGB in `[0, 1]`)
          - `inv_z`: `[B, 1, H, W]` (normalized inverse depth `0.35 / Z_cam`, resolves interior occlusion edges!)
        """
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

        v_chunks, n_chunks = [], []
        for i, (vl, nl) in enumerate(zip(v_local_list, n_local_list)):
            if active_mask is not None and not active_mask[i]:
                v_chunks.append(vl * 0.0 + torch.tensor([[0.0, 0.0, -5.0]], device=self.device))
                n_chunks.append(nl)
            else:
                v_chunks.append(vl @ R_tot[i].T + t_tot[i : i + 1])
                n_chunks.append(nl @ R_tot[i].T)
        V_w = torch.cat(v_chunks, dim=0)
        N_w = torch.cat(n_chunks, dim=0)

        # Lambertian directional + ambient shading
        ndotl = torch.clamp((N_w * self.light_dir.unsqueeze(0)).sum(dim=-1, keepdim=True), 0.0, 1.0)
        shade = 0.34 + 0.66 * ndotl
        v_rgb = (v_albedo * shade).clamp(0.0, 1.0)  # [V_tot, 3]

        B = cam_pack["R"].shape[0]
        Xc = torch.einsum("bij,vj->bvi", cam_pack["R"], V_w) + cam_pack["t"][:, None, :]
        fy = cam_pack["fy"][:, None]
        near, far = cam_pack["near"], cam_pack["far"]
        x_clip = (2.0 * fy / W) * Xc[:, :, 0]
        y_clip = (2.0 * fy / H) * Xc[:, :, 1]
        z_clip = ((far + near) * Xc[:, :, 2] - 2.0 * far * near) / (far - near)
        pos_clip = torch.stack([x_clip, y_clip, z_clip, Xc[:, :, 2]], dim=-1).contiguous()

        inv_z_v = (0.35 / Xc[:, :, 2].clamp(min=0.08)).unsqueeze(-1)  # [B, V_tot, 1]
        attr_static = torch.cat([v_col_attr, v_rgb], dim=-1)[None].expand(B, -1, -1)  # [B, V_tot, 6]
        attr_b = torch.cat([attr_static, inv_z_v], dim=-1).contiguous()  # [B, V_tot, 7]

        rast, _ = dr.rasterize(self.ctx, pos_clip, f_concat, resolution=[H, W])
        img, _ = dr.interpolate(attr_b, rast, f_concat)
        img = img * (rast[..., 3:4] > 0).float()
        aa = dr.antialias(img, rast, pos_clip, f_concat)  # [B, H, W, 7]
        aa_nchw = aa.permute(0, 3, 1, 2).contiguous()
        warped = F.grid_sample(aa_nchw, cam_pack["grid"], mode="bilinear", padding_mode="zeros", align_corners=False)
        sil = warped[:, 0:3].clamp(0.0, 1.0)
        rgb = warped[:, 3:6].clamp(0.0, 1.0)
        inv_z = warped[:, 6:7].clamp(0.0, 3.0)
        return sil, rgb, inv_z

    def refine_scene_edge_dino(
        self,
        pieces: list[dict[str, Any]],
        view_dets: dict[str, list[dict[str, Any]]],
        cam_params: dict[str, dict[str, Any]],
        view_bgrs: dict[str, np.ndarray],
        arm_masks: dict[str, np.ndarray] | None = None,
        n_iters: int = 85,
        w_sobel_edge: float = 0.25,
        w_dinov2_patch_cos: float = 0.20,
        include_low_opp_photometric: bool = False,
        dino_every: int = 4,
        dino_size: int = 224,
        do_prune_spawn: bool = True,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        t0 = time.time()
        if not pieces:
            return pieces, {"wall_s": 0.0, "n_in": 0, "n_out": 0}

        all_avail = [vn for vn in ("top", "side", "low_opp") if vn in cam_params and vn in view_bgrs]
        if not all_avail:
            return pieces, {"wall_s": 0.0, "n_in": len(pieces), "n_out": len(pieces)}

        if include_low_opp_photometric:
            view_names = all_avail
        else:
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

        # Build self-contained target tensors + real Sobel maps + piece-free BG + frozen DINOv2 targets!
        t_w_list, t_b_list, t_u_list = [], [], []
        dt_list, bare_list, empty_list, valid_list = [], [], [], []
        real_rgb_list, bg_rgb_list, crop_boxes = [], [], []
        sil_weights, photo_weights = [], []
        raw_cues_map: dict[str, dict[str, np.ndarray]] = {}

        for vn in view_names:
            cues = ODR_BASE._compute_raw_photo_cues(view_bgrs[vn], cam_params[vn], W, H, arm_masks.get(vn) if arm_masks else None)
            raw_cues_map[vn] = cues
            bg_rgb, cbox = _compute_piece_free_board_bg_rgb(view_bgrs[vn], cam_params[vn], W, H)
            bg_rgb_list.append(bg_rgb.transpose(2, 0, 1))
            crop_boxes.append(cbox)
            r_bgr = cv2.resize(view_bgrs[vn], (W, H), interpolation=cv2.INTER_AREA)
            r_rgb = cv2.cvtColor(r_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            real_rgb_list.append(r_rgb.transpose(2, 0, 1))

            am_v = arm_masks.get(vn) if arm_masks else None
            mw = np.zeros((H, W), dtype=np.float32)
            mb = np.zeros((H, W), dtype=np.float32)
            for d in view_dets.get(vn, []):
                if am_v is not None:
                    b_d = d.get("bbox")
                    if b_d is not None:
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
            t_w_list.append(mw)
            t_b_list.append(mb)
            t_u_list.append(mu)
            dt_list.append(cues["dt_edge"])
            bare_list.append(cues["bare_board"])
            empty_list.append(np.ones((H, W), dtype=np.float32) if vn == "top" else np.maximum(cues["empty_certain"], 0.14).astype(np.float32))
            valid_list.append(cues["valid_mask"])
            # For grazing LOW_OPP when enabled photometrically, keep silhouette weight 0.0 so grazing 2D det
            # noise never pulls XY, while allowing photometric Sobel edge + DINOv2 patch-cosine to guide ranks!
            sil_weights.append({"top": 3.40, "side": 1.60, "low_opp": 0.00 if include_low_opp_photometric else 0.90}.get(vn, 1.0))
            photo_weights.append({"top": 1.20, "side": 1.50, "low_opp": 0.80}.get(vn, 1.0))

        T_tgt = torch.from_numpy(np.stack([np.stack(t_w_list, 0), np.stack(t_b_list, 0), np.stack(t_u_list, 0)], axis=1)).to(self.device)
        DT_edge = torch.from_numpy(np.stack(dt_list, 0)[:, None]).to(self.device)
        BARE = torch.from_numpy(np.stack(bare_list, 0)[:, None]).to(self.device)
        FP_GATE = torch.from_numpy(np.stack(empty_list, 0)[:, None]).to(self.device)
        VALID = torch.from_numpy(np.stack(valid_list, 0)[:, None]).to(self.device)
        REAL_RGB = torch.from_numpy(np.stack(real_rgb_list, 0)).to(self.device)  # [B, 3, H, W]
        BG_RGB = torch.from_numpy(np.stack(bg_rgb_list, 0)).to(self.device)      # [B, 3, H, W]

        W_sil = torch.tensor(sil_weights, dtype=torch.float32, device=self.device)
        W_sil = W_sil / max(1e-6, float(W_sil.sum().item())) * float((W_sil > 0).sum().item())
        W_pho = torch.tensor(photo_weights, dtype=torch.float32, device=self.device)
        W_pho = W_pho / W_pho.mean()

        # Precompute real raw-photo luminance Sobel magnitude & frozen DINOv2 patch tokens ONCE!
        with torch.no_grad():
            real_lum = 0.299 * REAL_RGB[:, 0:1] + 0.587 * REAL_RGB[:, 1:2] + 0.114 * REAL_RGB[:, 2:3]
            G_REAL = self._sobel_mag(real_lum)  # [B, 1, H, W]
            # Per-view cropped real DINOv2 tokens & valid patch masks
            p_grid = dino_size // 14
            real_dino_crops = []
            valid_dino_patches = []
            for b in range(B):
                x0, y0, x1, y1 = crop_boxes[b]
                rc = F.interpolate(REAL_RGB[b : b + 1, :, y0:y1, x0:x1], size=(dino_size, dino_size), mode="bilinear", align_corners=False)
                vc = F.interpolate(VALID[b : b + 1, :, y0:y1, x0:x1], size=(p_grid, p_grid), mode="area").reshape(1, p_grid * p_grid)
                real_dino_crops.append(rc)
                valid_dino_patches.append((vc > 0.5).float())
            F_REAL_DINO = self._dino_patch_tokens(torch.cat(real_dino_crops, dim=0), size=dino_size)  # [B, Np, 384]
            V_DINO_PATCH = torch.cat(valid_dino_patches, dim=0)  # [B, Np]

        work_pieces = [json.loads(json.dumps(p)) for p in pieces]
        N = len(work_pieces)

        def _pack(plist):
            v_loc, n_loc, f_chunks, attr_chunks, alb_chunks, bR_list, com_list = [], [], [], [], [], [], []
            xy_l, yaw_l, z_l, is_fa = [], [], [], []
            v_off = 0
            for p in plist:
                pt, pc, col = p["piece_type"], p["pose_class"], p["color"]
                vl, nl, fl = self.mesh_v[pt], self.mesh_n[pt], self.mesh_f[pt]
                v_loc.append(vl); n_loc.append(nl)
                f_chunks.append(fl + v_off)
                v_off += vl.shape[0]
                a = torch.zeros((vl.shape[0], 3), dtype=torch.float32, device=self.device)
                a[:, 0 if col == "white" else 1] = 1.0
                a[:, 2] = 1.0
                attr_chunks.append(a)
                alb_rgb = [0.85, 0.77, 0.62] if col == "white" else [0.22, 0.14, 0.09]
                alb_chunks.append(torch.tensor(alb_rgb, dtype=torch.float32, device=self.device).unsqueeze(0).expand(vl.shape[0], 3))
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
                v_loc, n_loc,
                torch.cat(f_chunks, 0).contiguous(),
                torch.cat(attr_chunks, 0).contiguous(),
                torch.cat(alb_chunks, 0).contiguous(),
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

        def _photometric_edge_and_bare_loss(sil: torch.Tensor, rgb: torch.Tensor, inv_z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            alpha = sil[:, 2:3]
            pu = alpha * VALID
            # Composite Lambertian piece RGB onto piece-free quadratic board BG
            comp_rgb = alpha * rgb + (1.0 - alpha) * BG_RGB
            comp_lum = 0.299 * comp_rgb[:, 0:1] + 0.587 * comp_rgb[:, 1:2] + 0.114 * comp_rgb[:, 2:3]

            # Interior + exterior Sobel gradient magnitude on shaded luminance + inverse-depth discontinuities!
            g_lum = self._sobel_mag(comp_lum)
            g_invz = self._sobel_mag(inv_z)
            g_pred = (g_lum + 0.35 * g_invz) * VALID

            # Active neighborhood mask (dilated rendered + detected foreground so bare board edges don't dominate)
            fg_band = F.max_pool2d(torch.maximum(alpha.detach(), T_tgt[:, 2:3]), kernel_size=7, stride=1, padding=3) * VALID
            gp_m = g_pred * fg_band
            gr_m = G_REAL * fg_band
            num = (gp_m * gr_m).sum(dim=(1, 2, 3))
            den = torch.sqrt((gp_m * gp_m).sum(dim=(1, 2, 3)) + 1e-6) * torch.sqrt((gr_m * gr_m).sum(dim=(1, 2, 3)) + 1e-6)
            sobel_cos_l = ((1.0 - num / den) * W_pho).mean()
            edge_dt_l = ((g_pred * DT_edge).sum(dim=(1, 2, 3)) / (g_pred.sum(dim=(1, 2, 3)) + 10.0) * W_pho).mean()
            sobel_total = 0.65 * sobel_cos_l + 0.35 * edge_dt_l

            bare_l = ((pu * BARE).sum(dim=(1, 2, 3)) / (pu.sum(dim=(1, 2, 3)) + 10.0) * W_sil).sum() / max(1e-6, float(W_sil.sum().item()))
            return sobel_total, bare_l, comp_rgb

        def _dinov2_patch_loss(comp_rgb: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
            pred_crops = []
            fg_patches = []
            p_grid = dino_size // 14
            for b in range(B):
                x0, y0, x1, y1 = crop_boxes[b]
                pc = F.interpolate(comp_rgb[b : b + 1, :, y0:y1, x0:x1], size=(dino_size, dino_size), mode="bilinear", align_corners=False)
                # Weight by rendered+target piece presence so background patches don't dilute piece gradients
                fg_u = torch.maximum(alpha[b : b + 1, :, y0:y1, x0:x1].detach(), T_tgt[b : b + 1, 2:3, y0:y1, x0:x1])
                fp = F.interpolate(fg_u, size=(p_grid, p_grid), mode="area").reshape(1, p_grid * p_grid)
                pred_crops.append(pc)
                fg_patches.append((fp > 0.06).float())
            F_pred = self._dino_patch_tokens(torch.cat(pred_crops, dim=0), size=dino_size)  # [B, Np, 384]
            W_p = torch.cat(fg_patches, dim=0) * V_DINO_PATCH  # [B, Np]
            cos_sim = (F_pred * F_REAL_DINO).sum(dim=-1)  # [B, Np]
            per_view_l = ((1.0 - cos_sim) * W_p).sum(dim=-1) / (W_p.sum(dim=-1) + 1e-6)
            return (per_view_l * W_pho).mean()

        v_loc, n_loc, f_cat, v_attr, v_alb, bRs, com_xy, xy0, yaw0, z_fix, is_fa = _pack(work_pieces)

        with torch.no_grad():
            s0, _, _ = self._render_scene_shaded_batch(cam_pack, v_loc, n_loc, f_cat, v_attr, v_alb, xy0, yaw0, z_fix, bRs, com_xy)
            _, ious_before = _soft_iou_loss(s0)

        # Stage 0b: Identical TOP-only 18-angle CoM-pivoted yaw sweep for fallen pieces & knights!
        if "top" in view_names:
            top_i = view_names.index("top")
            cam_top = {k: (v[top_i : top_i + 1] if isinstance(v, torch.Tensor) else v) for k, v in cam_pack.items()}
            val_top = VALID[top_i, 0]
            tv_w = T_tgt[top_i, 0] * val_top
            tv_b = T_tgt[top_i, 1] * val_top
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

        # Stage 1-2: Joint Multi-View Adam + Sobel Interior Edge + Frozen DINOv2 Patch-Cosine + Tight Contact Barrier!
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
                if con.dist >= -0.00015:
                    continue
                p1 = gid_to_pidx.get(int(con.geom1), -1)
                p2 = gid_to_pidx.get(int(con.geom2), -1)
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
        dino_calls = 0
        last_sobel = 0.0
        last_dino = 0.0

        for it in range(n_iters):
            if it % 4 == 0 or it >= n_iters - 20:
                active_contacts, max_pen_mm = _refresh_contacts(xy_p.detach().cpu().numpy(), yaw_p.detach().cpu().numpy())
            opt.zero_grad()
            sil, rgb, inv_z = self._render_scene_shaded_batch(cam_pack, v_loc, n_loc, f_cat, v_attr, v_alb, xy_p, yaw_p, z_fix, bRs, com_xy)
            l_iou, _ = _soft_iou_loss(sil)
            l_sobel, l_bare, comp_rgb = _photometric_edge_and_bare_loss(sil, rgb, inv_z)
            last_sobel = float(l_sobel.item())

            l_dino = torch.tensor(0.0, device=self.device)
            if w_dinov2_patch_cos > 0.0 and (it % dino_every == 0 or it == n_iters - 1):
                l_dino = _dinov2_patch_loss(comp_rgb, sil[:, 2:3])
                last_dino = float(l_dino.item())
                dino_calls += 1

            # Tightened exact linearized 3-part convex-hull contact barrier (targets <= 0.55 mm!)
            l_col = torch.tensor(0.0, device=self.device)
            if active_contacts:
                w_col = 7500.0 if it >= n_iters // 2 else 2500.0
                for (i, j, pen0, nxy_np, d0_np) in active_contacts:
                    nxy_t = torch.from_numpy(nxy_np).to(self.device)
                    d0_t = torch.from_numpy(d0_np).to(self.device)
                    delta_sep = torch.dot((xy_p[j] - xy_p[i]) - d0_t, nxy_t)
                    # Push to >= 0.15 mm positive clearance so final settled/raw pen stays <= 0.55 mm!
                    rem_pen = F.relu(torch.tensor(pen0 + 0.00015, device=self.device) - delta_sep)
                    l_col = l_col + w_col * (rem_pen ** 2)

            l_anchor = 20.0 * ((xy_p - xy0) ** 2).mean()
            loss = l_iou + w_sobel_edge * l_sobel + w_dinov2_patch_cos * l_dino + 0.50 * l_bare + l_col + l_anchor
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

            obj_val = float((l_iou + w_sobel_edge * l_sobel + 0.55 * l_bare + l_col).item())
            if it >= n_iters - 25 and max_pen_mm <= 0.55 and obj_val < best_obj:
                best_obj = obj_val
                best_state = (xy_p.detach().clone(), yaw_p.detach().clone())

        xy_fin, yaw_fin = best_state if best_obj < 1e8 else (xy_p.detach().clone(), yaw_p.detach().clone())
        _, max_pen_fin = _refresh_contacts(xy_fin.cpu().numpy(), yaw_fin.cpu().numpy())

        # Stage 3A: Identical non-circular Leave-One-Out phantom prune
        kept_flags = [True] * N
        n_pruned = 0
        if do_prune_spawn:
            with torch.no_grad():
                s_base, r_base, z_base = self._render_scene_shaded_batch(cam_pack, v_loc, n_loc, f_cat, v_attr, v_alb, xy_fin, yaw_fin, z_fix, bRs, com_xy, kept_flags)
                li_b, _ = _soft_iou_loss(s_base)
                _, bare_b, _ = _photometric_edge_and_bare_loss(s_base, r_base, z_base)
                base_sc = float(li_b.item() + 0.55 * bare_b.item())
                for i in range(N):
                    if work_pieces[i].get("on_board", True) and float(work_pieces[i].get("confidence", 1.0)) >= 0.65:
                        continue
                    kept_flags[i] = False
                    s_i, r_i, z_i = self._render_scene_shaded_batch(cam_pack, v_loc, n_loc, f_cat, v_attr, v_alb, xy_fin, yaw_fin, z_fix, bRs, com_xy, kept_flags)
                    li_i, _ = _soft_iou_loss(s_i)
                    _, bare_i, _ = _photometric_edge_and_bare_loss(s_i, r_i, z_i)
                    sc_i = float(li_i.item() + 0.55 * bare_i.item())
                    if sc_i < base_sc - 0.0015:
                        base_sc = sc_i
                        n_pruned += 1
                    else:
                        kept_flags[i] = True

        # Write refined poses back (CoM XY -> MuJoCo body origin XY)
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
            v2, n2, f2, a2, al2, bR2, c2, xy2, yw2, z2, _ = _pack(out_pieces)
            s_fin, _, _ = self._render_scene_shaded_batch(cam_pack, v2, n2, f2, a2, al2, xy2, yw2, z2, bR2, c2)
            _, ious_after = _soft_iou_loss(s_fin)

        meta = {
            "stage": "S5b_OpenDiffRast_BatchB_EdgeDino",
            "n_in": N,
            "n_out": len(out_pieces),
            "n_pruned": n_pruned,
            "views": view_names,
            "w_sobel_edge": w_sobel_edge,
            "w_dinov2_patch_cos": w_dinov2_patch_cos,
            "include_low_opp_photometric": include_low_opp_photometric,
            "dino_calls": dino_calls,
            "final_sobel_loss": round(last_sobel, 4),
            "final_dino_loss": round(last_dino, 4),
            "det_soft_iou_before": dict(zip(view_names, ious_before)),
            "det_soft_iou_after": dict(zip(view_names, ious_after)),
            "max_col_pen_mm": round(float(max_pen_fin), 3),
            "wall_s": round(time.time() - t0, 3),
        }
        return out_pieces, meta
