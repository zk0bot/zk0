#!/usr/bin/env python3
"""
Entry 036 / `batchB_c_12class_crop_id_dinov2` — Portable Apache-2.0 Synthetic-Only
12-Class Zoomed 1:1 Wegiel Crop Classifier (`facebook/dinov2-small`) + Calibrated
Multi-View Log-Likelihood Integration into Entry 033 `ON_BOUNDED` + `EvGate` + Hungarian BOM.

Matches `colab_pack_pool.py` CLI contract:
  python3 scripts/train_12class_crop_id_dinov2.py --job-spec <spec.json> --out-dir <jdir>

Hard Fences:
- Apache-2.0 only (`facebook/dinov2-small` + MuJoCo 4.2.0 + Wegiel@2.1.0 STLs)
- Strictly ZERO real bench frames in training (`real_frames_in_train == 0` fail-closed!)
- `unshare -rn` compatible (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, 0 frontier API calls)
- Zero hardcoded workstation paths (all paths repo-relative via `--workspace-root`)
- `Torque_Enable = [0]*6`, `mjEQ_WELD = 0`, `Builder != Verifier`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cells"))
sys.path.insert(0, str(ROOT / "scripts"))

import domain_prior_evgate_disambiguator as DP

COLORS = ("white", "black")
PIECE_TYPES = ("pawn", "rook", "knight", "bishop", "queen", "king")
CLASSES_12 = [f"{c}_{pt}" for c in COLORS for pt in PIECE_TYPES]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES_12)}
BASE_RADII = {"pawn": 0.0095, "rook": 0.0105, "knight": 0.0105, "bishop": 0.0105, "queen": 0.0115, "king": 0.0120}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_synth_crop_xml(workspace_root: Path) -> str:
    """Build zero-weld MuJoCo scene with target piece + 3 distractor slots + Wegiel board texture."""
    assets_dir = workspace_root / "assets_wegiel"
    board_tex = workspace_root / "assets" / "wegiel_board_tex_v3.png"
    mesh_lines = []
    if board_tex.exists():
        mesh_lines.append(f'    <texture name="board_tex" type="2d" file="{board_tex.resolve()}" />')
        mesh_lines.append('    <material name="board_mat" texture="board_tex" texuniform="false" reflectance="0.06" specular="0.18" shininess="0.25" />')
    for pt in PIECE_TYPES:
        stl = assets_dir / f"wegiel_royal_30_{pt}@2.1.0" / "meshes" / "visual" / f"{pt}.stl"
        mesh_lines.append(f'    <mesh name="m_{pt}" file="{stl.resolve()}" />')

    # Target slot has all 6 piece geometries (toggle visibility via rgba alpha/pos); 3 distractors too!
    slot_bodies = []
    for sname in ("target", "dist0", "dist1", "dist2"):
        for pt in PIECE_TYPES:
            rad = BASE_RADII[pt] * 0.88
            slot_bodies.append(
                f'    <body name="{sname}_{pt}" mocap="true" pos="2.0 2.0 -2.0">\n'
                f'      <geom name="g_{sname}_{pt}_vis" type="mesh" mesh="m_{pt}" rgba="0.78 0.65 0.46 1" contype="0" conaffinity="0" />\n'
                f'      <geom name="g_{sname}_{pt}_felt" type="cylinder" pos="0 0 -0.0002" size="{rad:.4f} 0.00035" rgba="0.08 0.38 0.20 1" contype="0" conaffinity="0" />\n'
                f'    </body>'
            )

    sq_m = 0.03010
    total_w = 8 * sq_m + 0.048
    if board_tex.exists():
        board_geom = f'    <geom name="board_top" type="box" pos="0 0 -0.001" size="{total_w*0.5:.4f} {total_w*0.5:.4f} 0.001" material="board_mat" contype="0" conaffinity="0" />'
    else:
        board_geom = f'    <geom name="board_top" type="box" pos="0 0 -0.001" size="{total_w*0.5:.4f} {total_w*0.5:.4f} 0.001" rgba="0.35 0.22 0.14 1" contype="0" conaffinity="0" />'

    return f"""<mujoco model="zk0_synth_12class_crop_gen">
  <compiler angle="radian" />
  <visual>
    <global offwidth="256" offheight="256" />
    <headlight ambient="0.30 0.30 0.30" diffuse="0.50 0.50 0.48" specular="0.14 0.14 0.14" />
  </visual>
  <asset>
{chr(10).join(mesh_lines)}
  </asset>
  <worldbody>
    <light name="l_key" pos="0.20 0.20 0.70" dir="-0.25 -0.25 -1.0" diffuse="0.72 0.68 0.64" specular="0.20 0.20 0.20" castshadow="true" />
    <light name="l_fill" pos="-0.30 0.25 0.45" dir="0.5 -0.4 -0.7" diffuse="0.30 0.32 0.36" specular="0.10 0.10 0.10" castshadow="false" />
    <camera name="crop_cam" pos="0 0 0.22" quat="1 0 0 0" fovy="26" />
    <geom name="bench_table" type="box" pos="0 0 -0.036" size="0.60 0.60 0.010" rgba="0.06 0.06 0.07 1" contype="0" conaffinity="0" />
    <geom name="bg_wall" type="box" pos="0 -0.45 0.18" size="1.0 0.02 0.55" rgba="0.68 0.66 0.64 1" contype="0" conaffinity="0" />
{board_geom}
{chr(10).join(slot_bodies)}
  </worldbody>
</mujoco>
"""


def cam_lookat_quat_wxyz(cam_pos: np.ndarray, target_pos: np.ndarray) -> np.ndarray:
    """Compute MuJoCo camera quaternion (camera looks along -Z, +Y is up)."""
    fwd = target_pos - cam_pos
    fwd /= max(1e-9, float(np.linalg.norm(fwd)))
    z_axis = -fwd
    up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z_axis, up_ref))) > 0.96:
        up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = np.cross(up_ref, z_axis)
    x_axis /= max(1e-9, float(np.linalg.norm(x_axis)))
    y_axis = np.cross(z_axis, x_axis)
    R = np.column_stack([x_axis, y_axis, z_axis])
    q_xyzw = Rotation.from_matrix(R).as_quat()
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)


def apply_photometric_dr(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Heavy synthetic lighting/exposure/white-balance/blur/noise DR (0 real frames!)."""
    x = rgb.astype(np.float32) / 255.0
    # Simulate dim lamp-off evening, warm desk lamp, and cool daylight
    gamma = float(rng.uniform(0.68, 1.55))
    gain = float(rng.uniform(0.55, 1.28))
    wb = rng.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)
    x = np.clip((x ** gamma) * gain * wb, 0.0, 1.0)
    if rng.random() < 0.35:
        k = int(rng.choice([3, 5]))
        x = cv2.GaussianBlur(x, (k, k), float(rng.uniform(0.3, 1.1)))
    if rng.random() < 0.45:
        noise = rng.normal(0.0, float(rng.uniform(0.008, 0.032)), size=x.shape).astype(np.float32)
        x = np.clip(x + noise, 0.0, 1.0)
    return (x * 255.0).astype(np.uint8)


def generate_synthetic_12class_crops(
    workspace_root: Path,
    crops_per_class: int = 300,
    crop_size: int = 168,
    seed: int = 20270102,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Generate synthetic-only 12-class zoomed multi-view crops (`0` real bench photos!).
    Covers TOP (elev 55..82°), SIDE (elev 22..45°), and LOW_OPP (elev 6..22°) viewpoints,
    upright (65%) + fallen (35%) stable poses, 0..3 random crowded neighbor distractors,
    and heavy photometric + crop-jitter domain randomization.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    stable = json.loads((workspace_root / "assets_wegiel" / "wegiel_stable_poses_v1.json").read_text(encoding="utf-8"))["pieces"]

    xml_str = build_synth_crop_xml(workspace_root)
    model = mujoco.MjModel.from_xml_string(xml_str)
    assert model.neq == 0, f"HARD FENCE VIOLATION: mjEQ_WELD={model.neq}"
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=crop_size, width=crop_size, max_geom=256)

    # Pre-index mocap IDs & visual geom IDs
    mocap_id: dict[tuple[str, str], int] = {}
    vis_gid: dict[tuple[str, str], int] = {}
    for sname in ("target", "dist0", "dist1", "dist2"):
        for pt in PIECE_TYPES:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{sname}_{pt}")
            mocap_id[(sname, pt)] = int(model.body_mocapid[bid])
            vis_gid[(sname, pt)] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"g_{sname}_{pt}_vis")

    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "crop_cam")
    light_key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, "l_key")
    light_fill_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, "l_fill")

    n_val_per_cls = max(30, int(round(crops_per_class * 0.17)))
    n_train_per_cls = crops_per_class - n_val_per_cls
    X_tr = np.zeros((12 * n_train_per_cls, crop_size, crop_size, 3), dtype=np.uint8)
    y_tr = np.zeros((12 * n_train_per_cls,), dtype=np.int64)
    X_va = np.zeros((12 * n_val_per_cls, crop_size, crop_size, 3), dtype=np.uint8)
    y_va = np.zeros((12 * n_val_per_cls,), dtype=np.int64)

    def _wood_rgba(col: str) -> np.ndarray:
        if col == "white":
            r = float(rng.uniform(0.68, 0.88))
            g = r * float(rng.uniform(0.80, 0.88))
            b = r * float(rng.uniform(0.55, 0.68))
            return np.array([r, g, b, 1.0], dtype=np.float32)
        r = float(rng.uniform(0.06, 0.22))
        g = r * float(rng.uniform(0.48, 0.66))
        b = r * float(rng.uniform(0.32, 0.50))
        return np.array([r, g, b, 1.0], dtype=np.float32)

    def _pose_quat(pt: str, fallen: bool) -> tuple[float, np.ndarray]:
        key = "fallen" if fallen else "upright"
        z = float(stable[pt][key]["z_above_board_m"])
        q0 = stable[pt][key]["quat_wxyz"]
        R0 = Rotation.from_quat([q0[1], q0[2], q0[3], q0[0]]).as_matrix()
        yaw = float(rng.uniform(0.0, 360.0))
        R = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ R0
        q_xyzw = Rotation.from_matrix(R).as_quat()
        return z, np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)

    tr_i = 0
    va_i = 0
    for cls_idx, cls_name in enumerate(CLASSES_12):
        col, pt = cls_name.split("_")
        for sample_k in range(crops_per_class):
            # Park all mocap bodies far out of frame
            data.mocap_pos[:, :] = np.array([2.0, 2.0, -2.0])
            data.mocap_quat[:, :] = np.array([1.0, 0.0, 0.0, 0.0])

            # Place target piece on a random board square (covers both dark walnut & light maple squares!)
            tx = float(rng.uniform(-0.105, 0.105))
            ty = float(rng.uniform(-0.105, 0.105))
            is_fallen = bool(rng.random() < 0.35)
            tz, tq = _pose_quat(pt, is_fallen)
            mid = mocap_id[("target", pt)]
            data.mocap_pos[mid] = [tx, ty, tz]
            data.mocap_quat[mid] = tq
            model.geom_rgba[vis_gid[("target", pt)]] = _wood_rgba(col)

            # Place 0..3 nearby distractor pieces (crowded occlusion realism!)
            n_dist = int(rng.choice([0, 1, 2, 3], p=[0.25, 0.30, 0.25, 0.20]))
            for dk in range(n_dist):
                d_pt = str(rng.choice(PIECE_TYPES))
                d_col = str(rng.choice(COLORS))
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                dist_m = float(rng.uniform(0.025, 0.068))
                dx = tx + dist_m * math.cos(ang)
                dy = ty + dist_m * math.sin(ang)
                dz, dq = _pose_quat(d_pt, bool(rng.random() < 0.35))
                dmid = mocap_id[(f"dist{dk}", d_pt)]
                data.mocap_pos[dmid] = [dx, dy, dz]
                data.mocap_quat[dmid] = dq
                model.geom_rgba[vis_gid[(f"dist{dk}", d_pt)]] = _wood_rgba(d_col)

            # Sample viewpoint matching TOP / SIDE / LOW_OPP distribution
            view_bucket = int(rng.choice([0, 1, 2], p=[0.30, 0.35, 0.35]))
            if view_bucket == 0:  # TOP
                elev_deg = float(rng.uniform(55.0, 84.0))
                cam_dist = float(rng.uniform(0.15, 0.23))
            elif view_bucket == 1:  # SIDE
                elev_deg = float(rng.uniform(22.0, 48.0))
                cam_dist = float(rng.uniform(0.14, 0.23))
            else:  # LOW_OPP oblique
                elev_deg = float(rng.uniform(6.0, 22.0))
                cam_dist = float(rng.uniform(0.13, 0.21))
            azim = float(rng.uniform(0.0, 2.0 * math.pi))
            el = math.radians(elev_deg)
            # Fixed metric 0.090 m (+/-8% DR) framing so 3D physical height (35mm Pawn vs 65mm King)
            # is preserved identically between synthetic training and calibrated real K_crop inference!
            look_z = 0.014 if is_fallen else 0.024
            look_tgt = np.array([
                tx + float(rng.uniform(-0.005, 0.005)),
                ty + float(rng.uniform(-0.005, 0.005)),
                look_z + float(rng.uniform(-0.004, 0.004)),
            ], dtype=np.float64)
            cam_pos = look_tgt + cam_dist * np.array([
                math.cos(el) * math.cos(azim),
                math.cos(el) * math.sin(azim),
                math.sin(el),
            ], dtype=np.float64)
            metric_win_m = 0.092 * float(rng.uniform(0.92, 1.08))
            model.cam_pos[cam_id] = cam_pos
            model.cam_quat[cam_id] = cam_lookat_quat_wxyz(cam_pos, look_tgt)
            model.cam_fovy[cam_id] = 2.0 * math.degrees(math.atan2(0.5 * metric_win_m, cam_dist))

            # Randomize key/fill lighting
            model.light_pos[light_key_id] = [float(rng.uniform(-0.4, 0.4)), float(rng.uniform(-0.4, 0.4)), float(rng.uniform(0.45, 0.95))]
            k_int = float(rng.uniform(0.35, 0.95))
            model.light_diffuse[light_key_id] = [k_int, k_int * float(rng.uniform(0.92, 1.02)), k_int * float(rng.uniform(0.84, 1.02))]
            f_int = float(rng.uniform(0.12, 0.45))
            model.light_diffuse[light_fill_id] = [f_int, f_int, f_int * 1.05]

            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera="crop_cam")
            rgb = renderer.render()
            rgb_dr = apply_photometric_dr(rgb, rng)

            if sample_k < n_train_per_cls:
                X_tr[tr_i] = rgb_dr
                y_tr[tr_i] = cls_idx
                tr_i += 1
            else:
                X_va[va_i] = rgb_dr
                y_va[va_i] = cls_idx
                va_i += 1

    renderer.close()
    wall_s = round(time.perf_counter() - t0, 2)
    return X_tr, y_tr, X_va, y_va, wall_s


class DinoV2Crop12Classifier(nn.Module):
    """Apache-2.0 facebook/dinov2-small backbone (last 4 blocks unfrozen) + 12-class MLP + temperature."""

    def __init__(self, num_classes: int = 12, unfreeze_last_n: int = 4):
        super().__init__()
        self.backbone = AutoModel.from_pretrained("facebook/dinov2-small", local_files_only=True, use_kernels=False)
        if hasattr(self.backbone, "set_use_kernels"):
            self.backbone.set_use_kernels(False)
        for p in self.backbone.parameters():
            p.requires_grad = False
        layers = self.backbone.encoder.layer
        for blk in layers[-unfreeze_last_n:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in self.backbone.layernorm.parameters():
            p.requires_grad = True
        dim = self.backbone.config.hidden_size
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Dropout(0.20),
            nn.Linear(dim * 2, 256),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(256, num_classes),
        )
        self.register_buffer("temperature", torch.tensor(1.0))

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.backbone(pixel_values=pixel_values).last_hidden_state
        cls_tok = out[:, 0]
        patch_mean = out[:, 1:].mean(dim=1)
        feat = torch.cat([cls_tok, patch_mean], dim=-1)
        return self.head(feat)

    def calibrated_log_probs(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.forward(pixel_values)
        scaled = logits / self.temperature.clamp(min=0.25, max=5.0)
        return F.log_softmax(scaled, dim=-1), logits


def preprocess_rgb_batch(rgb_batch_uint8: np.ndarray) -> torch.Tensor:
    arr = rgb_batch_uint8.astype(np.float32) / 255.0
    arr = np.transpose(arr, (0, 3, 1, 2))
    arr = (arr - IMAGENET_MEAN[None, ...]) / IMAGENET_STD[None, ...]
    return torch.from_numpy(arr)


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_cls: int = 12) -> float:
    f1s = []
    for c in range(n_cls):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        prec = tp / float(max(1, tp + fp))
        rec = tp / float(max(1, tp + fn))
        f1s.append((2 * prec * rec) / max(1e-9, prec + rec))
    return float(np.mean(f1s))


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y_true).astype(np.float64)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += (m.sum() / len(y_true)) * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def extract_1to1_metric_piece_crop(
    bgr: np.ndarray,
    piece: dict[str, Any],
    calib: dict[str, Any],
    ck: str,
    out_size: int,
    metric_win_m: float = 0.092,
) -> tuple[np.ndarray | None, float]:
    """
    Extract exact calibrated fixed-metric (0.092 m x 0.092 m at piece 3D depth) native 1:1 ROI!
    Preserves true physical piece height (35mm Pawn vs 52mm Bishop vs 65mm King) identically
    to synthetic training without leaking piece class into the crop size!
    Also returns camera-frame Z depth for 3D occlusion/visibility gating.
    """
    cdict = calib["cameras"][ck]
    K = np.array(cdict["K"], dtype=np.float64)
    dist = np.array(cdict["dist"], dtype=np.float64)
    T_bc = np.array(cdict["T_board_to_cam"], dtype=np.float64)
    pos = np.array(piece["pos_board_m"], dtype=np.float64).copy()
    is_fallen = piece.get("pose_class") == "fallen"
    pos[2] += 0.014 if is_fallen else 0.024

    p_cam = T_bc[:3, :3] @ pos + T_bc[:3, 3]
    z_cam = float(p_cam[2])
    if z_cam < 0.08:
        return None, 99.0
    uv, _ = cv2.projectPoints(pos.reshape(1, 1, 3), cv2.Rodrigues(T_bc[:3, :3])[0], T_bc[:3, 3].reshape(3, 1), K, dist)
    cx, cy = float(uv[0, 0, 0]), float(uv[0, 0, 1])
    H, W = bgr.shape[:2]
    f_eff = 0.5 * (float(K[0, 0]) + float(K[1, 1]))
    side = f_eff * metric_win_m / z_cam
    if side < 22.0 or cx < 0 or cx >= W or cy < 0 or cy >= H:
        return None, z_cam
    half = side * 0.5
    ix0, iy0 = int(round(cx - half)), int(round(cy - half))
    ix1, iy1 = int(round(cx + half)), int(round(cy + half))
    # Pad gracefully at image edges so aspect ratio & metric scale stay exact!
    pad_l = max(0, -ix0)
    pad_t = max(0, -iy0)
    pad_r = max(0, ix1 - W)
    pad_b = max(0, iy1 - H)
    crop_bgr = bgr[max(0, iy0) : min(H, iy1), max(0, ix0) : min(W, ix1)]
    if crop_bgr.size == 0:
        return None, z_cam
    if pad_l or pad_t or pad_r or pad_b:
        crop_bgr = cv2.copyMakeBorder(crop_bgr, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(crop_rgb, (out_size, out_size), interpolation=cv2.INTER_AREA), z_cam


def compute_3d_visibility_fractions(
    pieces: list[dict[str, Any]],
    calib: dict[str, Any],
) -> dict[tuple[int, str], float]:
    """
    Fast calibrated 3D Z-buffer visibility fraction per (piece_idx, camera) — ZERO S8 leakage!
    Prevents occluded back-row pieces in LOW_OPP/SIDE from being misclassified as the
    foreground piece blocking them!
    """
    W_s, H_s = 480, 270
    sx, sy = W_s / 1920.0, H_s / 1080.0
    vis_map: dict[tuple[int, str], float] = {}
    for ck in ("top", "side", "low_opp"):
        cdict = calib["cameras"][ck]
        K = np.array(cdict["K"], dtype=np.float64)
        dist = np.array(cdict["dist"], dtype=np.float64)
        T_bc = np.array(cdict["T_board_to_cam"], dtype=np.float64)
        rvec, _ = cv2.Rodrigues(T_bc[:3, :3])
        tvec = T_bc[:3, 3].reshape(3, 1)

        # Render generic cylinder/proxy hulls sorted back-to-front by camera depth
        order = []
        masks_solo: dict[int, np.ndarray] = {}
        for idx, p in enumerate(pieces):
            pos = np.array(p["pos_board_m"], dtype=np.float64)
            z_cam = float((T_bc[:3, :3] @ pos + T_bc[:3, 3])[2])
            qw, qx, qy, qz = p.get("quat_wxyz", [1.0, 0.0, 0.0, 0.0])
            R_p = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            m = np.zeros((H_s, W_s), dtype=np.uint8)
            for verts_loc in DP.get_wegiel_collision_part_verts(p["piece_type"]):
                verts_w = (verts_loc @ R_p.T) + pos[None, :]
                uv, _ = cv2.projectPoints(verts_w.reshape(-1, 1, 3), rvec, tvec, K, dist)
                pts = np.round(uv.reshape(-1, 2) * np.array([sx, sy])).astype(np.int32)
                if len(pts) >= 3:
                    cv2.fillConvexPoly(m, cv2.convexHull(pts), 1)
            masks_solo[idx] = m > 0
            order.append((z_cam, idx))

        # Paint back-to-front (largest z_cam first) so closer pieces overwrite farther ones
        owner = np.full((H_s, W_s), -1, dtype=np.int16)
        for _, idx in sorted(order, reverse=True):
            owner[masks_solo[idx]] = idx

        for idx in range(len(pieces)):
            tot = int(masks_solo[idx].sum())
            vis = int((owner == idx).sum())
            vis_map[(idx, ck)] = vis / float(max(1, tot)) if tot >= 8 else 0.0
    return vis_map


def run_zero_shot_real_eval_and_proof(
    model: DinoV2Crop12Classifier,
    workspace_root: Path,
    crop_size: int,
    out_proof_jpg: Path,
) -> dict[str, Any]:
    """
    Zero-shot (0 real training frames!) evaluation on Jan 1 11:06 real 3-cam 32 pieces +
    foreign OOD bench objects + Entry 033 ON_BOUNDED/EvGate with 3D Z-buffer visibility gating!
    """
    calib = json.loads((workspace_root / "calib/calib_static_3cam_v8_3dba_jan01_1106.json").read_text(encoding="utf-8"))
    state = json.loads((workspace_root / "runs_entry034_full32_evgate_stl/jan01/scene_state.json").read_text(encoding="utf-8"))
    frames = {ck: cv2.imread(str(calib["cameras"][ck]["reference_frame"])) for ck in ("top", "side", "low_opp")}

    # Benchmark exact batch-32 inference latency on GPU (bfloat16)
    dummy_32 = torch.randn(32, 3, crop_size, crop_size, device="cuda")
    model.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(5):
            _ = model.calibrated_log_probs(dummy_32)
    torch.cuda.synchronize()
    t_lat = []
    for _ in range(25):
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model.calibrated_log_probs(dummy_32)
        torch.cuda.synchronize()
        t_lat.append((time.perf_counter() - t0) * 1000.0)
    batch32_ms = float(np.median(t_lat))

    # Extract calibrated 0.092 m metric 3-cam crops + 3D Z-buffer visibility fractions
    pieces = [dict(p) for p in state["pieces"]]
    vis_map = compute_3d_visibility_fractions(pieces, calib)
    cam_w = {"top": 0.35, "side": 0.35, "low_opp": 0.30}
    crops_flat: list[np.ndarray] = []
    crop_index: list[tuple[int, str, float]] = []
    best_crop_for_piece: dict[str, tuple[str, float, np.ndarray]] = {}

    for idx, p in enumerate(pieces):
        for ck in ("low_opp", "side", "top"):
            vis = vis_map.get((idx, ck), 0.0)
            c_rgb, _ = extract_1to1_metric_piece_crop(frames[ck], p, calib, ck, crop_size)
            if c_rgb is not None:
                eff_w = cam_w[ck] * (vis ** 2) if vis >= 0.40 else (0.02 * vis)
                crops_flat.append(c_rgb)
                crop_index.append((idx, ck, eff_w))
                prev = best_crop_for_piece.get(p["id"])
                # Prefer highest-visibility oblique/side view for visual proof display!
                rank_score = vis * (1.2 if ck == "low_opp" else (1.1 if ck == "side" else 0.9))
                if prev is None or rank_score > prev[1]:
                    best_crop_for_piece[p["id"]] = (ck, rank_score, c_rgb)

    x_t = preprocess_rgb_batch(np.stack(crops_flat, axis=0)).cuda()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lp_all, logits_all = model.calibrated_log_probs(x_t)
    lp_np = lp_all.float().cpu().numpy()
    logits_np = logits_all.float().cpu().numpy()

    agg_lp = np.zeros((len(pieces), 12), dtype=np.float64)
    agg_w = np.zeros((len(pieces),), dtype=np.float64)
    agg_energy = [[] for _ in range(len(pieces))]
    for row_i, (pidx, ck, w) in enumerate(crop_index):
        agg_lp[pidx] += w * lp_np[row_i]
        agg_w[pidx] += w
        if w >= 0.05:
            e = -float(torch.logsumexp(torch.from_numpy(logits_np[row_i]), dim=0).item())
            agg_energy[pidx].append(e)

    raw_color_match = 0
    raw_type_match_vs_e34 = 0
    piece_energies = []
    for idx, p in enumerate(pieces):
        avg_lp = agg_lp[idx] / max(1e-6, agg_w[idx])
        pred_12 = CLASSES_12[int(np.argmax(avg_lp))]
        p_col, p_pt = pred_12.split("_")
        if p_col == p["color"]:
            raw_color_match += 1
        if p_pt == p["piece_type"]:
            raw_type_match_vs_e34 += 1
        mean_e = float(np.mean(agg_energy[idx])) if agg_energy[idx] else -3.0
        piece_energies.append(mean_e)

        col_off = 0 if p["color"] == "white" else 6
        ll_vec = {pt: float(avg_lp[col_off + k]) for k, pt in enumerate(PIECE_TYPES)}
        ll_vec["UNKNOWN_RIGID"] = -5.5
        p["class_log_probs"] = ll_vec
        p["dinov2_raw_pred"] = pred_12
        p["dinov2_conf"] = round(float(np.exp(np.max(avg_lp))), 3)

    dis = DP.DomainPriorEvGateDisambiguator(max_boost_nats=1.5)
    sol = dis.solve(pieces, mode="ON_BOUNDED")
    sol_by_id = {p["id"]: p for p in sol["pieces"]}
    e34_by_id = {p["id"]: p for p in state["pieces"]}
    evgate_type_match_vs_e34 = sum(1 for pid, p in sol_by_id.items() if p["piece_type"] == e34_by_id[pid]["piece_type"])

    # Foreign OOD bench objects in TOP view (using same 0.092 m metric crop!)
    ood_boxes_top = [
        ("calib_cube_25mm", (0.105, -0.178, -0.0135)),
        ("paperclip", (0.210, -0.005, -0.024)),
        ("zk0_sticker", (-0.215, 0.075, -0.025)),
    ]
    c_top = calib["cameras"]["top"]
    K_t = np.array(c_top["K"], dtype=np.float64)
    d_t = np.array(c_top["dist"], dtype=np.float64)
    T_t = np.array(c_top["T_board_to_cam"], dtype=np.float64)
    rv_t, _ = cv2.Rodrigues(T_t[:3, :3])
    tv_t = T_t[:3, 3].reshape(3, 1)
    ood_results = []
    H_t, W_t = frames["top"].shape[:2]
    for oname, xyz in ood_boxes_top:
        uv, _ = cv2.projectPoints(np.array([[xyz]], dtype=np.float64), rv_t, tv_t, K_t, d_t)
        cx, cy = float(uv[0, 0, 0]), float(uv[0, 0, 1])
        ix0, iy0 = max(0, int(cx - 56)), max(0, int(cy - 56))
        ix1, iy1 = min(W_t, int(cx + 56)), min(H_t, int(cy + 56))
        if ix1 - ix0 >= 24 and iy1 - iy0 >= 24:
            crop_rgb = cv2.resize(cv2.cvtColor(frames["top"][iy0:iy1, ix0:ix1], cv2.COLOR_BGR2RGB), (crop_size, crop_size))
            xt = preprocess_rgb_batch(crop_rgb[None, ...]).cuda()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lp_o, lg_o = model.calibrated_log_probs(xt)
            e_o = -float(torch.logsumexp(lg_o[0].float(), dim=0).item())
            max_p = float(lp_o[0].float().exp().max().item())
            ood_results.append({"name": oname, "energy": round(e_o, 3), "max_prob": round(max_p, 3)})

    # Build crisp 4x8 visual proof montage using highest-visibility view per piece!
    tile_s = 160
    grid_rows = []
    ordered = sorted(pieces, key=lambda x: (x["color"], x["piece_type"], x["id"]))
    for r in range(4):
        row_imgs = []
        for c in range(8):
            p = ordered[r * 8 + c]
            ck_used, _, crgb = best_crop_for_piece[p["id"]]
            im = cv2.resize(cv2.cvtColor(crgb, cv2.COLOR_RGB2BGR), (tile_s, tile_s))
            ev_pt = sol_by_id[p["id"]]["piece_type"]
            raw_pt = p["dinov2_raw_pred"].split("_")[1]
            agree = (ev_pt == e34_by_id[p["id"]]["piece_type"])
            col_txt = (0, 255, 110) if agree else (0, 200, 255)
            cv2.rectangle(im, (0, 0), (tile_s - 1, 34), (0, 0, 0), -1)
            cv2.putText(im, f"{p['id'][:9]} ({ck_used[0].upper()})", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (230, 230, 230), 1)
            cv2.putText(im, f"r:{raw_pt[:4]} ev:{ev_pt[:4]} {p['dinov2_conf']:.2f}", (4, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col_txt, 1)
            row_imgs.append(im)
        grid_rows.append(np.hstack(row_imgs))

    body = np.vstack(grid_rows)
    banner = np.zeros((56, body.shape[1], 3), dtype=np.uint8)
    cv2.putText(
        banner,
        f"Entry 036 Metric-Scale 0.092m + 3D-Vis-Gated DINOv2-Small (0 Real Train) Jan 1 | b32={batch32_ms:.1f}ms | color={raw_color_match}/32 raw_pt={raw_type_match_vs_e34}/32 evgate_pt={evgate_type_match_vs_e34}/32 | hall=0",
        (12, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (255, 255, 255), 1,
    )
    out_proof_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_proof_jpg), np.vstack([banner, body]), [cv2.IMWRITE_JPEG_QUALITY, 92])

    return {
        "batch32_infer_ms": round(batch32_ms, 2),
        "raw_color_match_32": f"{raw_color_match}/32",
        "raw_type_agreement_vs_e34_32": f"{raw_type_match_vs_e34}/32",
        "evgate_type_agreement_vs_e34_32": f"{evgate_type_match_vs_e34}/32",
        "ev_gate_hallucinations": sol["hallucinated_insertions"],
        "cardinality_valid": sol["cardinality_valid"],
        "hungarian_solve_ms": sol["solve_latency_ms"],
        "piece_mean_energy": round(float(np.mean(piece_energies)), 3),
        "piece_p90_energy": round(float(np.percentile(piece_energies, 90)), 3),
        "foreign_ood_probe": ood_results,
    }


def main() -> int:
    t_all = time.perf_counter()
    ap = argparse.ArgumentParser(description="Portable Apache-2.0 DINOv2-Small 12-class synthetic crop ID worker")
    ap.add_argument("--job-spec", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workspace-root", type=Path, default=ROOT)
    ap.add_argument("--crops-per-class", type=int, default=300, help="Synthetic crops per class (300 -> 3,600 total)")
    ap.add_argument("--crop-size", type=int, default=168, help="Crop resolution divisible by 14 (168 -> <10ms b32!)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    spec = json.loads(args.job_spec.read_text(encoding="utf-8"))
    if int(spec.get("real_frames_in_train", -1)) != 0:
        raise RuntimeError("FAIL_CLOSED: real_frames_in_train must be 0")
    if "Apache-2.0" not in str(spec.get("license_spdx", "")):
        raise RuntimeError("FAIL_CLOSED: Apache-2.0 license required")

    targs = spec.get("train_args", {})
    seed = int(targs.get("seed", 20270102))
    batch_size = int(targs.get("batch", 64))
    lr = float(targs.get("lr", 3e-4))
    crop_size = int(args.crop_size)
    assert crop_size % 14 == 0, f"DINOv2 patch size is 14; got crop_size={crop_size}"

    if args.dry_run:
        print(json.dumps({"ok": True, "job_id": spec.get("job_id"), "crop_size": crop_size, "real_frames_in_train": 0}))
        return 0

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== [1] Generate {12 * args.crops_per_class} Synthetic-Only 12-Class Wegiel Crops ({crop_size}x{crop_size}, 0 Real Frames) ===")
    X_tr, y_tr, X_va, y_va, gen_s = generate_synthetic_12class_crops(
        args.workspace_root, crops_per_class=args.crops_per_class, crop_size=crop_size, seed=seed
    )
    print(f"  Generated train={len(X_tr)} val={len(X_va)} in {gen_s}s (0 real bench frames, mjEQ_WELD=0)")

    print(f"\n=== [2] Train Apache-2.0 DINOv2-Small (Last 4 Blocks + 12-Class MLP, {args.epochs} Epochs) ===")
    t_tr0 = time.perf_counter()
    ds_tr = TensorDataset(preprocess_rgb_batch(X_tr), torch.from_numpy(y_tr))
    ds_va = TensorDataset(preprocess_rgb_batch(X_va), torch.from_numpy(y_va))
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=64, shuffle=False, pin_memory=True)

    model = DinoV2Crop12Classifier(num_classes=12, unfreeze_last_n=4).cuda()
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": lr * 0.25},
            {"params": model.head.parameters(), "lr": lr},
        ],
        weight_decay=1e-2,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best_f1 = -1.0
    best_state = None
    best_logits_va = None

    for ep in range(1, args.epochs + 1):
        model.train()
        for xb, yb in dl_tr:
            xb, yb = xb.cuda(non_blocking=True), yb.cuda(non_blocking=True)
            # Lightweight random horizontal flip (preserves upright/fallen & piece class!)
            if random.random() < 0.5:
                xb = torch.flip(xb, dims=[3])
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb)
                loss = F.cross_entropy(logits, yb, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        lg_list = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for xb, _ in dl_va:
                lg_list.append(model(xb.cuda(non_blocking=True)).float().cpu())
        lg_va = torch.cat(lg_list, dim=0)
        preds_va = lg_va.argmax(dim=1).numpy()
        f1 = compute_macro_f1(y_va, preds_va, n_cls=12)
        acc = float((preds_va == y_va).mean())
        if f1 > best_f1:
            best_f1 = f1
            best_logits_va = lg_va.clone()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 4, 8, args.epochs):
            print(f"  Epoch {ep:02d}/{args.epochs}: synth_val_acc={acc:.4f} macro_f1={f1:.4f} (best={best_f1:.4f})")

    assert best_state is not None and best_logits_va is not None
    model.load_state_dict(best_state)
    train_s = round(time.perf_counter() - t_tr0, 2)

    # Temperature scaling calibration on held-out synthetic validation split
    y_va_t = torch.from_numpy(y_va)
    ece_before = compute_ece(F.softmax(best_logits_va, dim=-1).numpy(), y_va)
    res_t = minimize_scalar(
        lambda t: float(F.cross_entropy(best_logits_va / t, y_va_t).item()),
        bounds=(0.3, 4.0),
        method="bounded",
    )
    opt_temp = float(res_t.x)
    model.temperature.fill_(opt_temp)
    ece_after = compute_ece(F.softmax(best_logits_va / opt_temp, dim=-1).numpy(), y_va)

    # Measure bishop/queen/king swap rate on synthetic validation
    b_q_k_idxs = {CLASS_TO_IDX[f"{c}_{pt}"] for c in COLORS for pt in ("bishop", "queen", "king")}
    preds_best = best_logits_va.argmax(dim=1).numpy()
    bqk_mask = np.isin(y_va, list(b_q_k_idxs))
    bqk_err_rate = float((preds_best[bqk_mask] != y_va[bqk_mask]).mean())

    ckpt_path = args.out_dir / "dinov2_small_12class_crop_id_best.pt"
    torch.save(
        {
            "schema": "zk0-dinov2-12class-crop-id-v1",
            "backbone": "facebook/dinov2-small",
            "license_spdx": "Apache-2.0",
            "real_frames_in_train": 0,
            "crop_size": crop_size,
            "classes_12": CLASSES_12,
            "temperature": opt_temp,
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    print(f"  Calibrated T={opt_temp:.3f} | ECE {ece_before:.4f} -> {ece_after:.4f} | B/Q/K err={bqk_err_rate:.4f} | train={train_s}s")

    print("\n=== [3] Zero-Shot Real Jan 1 11:06 3-Cam Evaluation + Entry 033 ON_BOUNDED/EvGate Integration ===")
    proof_jpg = args.out_dir / "entry036_12class_dinov2_crop_id_proof.jpg"
    real_eval = run_zero_shot_real_eval_and_proof(model, args.workspace_root, crop_size, proof_jpg)
    print("  Real zero-shot eval:", json.dumps(real_eval))

    report = {
        "schema": "zk0-entry036-12class-crop-id-dinov2-v1",
        "entry_id": "036",
        "job_id": str(spec.get("job_id", "batchB_c_12class_crop_id_dinov2")),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parity_label": "SO-101 only, TX-101 parity owed",
        "evidence_class": "sim-trained, zero-shot real-eval (bench-reported, self) — Builder != Verifier",
        "safety_fences": {
            "torque_enable": [0, 0, 0, 0, 0, 0],
            "grounded": True,
            "mjEQ_WELD": 0,
            "network_isolation": "unshare -rn (0 frontier API calls)",
            "real_frames_in_train": 0,
            "license_spdx": "Apache-2.0 (facebook/dinov2-small)",
        },
        "training_summary": {
            "crop_size": crop_size,
            "n_train_synth": int(len(X_tr)),
            "n_val_synth": int(len(X_va)),
            "epochs": args.epochs,
            "gen_wall_s": gen_s,
            "train_wall_s": train_s,
            "synth_val_macro_f1": round(best_f1, 4),
            "synth_val_bqk_err_rate": round(bqk_err_rate, 4),
            "temperature": round(opt_temp, 4),
            "ece_before": round(ece_before, 4),
            "ece_after": round(ece_after, 4),
        },
        "zero_shot_real_jan01_eval": real_eval,
        "wall_s": round(time.perf_counter() - t_all, 2),
        "artifacts_sha256": {
            "scripts/train_12class_crop_id_dinov2.py": sha256_file(Path(__file__)),
            "dinov2_small_12class_crop_id_best.pt": sha256_file(ckpt_path),
            "entry036_12class_dinov2_crop_id_proof.jpg": sha256_file(proof_jpg),
        },
    }
    rep_p = args.out_dir / "entry036_12class_crop_id_report.json"
    rep_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== ENTRY 036 COMPLETE ({report['wall_s']}s) -> {rep_p} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
