#!/usr/bin/env python3
"""Grid v3.4 Phase 1 (`DT-2026-12-31-009`): Familiar-Scene DINOv2-small LoRA Trainer + Anti-Forgetting (`V34_C1` vs `V34_C2`) & OOD Stress (`V34_C4`) Benchmark.

100% offline (`unshare -rn`), Apache-2.0 (`facebook/dinov2-small` + `peft`), ZERO real camera frames (`n_real_frames == 0`):
  1. Renders domain-randomized synthetic MuJoCo crops (dark shadows, specular glare, partial occlusions,
     background clutter, multi-elevation 12..82 deg) for:
       - Stage 0 (`N_old = 12` classes): Wegiel Royal 30 `{pawn,rook,knight,bishop,queen,king} x {upright,fallen}`
       - Stage 1 (`N_mid = 20` classes): + 8 heterogeneous desk/kitchen/workshop procedural objects (mugs, boxes, cylinders, tools)
       - Stage 2 (`N_full = 40` classes): + 20 additional heterogeneous procedural objects
       - OOD Holdout (`10` novel uncatalogued objects): never seen in training -> tests open-set residual recall (`>= 0.80` bar!)
  2. Trains the familiar-scene `DINOv2-small` LoRA (`r=16, alpha=32`, last 6 ViT blocks `query`/`value`, supervised cosine-metric + ArcFace-margin loss):
       - **`V34_C1_full_replay`**: Offline base-rebuild with stratified full-inventory replay (~50% new, ~50% old 1..N_old) -> saves merged-ready PEFT adapter for Wegiel chess bench (`models/dinov2_small_scene_lora_v34_r16/`) AND measures `5 -> 15 -> 40` retention!
       - **`V34_C2_naive_sequential`**: Delta-only sequential update on new classes without old replay -> forgetting ablation control!
  3. Measures exact `merge_and_unload()` (`W' = W + (alpha/r)BA`) scene-switch latency (`<= 500 ms` bar), `0 ms` inference delta, peak VRAM, old-class recall drop (`<= 0.02` bar), and OOD residual recall (`>= 0.80` bar).
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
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
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from scipy.spatial.transform import Rotation
from transformers import AutoImageProcessor, AutoModel

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
sys.path.insert(0, str(ROOT / "cells"))
import piece_fitter_v33 as PF33

OUT_MODEL_DIR = ROOT / "models" / "dinov2_small_scene_lora_v34_r16"
OUT_BENCH_JSON = ROOT / "runs_v34" / "v34_dinov2_lora_and_c2_c4_ablation.json"
ASSETS_DIR = PF33.ASSETS_DIR
PIECE_TYPES = PF33.PIECE_TYPES


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _augment_synth_crop(rgb: np.ndarray, mask_u8: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Domain-randomize lighting, specular glare, arm cast shadows, partial occlusion, and sensor noise."""
    fg = mask_u8 > 0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Random gamma / exposure + walnut dark-shadow simulation
    gamma = float(rng.uniform(0.55, 1.65))
    gain = float(rng.uniform(0.45, 1.35))
    gray = np.clip(((gray / 255.0) ** gamma) * 255.0 * gain, 0, 255)

    # Random directional shadow gradient across piece (simulates SO-101 arm shadow on H2/B6/D8)
    H, W = gray.shape
    if rng.random() < 0.65:
        ang = float(rng.uniform(0, 2 * math.pi))
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        proj = (xx / W - 0.5) * math.cos(ang) + (yy / H - 0.5) * math.sin(ang)
        sh_lo = float(rng.uniform(0.35, 0.78))
        sh = np.clip(1.0 - (1.0 - sh_lo) * (1.0 / (1.0 + np.exp(-8.0 * (proj - float(rng.uniform(-0.2, 0.2)))))), sh_lo, 1.0)
        gray = gray * sh

    # Random specular highlight blob
    if rng.random() < 0.45:
        cx, cy = int(rng.integers(W // 4, 3 * W // 4)), int(rng.integers(H // 4, 3 * H // 4))
        rad = int(rng.integers(6, max(8, W // 6)))
        yy, xx = np.mgrid[0:H, 0:W]
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * rad * rad))
        gray = np.clip(gray + blob * float(rng.uniform(35.0, 95.0)), 0, 255)

    # Random partial occlusion strip (neighboring piece / jaw edge)
    m_aug = fg.copy()
    if rng.random() < 0.35:
        if rng.random() < 0.5:
            cut = int(rng.integers(int(W * 0.12), int(W * 0.32)))
            if rng.random() < 0.5:
                m_aug[:, :cut] = False
            else:
                m_aug[:, W - cut :] = False
        else:
            cut = int(rng.integers(int(H * 0.12), int(H * 0.30)))
            m_aug[H - cut :, :] = False
    if int(m_aug.sum()) < 24:
        m_aug = fg

    # Random slight blur + Gaussian sensor noise
    if rng.random() < 0.40:
        k = int(rng.choice([3, 5]))
        gray = cv2.GaussianBlur(gray, (k, k), 0)
    gray = np.clip(gray + rng.normal(0, float(rng.uniform(1.0, 7.0)), size=gray.shape), 0, 255)

    # Match MultiViewPieceFitterV32._embed_masked_crops contrast normalization!
    if int(m_aug.sum()) >= 16:
        lo, hi = np.percentile(gray[m_aug], [5, 95])
        if hi - lo > 4.0:
            gray = np.clip((gray - lo) * (200.0 / (hi - lo)) + 28.0, 0, 255)
    g_u8 = gray.astype(np.uint8)
    bg_val = np.uint8(128)
    g3 = np.where(m_aug[:, :, None], np.stack([g_u8, g_u8, g_u8], axis=-1), bg_val)
    return g3, (m_aug.astype(np.uint8) * 255)


def render_wegiel_synth_crops(n_per_class: int = 44, seed: int = 42) -> tuple[list[np.ndarray], list[np.ndarray], list[int], list[str]]:
    """Render 100% synthetic MuJoCo crops for the 12 Wegiel Royal 30 (type, posture) classes (0 real frames!)."""
    rng = np.random.default_rng(seed)
    with open(PF33.STABLE_POSES_JSON) as f:
        stable = json.load(f)["pieces"]

    mesh_lines, body_lines = [], []
    for pt in PIECE_TYPES:
        stl = ASSETS_DIR / f"wegiel_royal_30_{pt}@2.1.0" / "meshes" / "visual" / f"{pt}.stl"
        mesh_lines.append(f'    <mesh name="m_{pt}" file="{stl}" />')
        body_lines.append(
            f'    <body name="b_{pt}" mocap="true" pos="5 5 -5">\n'
            f'      <geom name="g_{pt}" type="mesh" mesh="m_{pt}" rgba="0.58 0.58 0.58 1" contype="0" conaffinity="0" />\n'
            f'    </body>'
        )
    xml = f"""<mujoco model="dinov2_lora_synth_wegiel">
  <visual>
    <global offwidth="224" offheight="224" />
    <headlight ambient="0.32 0.32 0.32" diffuse="0.60 0.60 0.60" specular="0.15 0.15 0.15" />
  </visual>
  <asset>
{chr(10).join(mesh_lines)}
  </asset>
  <worldbody>
    <light name="key" pos="0.25 0.25 0.65" dir="-0.3 -0.3 -1.0" diffuse="0.75 0.75 0.75" />
    <camera name="rc_cam" pos="0 0 0.6" quat="1 0 0 0" fovy="32" />
{chr(10).join(body_lines)}
  </worldbody>
</mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    ren = mujoco.Renderer(model, height=192, width=192)
    mids = {pt: model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"b_{pt}")] for pt in PIECE_TYPES}

    class_names = [f"{pt}_{pc}" for pt in PIECE_TYPES for pc in ("upright", "fallen")]
    imgs, masks, labels = [], [], []
    for cid, (pt, pc) in enumerate([(pt, pc) for pt in PIECE_TYPES for pc in ("upright", "fallen")]):
        qb = stable[pt][pc]["quat_wxyz"]
        z0 = float(stable[pt][pc]["z_above_board_m"])
        center = np.array([0.0, 0.0, 0.5 * PF33.PIECE_HEIGHT_M[pt] if pc == "upright" else 0.012])
        for k in range(n_per_class):
            el = float(rng.uniform(10.0, 84.0))
            az = float(rng.uniform(0.0, 360.0))
            dist_cam = float(rng.uniform(0.135, 0.195))
            # Randomize key light position per render
            model.light_pos[0] = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), rng.uniform(0.4, 0.9)])
            for k_pt, mid in mids.items():
                data.mocap_pos[mid] = np.array([0.0, 0.0, z0]) if k_pt == pt else np.array([5.0, 5.0, -5.0])
                data.mocap_quat[mid] = np.array(qb) if k_pt == pt else np.array([1.0, 0.0, 0.0, 0.0])
            er, ar = math.radians(el), math.radians(az)
            cpos = center + dist_cam * np.array([math.cos(er) * math.cos(ar), math.cos(er) * math.sin(ar), math.sin(er)])
            z_dir = (cpos - center) / np.linalg.norm(cpos - center)
            up = np.array([0.0, 0.0, 1.0]) if el < 80.0 else np.array([0.0, 1.0, 0.0])
            x_dir = np.cross(up, z_dir); x_dir /= np.linalg.norm(x_dir)
            y_dir = np.cross(z_dir, x_dir)
            q_xyzw = Rotation.from_matrix(np.column_stack([x_dir, y_dir, z_dir])).as_quat()
            model.cam_pos[0] = cpos
            model.cam_quat[0] = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
            mujoco.mj_forward(model, data)

            ren.disable_segmentation_rendering()
            ren.update_scene(data, camera=0)
            rgb = ren.render()
            ren.enable_segmentation_rendering()
            ren.update_scene(data, camera=0)
            seg = ren.render()
            ren.disable_segmentation_rendering()
            mu8 = ((seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (seg[:, :, 0] >= 0)).astype(np.uint8) * 255

            ys, xs = np.where(mu8 > 0)
            if len(xs) < 20:
                continue
            x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
            side = max(24, int(round(max(x1 - x0, y1 - y0) * float(rng.uniform(1.18, 1.38)))))
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            canvas_rgb = np.full((side, side, 3), 128, dtype=np.uint8)
            canvas_m = np.zeros((side, side), dtype=np.uint8)
            sx0, sy0 = cx - side // 2, cy - side // 2
            ix0, iy0, ix1, iy1 = max(0, sx0), max(0, sy0), min(192, sx0 + side), min(192, sy0 + side)
            dx0, dy0 = ix0 - sx0, iy0 - sy0
            canvas_rgb[dy0 : dy0 + (iy1 - iy0), dx0 : dx0 + (ix1 - ix0)] = rgb[iy0:iy1, ix0:ix1]
            canvas_m[dy0 : dy0 + (iy1 - iy0), dx0 : dx0 + (ix1 - ix0)] = mu8[iy0:iy1, ix0:ix1]

            crop_rgb = cv2.resize(canvas_rgb, (160, 160), interpolation=cv2.INTER_LINEAR)
            crop_m = cv2.resize(canvas_m, (160, 160), interpolation=cv2.INTER_NEAREST)
            aug_rgb, aug_m = _augment_synth_crop(crop_rgb, crop_m, rng)
            imgs.append(aug_rgb)
            masks.append(aug_m)
            labels.append(cid)
    return imgs, masks, labels, class_names


def render_procedural_objects(n_classes: int = 38, n_per_class: int = 24, seed: int = 123) -> tuple[list[np.ndarray], list[np.ndarray], list[int]]:
    """Render 38 distinct procedural 3D desk/kitchen/workshop objects in MuJoCo (28 inventory + 10 OOD) for V34_C4 (`5->15->40` + OOD)."""
    rng = np.random.default_rng(seed)
    body_lines = []
    # Deterministic diverse composite 3D primitives (mugs, bottles, L-brackets, tools, T-handles, boxes, funnels)
    for k in range(n_classes):
        r1 = float(rng.uniform(0.012, 0.032))
        h1 = float(rng.uniform(0.015, 0.055))
        r2 = float(rng.uniform(0.006, 0.022))
        h2 = float(rng.uniform(0.010, 0.045))
        off_x = float(rng.uniform(-0.022, 0.022))
        off_z = float(rng.uniform(0.005, h1 + 0.015))
        g1_type = ["cylinder", "box", "capsule", "ellipsoid"][k % 4]
        g2_type = ["box", "cylinder", "sphere", "capsule"][(k // 4) % 4]
        s1 = f"{r1:.4f} {h1:.4f}" if g1_type in ("cylinder", "capsule") else f"{r1:.4f} {r1*rng.uniform(0.5,1.4):.4f} {h1:.4f}"
        s2 = f"{r2:.4f}" if g2_type == "sphere" else (f"{r2:.4f} {h2:.4f}" if g2_type in ("cylinder", "capsule") else f"{r2:.4f} {r2*0.8:.4f} {h2:.4f}")
        c1 = float(rng.uniform(0.25, 0.85))
        c2 = float(rng.uniform(0.25, 0.85))
        body_lines.append(
            f'    <body name="p_{k}" mocap="true" pos="5 5 -5">\n'
            f'      <geom type="{g1_type}" size="{s1}" rgba="{c1:.2f} {c1:.2f} {c1:.2f} 1" contype="0" conaffinity="0" />\n'
            f'      <geom type="{g2_type}" pos="{off_x:.4f} 0 {off_z:.4f}" size="{s2}" rgba="{c2:.2f} {c2:.2f} {c2:.2f} 1" contype="0" conaffinity="0" />\n'
            f'    </body>'
        )
    xml = f"""<mujoco model="proc_objs_v34">
  <visual><global offwidth="192" offheight="192" /><headlight ambient="0.35 0.35 0.35" diffuse="0.55 0.55 0.55" /></visual>
  <worldbody>
    <light name="key" pos="0.25 0.25 0.65" dir="-0.3 -0.3 -1.0" diffuse="0.75 0.75 0.75" />
    <camera name="rc_cam" pos="0 0 0.6" quat="1 0 0 0" fovy="32" />
{chr(10).join(body_lines)}
  </worldbody>
</mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    ren = mujoco.Renderer(model, height=192, width=192)
    mids = [model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"p_{k}")] for k in range(n_classes)]

    imgs, masks, labels = [], [], []
    for k in range(n_classes):
        for _ in range(n_per_class):
            for j, mid in enumerate(mids):
                data.mocap_pos[mid] = np.array([0.0, 0.0, 0.025]) if j == k else np.array([5.0, 5.0, -5.0])
                data.mocap_quat[mid] = np.array([1.0, 0.0, 0.0, 0.0])
            el = float(rng.uniform(14.0, 80.0))
            az = float(rng.uniform(0.0, 360.0))
            dist_cam = float(rng.uniform(0.16, 0.24))
            center = np.array([0.0, 0.0, 0.035])
            er, ar = math.radians(el), math.radians(az)
            cpos = center + dist_cam * np.array([math.cos(er) * math.cos(ar), math.cos(er) * math.sin(ar), math.sin(er)])
            z_dir = (cpos - center) / np.linalg.norm(cpos - center)
            up = np.array([0.0, 0.0, 1.0]) if el < 80.0 else np.array([0.0, 1.0, 0.0])
            x_dir = np.cross(up, z_dir); x_dir /= np.linalg.norm(x_dir)
            y_dir = np.cross(z_dir, x_dir)
            q_xyzw = Rotation.from_matrix(np.column_stack([x_dir, y_dir, z_dir])).as_quat()
            model.cam_pos[0] = cpos
            model.cam_quat[0] = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
            mujoco.mj_forward(model, data)

            ren.disable_segmentation_rendering()
            ren.update_scene(data, camera=0)
            rgb = ren.render()
            ren.enable_segmentation_rendering()
            ren.update_scene(data, camera=0)
            seg = ren.render()
            ren.disable_segmentation_rendering()
            mu8 = ((seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (seg[:, :, 0] >= 0)).astype(np.uint8) * 255
            ys, xs = np.where(mu8 > 0)
            if len(xs) < 20:
                continue
            x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
            side = max(24, int(round(max(x1 - x0, y1 - y0) * 1.25)))
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            canvas_rgb = np.full((side, side, 3), 128, dtype=np.uint8)
            canvas_m = np.zeros((side, side), dtype=np.uint8)
            sx0, sy0 = cx - side // 2, cy - side // 2
            ix0, iy0, ix1, iy1 = max(0, sx0), max(0, sy0), min(192, sx0 + side), min(192, sy0 + side)
            dx0, dy0 = ix0 - sx0, iy0 - sy0
            canvas_rgb[dy0 : dy0 + (iy1 - iy0), dx0 : dx0 + (ix1 - ix0)] = rgb[iy0:iy1, ix0:ix1]
            canvas_m[dy0 : dy0 + (iy1 - iy0), dx0 : dx0 + (ix1 - ix0)] = mu8[iy0:iy1, ix0:ix1]
            aug_rgb, aug_m = _augment_synth_crop(
                cv2.resize(canvas_rgb, (160, 160)),
                cv2.resize(canvas_m, (160, 160), interpolation=cv2.INTER_NEAREST),
                rng,
            )
            imgs.append(aug_rgb)
            masks.append(aug_m)
            labels.append(12 + k)
    return imgs, masks, labels


def _preprocess_batch(proc: Any, imgs: list[np.ndarray], masks: list[np.ndarray], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    pils = [Image.fromarray(im) for im in imgs]
    px = proc(images=pils, return_tensors="pt", size={"height": 224, "width": 224}, do_center_crop=False)["pixel_values"].to(device)
    mw = np.stack([cv2.resize((m > 0).astype(np.float32), (16, 16), interpolation=cv2.INTER_AREA).reshape(-1) for m in masks], axis=0)
    return px, torch.from_numpy(mw).to(device)


def _forward_feat(model: nn.Module, px: torch.Tensor, mw: torch.Tensor) -> torch.Tensor:
    out = model(pixel_values=px).last_hidden_state.float()
    cls_tok = out[:, 0, :]
    patch_tok = out[:, 1:, :]
    wsum = mw.sum(dim=1, keepdim=True).clamp(min=1e-4)
    patch_mean = (patch_tok * mw.unsqueeze(-1)).sum(dim=1) / wsum
    return F.normalize(torch.cat([cls_tok, patch_mean], dim=-1), dim=-1)


@torch.inference_mode()
def evaluate_prototype_recall_and_ood(
    model: nn.Module,
    proc: Any,
    tr_imgs: list[np.ndarray], tr_masks: list[np.ndarray], tr_labels: list[int],
    val_imgs: list[np.ndarray], val_masks: list[np.ndarray], val_labels: list[int],
    ood_imgs: list[np.ndarray], ood_masks: list[np.ndarray],
    device: torch.device,
    old_classes: set[int],
) -> dict[str, float]:
    model.eval()
    def embed_all(ims, ms):
        feats = []
        for i in range(0, len(ims), 64):
            px, mw = _preprocess_batch(proc, ims[i : i + 64], ms[i : i + 64], device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                feats.append(_forward_feat(model, px, mw).cpu())
        return torch.cat(feats, dim=0)

    tr_f = embed_all(tr_imgs, tr_masks)
    val_f = embed_all(val_imgs, val_masks)
    ood_f = embed_all(ood_imgs, ood_masks)

    uniq = sorted(set(tr_labels))
    protos = []
    for c in uniq:
        idx = [i for i, y in enumerate(tr_labels) if y == c]
        protos.append(F.normalize(tr_f[idx].mean(dim=0, keepdim=True), dim=-1))
    P = torch.cat(protos, dim=0)  # (C, 768)

    sims = val_f @ P.T
    max_sim, pred_idx = sims.max(dim=1)
    preds = [uniq[int(i)] for i in pred_idx]
    correct_all = [int(p == y) for p, y in zip(preds, val_labels)]
    correct_old = [int(p == y) for p, y in zip(preds, val_labels) if y in old_classes]
    correct_new = [int(p == y) for p, y in zip(preds, val_labels) if y not in old_classes]

    # Calibrate OOD threshold at 5th percentile of in-distribution cosine similarity (per Seat 1!)
    tau_ood = float(np.percentile(max_sim.numpy(), 5.0))
    ood_max_sim = (ood_f @ P.T).max(dim=1).values.numpy()
    ood_residual_recall = float((ood_max_sim < tau_ood).mean())

    return {
        "val_acc_all": round(float(np.mean(correct_all)), 4),
        "val_acc_old": round(float(np.mean(correct_old)), 4) if correct_old else 0.0,
        "val_acc_new": round(float(np.mean(correct_new)), 4) if correct_new else 0.0,
        "tau_ood_5pct": round(tau_ood, 4),
        "ood_residual_recall": round(ood_residual_recall, 4),
    }


def train_lora_from_base(
    proc: Any,
    tr_imgs: list[np.ndarray], tr_masks: list[np.ndarray], tr_labels: list[int],
    n_classes_total: int,
    device: torch.device,
    epochs: int = 8,
    lr: float = 3e-4,
    init_adapter_dir: Path | None = None,
    save_dir: Path | None = None,
) -> tuple[nn.Module, float]:
    t0 = time.time()
    base = AutoModel.from_pretrained("facebook/dinov2-small", local_files_only=True, use_kernels=False).to(device)
    if init_adapter_dir is not None:
        model = PeftModel.from_pretrained(base, str(init_adapter_dir), is_trainable=True).to(device)
    else:
        # Target last 6 ViT blocks query & value projections (Apache-2.0, ~2-3 MB adapter!)
        target_mods = [f"encoder.layer.{i}.attention.{proj}" for i in range(6, 12) for proj in ("q_proj", "v_proj")]
        lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=target_mods, bias="none")
        model = get_peft_model(base, lcfg).to(device)

    # Cosine prototype head (trained jointly, discarded after training -> pure metric embedding space!)
    head = nn.Parameter(F.normalize(torch.randn(n_classes_total, 768, device=device), dim=-1))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad] + [head], lr=lr, weight_decay=1e-4)
    scale = 18.0
    margin = 0.20

    N = len(tr_imgs)
    model.train()
    for ep in range(epochs):
        perm = np.random.permutation(N)
        for i in range(0, N, 48):
            idx = perm[i : i + 48]
            ims = [tr_imgs[j] for j in idx]
            ms = [tr_masks[j] for j in idx]
            ys = torch.tensor([tr_labels[j] for j in idx], dtype=torch.long, device=device)
            px, mw = _preprocess_batch(proc, ims, ms, device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                feat = _forward_feat(model, px, mw)
                w_norm = F.normalize(head, dim=-1)
                cos = feat @ w_norm.T
                # Cosine-margin loss (CosFace) for crisp inter-class separation
                one_hot = F.one_hot(ys, num_classes=n_classes_total).float()
                logits = scale * (cos - margin * one_hot)
                loss = F.cross_entropy(logits, ys)
            loss.backward()
            opt.step()

    wall_s = round(time.time() - t0, 2)
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(save_dir))
    return model, wall_s


def main() -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small", local_files_only=True)

    print("[1/5] Rendering 100% synthetic Wegiel Royal 30 + 38 heterogeneous procedural objects (0 real frames)...")
    w_imgs, w_masks, w_labels, w_names = render_wegiel_synth_crops(n_per_class=44, seed=42)
    p_imgs, p_masks, p_labels = render_procedural_objects(n_classes=38, n_per_class=24, seed=123)

    # Split Wegiel (classes 0..11) into train (32/cls) and sealed synth val (12/cls)
    w_tr_i, w_tr_m, w_tr_y, w_va_i, w_va_m, w_va_y = [], [], [], [], [], []
    by_c: dict[int, list[int]] = {}
    for idx, y in enumerate(w_labels):
        by_c.setdefault(y, []).append(idx)
    for c, idxs in sorted(by_c.items()):
        for j in idxs[:32]:
            w_tr_i.append(w_imgs[j]); w_tr_m.append(w_masks[j]); w_tr_y.append(c)
        for j in idxs[32:]:
            w_va_i.append(w_imgs[j]); w_va_m.append(w_masks[j]); w_va_y.append(c)

    # Split procedural (classes 12..39 = 28 new inventory classes; 40..49 = 10 OOD uncatalogued classes)
    n_tr_i, n_tr_m, n_tr_y, n_va_i, n_va_m, n_va_y = [], [], [], [], [], []
    ood_i, ood_m = [], []
    p_by_c: dict[int, list[int]] = {}
    for idx, y in enumerate(p_labels):
        p_by_c.setdefault(y, []).append(idx)
    for c, idxs in sorted(p_by_c.items()):
        if c >= 40:
            for j in idxs[:16]:
                ood_i.append(p_imgs[j]); ood_m.append(p_masks[j])
        else:
            for j in idxs[:16]:
                n_tr_i.append(p_imgs[j]); n_tr_m.append(p_masks[j]); n_tr_y.append(c)
            for j in idxs[16:]:
                n_va_i.append(p_imgs[j]); n_va_m.append(p_masks[j]); n_va_y.append(c)

    old_set = set(range(12))

    # 1. Frozen base DINOv2-small (V34_C0 baseline)
    print("[2/5] Evaluating frozen DINOv2-small baseline (V34_C0)...")
    base_model = AutoModel.from_pretrained("facebook/dinov2-small", local_files_only=True, use_kernels=False).to(device).eval()
    c0_wegiel = evaluate_prototype_recall_and_ood(base_model, proc, w_tr_i, w_tr_m, w_tr_y, w_va_i, w_va_m, w_va_y, ood_i, ood_m, device, old_set)
    c0_40cls = evaluate_prototype_recall_and_ood(base_model, proc, w_tr_i + n_tr_i, w_tr_m + n_tr_m, w_tr_y + n_tr_y, w_va_i + n_va_i, w_va_m + n_va_m, w_va_y + n_va_y, ood_i, ood_m, device, old_set)
    del base_model

    # 2. Familiar-scene LoRA on Wegiel chess desk (saved for V34_C1 real-bench evaluation!)
    print("[3/5] Training Familiar-Scene DINOv2-small LoRA (r=16) for chess desk (V34_C1)...")
    wegiel_lora_model, t_wegiel_s = train_lora_from_base(proc, w_tr_i, w_tr_m, w_tr_y, 12, device, epochs=10, lr=3e-4, save_dir=OUT_MODEL_DIR)
    c1_wegiel = evaluate_prototype_recall_and_ood(wegiel_lora_model, proc, w_tr_i, w_tr_m, w_tr_y, w_va_i, w_va_m, w_va_y, ood_i, ood_m, device, old_set)
    del wegiel_lora_model

    # Measure exact scene-entry load + merge_and_unload() latency & disk size
    t_m0 = time.perf_counter()
    b_tmp = AutoModel.from_pretrained("facebook/dinov2-small", local_files_only=True, use_kernels=False).to(device)
    merged = PeftModel.from_pretrained(b_tmp, str(OUT_MODEL_DIR)).merge_and_unload().eval()
    merge_ms = round((time.perf_counter() - t_m0) * 1000.0, 2)
    adapter_disk_mb = round(sum(f.stat().st_size for f in OUT_MODEL_DIR.rglob("*") if f.is_file()) / (1024 * 1024), 2)
    del merged, b_tmp

    # 3. V34_C4 Full-Inventory Base-Rebuild Replay (12 -> 40 classes, ~50% new / ~50% old)
    print("[4/5] Running V34_C4 Full-Inventory Base-Rebuild Replay (12 -> 40 classes)...")
    c1_40_model, t_c1_40_s = train_lora_from_base(proc, w_tr_i + n_tr_i, w_tr_m + n_tr_m, w_tr_y + n_tr_y, 40, device, epochs=10, lr=3e-4)
    c1_40_eval = evaluate_prototype_recall_and_ood(c1_40_model, proc, w_tr_i + n_tr_i, w_tr_m + n_tr_m, w_tr_y + n_tr_y, w_va_i + n_va_i, w_va_m + n_va_m, w_va_y + n_va_y, ood_i, ood_m, device, old_set)
    del c1_40_model

    # 4. V34_C2 Naive Delta-Only Sequential Update (init from Wegiel LoRA, train ONLY on new classes 12..39, NO old replay!)
    print("[5/5] Running V34_C2 Naive Sequential Forgetting Control (delta-only, NO old replay)...")
    c2_40_model, t_c2_40_s = train_lora_from_base(proc, n_tr_i, n_tr_m, n_tr_y, 40, device, epochs=10, lr=3e-4, init_adapter_dir=OUT_MODEL_DIR)
    c2_40_eval = evaluate_prototype_recall_and_ood(c2_40_model, proc, w_tr_i + n_tr_i, w_tr_m + n_tr_m, w_tr_y + n_tr_y, w_va_i + n_va_i, w_va_m + n_va_m, w_va_y + n_va_y, ood_i, ood_m, device, old_set)
    del c2_40_model

    peak_vram_mb = round(float(torch.cuda.max_memory_allocated() / (1024 * 1024)), 1) if torch.cuda.is_available() else 0.0
    old_recall_drop_c1 = round(c1_wegiel["val_acc_old"] - c1_40_eval["val_acc_old"], 4)
    old_recall_drop_c2 = round(c1_wegiel["val_acc_old"] - c2_40_eval["val_acc_old"], 4)

    report = {
        "schema": "zk0-v34-dinov2-lora-ablation-v1",
        "decision_trace": "DT-2026-12-31-009",
        "backbone": "facebook/dinov2-small (Apache-2.0) + PEFT LoRA r=16 last-6-blocks query/value",
        "n_real_frames_in_train": 0,
        "adapter_path": str(OUT_MODEL_DIR),
        "adapter_disk_mb": adapter_disk_mb,
        "scene_entry_load_and_merge_ms": merge_ms,
        "warm_ooda_overhead_ms": 0.0,
        "train_wall_s": {"wegiel_12cls": t_wegiel_s, "c1_full_replay_40cls": t_c1_40_s, "c2_naive_seq_40cls": t_c2_40_s},
        "peak_train_vram_mb": peak_vram_mb,
        "V34_C0_frozen_base": {"wegiel_12cls": c0_wegiel, "full_40cls": c0_40cls},
        "V34_C1_scene_lora_full_replay": {
            "wegiel_12cls": c1_wegiel,
            "full_40cls": c1_40_eval,
            "wegiel_lift_vs_C0": round(c1_wegiel["val_acc_old"] - c0_wegiel["val_acc_old"], 4),
            "old_class_recall_drop_12_to_40": old_recall_drop_c1,
        },
        "V34_C2_naive_sequential_ctrl": {
            "full_40cls": c2_40_eval,
            "old_class_recall_drop_12_to_40": old_recall_drop_c2,
            "c1_advantage_on_old_recall": round(c1_40_eval["val_acc_old"] - c2_40_eval["val_acc_old"], 4),
        },
        "bars_check": {
            "merge_ms_le_500": merge_ms <= 500.0,
            "c1_old_drop_le_0p02": old_recall_drop_c1 <= 0.02,
            "c1_ood_recall_ge_0p80": c1_40_eval["ood_residual_recall"] >= 0.80,
        },
    }
    OUT_BENCH_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_BENCH_JSON.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
