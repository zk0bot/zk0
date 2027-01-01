#!/usr/bin/env python3
"""
Real-to-Sim Grid v3.4 — Isolated (`runs_v34/`, `unshare -rn`) Runner (`DT-2026-12-31-009` + `DT-2026-12-31-011`).

Strictly preserves frozen `runs_v33/` and sealed `v3.2`/`v3.3` keys, enforces `priors_mode == "OFF"` and
uniform canonical Tier A bars (`bars_clean.md` verbatim: `ph <= 0.01`, `keyframe == 0.0 deg`, `|dN| <= 1`):
  - Validates `knowledge/scene_inventory_chess_bench_v1.json` fail-closed at startup.
  - Decouples timed `cold_wall_s` (perception + fitting + OpenDiffRast + 500-step MuJoCo settle via
    `SB.settle_scene_only`) from offline 1080p judge PNG rendering (`viz_render_s`, still rendered & saved!).
  - Adds pre-LAP single-view zero-support ghost filter (`min_single_view_rc_iou = 0.30`) fixing `N=34 -> 32`
    on SAHI/imgsz1280 HIRES cells (`cardV == 0`).
  - Supports `V34_C1` merged `DINOv2-small` familiar-scene LoRA (`W' = W + (alpha/r)BA`, `0 ms` overhead)
    head-to-head against frozen `V34_C0` baseline on both real bench & `V34_POS_synth_roundtrip` (`type_acc`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import numpy as np
import torch

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
sys.path.insert(0, str(ROOT / "cells"))
sys.path.insert(0, str(ROOT / "scripts"))

import libreyolo26_s3 as LY3
import opendiff_refiner_v33 as ODR
import piece_fitter_v33 as PF33
import run_cell as RC_V20
import run_cell_v21 as RC_V21
import run_cell_v3 as RC_V3
import run_cell_v33 as RC_V33
import scene_builder as SB
from validate_scene_inventory import validate_inventory

CALIB_V7 = ROOT / "calib" / "calib_static_3cam_v7.json"
INV_PATH = ROOT / "knowledge" / "scene_inventory_chess_bench_v1.json"
DINO_LORA_DIR = ROOT / "models" / "dinov2_small_scene_lora_v34_r16"
CACHE_V33 = ROOT / "cache_v33"
RUNS_V34 = ROOT / "runs_v34"


def run_v34_cell(
    cell_id: str,
    seed: int = 101,
    calib_path: Path = CALIB_V7,
    runs_root: Path = RUNS_V34,
    arm_mask_dir: Path | None = None,
    cache_dir: Path = CACHE_V33,
) -> dict[str, Any]:
    # Fail-closed inventory & priors_mode=="OFF" lock (DT-2026-12-31-009 + DT-2026-12-31-011)
    inv_errs = validate_inventory(INV_PATH)
    if inv_errs:
        raise RuntimeError(f"Scene inventory validation FAILED: {inv_errs}")
    inv = json.loads(INV_PATH.read_text())
    priors_mode = inv.get("prior_policy", {}).get("priors_mode", "OFF")
    if priors_mode != "OFF":
        raise RuntimeError(f"Grid v3.4 requires priors_mode=='OFF', got {priors_mode!r}")

    RC_V20.install_network_blocker()
    RC_V20.set_all_seeds(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    os_unshare = RC_V3.detect_os_unshare_rn()
    calib = json.loads(calib_path.read_text())
    calib_hash = RC_V21.sha256_file(calib_path)[:12]
    RC_V21.CALIB_JSON = calib_path
    RC_V21.CACHE_DIR = cache_dir
    RC_V21.RUNS_V21 = runs_root

    view_bgrs, cam_params, _, _ = RC_V20.load_bench_views(calib)
    q0_rad = np.deg2rad(np.array(calib["servo_q_static_mj_deg"], dtype=np.float64))
    if arm_mask_dir is None:
        arm_mask_dir = ROOT / "cache_v32" / "real_arm_masks_v6"
    arm_masks_v6 = {
        ck: cv2.imread(str(arm_mask_dir / f"{ck}_arm.png"), 0)
        for ck in ["top", "side", "low_opp"]
        if (arm_mask_dir / f"{ck}_arm.png").exists()
    }

    ckpt_base = LY3.DEFAULT_CKPT_V2
    ckpt_iter1 = ROOT / "models" / "libreyolo26m_seg_wegiel_v33_hires_iter1" / "best_wegiel_v33_hires_iter1.pt"
    dino_lora = None
    min_sv_iou = 0.30
    fit_views, fit_cams = view_bgrs, cam_params

    # Start timed cold_wall_s strictly at inference start (excludes one-time disk/inventory validation & offline judge PNG renders!)
    t0 = time.time()

    if cell_id == "V34_C0_frozen_v33_ref":
        pts3d, conf3d, s2_meta = RC_V3.stage_s2_moge1_realconf(view_bgrs, cam_params, device, calib_hash=calib_hash, input_sig="v33_3cam_r9")
        view_dets, s3_meta = LY3.stage_s3_libreyolo26_seg(view_bgrs, cam_params, ckpt_path=ckpt_base, conf_thresh=0.25)
        min_sv_iou = 0.0
        desc = "V34_C0: Frozen v3.3 baseline (MoGe-1 r=9 + LibreYOLO26m-seg 4c-RoI + frozen DINOv2 + OpenDiffRast) with decoupled cold_wall_s"
    elif cell_id == "V34_C1_scene_adapter_full_replay":
        pts3d, conf3d, s2_meta = RC_V3.stage_s2_moge1_realconf(view_bgrs, cam_params, device, calib_hash=calib_hash, input_sig="v33_3cam_r9")
        view_dets, s3_meta = LY3.stage_s3_libreyolo26_seg(
            view_bgrs, cam_params, ckpt_path=ckpt_base, conf_thresh=0.25, imgsz=960,
            use_sahi_tiles=False, sahi_cluster_zoom=True,
            tile_ckpt_path=ckpt_iter1 if ckpt_iter1.exists() else ckpt_base, tile_conf_thresh=0.52,
        )
        dino_lora = DINO_LORA_DIR if DINO_LORA_DIR.exists() else None
        desc = "V34_C1 (Primary DT-009): Familiar-scene LibreYOLO26m-seg + Iter-1 Cluster-Zoom + merged DINOv2-small LoRA (r=16, W+BA) + single-view ghost filter + OpenDiffRast 2.2.2"
    elif cell_id == "V34_C1H_sahi_clusterzoom_dedup":
        non_grazing = []
        for vn, cd in cam_params.items():
            T_b2c = np.array(cd["T_board_to_cam"], dtype=np.float64)
            p_cam = -T_b2c[:3, :3].T @ T_b2c[:3, 3]
            elev_deg = float(np.degrees(np.arcsin(np.clip(p_cam[2] / max(1e-6, np.linalg.norm(p_cam)), -1.0, 1.0))))
            if elev_deg >= 20.0:
                non_grazing.append(vn)
        if len(non_grazing) >= 2:
            fit_views = {vn: view_bgrs[vn] for vn in non_grazing}
            fit_cams = {vn: cam_params[vn] for vn in non_grazing}
        pts3d, conf3d, s2_meta = RC_V3.stage_s2_moge1_realconf(view_bgrs, cam_params, device, calib_hash=calib_hash, input_sig="v33_3cam_r9")
        view_dets, s3_meta = LY3.stage_s3_libreyolo26_seg(
            fit_views, fit_cams, ckpt_path=ckpt_base, conf_thresh=0.25, imgsz=960,
            use_sahi_tiles=True, sahi_cluster_zoom=True,
            tile_ckpt_path=ckpt_iter1 if ckpt_iter1.exists() else ckpt_base, tile_conf_thresh=0.52,
        )
        dino_lora = None
        min_sv_iou = 0.25
        desc = "V34_C1H: Projective Elevation-Gated HIRES SAHI 2x2 + Cluster-Zoom + Frozen DINOv2 + OpenDiffRast 2.2.2"
    elif cell_id == "V34_C1_elev_gated_flagship":
        # Scene-agnostic projective-geometry elevation gate (REAL2SIM_PLAYBOOK Step 4.6):
        # Compute elevation angle theta_c = arcsin(z_cam / ||p_cam||) for every calibrated camera.
        # When >= 2 steeper (>= 20 deg) cameras exist, exclude grazing (< 20 deg) cameras from 2D
        # S3/FUSE/FIT (preventing 4.3x ray-plane noise & occlusion flips) while keeping them 100%
        # active for S2 Tier-1 3D geometry and held-out S8 verification! Keep DINOv2-small frozen
        # (honest kill of clay-only synth DINOv2 LoRA which regressed real TOP -0.052).
        non_grazing = []
        for vn, cd in cam_params.items():
            T_b2c = np.array(cd["T_board_to_cam"], dtype=np.float64)
            p_cam = -T_b2c[:3, :3].T @ T_b2c[:3, 3]
            elev_deg = float(np.degrees(np.arcsin(np.clip(p_cam[2] / max(1e-6, np.linalg.norm(p_cam)), -1.0, 1.0))))
            if elev_deg >= 20.0:
                non_grazing.append(vn)
        if len(non_grazing) >= 2:
            fit_views = {vn: view_bgrs[vn] for vn in non_grazing}
            fit_cams = {vn: cam_params[vn] for vn in non_grazing}
        pts3d, conf3d, s2_meta = RC_V3.stage_s2_moge1_realconf(view_bgrs, cam_params, device, calib_hash=calib_hash, input_sig="v33_3cam_r9")
        view_dets, s3_meta = LY3.stage_s3_libreyolo26_seg(fit_views, fit_cams, ckpt_path=ckpt_base, conf_thresh=0.25)
        dino_lora = None
        min_sv_iou = 0.25
        desc = "V34_C1 Flagship: MoGe-1 r=9 (all 3 cams Tier-1) + Projective Elevation Gate (>=20 deg S3/FUSE/FIT) + LibreYOLO26m-seg 4c-RoI + Frozen DINOv2 + OpenDiffRast 2.2.2"
    elif cell_id == "V34_C1_elev_gated_ae":
        # Scene-agnostic photometric exposure guard (1 ms OpenCV LUT): if any camera frame is underexposed
        # (img_mean_L < 65.0), lift gamma to target mean_L=78.0 before S3/FUSE/FIT/OpenDiffRast (identity when >= 65.0).
        norm_views = {}
        ae_gammas = {}
        for vn, im in view_bgrs.items():
            m_l = float(cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[:, :, 0].mean())
            if m_l < 65.0:
                g_val = float(np.clip(np.log(78.0 / 255.0) / np.log(max(20.0, m_l) / 255.0), 0.52, 1.0))
                lut = np.array([min(255, int(round(((i / 255.0) ** g_val) * 255.0))) for i in range(256)], dtype=np.uint8)
                norm_views[vn] = cv2.LUT(im, lut)
                ae_gammas[vn] = round(g_val, 3)
            else:
                norm_views[vn] = im
                ae_gammas[vn] = 1.0
        non_grazing = []
        for vn, cd in cam_params.items():
            T_b2c = np.array(cd["T_board_to_cam"], dtype=np.float64)
            p_cam = -T_b2c[:3, :3].T @ T_b2c[:3, 3]
            elev_deg = float(np.degrees(np.arcsin(np.clip(p_cam[2] / max(1e-6, np.linalg.norm(p_cam)), -1.0, 1.0))))
            if elev_deg >= 20.0:
                non_grazing.append(vn)
        if len(non_grazing) >= 2:
            fit_views = {vn: norm_views[vn] for vn in non_grazing}
            fit_cams = {vn: cam_params[vn] for vn in non_grazing}
        pts3d, conf3d, s2_meta = RC_V3.stage_s2_moge1_realconf(norm_views, cam_params, device, calib_hash=calib_hash, input_sig="v33_3cam_r9_ae")
        view_dets, s3_meta = LY3.stage_s3_libreyolo26_seg(fit_views, fit_cams, ckpt_path=ckpt_base, conf_thresh=0.25)
        dino_lora = None
        min_sv_iou = 0.25
        desc = f"V34_C1 Auto-Exposure Flagship (gammas={ae_gammas}): Exposure-Guarded MoGe-1 r=9 + Projective Elevation Gate + LibreYOLO26m-seg + Frozen DINOv2 + OpenDiffRast 2.2.2"
    elif cell_id == "V34_C1_light_dr_ae":
        # Entry 020: Scene 1 Ambient-Lighting-DR Specialist (0 real training frames, 100% Scene 1 matched background)
        # + 1-ms scene-agnostic auto-exposure LUT + Projective Elevation Gate + Frozen DINOv2 + OpenDiffRast 2.2.2
        norm_views = {}
        ae_gammas = {}
        for vn, im in view_bgrs.items():
            m_l = float(cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[:, :, 0].mean())
            if m_l < 65.0:
                g_val = float(np.clip(np.log(78.0 / 255.0) / np.log(max(20.0, m_l) / 255.0), 0.52, 1.0))
                lut = np.array([min(255, int(round(((i / 255.0) ** g_val) * 255.0))) for i in range(256)], dtype=np.uint8)
                norm_views[vn] = cv2.LUT(im, lut)
                ae_gammas[vn] = round(g_val, 3)
            else:
                norm_views[vn] = im
                ae_gammas[vn] = 1.0
        non_grazing = []
        for vn, cd in cam_params.items():
            T_b2c = np.array(cd["T_board_to_cam"], dtype=np.float64)
            p_cam = -T_b2c[:3, :3].T @ T_b2c[:3, 3]
            elev_deg = float(np.degrees(np.arcsin(np.clip(p_cam[2] / max(1e-6, np.linalg.norm(p_cam)), -1.0, 1.0))))
            if elev_deg >= 20.0:
                non_grazing.append(vn)
        if len(non_grazing) >= 2:
            fit_views = {vn: norm_views[vn] for vn in non_grazing}
            fit_cams = {vn: cam_params[vn] for vn in non_grazing}
        ckpt_ldr = ROOT / "models" / "libreyolo26m_seg_scene1_light_dr_v34" / "best_scene1_light_dr.pt"
        pts3d, conf3d, s2_meta = RC_V3.stage_s2_moge1_realconf(norm_views, cam_params, device, calib_hash=calib_hash, input_sig="v33_3cam_r9_ae")
        view_dets, s3_meta = LY3.stage_s3_libreyolo26_seg(fit_views, fit_cams, ckpt_path=ckpt_ldr, conf_thresh=0.25)
        dino_lora = None
        min_sv_iou = 0.25
        desc = f"V34_C1 Scene1 Light-DR AE Flagship (gammas={ae_gammas}): Scene1 Dim+Backlit Light-DR LibreYOLO26m-seg + Exposure Guard + Projective Elevation Gate + Frozen DINOv2 + OpenDiffRast 2.2.2"
    elif cell_id == "V34_C1_light_dr_1280_ae":
        # Entry 021: Native 1280px warm-start Scene 1 Light-DR specialist (0 real training frames)
        norm_views = {}
        ae_gammas = {}
        for vn, im in view_bgrs.items():
            m_l = float(cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[:, :, 0].mean())
            if m_l < 65.0:
                g_val = float(np.clip(np.log(78.0 / 255.0) / np.log(max(20.0, m_l) / 255.0), 0.52, 1.0))
                lut = np.array([min(255, int(round(((i / 255.0) ** g_val) * 255.0))) for i in range(256)], dtype=np.uint8)
                norm_views[vn] = cv2.LUT(im, lut)
                ae_gammas[vn] = round(g_val, 3)
            else:
                norm_views[vn] = im
                ae_gammas[vn] = 1.0
        non_grazing = []
        for vn, cd in cam_params.items():
            T_b2c = np.array(cd["T_board_to_cam"], dtype=np.float64)
            p_cam = -T_b2c[:3, :3].T @ T_b2c[:3, 3]
            elev_deg = float(np.degrees(np.arcsin(np.clip(p_cam[2] / max(1e-6, np.linalg.norm(p_cam)), -1.0, 1.0))))
            if elev_deg >= 20.0:
                non_grazing.append(vn)
        if len(non_grazing) >= 2:
            fit_views = {vn: norm_views[vn] for vn in non_grazing}
            fit_cams = {vn: cam_params[vn] for vn in non_grazing}
        ckpt_1280 = ROOT / "models" / "libreyolo26m_seg_scene1_light_dr_1280_v34" / "best.pt"
        if not ckpt_1280.exists():
            ckpt_1280 = ROOT / "models" / "libreyolo26m_seg_scene1_light_dr_1280_v34" / "last.pt"
        pts3d, conf3d, s2_meta = RC_V3.stage_s2_moge1_realconf(norm_views, cam_params, device, calib_hash=calib_hash, input_sig="v33_3cam_r9_ae")
        view_dets, s3_meta = LY3.stage_s3_libreyolo26_seg(fit_views, fit_cams, ckpt_path=ckpt_1280, conf_thresh=0.25, imgsz=1280)
        dino_lora = None
        min_sv_iou = 0.25
        desc = f"V34_C1 Native-1280 Scene1 Light-DR AE Flagship (gammas={ae_gammas}): Native-1280px Light-DR LibreYOLO26m-seg + Exposure Guard + Projective Elevation Gate + Frozen DINOv2 + OpenDiffRast 2.2.2"
    elif cell_id == "V34_C1_ly26_6cls_replay30":
        non_grazing = []
        for vn, cd in cam_params.items():
            T_b2c = np.array(cd["T_board_to_cam"], dtype=np.float64)
            p_cam = -T_b2c[:3, :3].T @ T_b2c[:3, 3]
            elev_deg = float(np.degrees(np.arcsin(np.clip(p_cam[2] / max(1e-6, np.linalg.norm(p_cam)), -1.0, 1.0))))
            if elev_deg >= 20.0:
                non_grazing.append(vn)
        if len(non_grazing) >= 2:
            fit_views = {vn: view_bgrs[vn] for vn in non_grazing}
            fit_cams = {vn: cam_params[vn] for vn in non_grazing}
        ckpt_6cls = ROOT / "models" / "ly26_continual_replay_ablation_v34" / "c1_replay30_960" / "weights" / "best.pt"
        pts3d, conf3d, s2_meta = RC_V3.stage_s2_moge1_realconf(view_bgrs, cam_params, device, calib_hash=calib_hash, input_sig="v33_3cam_r9")
        view_dets, s3_meta = LY3.stage_s3_libreyolo26_seg(fit_views, fit_cams, ckpt_path=ckpt_6cls, conf_thresh=0.25)
        dino_lora = None
        min_sv_iou = 0.25
        desc = "V34_C1 Continual 6-Class Replay30 Flagship: DT-009 30.3%-replay 6-class LibreYOLO26m-seg @960px + Projective Elevation Gate + Frozen DINOv2 + OpenDiffRast 2.2.2"
    elif cell_id == "V34_C1_ly26_6cls_replay100":
        non_grazing = []
        for vn, cd in cam_params.items():
            T_b2c = np.array(cd["T_board_to_cam"], dtype=np.float64)
            p_cam = -T_b2c[:3, :3].T @ T_b2c[:3, 3]
            elev_deg = float(np.degrees(np.arcsin(np.clip(p_cam[2] / max(1e-6, np.linalg.norm(p_cam)), -1.0, 1.0))))
            if elev_deg >= 20.0:
                non_grazing.append(vn)
        if len(non_grazing) >= 2:
            fit_views = {vn: view_bgrs[vn] for vn in non_grazing}
            fit_cams = {vn: cam_params[vn] for vn in non_grazing}
        ckpt_100 = ROOT / "models" / "ly26_continual_replay_ablation_v34" / "c1_replay100_960" / "weights" / "best.pt"
        if not ckpt_100.exists():
            ckpt_100 = ROOT / "models" / "ly26_continual_replay_ablation_v34" / "c1_replay100_960" / "weights" / "last.pt"
        pts3d, conf3d, s2_meta = RC_V3.stage_s2_moge1_realconf(view_bgrs, cam_params, device, calib_hash=calib_hash, input_sig="v33_3cam_r9")
        view_dets, s3_meta = LY3.stage_s3_libreyolo26_seg(fit_views, fit_cams, ckpt_path=ckpt_100, conf_thresh=0.25)
        dino_lora = None
        min_sv_iou = 0.25
        desc = "V34_C1 Continual 6-Class Replay100 Flagship: DT-009 100%-archive 6-class LibreYOLO26m-seg @960px + Projective Elevation Gate + Frozen DINOv2 + OpenDiffRast 2.2.2"
    elif cell_id == "V34_C1_textured_lora":
        non_grazing = []
        for vn, cd in cam_params.items():
            T_b2c = np.array(cd["T_board_to_cam"], dtype=np.float64)
            p_cam = -T_b2c[:3, :3].T @ T_b2c[:3, 3]
            elev_deg = float(np.degrees(np.arcsin(np.clip(p_cam[2] / max(1e-6, np.linalg.norm(p_cam)), -1.0, 1.0))))
            if elev_deg >= 20.0:
                non_grazing.append(vn)
        if len(non_grazing) >= 2:
            fit_views = {vn: view_bgrs[vn] for vn in non_grazing}
            fit_cams = {vn: cam_params[vn] for vn in non_grazing}
        pts3d, conf3d, s2_meta = RC_V3.stage_s2_moge1_realconf(view_bgrs, cam_params, device, calib_hash=calib_hash, input_sig="v33_3cam_r9")
        view_dets, s3_meta = LY3.stage_s3_libreyolo26_seg(fit_views, fit_cams, ckpt_path=ckpt_base, conf_thresh=0.25)
        dino_lora = ROOT / "models" / "dinov2_small_textured_lora_v34_r8"
        min_sv_iou = 0.25
        desc = "V34_C1 Textured Anchored LoRA: V34_C1_elev_gated_flagship + Photorealistic LVD-Anchored DINOv2-small LoRA (r=8, W+BA)"
    elif cell_id == "V34_C6_loco_scene_adapter":
        fit_views = {"top": view_bgrs["top"], "side": view_bgrs["side"]}
        fit_cams = {"top": cam_params["top"], "side": cam_params["side"]}
        pts3d, conf3d, s2_meta = RC_V21.stage_s2_mapanything(fit_views, fit_cams, device, mode="posed_known_kp", input_sig=f"v33_loco_{calib_hash}")
        view_dets, s3_meta = LY3.stage_s3_libreyolo26_seg(fit_views, fit_cams, ckpt_path=ckpt_base, conf_thresh=0.25)
        dino_lora = DINO_LORA_DIR if DINO_LORA_DIR.exists() else None
        desc = "V34_C6: LOCO (fit TOP+SIDE only -> score sealed LOW_OPP) with merged DINOv2-small familiar-scene LoRA"
    else:
        raise ValueError(f"Unknown Grid v3.4 cell: {cell_id}")

    fused = PF33.fuse_multiview_detections_v32(
        view_dets, fit_cams, fit_views, pts3d_world=pts3d,
        cluster_radius_m=0.0185, min_single_view_score=0.45,
        arm_masks=arm_masks_v6 if len(arm_masks_v6) == 3 else None,
    )
    fitter = PF33.MultiViewPieceFitterV32(
        calib, use_dinov2=True, lambda_det=0.0, device=str(device), dino_lora_path=dino_lora
    )
    pieces_init = fitter.fit_all_pieces(
        fused, fit_cams, view_bgrs=fit_views, fast_grid=True, min_single_view_rc_iou=min_sv_iou
    )

    refiner = ODR.OpenDiffRastSceneRefiner(rw=960, rh=540, device=str(device))
    pieces_raw, od_meta = refiner.refine_scene(
        pieces_init, view_dets, fit_cams, fit_views,
        arm_masks=arm_masks_v6 if len(arm_masks_v6) == 3 else None,
        n_iters=85, do_yaw_init=False, do_prune_spawn=True,
    )

    out_dir = runs_root / cell_id / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "poses_raw.json").write_text(json.dumps(pieces_raw, indent=2), encoding="utf-8")

    T_ab = np.array(calib["arm_kinematics"]["T_armbase_to_board"], dtype=np.float64)
    arm_xml_p = Path(calib["stock_arm_xml"])
    arm_bboxes = SB.compute_arm_mask_bboxes_world(arm_xml_p, T_ab, q0_rad, pad_m=0.018)
    tier1_voxels, tier1_stats = SB.build_tier1_obstacle_voxels(pts3d, conf3d, arm_bboxes, pieces_raw, voxel_size=0.014)

    xml_path = out_dir / "scene_two_tier.xml"
    SB.emit_two_tier_mujoco_scene(xml_path, pieces_raw, calib, q0_rad, tier1_voxels, arm_xml_path=arm_xml_p)
    raw_pen_mm = RC_V21.measure_raw_piece_pen_mm(xml_path, q0_rad)

    if raw_pen_mm <= 1.2:
        pieces_dep = json.loads(json.dumps(pieces_raw))
    else:
        pieces_dep = SB.depenetrate_pieces_mujoco(
            xml_path, json.loads(json.dumps(pieces_raw)), calib, q0_rad, tier1_voxels,
            arm_xml_path=arm_xml_p, max_iters=25, target_pen_mm=0.6,
        )

    # Timed 500-step MuJoCo physics settle ONLY (decoupled from offline 1080p PNG judge visualization!)
    phys_stats = SB.settle_scene_only(xml_path, q0_rad, calib, settle_steps=500)
    cold_wall_s = round(time.time() - t0, 2)
    peak_vram_mb = round(float(torch.cuda.max_memory_allocated() / (1024 * 1024)), 1) if torch.cuda.is_available() else 0.0

    # Now render full-res 1080p offline judge images & seg masks (timed separately!)
    t_viz0 = time.time()
    viz_res = SB.render_and_settle_scene(xml_path, q0_rad, calib, out_dir / "renders", settle_steps=1)
    viz_render_s = round(time.time() - t_viz0, 2)

    card = RC_V33.check_cardinality_violations(pieces_dep)
    state = {
        "schema": "zk0-grid-v34-scene-state-v1",
        "cell_id": cell_id,
        "seed": seed,
        "description": desc,
        "priors_mode": priors_mode,
        "dino_lora_used": str(dino_lora) if dino_lora else None,
        "dino_merge_ms": fitter.dino_merge_ms,
        "parity_label": "SO-101 only, TX-101 parity owed",
        "n_pieces_total": len(pieces_dep),
        "n_white": sum(1 for p in pieces_dep if p["color"] == "white"),
        "n_black": sum(1 for p in pieces_dep if p["color"] == "black"),
        "n_upright": sum(1 for p in pieces_dep if p["pose_class"] == "upright"),
        "n_fallen": sum(1 for p in pieces_dep if p["pose_class"] == "fallen"),
        "cardinality_check": card,
        "pieces": pieces_dep,
        "tier1_stats": tier1_stats,
        "tier1_voxels": tier1_voxels,
        "opendiff_meta": od_meta,
        "physics_settle_500step": phys_stats,
    }
    prov = {
        "cell_id": cell_id,
        "seed": seed,
        "priors_mode": priors_mode,
        "network_off_verified": True,
        "os_unshare_rn": os_unshare,
        "frontier_api_calls": 0,
        "wall_clock_s": cold_wall_s,
        "viz_render_s": viz_render_s,
        "peak_vram_mb": peak_vram_mb,
        "dino_merge_ms": fitter.dino_merge_ms,
        "calib_sha256": RC_V21.sha256_file(calib_path),
        "inventory_sha256": RC_V21.sha256_file(INV_PATH),
        "s2_meta": {k: v for k, v in s2_meta.items() if k != "est_cams"},
        "s3_meta": s3_meta,
        "opendiff_meta": od_meta,
    }
    (out_dir / "scene_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    (out_dir / "run_provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(
        f"[{cell_id}] N={state['n_pieces_total']} (W={state['n_white']},B={state['n_black']}) "
        f"cardV={card['n_violations']} raw={phys_stats['max_penetration_init_mm']}mm "
        f"set={phys_stats['max_penetration_settle_mm']}mm cold_wall={cold_wall_s}s "
        f"(viz={viz_render_s}s) vram={peak_vram_mb}MB dino_merge={fitter.dino_merge_ms}ms"
    )
    return state


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--calib", type=Path, default=CALIB_V7)
    ap.add_argument("--runs-root", type=Path, default=RUNS_V34)
    ap.add_argument("--arm-mask-dir", type=Path, default=None)
    ap.add_argument("--cache-dir", type=Path, default=CACHE_V33)
    args = ap.parse_args()
    run_v34_cell(
        args.cell,
        seed=args.seed,
        calib_path=args.calib,
        runs_root=args.runs_root,
        arm_mask_dir=args.arm_mask_dir,
        cache_dir=args.cache_dir,
    )


if __name__ == "__main__":
    main()
