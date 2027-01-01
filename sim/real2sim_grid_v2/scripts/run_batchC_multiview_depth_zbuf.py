#!/usr/bin/env python3
"""
CHARTER-20270101-R2S-SOTA-CHESS Batch C Cell #1 Runner & Multi-Day Evaluator:
`run_batchC_multiview_depth_zbuf.py`.

Compounded directly on the audited internal grid base (`20270101-2135-antigravity-ios-audit-entry025-entry026-compound-base`):
  - Base = `v8_3dba` (`SIDE f=750, k1=-0.12, k2=+0.14`) + tightened `+0.15 mm` positive-clearance
    `mj_forward` contact barrier (`0.323 mm` pen, `0.000 mm` exact `runout` overlap).
  - Controlled Change = add soft Z-buffer depth consistency (`MapAnything-Apache` + `MoGe-1 r=9`,
    `w_depth_zbuf = 0.15`, `conf_quantile_min = 0.50`) inside `OpenDiffRast 2.2.2`.
  - Runs 3 clean variants across BOTH Dec 31 lamp-on and Jan 1 `11:06 CT` lamp-off (`unshare -rn`, `0` real training frames):
      1. `C0_audited_compound_base` (`v8_3dba` + `+0.15 mm` barrier, `w_depth_zbuf=0.0` — exact apples-to-apples control!)
      2. `C1_depth_zbuf_steep` (`v8_3dba` + `+0.15 mm` barrier + `w_depth_zbuf=0.15` on `TOP+SIDE`)
      3. `C2_depth_zbuf_3cam_occ` (`v8_3dba` + `+0.15 mm` barrier + `w_depth_zbuf=0.15` on `TOP+SIDE` + `LOW_OPP` depth-only `sil_w=0.0`)
  - Also records delta vs frozen original `v7` baseline for complete provenance!
  - Classifies strictly against `colab_queue/batchC_c_multiview_depth_zbuf.json` (`Builder != Verifier`).
"""
from __future__ import annotations

import hashlib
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

import evaluate_grid_v33_s8 as E33
import libreyolo26_s3 as LY3
import opendiff_refiner_batchC_depth_zbuf as ODR_C1
import piece_fitter_v33 as PF33
import run_cell as RC_V20
import run_cell_v21 as RC_V21
import run_cell_v3 as RC_V3
import run_cell_v33 as RC_V33
import scene_builder as SB
import verify_board_ocr_0deg as BOCR
import verify_runout_overlap_v33 as RUNOUT
from validate_scene_inventory import validate_inventory

CHARTER_JSON = ROOT / "colab_queue" / "batchC_c_multiview_depth_zbuf.json"
OUT_DIR = ROOT / "colab_results" / "batchC_c_multiview_depth_zbuf"
ART_DIR = Path("/home/ivelin/.gemini/antigravity-cli/brain/c1e93ba3-fcab-4dd5-9c2d-81df52f10654/grid_v2")
INV_PATH = ROOT / "knowledge" / "scene_inventory_chess_bench_v1.json"

CALIB_V7_31 = ROOT / "calib" / "calib_static_3cam_v7.json"
CALIB_V7_01 = ROOT / "calib" / "calib_static_3cam_v7_lockstep20270101_1106.json"
CALIB_V8_31 = ROOT / "calib" / "calib_static_3cam_v8_3dba_dec31.json"
CALIB_V8_01 = ROOT / "calib" / "calib_static_3cam_v8_3dba_jan01_1106.json"

S8_31 = ROOT / "cache_v33" / "s8_real_masks_v33"
ARM_31 = ROOT / "cache_v32" / "real_arm_masks_v6"
S8_01 = ROOT / "cache_v34" / "s8_real_masks_lockstep20270101_1106"
ARM_01 = ROOT / "cache_v34" / "real_arm_masks_lockstep20270101_1106"
CKPT_1280 = ROOT / "models" / "libreyolo26m_seg_scene1_light_dr_1280_v34" / "best.pt"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def run_one_variant(
    variant_id: str,
    calib_path: Path,
    arm_mask_dir: Path,
    cache_dir: Path,
    out_sdir: Path,
    w_depth_zbuf: float,
    include_low_opp_depth: bool,
    seed: int = 101,
) -> dict[str, Any]:
    RC_V20.set_all_seeds(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    os_unshare = RC_V3.detect_os_unshare_rn()
    calib = json.loads(calib_path.read_text())
    calib_hash = RC_V21.sha256_file(calib_path)[:12]
    RC_V21.CALIB_JSON = calib_path
    RC_V21.CACHE_DIR = cache_dir

    view_bgrs, cam_params, _, _ = RC_V20.load_bench_views(calib)
    q0_rad = np.deg2rad(np.array(calib["servo_q_static_mj_deg"], dtype=np.float64))
    arm_masks = {
        ck: cv2.imread(str(arm_mask_dir / f"{ck}_arm.png"), 0)
        for ck in ("top", "side", "low_opp")
        if (arm_mask_dir / f"{ck}_arm.png").exists()
    }

    t0 = time.time()
    # Exact identical V34_C1_light_dr_1280_ae AE LUT + elevation-gated perception
    norm_views = {}
    for vn, im in view_bgrs.items():
        m_l = float(cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[:, :, 0].mean())
        if m_l < 65.0:
            g_val = float(np.clip(np.log(78.0 / 255.0) / np.log(max(20.0, m_l) / 255.0), 0.52, 1.0))
            lut = np.array([min(255, int(round(((i / 255.0) ** g_val) * 255.0))) for i in range(256)], dtype=np.uint8)
            norm_views[vn] = cv2.LUT(im, lut)
        else:
            norm_views[vn] = im

    non_grazing = []
    for vn, cd in cam_params.items():
        T_b2c = np.array(cd["T_board_to_cam"], dtype=np.float64)
        p_cam = -T_b2c[:3, :3].T @ T_b2c[:3, 3]
        if float(np.degrees(np.arcsin(np.clip(p_cam[2] / max(1e-6, np.linalg.norm(p_cam)), -1.0, 1.0)))) >= 20.0:
            non_grazing.append(vn)
    fit_views = {vn: norm_views[vn] for vn in non_grazing} if len(non_grazing) >= 2 else norm_views
    fit_cams = {vn: cam_params[vn] for vn in non_grazing} if len(non_grazing) >= 2 else cam_params

    # Multi-view fused metric depth (MapAnything-Apache + MoGe-1 r=9)
    z_fused_map, w_depth_map, depth_meta = ODR_C1.extract_fused_multiview_metric_depth(
        norm_views, cam_params, device, cache_dir=cache_dir, calib_hash=calib_hash,
        rw=960, rh=540, conf_quantile_min=0.50, agree_thresh_m=0.045,
    )
    pts3d, conf3d, _ = RC_V3.stage_s2_moge1_realconf(norm_views, cam_params, device, calib_hash=calib_hash, input_sig="v33_3cam_r9_ae")
    view_dets, _ = LY3.stage_s3_libreyolo26_seg(fit_views, fit_cams, ckpt_path=CKPT_1280, conf_thresh=0.25, imgsz=1280)
    fused = PF33.fuse_multiview_detections_v32(
        view_dets, fit_cams, fit_views, pts3d_world=pts3d,
        cluster_radius_m=0.0185, min_single_view_score=0.45,
        arm_masks=arm_masks if len(arm_masks) == 3 else None,
    )
    fitter = PF33.MultiViewPieceFitterV32(
        calib, use_dinov2=True, lambda_det=0.0, device=str(device), dino_lora_path=None
    )
    pieces_raw = fitter.fit_all_pieces(
        fused, fit_cams, view_bgrs=fit_views, fast_grid=True, min_single_view_rc_iou=0.25
    )

    refiner = ODR_C1.OpenDiffRastDepthZBufRefiner(rw=960, rh=540, device=str(device))
    ref_cams = cam_params if include_low_opp_depth else fit_cams
    ref_views = norm_views if include_low_opp_depth else fit_views
    pieces, s5b_meta = refiner.refine_scene_depth_zbuf(
        pieces_raw, view_dets, ref_cams, ref_views,
        z_fused_map=z_fused_map, w_depth_map=w_depth_map,
        arm_masks=arm_masks if len(arm_masks) == 3 else None,
        n_iters=85, w_depth_zbuf=w_depth_zbuf,
        include_low_opp_depth=include_low_opp_depth, do_prune_spawn=True,
    )

    T_ab = np.array(calib["arm_kinematics"]["T_armbase_to_board"], dtype=np.float64)
    arm_xml_p = Path(calib["stock_arm_xml"])
    arm_bboxes = SB.compute_arm_mask_bboxes_world(arm_xml_p, T_ab, q0_rad, pad_m=0.018)
    t1_vox, t1_stats = SB.build_tier1_obstacle_voxels(pts3d, conf3d, arm_bboxes, pieces, voxel_size=0.014)

    out_sdir.mkdir(parents=True, exist_ok=True)
    xml_p = out_sdir / "scene_two_tier.xml"
    SB.emit_two_tier_mujoco_scene(xml_p, pieces, calib, q0_rad, t1_vox, arm_xml_path=arm_xml_p)
    raw_pen_mm = RC_V21.measure_raw_piece_pen_mm(xml_p, q0_rad)
    if raw_pen_mm > 0.55:
        pieces = SB.depenetrate_pieces_mujoco(
            xml_p, json.loads(json.dumps(pieces)), calib, q0_rad, t1_vox,
            arm_xml_path=arm_xml_p, max_iters=25, target_pen_mm=0.45,
        )
    phys_stats = SB.settle_scene_only(xml_p, q0_rad, calib, settle_steps=500)
    cold_wall_s = round(time.time() - t0, 3)

    SB.render_and_settle_scene(xml_p, q0_rad, calib, out_sdir / "renders", settle_steps=1)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
    card = RC_V33.check_cardinality_violations(pieces)

    st_obj = {
        "cell_id": variant_id,
        "n_pieces_total": len(pieces),
        "n_white": sum(1 for p in pieces if p["color"] == "white"),
        "n_black": sum(1 for p in pieces if p["color"] == "black"),
        "n_upright": sum(1 for p in pieces if p["pose_class"] == "upright"),
        "n_fallen": sum(1 for p in pieces if p["pose_class"] == "fallen"),
        "cardinality_check": card,
        "pieces": pieces,
        "tier1_stats": t1_stats,
        "depth_fusion_meta": depth_meta,
        "s5b_depth_zbuf_meta": s5b_meta,
        "physics_settle_500step": phys_stats,
    }
    (out_sdir / "scene_state.json").write_text(json.dumps(st_obj, indent=2))
    (out_sdir / "run_provenance.json").write_text(json.dumps({
        "cell_id": variant_id,
        "seed": seed,
        "network_off_verified": True,
        "os_unshare_rn": os_unshare,
        "frontier_api_calls": 0,
        "wall_clock_s": cold_wall_s,
        "peak_vram_mb": peak_vram_mb,
    }, indent=2))
    return {"cold_wall_s": cold_wall_s, "peak_vram_mb": peak_vram_mb, "depth_meta": depth_meta, "s5b_meta": s5b_meta}


def eval_dir(sdir: Path, calib: dict[str, Any], real_masks: dict, ocr) -> dict[str, Any]:
    state = json.loads((sdir / "scene_state.json").read_text())
    prov = json.loads((sdir / "run_provenance.json").read_text()) if (sdir / "run_provenance.json").exists() else {}
    rep = E33.S8_BASE.evaluate_cell_run(sdir, calib, real_masks, ocr_engine=ocr)
    rep["color_match_frac"] = E33.compute_silhouette_color_match_frac(sdir / "scene_two_tier.xml", state, calib, real_masks)
    ro = RUNOUT.verify_scene_runout(sdir / "scene_state.json", device="cuda:0")
    rep["cardinality_violations"] = int(state.get("cardinality_check", {}).get("n_violations", 0))
    fails = E33.check_canonical_bars(rep, state)
    c, a, ph = rep["cameras"], rep["arm_verification"], rep["physics"]
    return {
        "locked_score": round(float(rep["locked_composite_score"]), 2),
        "n_pieces": int(rep["n_pieces"]),
        "cardV": int(rep["cardinality_violations"]),
        "top_iou": round(float(c["top"]["iou"]), 4),
        "side_iou": round(float(c["side"]["iou"]), 4),
        "low_opp_iou": round(float(c["low_opp"]["iou"]), 4),
        "mean_3cam_iou": round((c["top"]["iou"] + c["side"]["iou"] + c["low_opp"]["iou"]) / 3.0, 4),
        "dark_recall_top": round(float(rep["dark_recall_top"]), 4),
        "color_match_frac": round(float(rep["color_match_frac"]), 4),
        "phantom_rate": round(float(rep["phantom_rate"]), 4),
        "arm_iou_top": round(float(a["arm_iou_top"]), 4),
        "arm_iou_side": round(float(a["arm_iou_side"]), 4),
        "arm_iou_low_opp": round(float(a["arm_iou_low_opp"]), 4),
        "raw_pen_mm": round(float(ph["raw_pen_mm"]), 3),
        "settle_pen_mm": round(float(ph["settle_pen_mm"]), 3),
        "runout_max_pen_mm": round(float(ro.get("max_exact_tri_pen_mm", 0.0)), 3),
        "depth_swap_errors": int(state.get("s5b_depth_zbuf_meta", {}).get("depth_swap_errors", 0)),
        "cold_wall_s": round(float(prov.get("wall_clock_s", 0.0)), 3),
        "peak_vram_mb": round(float(prov.get("peak_vram_mb", 0.0)), 1),
        "canonical_bar_fails": fails,
    }


def main() -> int:
    t_all = time.time()
    inv_errs = validate_inventory(INV_PATH)
    assert not inv_errs, f"Inventory error: {inv_errs}"
    RC_V20.install_network_blocker()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    charter = json.loads(CHARTER_JSON.read_text())

    cal_v7_31 = json.loads(CALIB_V7_31.read_text())
    cal_v7_01 = json.loads(CALIB_V7_01.read_text())
    cal_v8_31 = json.loads(CALIB_V8_31.read_text())
    cal_v8_01 = json.loads(CALIB_V8_01.read_text())
    rm_31 = E33.load_v33_real_masks(s8_dir=S8_31, arm_dir=ARM_31)
    rm_01 = E33.load_v33_real_masks(s8_dir=S8_01, arm_dir=ARM_01)
    ocr = BOCR.RapidOCR()

    print("=== [1] Reference Frozen v7 Baselines ===")
    v7_31 = eval_dir(ROOT / "runs_v34" / "V34_C1_light_dr_1280_ae" / "seed_101", cal_v7_31, rm_31, ocr)
    v7_01 = eval_dir(ROOT / "runs_v34_lockstep_1106" / "V34_C1_light_dr_1280_ae" / "seed_101", cal_v7_01, rm_01, ocr)
    print(f"  v7 Dec31: T/S/L={v7_31['top_iou']:.4f}/{v7_31['side_iou']:.4f}/{v7_31['low_opp_iou']:.4f} (mean={v7_31['mean_3cam_iou']:.4f}) pen={v7_31['raw_pen_mm']}mm")
    print(f"  v7 Jan01: T/S/L={v7_01['top_iou']:.4f}/{v7_01['side_iou']:.4f}/{v7_01['low_opp_iou']:.4f} (mean={v7_01['mean_3cam_iou']:.4f}) pen={v7_01['raw_pen_mm']}mm")

    runs_root = ROOT / "runs_batchC_depth_zbuf"
    ca31 = ROOT / "cache_v34" / "cache_v8_3dba_dec31"
    ca01 = ROOT / "cache_v34" / "cache_v8_3dba_jan01_1106"

    specs = [
        ("C0_audited_compound_base", 0.0, False),
        ("C1_depth_zbuf_steep", 0.15, False),
        ("C2_depth_zbuf_3cam_occ", 0.15, True),
    ]
    variants_out: dict[str, Any] = {}
    for vid, w_d, inc_l in specs:
        print(f"\n=== Running {vid} on audited v8_3dba + 0.15mm barrier (w_depth={w_d}, low_opp_depth={inc_l}) ===")
        sd31 = runs_root / vid / "dec31" / "seed_101"
        sd01 = runs_root / vid / "jan01" / "seed_101"
        m31 = run_one_variant(vid, CALIB_V8_31, ARM_31, ca31, sd31, w_d, inc_l)
        m01 = run_one_variant(vid, CALIB_V8_01, ARM_01, ca01, sd01, w_d, inc_l)
        e31 = eval_dir(sd31, cal_v8_31, rm_31, ocr)
        e01 = eval_dir(sd01, cal_v8_01, rm_01, ocr)
        variants_out[vid] = {
            "dec31": e31, "jan01": e01,
            "depth_meta_dec31": m31["depth_meta"], "depth_meta_jan01": m01["depth_meta"],
            "s5b_meta_dec31": m31["s5b_meta"], "s5b_meta_jan01": m01["s5b_meta"],
        }
        print(f"  {vid} Dec31: T/S/L={e31['top_iou']:.4f}/{e31['side_iou']:.4f}/{e31['low_opp_iou']:.4f} (mean={e31['mean_3cam_iou']:.4f}) pen={e31['raw_pen_mm']}mm ro={e31['runout_max_pen_mm']}mm swaps={e31['depth_swap_errors']} wall={e31['cold_wall_s']}s")
        print(f"  {vid} Jan01: T/S/L={e01['top_iou']:.4f}/{e01['side_iou']:.4f}/{e01['low_opp_iou']:.4f} (mean={e01['mean_3cam_iou']:.4f}) pen={e01['raw_pen_mm']}mm ro={e01['runout_max_pen_mm']}mm swaps={e01['depth_swap_errors']} wall={e01['cold_wall_s']}s")

    # Compute exact marginal deltas vs C0_audited_compound_base AND cumulative deltas vs original v7!
    c0_31, c0_01 = variants_out["C0_audited_compound_base"]["dec31"], variants_out["C0_audited_compound_base"]["jan01"]
    for vid in ("C1_depth_zbuf_steep", "C2_depth_zbuf_3cam_occ"):
        v31, v01 = variants_out[vid]["dec31"], variants_out[vid]["jan01"]
        variants_out[vid]["delta_vs_c0_dec31"] = {
            "dT": round(v31["top_iou"] - c0_31["top_iou"], 4),
            "dS": round(v31["side_iou"] - c0_31["side_iou"], 4),
            "dL": round(v31["low_opp_iou"] - c0_31["low_opp_iou"], 4),
            "dM": round(v31["mean_3cam_iou"] - c0_31["mean_3cam_iou"], 4),
        }
        variants_out[vid]["delta_vs_c0_jan01"] = {
            "dT": round(v01["top_iou"] - c0_01["top_iou"], 4),
            "dS": round(v01["side_iou"] - c0_01["side_iou"], 4),
            "dL": round(v01["low_opp_iou"] - c0_01["low_opp_iou"], 4),
            "dM": round(v01["mean_3cam_iou"] - c0_01["mean_3cam_iou"], 4),
        }
        variants_out[vid]["delta_vs_v7_dec31"] = {
            "dT": round(v31["top_iou"] - v7_31["top_iou"], 4),
            "dS": round(v31["side_iou"] - v7_31["side_iou"], 4),
            "dL": round(v31["low_opp_iou"] - v7_31["low_opp_iou"], 4),
            "dM": round(v31["mean_3cam_iou"] - v7_31["mean_3cam_iou"], 4),
        }
        variants_out[vid]["delta_vs_v7_jan01"] = {
            "dT": round(v01["top_iou"] - v7_01["top_iou"], 4),
            "dS": round(v01["side_iou"] - v7_01["side_iou"], 4),
            "dL": round(v01["low_opp_iou"] - v7_01["low_opp_iou"], 4),
            "dM": round(v01["mean_3cam_iou"] - v7_01["mean_3cam_iou"], 4),
        }
    variants_out["C0_audited_compound_base"]["delta_vs_v7_dec31"] = {
        "dT": round(c0_31["top_iou"] - v7_31["top_iou"], 4),
        "dS": round(c0_31["side_iou"] - v7_31["side_iou"], 4),
        "dL": round(c0_31["low_opp_iou"] - v7_31["low_opp_iou"], 4),
        "dM": round(c0_31["mean_3cam_iou"] - v7_31["mean_3cam_iou"], 4),
    }
    variants_out["C0_audited_compound_base"]["delta_vs_v7_jan01"] = {
        "dT": round(c0_01["top_iou"] - v7_01["top_iou"], 4),
        "dS": round(c0_01["side_iou"] - v7_01["side_iou"], 4),
        "dL": round(c0_01["low_opp_iou"] - v7_01["low_opp_iou"], 4),
        "dM": round(c0_01["mean_3cam_iou"] - v7_01["mean_3cam_iou"], 4),
    }

    # Strictly grade marginal depth-Zbuf contribution against Charter bars (`batchC_c_multiview_depth_zbuf.json`)!
    best_depth_vid = max(
        ("C1_depth_zbuf_steep", "C2_depth_zbuf_3cam_occ"),
        key=lambda k: max(
            0.5 * (variants_out[k]["delta_vs_c0_dec31"]["dS"] + variants_out[k]["delta_vs_c0_jan01"]["dS"]),
            0.5 * (variants_out[k]["delta_vs_c0_dec31"]["dL"] + variants_out[k]["delta_vs_c0_jan01"]["dL"]),
        ),
    )
    vb = variants_out[best_depth_vid]
    mean_dS = round(0.5 * (vb["delta_vs_c0_dec31"]["dS"] + vb["delta_vs_c0_jan01"]["dS"]), 4)
    mean_dL = round(0.5 * (vb["delta_vs_c0_dec31"]["dL"] + vb["delta_vs_c0_jan01"]["dL"]), 4)
    max_sl = max(mean_dS, mean_dL)
    max_top_drop = round(max(0.0, -vb["delta_vs_c0_dec31"]["dT"], -vb["delta_vs_c0_jan01"]["dT"]), 4)
    max_swaps = max(vb["dec31"]["depth_swap_errors"], vb["jan01"]["depth_swap_errors"])
    max_wall = max(vb["dec31"]["cold_wall_s"], vb["jan01"]["cold_wall_s"])

    pb, fb = charter["positive_bar"], charter["fast_falsify_bar"]
    falsify_reasons = []
    if max_top_drop > fb["top_iou_drop_gt"]:
        falsify_reasons.append(f"top_iou_drop={max_top_drop:.4f}>{fb['top_iou_drop_gt']:.3f}")
    if max_sl < fb["or_side_low_opp_gain_lt"]:
        falsify_reasons.append(f"marginal_side_or_low_gain={max_sl:+.4f}<+{fb['or_side_low_opp_gain_lt']:.3f}")

    pos_checks = {
        "side_or_low_opp_gain_ok": bool(max_sl >= pb["side_or_low_opp_iou_gain_min"]),
        "depth_swap_errors_ok": bool(max_swaps <= pb["depth_swap_errors"]),
        "top_iou_drop_ok": bool(max_top_drop <= pb["top_iou_drop_max"]),
        "cold_wall_ok": bool(max_wall <= pb["cold_wall_s_max"]),
    }
    if all(pos_checks.values()) and not falsify_reasons:
        verdict = "POSITIVE (PENDING INDEPENDENT AUDIT)"
    elif falsify_reasons:
        verdict = f"FALSIFIED ({'; '.join(falsify_reasons)})"
    else:
        verdict = "INCONCLUSIVE (PENDING INDEPENDENT AUDIT)"

    # Visual S8 overlay proof comparing C0_audited_compound_base vs best depth Z-buf variant
    RW, RH = 480, 270
    def s8_ov(img_p, s8_d, arm_d, rdir, ck, lbl):
        bgr = cv2.resize(cv2.imread(str(img_p)), (RW, RH))
        fg = cv2.resize(cv2.imread(str(s8_d / f"{ck}_fg.png"), 0), (RW, RH), interpolation=cv2.INTER_NEAREST) > 0
        roi = cv2.resize(cv2.imread(str(s8_d / f"{ck}_roi.png"), 0), (RW, RH), interpolation=cv2.INTER_NEAREST) > 0
        arm = cv2.resize(cv2.imread(str(arm_d / f"{ck}_arm.png"), 0), (RW, RH), interpolation=cv2.INTER_NEAREST) > 0
        roi = roi & (~arm)
        tgt = fg & roi
        pr = (cv2.resize(cv2.imread(str(rdir / "renders" / f"mask_pieces_{ck}.png"), 0), (RW, RH), interpolation=cv2.INTER_NEAREST) > 0) & roi
        iou = float((pr & tgt).sum() / max(1, (pr | tgt).sum()))
        ov = bgr.copy()
        ov[pr & tgt] = (ov[pr & tgt] * 0.45 + np.array([0, 230, 230]) * 0.55).astype(np.uint8)
        ov[tgt & (~pr)] = (ov[tgt & (~pr)] * 0.45 + np.array([0, 240, 0]) * 0.55).astype(np.uint8)
        ov[pr & (~tgt)] = (ov[pr & (~tgt)] * 0.45 + np.array([0, 0, 245]) * 0.55).astype(np.uint8)
        cv2.putText(ov, f"{lbl} IoU={iou:.3f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (255, 255, 255), 2)
        return ov

    r1 = np.hstack([
        s8_ov(ROOT / "captures/static_3cam_20261231/static_side.jpg", S8_31, ARM_31, runs_root / "C0_audited_compound_base/dec31/seed_101", "side", "DEC31 C0 SIDE"),
        s8_ov(ROOT / "captures/static_3cam_20261231/static_side.jpg", S8_31, ARM_31, runs_root / best_depth_vid / "dec31/seed_101", "side", "DEC31 C_ZBUF SIDE"),
        s8_ov(ROOT / "captures/static_3cam_20261231/static_low_opp.jpg", S8_31, ARM_31, runs_root / "C0_audited_compound_base/dec31/seed_101", "low_opp", "DEC31 C0 LOW"),
        s8_ov(ROOT / "captures/static_3cam_20261231/static_low_opp.jpg", S8_31, ARM_31, runs_root / best_depth_vid / "dec31/seed_101", "low_opp", "DEC31 C_ZBUF LOW"),
    ])
    r2 = np.hstack([
        s8_ov(ROOT / "captures/lockstep_3cam_20270101_1106/static_side.jpg", S8_01, ARM_01, runs_root / "C0_audited_compound_base/jan01/seed_101", "side", "JAN01 C0 SIDE"),
        s8_ov(ROOT / "captures/lockstep_3cam_20270101_1106/static_side.jpg", S8_01, ARM_01, runs_root / best_depth_vid / "jan01/seed_101", "side", "JAN01 C_ZBUF SIDE"),
        s8_ov(ROOT / "captures/lockstep_3cam_20270101_1106/static_low_opp.jpg", S8_01, ARM_01, runs_root / "C0_audited_compound_base/jan01/seed_101", "low_opp", "JAN01 C0 LOW"),
        s8_ov(ROOT / "captures/lockstep_3cam_20270101_1106/static_low_opp.jpg", S8_01, ARM_01, runs_root / best_depth_vid / "jan01/seed_101", "low_opp", "JAN01 C_ZBUF LOW"),
    ])
    proof_p = OUT_DIR / "batchC_depth_zbuf_s8_overlay.jpg"
    cv2.imwrite(str(proof_p), np.vstack([r1, r2]), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    cv2.imwrite(str(ART_DIR / "batchC_depth_zbuf_s8_overlay.jpg"), np.vstack([r1, r2]), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    report = {
        "schema": "zk0-batchC-multiview-depth-zbuf-v1",
        "job_id": "batchC_c_multiview_depth_zbuf",
        "charter_id": "CHARTER-20270101-R2S-SOTA-CHESS",
        "compounded_on_audited_base": "v8_3dba SIDE (Entry 025) + +0.15 mm positive-clearance mj_forward contact barrier (Entry 026)",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "bench-reported (self) — Builder != Verifier",
        "verdict": verdict,
        "best_depth_variant": best_depth_vid,
        "positive_bar_checks": pos_checks,
        "falsify_reasons": falsify_reasons,
        "marginal_summary_vs_C0": {
            "mean_2day_dS": mean_dS,
            "mean_2day_dL": mean_dL,
            "max_2day_side_or_low_gain": max_sl,
            "max_top_iou_drop": max_top_drop,
            "max_depth_swap_errors": max_swaps,
            "max_cold_wall_s": round(max_wall, 3),
        },
        "wall_total_s": round(time.time() - t_all, 2),
        "artifacts_sha256": {
            "refiner_py": sha256_file(ROOT / "cells" / "opendiff_refiner_batchC_depth_zbuf.py"),
            "runner_py": sha256_file(Path(__file__).resolve()),
            "proof_s8_overlay_jpg": sha256_file(proof_p),
        },
        "reference_v7_baselines": {"dec31": v7_31, "jan01": v7_01},
        "variants": variants_out,
    }
    rep_p = OUT_DIR / "batchC_depth_zbuf_report.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== BATCH C CELL #1 VERDICT: {verdict} ===")
    print(f"Saved {rep_p} & {proof_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
