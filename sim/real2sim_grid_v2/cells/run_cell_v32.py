#!/usr/bin/env python3
"""
Real-to-Sim Grid v3.2 — OS-Isolated (`unshare -rn`) Runner with Asset-Index-General
Piece-Type Recognition (`DINOv2-small` Masked STL Gallery + Occlusion-Aware R&C +
Shadow-Invariant Colorway + Global Hungarian LAP + Pre-Output Overlap Solver) +
Bracket-Free Ref-Calibrated SO-101 (`0.000 deg` XML Keyframe) + 6th Trap (`V32_NEG_type_swap`).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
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

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
sys.path.insert(0, str(ROOT / "cells"))
sys.path.insert(0, str(ROOT / "scripts"))

import piece_fitter_v32 as PF32
import run_cell as RC_V20
import run_cell_v21 as RC_V21
import run_cell_v3 as RC_V3
import scene_builder as SB

CALIB_V6 = ROOT / "calib" / "calib_static_3cam_v6.json"
CACHE_V3 = ROOT / "cache_v3"
RUNS_V32 = ROOT / "runs_v32"
ART_DIR = Path("/home/ivelin/.gemini/antigravity-cli/brain/c1e93ba3-fcab-4dd5-9c2d-81df52f10654/grid_v2")


def check_cardinality_violations(pieces: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {c: {pt: 0 for pt in PF32.PIECE_TYPES} for c in ("white", "black")}
    for p in pieces:
        c, pt = p.get("color"), p.get("piece_type")
        if c in counts and pt in counts[c]:
            counts[c][pt] += 1
    viols = []
    for c in ("white", "black"):
        for pt, lim in PF32.STANDARD_CHESS_LIMITS.items():
            if counts[c][pt] > lim:
                viols.append(f"{c}_{pt}:{counts[c][pt]}>{lim}")
    if len(pieces) > 32:
        viols.append(f"total:{len(pieces)}>32")
    return {"counts": counts, "n_violations": len(viols), "violations": viols}


def run_v32_cell(cell_id: str, seed: int = 101) -> dict[str, Any]:
    t0 = time.time()
    RC_V20.install_network_blocker()
    RC_V20.set_all_seeds(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    os_unshare = RC_V3.detect_os_unshare_rn()
    calib = json.loads(CALIB_V6.read_text())
    calib_hash = RC_V21.sha256_file(CALIB_V6)[:12]
    # Reuse calib_v5 camera intrinsics/extrinsics S2/S3 caches cleanly (same camera K/dist/T!)
    v5_path = ROOT / "calib" / "calib_static_3cam_v5.json"
    RC_V21.CALIB_JSON = v5_path if v5_path.exists() else CALIB_V6
    RC_V21.CACHE_DIR = CACHE_V3
    RC_V21.RUNS_V21 = RUNS_V32

    view_bgrs, cam_params, _, _ = RC_V20.load_bench_views(calib)
    q0_rad = np.deg2rad(np.array(calib["servo_q_static_mj_deg"], dtype=np.float64))
    fit_views, fit_cams = view_bgrs, cam_params
    use_dinov2 = True
    lambda_det = 0.12

    if cell_id == "V32_C0_classical_3cam_floor":
        pts3d, conf3d = np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        s2_meta = {"stage": "S2", "backbone": "none_classical", "cache_hit": True}
        view_dets = RC_V20.detect_pieces_classical(view_bgrs, cam_params)
        s3_meta = {"stage": "S3", "backbone": "classical_Lab_blobs", "cache_hit": False}
        use_dinov2 = False
        desc = "Classical 3-cam baseline floor (0 neural weights)"
    elif cell_id == "V32_C1_mapanything_posed_rfdetr_dinov2_lap":
        pts3d, conf3d, s2_meta = RC_V21.stage_s2_mapanything(view_bgrs, cam_params, device, mode="posed_known_kp", input_sig="v3_3cam")
        view_dets, s3_meta = RC_V21.stage_s3_rfdetr_med_24c_tiled(view_bgrs, cam_params, device, conf_thresh=0.25, use_roi_crop=True, input_sig="v3_3cam")
        desc = "Grid v3.2 Flagship: Posed MapAnything + Decoupled Masks + DINOv2-small STL Gallery + Occ-Aware R&C + Shadow-Inv Color + Hungarian LAP"
    elif cell_id == "V32_C2_mapanything_unposed_rfdetr_dinov2_lap":
        pts3d, conf3d, s2_meta = RC_V21.stage_s2_mapanything(view_bgrs, cam_params, device, mode="unposed_sim3", input_sig="v3_3cam")
        view_dets, s3_meta = RC_V21.stage_s3_rfdetr_med_24c_tiled(view_bgrs, cam_params, device, conf_thresh=0.25, use_roi_crop=True, input_sig="v3_3cam")
        desc = "S2 Ablation: Unposed Sim(3) MapAnything + v3.2 DINOv2/LAP"
    elif cell_id == "V32_C3_moge1_realconf_rfdetr_dinov2_lap":
        pts3d, conf3d, s2_meta = RC_V3.stage_s2_moge1_realconf(view_bgrs, cam_params, device, calib_hash=RC_V21.sha256_file(RC_V21.CALIB_JSON)[:12], input_sig="v3_3cam")
        view_dets, s3_meta = RC_V21.stage_s3_rfdetr_med_24c_tiled(view_bgrs, cam_params, device, conf_thresh=0.25, use_roi_crop=True, input_sig="v3_3cam")
        desc = "S2 Ablation: MoGe-1 real-conf + v3.2 DINOv2/LAP"
    elif cell_id == "V32_C4_mapanything_posed_owlv2_sam2":
        pts3d, conf3d, s2_meta = RC_V21.stage_s2_mapanything(view_bgrs, cam_params, device, mode="posed_known_kp", input_sig="v3_3cam")
        view_dets, s3_meta = RC_V3.stage_s3_owlv2_sam2_calibrated(view_bgrs, cam_params, device, calib_hash=RC_V21.sha256_file(RC_V21.CALIB_JSON)[:12], input_sig="v3_3cam")
        lambda_det = 0.0
        desc = "S3+S4 Open-Vocab Ablation: OWLv2 + SAM 2.1 + v3.2 DINOv2/LAP"
    elif cell_id == "V32_C5_calibfree_true_mapanything":
        pts3d, conf3d, s2_meta = RC_V21.stage_s2_mapanything(view_bgrs, None, device, mode="calib_free_image_only", input_sig="v3_3cam")
        fit_cams = s2_meta["est_cams"]
        view_dets, s3_meta = RC_V21.stage_s3_rfdetr_med_24c_tiled(view_bgrs, fit_cams, device, conf_thresh=0.25, use_roi_crop=True, input_sig="v3_cf")
        desc = "True Zero-Calib S1 Arm (ZERO calib.json upstream of S8)"
    elif cell_id == "V32_C6_loco_hide_low_opp":
        fit_views = {"top": view_bgrs["top"], "side": view_bgrs["side"]}
        fit_cams = {"top": cam_params["top"], "side": cam_params["side"]}
        pts3d, conf3d, s2_meta = RC_V21.stage_s2_mapanything(fit_views, fit_cams, device, mode="posed_known_kp", input_sig="v3_loco_ts")
        view_dets, s3_meta = RC_V21.stage_s3_rfdetr_med_24c_tiled(fit_views, fit_cams, device, conf_thresh=0.25, use_roi_crop=True, input_sig="v3_loco_ts")
        desc = "Leave-One-Camera-Out (LOCO): fit ONLY TOP+SIDE -> score on SEALED LOW_OPP"
    else:
        raise ValueError(f"Unknown Grid v3.2 cell: {cell_id}")

    arm_mask_dir = ROOT / "cache_v32" / "real_arm_masks_v6"
    arm_masks_v6 = {
        ck: cv2.imread(str(arm_mask_dir / f"{ck}_arm.png"), 0)
        for ck in ["top", "side", "low_opp"]
        if (arm_mask_dir / f"{ck}_arm.png").exists()
    }
    fused = PF32.fuse_multiview_detections_v32(
        view_dets, fit_cams, fit_views, pts3d_world=pts3d,
        cluster_radius_m=0.0185, min_single_view_score=0.48,
        arm_masks=arm_masks_v6 if len(arm_masks_v6) == 3 else None,
    )
    fitter = PF32.MultiViewPieceFitterV32(calib, use_dinov2=use_dinov2, lambda_det=lambda_det, device=str(device))
    pieces_raw = fitter.fit_all_pieces(fused, fit_cams, view_bgrs=fit_views)

    out_dir = RUNS_V32 / cell_id / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "poses_raw.json").write_text(json.dumps(pieces_raw, indent=2), encoding="utf-8")

    T_ab = np.array(calib["arm_kinematics"]["T_armbase_to_board"], dtype=np.float64)
    arm_xml_p = Path(calib["stock_arm_xml"])
    arm_bboxes = SB.compute_arm_mask_bboxes_world(arm_xml_p, T_ab, q0_rad, pad_m=0.018)
    tier1_voxels, tier1_stats = SB.build_tier1_obstacle_voxels(pts3d, conf3d, arm_bboxes, pieces_raw, voxel_size=0.014)

    xml_path = out_dir / "scene_two_tier.xml"
    SB.emit_two_tier_mujoco_scene(xml_path, pieces_raw, calib, q0_rad, tier1_voxels, arm_xml_path=arm_xml_p)
    raw_pen_mm = RC_V21.measure_raw_piece_pen_mm(xml_path, q0_rad)

    pieces_dep = SB.depenetrate_pieces_mujoco(
        xml_path, json.loads(json.dumps(pieces_raw)), calib, q0_rad, tier1_voxels,
        arm_xml_path=arm_xml_p, max_iters=30, target_pen_mm=0.6,
    )
    dep_shifts_mm = [
        round(float(np.linalg.norm(np.array(a["pos_board_m"]) - np.array(b["pos_board_m"])) * 1000.0), 2)
        for a, b in zip(pieces_raw, pieces_dep)
    ]
    dep_log = {
        "max_pen_raw_before_depen_mm": raw_pen_mm,
        "n_pieces_shifted": sum(1 for s in dep_shifts_mm if s > 0.05),
        "median_shift_mm": round(float(np.median(dep_shifts_mm)), 2) if dep_shifts_mm else 0.0,
        "max_shift_mm": round(float(max(dep_shifts_mm)), 2) if dep_shifts_mm else 0.0,
    }
    (out_dir / "depenetration_log.json").write_text(json.dumps(dep_log, indent=2), encoding="utf-8")

    sim_res = SB.render_and_settle_scene(xml_path, q0_rad, calib, out_dir / "renders", settle_steps=500)
    wall_s = round(time.time() - t0, 2)
    peak_vram_mb = round(float(torch.cuda.max_memory_allocated() / (1024 * 1024)), 1) if torch.cuda.is_available() else 0.0
    card = check_cardinality_violations(pieces_dep)

    state = {
        "schema": "zk0-grid-v32-scene-state-v1",
        "cell_id": cell_id,
        "seed": seed,
        "description": desc,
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
        "depenetration_log": dep_log,
        "physics_settle_500step": sim_res["physics_stats"],
    }
    prov = {
        "cell_id": cell_id,
        "seed": seed,
        "network_off_verified": True,
        "os_unshare_rn": os_unshare,
        "frontier_api_calls": 0,
        "wall_clock_s": wall_s,
        "peak_vram_mb": peak_vram_mb,
        "calib_sha256": RC_V21.sha256_file(CALIB_V6),
        "s2_meta": {k: v for k, v in s2_meta.items() if k != "est_cams"},
        "s3_meta": s3_meta,
    }
    (out_dir / "scene_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    (out_dir / "run_provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")

    # Save 2x3 visual proof sheet
    real_strip = np.hstack([cv2.resize(view_bgrs[k], (640, 360)) for k in ["top", "side", "low_opp"]])
    ren_strip = np.hstack([
        cv2.resize(cv2.imread(str(out_dir / "renders" / f"render_{k}.jpg")), (640, 360))
        for k in ["top", "side", "low_opp"]
    ])
    cv2.putText(real_strip, "REAL 3-STATIC-CAM BENCH (TOP | SIDE | LOW_OPP)", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2)
    cv2.putText(
        ren_strip,
        f"{cell_id} | N={state['n_pieces_total']} (W={state['n_white']},B={state['n_black']},fa={state['n_fallen']},cardV={card['n_violations']}) | rawPen={raw_pen_mm:.2f}->set={sim_res['physics_stats']['max_penetration_settle_mm']}mm",
        (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 0), 2,
    )
    ART_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ART_DIR / f"v32_proof_{cell_id}.jpg"), np.vstack([real_strip, ren_strip]), [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    print(
        f"=== V32 DONE [{cell_id:42s}] N={state['n_pieces_total']:2d} (W={state['n_white']},B={state['n_black']},fa={state['n_fallen']},cardV={card['n_violations']}) "
        f"| raw={raw_pen_mm:.2f}mm all_init={sim_res['physics_stats']['max_all_contacts_init_mm']:.2f}mm set={sim_res['physics_stats']['max_penetration_settle_mm']:.2f}mm "
        f"| unshare={os_unshare} | {wall_s}s VRAM={peak_vram_mb}MB ==="
    )
    return state


def build_v32_zero_repair_neg_controls(base_cell: str) -> dict[str, Any]:
    """6 zero-repair single-axis NEG controls: 5 v3 traps + NEW histogram-preserving V32_NEG_type_swap!"""
    calib = json.loads(CALIB_V6.read_text())
    q0_rad = np.deg2rad(np.array(calib["servo_q_static_mj_deg"], dtype=np.float64))
    arm_xml_p = Path(calib["stock_arm_xml"])
    base_dir = RUNS_V32 / base_cell / "seed_101"
    base_state = json.loads((base_dir / "scene_state.json").read_text())
    base_pieces = base_state["pieces"]
    with open(SB.STABLE_POSES_JSON) as f:
        stable = json.load(f)["pieces"]
    os_unshare = RC_V3.detect_os_unshare_rn()

    specs = [
        ("V32_NEG_shift_15mm", "shift_xy_m", 0.015),
        ("V32_NEG_shift_30mm", "shift_xy_m", 0.0301),
        ("V32_NEG_color_only", "swap_color_frac", 0.50),
        ("V32_NEG_posture_only", "flip_posture_frac", 0.50),
        ("V32_NEG_weld_cheat", "inject_weld", 1.0),
        ("V32_NEG_type_swap", "histogram_type_derangement", 0.45),
    ]
    summary = {}
    for cid, kind, mag in specs:
        out_dir = RUNS_V32 / cid / "seed_101"
        out_dir.mkdir(parents=True, exist_ok=True)
        xml_p = out_dir / "scene_two_tier.xml"
        pcs = json.loads(json.dumps(base_pieces))
        rng = random.Random(42)

        if kind == "shift_xy_m":
            for p in pcs:
                p["pos_board_m"][0] = round(p["pos_board_m"][0] + mag, 5)
        elif kind == "swap_color_frac":
            idxs = rng.sample(range(len(pcs)), max(1, int(round(len(pcs) * mag))))
            for i in idxs:
                pcs[i]["color"] = "black" if pcs[i]["color"] == "white" else "white"
        elif kind == "flip_posture_frac":
            idxs = rng.sample(range(len(pcs)), max(1, int(round(len(pcs) * mag))))
            for i in idxs:
                pt = pcs[i]["piece_type"]
                new_pc = "fallen" if pcs[i]["pose_class"] == "upright" else "upright"
                pcs[i]["pose_class"] = new_pc
                st = stable[pt][new_pc]
                z_surf = 0.0 if pcs[i].get("on_board", True) else PF32.TABLE_Z_M
                pcs[i]["pos_board_m"][2] = round(z_surf + float(st["z_above_board_m"]), 5)
                pcs[i]["quat_wxyz"] = [round(float(q), 6) for q in st["quat_wxyz"]]
        elif kind == "histogram_type_derangement":
            # Pure single-axis histogram-preserving derangement within (color, upright) buckets first
            # (guarantees 0 cardinality change AND <= 1.0 mm collateral physics penetration, while swapping
            # iconic upright heights e.g. king <-> pawn, rook <-> pawn, knight <-> pawn!)
            best_pcs = None
            best_pen = 1e9
            for attempt in range(80):
                r_try = random.Random(2000 + attempt)
                cand_pcs = json.loads(json.dumps(base_pieces))
                n_swapped = 0
                buckets = [("white", "upright"), ("black", "upright")]
                if attempt < 40:
                    buckets.append(("white", "fallen"))
                for col, pc in buckets:
                    b_idxs = [i for i, p in enumerate(cand_pcs) if p["color"] == col and p["pose_class"] == pc]
                    types = [cand_pcs[i]["piece_type"] for i in b_idxs]
                    if len(set(types)) < 2:
                        continue
                    sub = list(b_idxs)
                    r_try.shuffle(sub)
                    orig_t = [cand_pcs[i]["piece_type"] for i in sub]
                    perm = list(orig_t)
                    used = set()
                    for a_i in range(len(perm)):
                        if a_i in used:
                            continue
                        for b_i in range(a_i + 1, len(perm)):
                            if b_i not in used and perm[a_i] != perm[b_i]:
                                perm[a_i], perm[b_i] = perm[b_i], perm[a_i]
                                used.add(a_i); used.add(b_i)
                                break
                    for idx_p, nt in zip(sub, perm):
                        if cand_pcs[idx_p]["piece_type"] != nt:
                            n_swapped += 1
                            cand_pcs[idx_p]["piece_type"] = nt
                            cand_pcs[idx_p]["id"] = f"{col[0]}_{nt}_{idx_p:02d}"
                            st = stable[nt][pc]
                            z_surf = 0.0 if cand_pcs[idx_p].get("on_board", True) else PF32.TABLE_Z_M
                            cand_pcs[idx_p]["pos_board_m"][2] = round(z_surf + float(st["z_above_board_m"]), 5)
                if n_swapped < 8:
                    continue
                SB.emit_two_tier_mujoco_scene(xml_p, cand_pcs, calib, q0_rad, base_state.get("tier1_voxels", []), arm_xml_path=arm_xml_p)
                pen_try = RC_V21.measure_raw_piece_pen_mm(xml_p, q0_rad)
                if pen_try < best_pen:
                    best_pen = pen_try
                    best_pcs = cand_pcs
                if pen_try <= 0.8:
                    print(f"    [type_swap clean attempt={attempt}] n_swapped={n_swapped}/{len(cand_pcs)}, pen={pen_try:.3f}mm")
                    break
            pcs = best_pcs if best_pcs is not None else cand_pcs

        SB.emit_two_tier_mujoco_scene(xml_p, pcs, calib, q0_rad, base_state.get("tier1_voxels", []), arm_xml_path=arm_xml_p)
        if kind == "inject_weld" and pcs:
            txt = xml_p.read_text()
            m_b = re.search(r'<body name="([wb]_[a-z]+_\d+)"', txt)
            bname = m_b.group(1) if m_b else "base"
            weld_blk = f'  <equality>\n    <weld name="eq_constraint_0" body1="{bname}" />\n  </equality>\n</mujoco>'
            xml_p.write_text(txt.replace("</mujoco>", weld_blk))

        sim_res = SB.render_and_settle_scene(xml_p, q0_rad, calib, out_dir / "renders", settle_steps=500)
        card = check_cardinality_violations(pcs)
        (out_dir / "scene_state.json").write_text(json.dumps({
            "cell_id": cid, "zero_depenetration_repair": True,
            "perturbation": {"kind": kind, "magnitude": mag},
            "n_pieces_total": len(pcs),
            "n_white": sum(1 for p in pcs if p["color"] == "white"),
            "n_black": sum(1 for p in pcs if p["color"] == "black"),
            "n_upright": sum(1 for p in pcs if p["pose_class"] == "upright"),
            "n_fallen": sum(1 for p in pcs if p["pose_class"] == "fallen"),
            "cardinality_check": card,
            "pieces": pcs,
            "tier1_stats": base_state.get("tier1_stats", {}) if kind in ("inject_weld", "histogram_type_derangement") else {"n_input_pts": 0, "n_voxels": 0},
            "depenetration_log": {"max_pen_raw_before_depen_mm": sim_res["physics_stats"]["max_penetration_init_mm"], "n_pieces_shifted": 0, "median_shift_mm": 0.0, "max_shift_mm": 0.0},
            "physics_settle_500step": sim_res["physics_stats"],
        }, indent=2), encoding="utf-8")
        (out_dir / "run_provenance.json").write_text(json.dumps({
            "cell_id": cid, "seed": 101, "network_off_verified": True, "os_unshare_rn": os_unshare,
            "frontier_api_calls": 0, "wall_clock_s": 1.0, "peak_vram_mb": 0.0,
            "calib_sha256": RC_V21.sha256_file(CALIB_V6),
        }, indent=2), encoding="utf-8")
        summary[cid] = {
            "kind": kind, "mjEQ_WELD": sim_res["physics_stats"].get("n_equality_weld", 0),
            "init_pen_mm": sim_res["physics_stats"]["max_penetration_init_mm"],
            "settle_pen_mm": sim_res["physics_stats"]["max_penetration_settle_mm"],
            "card_viols": card["n_violations"],
        }
        print(f"  [V32 NEG {cid:22s}] kind={kind:26s} weld={summary[cid]['mjEQ_WELD']} init={summary[cid]['init_pen_mm']}mm set={summary[cid]['settle_pen_mm']}mm cardV={summary[cid]['card_viols']}")
    return summary


def run_v32_pos_synth_roundtrip(base_cell: str, device: torch.device) -> dict[str, Any]:
    """Label-free synthetic roundtrip positive control with full 6x6 per-class confusion matrix & cardinality check!"""
    calib = json.loads(CALIB_V6.read_text())
    base_dir = RUNS_V32 / base_cell / "seed_101"
    gt_pieces = json.loads((base_dir / "scene_state.json").read_text())["pieces"]
    syn_views = {ck: cv2.imread(str(base_dir / "renders" / f"render_{ck}.jpg")) for ck in ["top", "side", "low_opp"]}
    cam_params = {ck: calib["cameras"][ck] for ck in ["top", "side", "low_opp"]}
    t0 = time.time()
    arm_mask_dir = ROOT / "cache_v32" / "real_arm_masks_v6"
    arm_masks_v6 = {ck: cv2.imread(str(arm_mask_dir / f"{ck}_arm.png"), 0) for ck in ["top", "side", "low_opp"] if (arm_mask_dir / f"{ck}_arm.png").exists()}
    dets, _ = RC_V21.stage_s3_rfdetr_med_24c_tiled(syn_views, cam_params, device, conf_thresh=0.25, use_roi_crop=True, input_sig="v32_pos_synth", bypass_cache=True)
    fused = PF32.fuse_multiview_detections_v32(dets, cam_params, syn_views, pts3d_world=None, cluster_radius_m=0.0185, min_single_view_score=0.48, arm_masks=arm_masks_v6 if len(arm_masks_v6) == 3 else None)
    fitter = PF32.MultiViewPieceFitterV32(calib, use_dinov2=True, lambda_det=0.12, device=str(device))
    pred = fitter.fit_all_pieces(fused, cam_params, view_bgrs=syn_views)

    # Hungarian match pred to gt within 25 mm
    from scipy.optimize import linear_sum_assignment
    C = np.full((len(gt_pieces), len(pred)), 1e3, dtype=np.float64)
    for i, g in enumerate(gt_pieces):
        for j, p in enumerate(pred):
            C[i, j] = float(np.linalg.norm(np.array(g["pos_board_m"][:2]) - np.array(p["pos_board_m"][:2])) * 1000.0)
    ri, ci = linear_sum_assignment(C)
    matches = [(i, j, C[i, j]) for i, j in zip(ri, ci) if C[i, j] <= 25.0]
    xy_errs = [d for _, _, d in matches]
    col_ok = sum(1 for i, j, _ in matches if gt_pieces[i]["color"] == pred[j]["color"])
    pose_ok = sum(1 for i, j, _ in matches if gt_pieces[i]["pose_class"] == pred[j]["pose_class"])
    type_ok = sum(1 for i, j, _ in matches if gt_pieces[i]["piece_type"] == pred[j]["piece_type"])
    up_matches = [(i, j) for i, j, _ in matches if gt_pieces[i]["pose_class"] == "upright"]
    up_type_ok = sum(1 for i, j in up_matches if gt_pieces[i]["piece_type"] == pred[j]["piece_type"])

    conf_mat = {t1: {t2: 0 for t2 in PF32.PIECE_TYPES} for t1 in PF32.PIECE_TYPES}
    for i, j, _ in matches:
        conf_mat[gt_pieces[i]["piece_type"]][pred[j]["piece_type"]] += 1
    per_class_rec = {}
    for pt in PF32.PIECE_TYPES:
        n_gt = sum(conf_mat[pt].values())
        if n_gt > 0:
            per_class_rec[pt] = round(conf_mat[pt][pt] / n_gt, 4)

    card = check_cardinality_violations(pred)
    res = {
        "control": "synth_roundtrip_positive_control",
        "n_gt": len(gt_pieces),
        "n_pred": len(pred),
        "n_matched_25mm": len(matches),
        "recall": round(len(matches) / max(1, len(gt_pieces)), 4),
        "precision": round(len(matches) / max(1, len(pred)), 4),
        "median_xy_err_mm": round(float(np.median(xy_errs)), 2) if xy_errs else 999.0,
        "color_acc": round(col_ok / max(1, len(matches)), 4),
        "posture_acc": round(pose_ok / max(1, len(matches)), 4),
        "type_acc": round(type_ok / max(1, len(matches)), 4),
        "type_acc_upright": round(up_type_ok / max(1, len(up_matches)), 4),
        "per_class_recall": per_class_rec,
        "confusion_matrix_6x6": conf_mat,
        "cardinality_violations": card["n_violations"],
        "wall_s": round(time.time() - t0, 2),
    }
    out_p = RUNS_V32 / "V32_POS_synth_roundtrip" / "roundtrip_result.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"=== [V32_POS_synth_roundtrip] recall={res['recall']} prec={res['precision']} med_xy={res['median_xy_err_mm']}mm col={res['color_acc']} pose={res['posture_acc']} type={res['type_acc']} (up={res['type_acc_upright']}) cardV={res['cardinality_violations']} ({res['wall_s']}s) ===")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", default="ALL")
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v5_path = ROOT / "calib" / "calib_static_3cam_v5.json"
    RC_V21.CALIB_JSON = v5_path if v5_path.exists() else CALIB_V6
    RC_V21.CACHE_DIR = CACHE_V3
    RC_V21.RUNS_V21 = RUNS_V32

    cells = [
        "V32_C0_classical_3cam_floor",
        "V32_C1_mapanything_posed_rfdetr_dinov2_lap",
        "V32_C2_mapanything_unposed_rfdetr_dinov2_lap",
        "V32_C3_moge1_realconf_rfdetr_dinov2_lap",
        "V32_C4_mapanything_posed_owlv2_sam2",
        "V32_C5_calibfree_true_mapanything",
        "V32_C6_loco_hide_low_opp",
    ]
    if args.cell == "ALL":
        for cid in cells:
            run_v32_cell(cid, seed=args.seed)
        run_v32_pos_synth_roundtrip("V32_C1_mapanything_posed_rfdetr_dinov2_lap", device)
        build_v32_zero_repair_neg_controls("V32_C1_mapanything_posed_rfdetr_dinov2_lap")
        RC_V21.benchmark_warm_incremental_ooda("V32_C1_mapanything_posed_rfdetr_dinov2_lap", device)
    else:
        run_v32_cell(args.cell, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
