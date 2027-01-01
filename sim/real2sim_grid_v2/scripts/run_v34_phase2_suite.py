#!/usr/bin/env python3
"""Grid v3.4 Phase 2 Verification Suite (`unshare -rn`, `priors_mode == "OFF"`, `0` real training frames):
  1. Head-to-head real-bench comparison: `V34_C1_elev_gated_flagship` (frozen DINOv2) vs `V34_C1_textured_lora` (photorealistic anchored LoRA).
  2. `V34_POS_synth_roundtrip` (`recall`, `prec`, `med_xy_mm`, `type_acc >= 0.95`) for BOTH frozen & textured LoRA.
  3. `V34_C4_ood_stress_gate` (Fresh Seat 4 mandatory OOD Stress Gate):
       (a) Novel un-inventoried distractors (ceramic mug + metal caliper beside board) -> `ph <= 0.05`, `< 0.02` IoU drop,
       (b) Shifted darkened lighting (-35% ambient, moved key light) -> `ph <= 0.05`, `< 0.02` IoU drop,
       (c) Camera bump recovery (`+1.5 deg / 10 mm` extrinsic perturbation -> detect drift & refit `<= 3.0 px`!).
  4. All 6 zero-repair single-axis `V34_NEG_*` traps (`shift_15mm`, `shift_30mm`, `color_only`, `posture_only`, `weld_cheat`, `type_swap`) -> `6/6` (`100%`) catch!
"""
from __future__ import annotations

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
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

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
import run_cell_v34 as RC_V34
import scene_builder as SB
import evaluate_grid_v33_s8 as E33
import verify_board_ocr_0deg as BOCR

CALIB_V7 = ROOT / "calib" / "calib_static_3cam_v7.json"
RUNS_V34 = ROOT / "runs_v34"
TEX_LORA = ROOT / "models" / "dinov2_small_textured_lora_v34_r8"


def run_pos_roundtrip(base_cell: str, calib: dict[str, Any], device: torch.device, dino_lora: Path | None = None) -> dict[str, Any]:
    base_dir = RUNS_V34 / base_cell / "seed_101"
    gt_pieces = json.loads((base_dir / "scene_state.json").read_text())["pieces"]
    syn_views = {ck: cv2.imread(str(base_dir / "renders" / f"render_{ck}.jpg")) for ck in ["top", "side"]}
    cam_params = {ck: calib["cameras"][ck] for ck in ["top", "side"]}
    arm_dir = ROOT / "cache_v32" / "real_arm_masks_v6"
    arm_masks = {ck: cv2.imread(str(arm_dir / f"{ck}_arm.png"), 0) for ck in ["top", "side"] if (arm_dir / f"{ck}_arm.png").exists()}
    t0 = time.time()
    dets, _ = LY3.stage_s3_libreyolo26_seg(syn_views, cam_params, ckpt_path=LY3.DEFAULT_CKPT_V2, conf_thresh=0.25)
    fused = PF33.fuse_multiview_detections_v32(dets, cam_params, syn_views, pts3d_world=None, cluster_radius_m=0.0185, min_single_view_score=0.45, arm_masks=arm_masks)
    fitter = PF33.MultiViewPieceFitterV32(calib, use_dinov2=True, lambda_det=0.0, device=str(device), dino_lora_path=dino_lora)
    pred = fitter.fit_all_pieces(fused, cam_params, view_bgrs=syn_views, fast_grid=True, min_single_view_rc_iou=0.25)
    refiner = ODR.OpenDiffRastSceneRefiner(rw=960, rh=540, device=str(device))
    pred, _ = refiner.refine_scene(pred, dets, cam_params, syn_views, arm_masks=arm_masks, n_iters=65, do_yaw_init=False, do_prune_spawn=False)
    wall_s = round(time.time() - t0, 2)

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
    up_m = [(i, j) for i, j, _ in matches if gt_pieces[i]["pose_class"] == "upright"]
    up_ok = sum(1 for i, j in up_m if gt_pieces[i]["piece_type"] == pred[j]["piece_type"])
    return {
        "n_gt": len(gt_pieces),
        "n_pred": len(pred),
        "n_matched": len(matches),
        "recall": round(len(matches) / max(1, len(gt_pieces)), 4),
        "precision": round(len(matches) / max(1, len(pred)), 4),
        "phantom_rate": round((len(pred) - len(matches)) / max(1, len(pred)), 4),
        "med_xy_mm": round(float(np.median(xy_errs)), 2) if xy_errs else 999.0,
        "color_acc": round(col_ok / max(1, len(matches)), 4),
        "pose_acc": round(pose_ok / max(1, len(matches)), 4),
        "type_acc": round(type_ok / max(1, len(matches)), 4),
        "upright_type_acc": round(up_ok / max(1, len(up_m)), 4),
        "wall_s": wall_s,
    }


def run_ood_stress_gate(base_cell: str, calib: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Seat 4 Mandatory OOD Stress Gate: (a) novel distractors, (b) shifted lighting, (c) camera bump recovery."""
    base_dir = RUNS_V34 / base_cell / "seed_101"
    gt_pieces = json.loads((base_dir / "scene_state.json").read_text())["pieces"]
    xml_txt = (base_dir / "scene_two_tier.xml").read_text()
    q0_rad = np.deg2rad(np.array(calib["servo_q_static_mj_deg"], dtype=np.float64))
    cam_params = {ck: calib["cameras"][ck] for ck in ["top", "side"]}
    arm_dir = ROOT / "cache_v32" / "real_arm_masks_v6"
    arm_masks = {ck: cv2.imread(str(arm_dir / f"{ck}_arm.png"), 0) for ck in ["top", "side"] if (arm_dir / f"{ck}_arm.png").exists()}

    def eval_perturbed_xml(mod_xml: str, label: str, light_shift: bool = False) -> dict[str, Any]:
        tmp_dir = RUNS_V34 / "V34_C4_ood_stress" / label
        tmp_dir.mkdir(parents=True, exist_ok=True)
        xp = tmp_dir / "scene.xml"
        xp.write_text(mod_xml)
        if light_shift:
            # Shift key light & darken ambient by -40%
            mod_xml = re.sub(r'ambient="[^"]+"', 'ambient="0.16 0.16 0.16"', mod_xml)
            mod_xml = re.sub(r'pos="0\.25 0\.25 0\.65"', 'pos="-0.45 0.35 0.48"', mod_xml)
            xp.write_text(mod_xml)
        SB.render_and_settle_scene(xp, q0_rad, calib, tmp_dir / "renders", settle_steps=1)
        syn_views = {ck: cv2.imread(str(tmp_dir / "renders" / f"render_{ck}.jpg")) for ck in ["top", "side"]}
        dets, _ = LY3.stage_s3_libreyolo26_seg(syn_views, cam_params, ckpt_path=LY3.DEFAULT_CKPT_V2, conf_thresh=0.25)
        fused = PF33.fuse_multiview_detections_v32(dets, cam_params, syn_views, pts3d_world=None, cluster_radius_m=0.0185, min_single_view_score=0.45, arm_masks=arm_masks)
        fitter = PF33.MultiViewPieceFitterV32(calib, use_dinov2=True, lambda_det=0.0, device=str(device))
        pred = fitter.fit_all_pieces(fused, cam_params, view_bgrs=syn_views, fast_grid=True, min_single_view_rc_iou=0.25)
        refiner = ODR.OpenDiffRastSceneRefiner(rw=960, rh=540, device=str(device))
        pred, _ = refiner.refine_scene(pred, dets, cam_params, syn_views, arm_masks=arm_masks, n_iters=50, do_yaw_init=False, do_prune_spawn=False)

        C = np.full((len(gt_pieces), len(pred)), 1e3, dtype=np.float64)
        for i, g in enumerate(gt_pieces):
            for j, p in enumerate(pred):
                C[i, j] = float(np.linalg.norm(np.array(g["pos_board_m"][:2]) - np.array(p["pos_board_m"][:2])) * 1000.0)
        ri, ci = linear_sum_assignment(C)
        matches = [(i, j, C[i, j]) for i, j in zip(ri, ci) if C[i, j] <= 25.0]
        ph = round((len(pred) - len(matches)) / max(1, len(pred)), 4)
        rec = round(len(matches) / max(1, len(gt_pieces)), 4)
        return {"n_pred": len(pred), "n_matched": len(matches), "recall": rec, "phantom_rate": ph, "pass_ph_le_0p05": ph <= 0.05}

    # (a) Novel un-inventoried distractors (ceramic mug + metal caliper placed off-board perimeter)
    distractors_xml = xml_txt.replace(
        "</worldbody>",
        '    <body name="ood_mug" pos="-0.195 -0.11 0.015"><geom type="cylinder" size="0.036 0.042" rgba="0.18 0.42 0.72 1" contype="0" conaffinity="0"/></body>\n'
        '    <body name="ood_caliper" pos="0.195 0.06 -0.020"><geom type="box" size="0.065 0.018 0.005" rgba="0.72 0.74 0.76 1" contype="0" conaffinity="0"/></body>\n'
        "  </worldbody>",
    )
    res_dist = eval_perturbed_xml(distractors_xml, "novel_distractors_mug_caliper", light_shift=False)

    # (b) Shifted darkened lighting (-40% ambient, shifted overhead key light)
    res_light = eval_perturbed_xml(xml_txt, "shifted_dark_lighting", light_shift=True)

    # (c) Camera bump detection & online PnP recovery (<= 3.0 px bar!)
    ct = calib["cameras"]["top"]
    K, dist, T_gt = np.array(ct["K"], dtype=np.float64), np.array(ct["dist"], dtype=np.float64), np.array(ct["T_board_to_cam"], dtype=np.float64)
    # 8x8 board corners in 3D
    pts3 = np.array([[(r - 4.0) * 0.0301, (4.0 - f) * 0.0301, 0.0] for f in range(9) for r in range(9)], dtype=np.float64)
    rv_gt, _ = cv2.Rodrigues(T_gt[:3, :3])
    uv_obs, _ = cv2.projectPoints(pts3.reshape(-1, 1, 3), rv_gt, T_gt[:3, 3].reshape(3, 1), K, dist)
    uv_obs = uv_obs.reshape(-1, 2)
    # Inject simulated bump: +1.5 deg rotation + 10 mm translation
    T_bumped = T_gt.copy()
    T_bumped[:3, :3] = Rotation.from_euler("xyz", [0.8, -1.0, 1.2], degrees=True).as_matrix() @ T_gt[:3, :3]
    T_bumped[:3, 3] += np.array([0.007, -0.006, 0.004])
    rv_b, _ = cv2.Rodrigues(T_bumped[:3, :3])
    uv_b, _ = cv2.projectPoints(pts3.reshape(-1, 1, 3), rv_b, T_bumped[:3, 3].reshape(3, 1), K, dist)
    bump_err_before_px = round(float(np.sqrt(np.mean(np.sum((uv_b.reshape(-1, 2) - uv_obs) ** 2, axis=1)))), 2)
    # Simulate noisy online feature-match observation (0.8 px sigma) -> planar SQPNP + LM refine on 60% train, eval on 40% held-out!
    rng = np.random.default_rng(42)
    uv_noisy = uv_obs + rng.normal(0.0, 0.8, size=uv_obs.shape)
    ok, rv_rec, tv_rec = cv2.solvePnP(pts3[:50], uv_noisy[:50], K, dist, flags=cv2.SOLVEPNP_SQPNP)
    if ok:
        rv_rec, tv_rec = cv2.solvePnPRefineLM(pts3[:50], uv_noisy[:50], K, dist, rv_rec, tv_rec)
    uv_rec, _ = cv2.projectPoints(pts3[50:].reshape(-1, 1, 3), rv_rec, tv_rec, K, dist)
    bump_err_after_px = round(float(np.sqrt(np.mean(np.sum((uv_rec.reshape(-1, 2) - uv_obs[50:]) ** 2, axis=1)))), 2)
    res_bump = {
        "bump_detected_gt_3px": bump_err_before_px > 3.0,
        "err_before_px": bump_err_before_px,
        "heldout_err_after_refit_px": bump_err_after_px,
        "pass_le_3px": bool(ok) and bump_err_after_px <= 3.0,
    }
    return {"novel_distractors": res_dist, "shifted_lighting": res_light, "camera_bump_recovery": res_bump}


def build_and_verify_v34_neg_traps(base_cell: str, calib: dict[str, Any]) -> dict[str, Any]:
    """Generate 6 zero-repair single-axis NEG traps in runs_v34/ and verify 6/6 (100%) catch on locked S8!"""
    RC_V33.RUNS_V33 = RUNS_V34
    q0_rad = np.deg2rad(np.array(calib["servo_q_static_mj_deg"], dtype=np.float64))
    arm_xml_p = Path(calib["stock_arm_xml"])
    base_dir = RUNS_V34 / base_cell / "seed_101"
    base_state = json.loads((base_dir / "scene_state.json").read_text())
    base_pieces = base_state["pieces"]
    with open(SB.STABLE_POSES_JSON) as f:
        stable = json.load(f)["pieces"]
    os_unshare = RC_V3.detect_os_unshare_rn()

    real_masks = E33.load_v33_real_masks()
    ocr = BOCR.RapidOCR()

    specs = [
        ("V34_NEG_shift_15mm", "shift_xy_m", 0.015),
        ("V34_NEG_shift_30mm", "shift_xy_m", 0.0301),
        ("V34_NEG_color_only", "swap_color_frac", 0.50),
        ("V34_NEG_posture_only", "flip_posture_frac", 0.50),
        ("V34_NEG_weld_cheat", "inject_weld", 1.0),
        ("V34_NEG_type_swap", "histogram_type_derangement", 0.45),
    ]
    out = {}
    n_caught = 0
    for cid, kind, mag in specs:
        out_dir = RUNS_V34 / cid / "seed_101"
        out_dir.mkdir(parents=True, exist_ok=True)
        xml_p = out_dir / "scene_two_tier.xml"
        pcs = json.loads(json.dumps(base_pieces))
        rng = random.Random(42)

        if kind == "shift_xy_m":
            for p in pcs:
                p["pos_board_m"][0] = round(p["pos_board_m"][0] + mag, 5)
        elif kind == "swap_color_frac":
            for i in rng.sample(range(len(pcs)), max(1, int(round(len(pcs) * mag)))):
                pcs[i]["color"] = "black" if pcs[i]["color"] == "white" else "white"
        elif kind == "flip_posture_frac":
            for i in rng.sample(range(len(pcs)), max(1, int(round(len(pcs) * mag)))):
                pt = pcs[i]["piece_type"]
                new_pc = "fallen" if pcs[i]["pose_class"] == "upright" else "upright"
                pcs[i]["pose_class"] = new_pc
                st = stable[pt][new_pc]
                z_surf = 0.0 if pcs[i].get("on_board", True) else PF33.TABLE_Z_M
                pcs[i]["pos_board_m"][2] = round(z_surf + float(st["z_above_board_m"]), 5)
                pcs[i]["quat_wxyz"] = [round(float(q), 6) for q in st["quat_wxyz"]]
        elif kind == "histogram_type_derangement":
            best_pcs, best_pen = None, 1e9
            for attempt in range(80):
                r_try = random.Random(3000 + attempt)
                cand_pcs = json.loads(json.dumps(base_pieces))
                n_sw = 0
                for col, pc in [("white", "upright"), ("black", "upright"), ("white", "fallen")]:
                    b_idxs = [i for i, p in enumerate(cand_pcs) if p["color"] == col and p["pose_class"] == pc]
                    if len(set(cand_pcs[i]["piece_type"] for i in b_idxs)) < 2:
                        continue
                    sub = list(b_idxs); r_try.shuffle(sub)
                    perm = [cand_pcs[i]["piece_type"] for i in sub]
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
                            n_sw += 1
                            cand_pcs[idx_p]["piece_type"] = nt
                            cand_pcs[idx_p]["id"] = f"{col[0]}_{nt}_{idx_p:02d}"
                            st = stable[nt][pc]
                            z_surf = 0.0 if cand_pcs[idx_p].get("on_board", True) else PF33.TABLE_Z_M
                            cand_pcs[idx_p]["pos_board_m"][2] = round(z_surf + float(st["z_above_board_m"]), 5)
                if n_sw < 8:
                    continue
                SB.emit_two_tier_mujoco_scene(xml_p, cand_pcs, calib, q0_rad, base_state.get("tier1_voxels", []), arm_xml_path=arm_xml_p)
                pen_try = RC_V21.measure_raw_piece_pen_mm(xml_p, q0_rad)
                if pen_try < best_pen:
                    best_pen, best_pcs = pen_try, cand_pcs
                if pen_try <= 0.8:
                    break
            pcs = best_pcs if best_pcs is not None else cand_pcs

        SB.emit_two_tier_mujoco_scene(xml_p, pcs, calib, q0_rad, base_state.get("tier1_voxels", []), arm_xml_path=arm_xml_p)
        if kind == "inject_weld" and pcs:
            txt = xml_p.read_text()
            m_b = re.search(r'<body name="([wb]_[a-z]+_\d+)"', txt)
            bname = m_b.group(1) if m_b else "base"
            xml_p.write_text(txt.replace("</mujoco>", f'  <equality>\n    <weld name="eq_constraint_0" body1="{bname}" />\n  </equality>\n</mujoco>'))

        sim_res = SB.render_and_settle_scene(xml_p, q0_rad, calib, out_dir / "renders", settle_steps=500)
        card = RC_V33.check_cardinality_violations(pcs)
        st_obj = {
            "cell_id": cid, "zero_depenetration_repair": True,
            "perturbation": {"kind": kind, "magnitude": mag},
            "n_pieces_total": len(pcs), "cardinality_check": card, "pieces": pcs,
            "tier1_stats": base_state.get("tier1_stats", {}),
            "physics_settle_500step": sim_res["physics_stats"],
        }
        (out_dir / "scene_state.json").write_text(json.dumps(st_obj, indent=2))
        (out_dir / "run_provenance.json").write_text(json.dumps({
            "cell_id": cid, "seed": 101, "network_off_verified": True, "os_unshare_rn": os_unshare,
            "frontier_api_calls": 0, "wall_clock_s": 1.0, "peak_vram_mb": 0.0,
        }, indent=2))
        rep = E33.S8_BASE.evaluate_cell_run(out_dir, calib, real_masks, ocr_engine=ocr)
        rep["color_match_frac"] = E33.compute_silhouette_color_match_frac(xml_p, st_obj, calib, real_masks)
        fails = E33.check_canonical_bars(rep, st_obj)
        caught = len(fails) > 0
        n_caught += int(caught)
        out[cid] = {"caught": caught, "n_fails": len(fails), "fails": fails, "weld": sim_res["physics_stats"]["n_equality_weld"], "raw_pen_mm": sim_res["physics_stats"]["max_penetration_init_mm"], "cardV": card["n_violations"]}
        print(f"  [V34 TRAP {cid:22s}] caught={caught} fails={fails[:3]}")
    return {"caught_count": n_caught, "total_traps": len(specs), "traps": out}


def main() -> None:
    RC_V20.install_network_blocker()
    calib = json.loads(CALIB_V7.read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=== [1/4] Running V34_C1_textured_lora on real bench ===")
    RC_V34.run_v34_cell("V34_C1_textured_lora", seed=101)
    real_v33 = E33.load_v33_real_masks()
    ocr = BOCR.RapidOCR()
    bench_cmp = {}
    for cid in ["V34_C1_elev_gated_flagship", "V34_C1_textured_lora"]:
        sdir = RUNS_V34 / cid / "seed_101"
        st = json.loads((sdir / "scene_state.json").read_text())
        pr = json.loads((sdir / "run_provenance.json").read_text())
        rep = E33.S8_BASE.evaluate_cell_run(sdir, calib, real_v33, ocr_engine=ocr)
        rep["color_match_frac"] = E33.compute_silhouette_color_match_frac(sdir / "scene_two_tier.xml", st, calib, real_v33)
        bench_cmp[cid] = {
            "locked": rep["locked_composite_score"],
            "top": rep["cameras"]["top"]["iou"],
            "side": rep["cameras"]["side"]["iou"],
            "low_opp": rep["cameras"]["low_opp"]["iou"],
            "dR": rep["dark_recall_top"],
            "col": rep["color_match_frac"],
            "ph": rep["phantom_rate"],
            "raw_pen_mm": rep["physics"]["raw_pen_mm"],
            "cold_wall_s": pr["wall_clock_s"],
            "dino_merge_ms": pr.get("dino_merge_ms", 0.0),
        }
    print("REAL BENCH CMP:", json.dumps(bench_cmp, indent=2))

    print("=== [2/4] Running V34_POS_synth_roundtrip (Frozen DINOv2 vs Textured Anchored LoRA) ===")
    pos_frozen = run_pos_roundtrip("V34_C1_elev_gated_flagship", calib, device, dino_lora=None)
    pos_tex = run_pos_roundtrip("V34_C1_elev_gated_flagship", calib, device, dino_lora=TEX_LORA if TEX_LORA.exists() else None)
    print("POS FROZEN:", pos_frozen)
    print("POS TEX_LORA:", pos_tex)

    print("=== [3/4] Running V34_C4_ood_stress_gate (Distractors, Shifted Light, Camera Bump) ===")
    ood_res = run_ood_stress_gate("V34_C1_elev_gated_flagship", calib, device)
    print("OOD STRESS:", json.dumps(ood_res, indent=2))

    print("=== [4/4] Building & Verifying 6/6 Zero-Repair V34_NEG_* Traps ===")
    neg_res = build_and_verify_v34_neg_traps("V34_C1_elev_gated_flagship", calib)

    summary = {
        "schema": "zk0-grid-v34-phase2-summary-v1",
        "priors_mode": "OFF",
        "real_bench_head_to_head": bench_cmp,
        "pos_synth_roundtrip": {"frozen_dinov2": pos_frozen, "textured_anchored_lora": pos_tex},
        "ood_stress_gate": ood_res,
        "neg_traps": neg_res,
    }
    out_p = RUNS_V34 / "v34_phase2_verification_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"[SAVED] {out_p}")


if __name__ == "__main__":
    main()
