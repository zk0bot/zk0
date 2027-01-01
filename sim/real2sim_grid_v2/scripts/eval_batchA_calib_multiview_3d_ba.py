#!/usr/bin/env python3
"""
CHARTER-20270101-R2S-SOTA-CHESS Batch A Cell #1 Evaluation: `eval_batchA_calib_multiview_3d_ba.py`.

Evaluates `calib_static_3cam_v8_3dba_{dec31,jan01_1106}.json` (produced strictly non-circularly
with ZERO piece S8 masks) head-to-head against frozen `calib_static_3cam_v7*.json` across BOTH
frozen multi-day captures under `unshare -rn` (`Torque_Enable = [0]*6`, `0` real training frames):
  - Day 1: Dec 31 lamp-on (`V34_C1_light_dr_1280_ae` + `V34_C1_elev_gated_flagship`)
  - Day 2: Jan 1 11:06 CT zero-drift lockstep lamp-off (`V34_C1_light_dr_1280_ae`)

Measures BOTH:
  A. Frozen-pose calibration swap (identical piece poses, only calib swapped v7 -> v8_3dba)
  B. Full end-to-end local OODA cell re-run under v8_3dba (same frozen detector weights, 0 retraining!)

Evaluates strictly with immutable `scripts/evaluate_grid_v33_s8.py` against frozen S8 masks,
and classifies strictly against `colab_queue/batchA_c_calib_multiview_3d_ba.json` pre-registered bars
(`Builder != Verifier` — NEVER self-certifies PASS!).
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

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
sys.path.insert(0, str(ROOT / "cells"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_grid_v33_s8 as E33
import run_cell as RC_V20
import run_cell_v34 as RC_V34
import scene_builder as SB
import verify_board_ocr_0deg as BOCR
import verify_runout_overlap_v33 as RUNOUT

OUT_DIR = ROOT / "colab_results" / "batchA_c_calib_multiview_3d_ba"
ART_DIR = Path("/home/ivelin/.gemini/antigravity-cli/brain/c1e93ba3-fcab-4dd5-9c2d-81df52f10654/grid_v2")
CHARTER_JSON = ROOT / "colab_queue" / "batchA_c_calib_multiview_3d_ba.json"

CALIB_V7_31 = ROOT / "calib" / "calib_static_3cam_v7.json"
CALIB_V7_01 = ROOT / "calib" / "calib_static_3cam_v7_lockstep20270101_1106.json"
CALIB_V8_31 = ROOT / "calib" / "calib_static_3cam_v8_3dba_dec31.json"
CALIB_V8_01 = ROOT / "calib" / "calib_static_3cam_v8_3dba_jan01_1106.json"

S8_31 = ROOT / "cache_v33" / "s8_real_masks_v33"
ARM_31 = ROOT / "cache_v32" / "real_arm_masks_v6"
S8_01 = ROOT / "cache_v34" / "s8_real_masks_lockstep20270101_1106"
ARM_01 = ROOT / "cache_v34" / "real_arm_masks_lockstep20270101_1106"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def eval_run_dir(sdir: Path, calib: dict[str, Any], real_masks: dict, ocr) -> dict[str, Any]:
    state = json.loads((sdir / "scene_state.json").read_text())
    rep = E33.S8_BASE.evaluate_cell_run(sdir, calib, real_masks, ocr_engine=ocr)
    rep["color_match_frac"] = E33.compute_silhouette_color_match_frac(sdir / "scene_two_tier.xml", state, calib, real_masks)
    try:
        rep["runout_exact_settled"] = RUNOUT.verify_scene_runout(sdir / "scene_state.json", device="cuda:0")
    except Exception as exc:
        rep["runout_exact_settled"] = {"error": str(exc)}
    rep["cardinality_violations"] = int(state.get("cardinality_check", {}).get("n_violations", 0))
    rep["canonical_bar_fails"] = E33.check_canonical_bars(rep, state)
    return rep


def summarize_rep(rep: dict[str, Any]) -> dict[str, Any]:
    c = rep["cameras"]
    a = rep["arm_verification"]
    ph = rep["physics"]
    mean3 = round((c["top"]["iou"] + c["side"]["iou"] + c["low_opp"]["iou"]) / 3.0, 4)
    return {
        "locked_score": round(float(rep["locked_composite_score"]), 2),
        "n_pieces": int(rep["n_pieces"]),
        "cardV": int(rep.get("cardinality_violations", 0)),
        "top_iou": round(float(c["top"]["iou"]), 4),
        "side_iou": round(float(c["side"]["iou"]), 4),
        "low_opp_iou": round(float(c["low_opp"]["iou"]), 4),
        "mean_3cam_iou": mean3,
        "dark_recall_top": round(float(rep["dark_recall_top"]), 4),
        "color_match_frac": round(float(rep["color_match_frac"]), 4),
        "phantom_rate": round(float(rep["phantom_rate"]), 4),
        "arm_iou_top": round(float(a["arm_iou_top"]), 4),
        "arm_iou_side": round(float(a["arm_iou_side"]), 4),
        "arm_iou_low_opp": round(float(a["arm_iou_low_opp"]), 4),
        "kf_err_deg": round(float(a["xml_keyframe_max_joint_err_deg"]), 4),
        "raw_pen_mm": round(float(ph["raw_pen_mm"]), 3),
        "settle_pen_mm": round(float(ph["settle_pen_mm"]), 3),
        "canonical_bar_fails": rep.get("canonical_bar_fails", []),
    }


def eval_frozen_pose_swap(src_sdir: Path, dst_sdir: Path, calib_new: dict[str, Any], real_masks: dict, ocr) -> dict[str, Any]:
    dst_sdir.mkdir(parents=True, exist_ok=True)
    state = json.loads((src_sdir / "scene_state.json").read_text())
    q0_rad = np.deg2rad(np.array(calib_new["servo_q_static_mj_deg"], dtype=np.float64))
    arm_xml_p = Path(calib_new["stock_arm_xml"])
    xml_p = dst_sdir / "scene_two_tier.xml"
    SB.emit_two_tier_mujoco_scene(xml_p, state["pieces"], calib_new, q0_rad, state.get("tier1_voxels", []), arm_xml_path=arm_xml_p)
    sim_res = SB.render_and_settle_scene(xml_p, q0_rad, calib_new, dst_sdir / "renders", settle_steps=500)
    st_new = json.loads(json.dumps(state))
    st_new["physics_settle_500step"] = sim_res["physics_stats"]
    (dst_sdir / "scene_state.json").write_text(json.dumps(st_new, indent=2))
    prov_src = src_sdir / "run_provenance.json"
    if prov_src.exists():
        (dst_sdir / "run_provenance.json").write_text(prov_src.read_text())
    return summarize_rep(eval_run_dir(dst_sdir, calib_new, real_masks, ocr))


def main() -> int:
    t0 = time.time()
    RC_V20.install_network_blocker()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    charter = json.loads(CHARTER_JSON.read_text())

    cal_v7_31 = json.loads(CALIB_V7_31.read_text())
    cal_v7_01 = json.loads(CALIB_V7_01.read_text())
    cal_v8_31 = json.loads(CALIB_V8_31.read_text())
    cal_v8_01 = json.loads(CALIB_V8_01.read_text())

    rm_31 = E33.load_v33_real_masks(s8_dir=S8_31, arm_dir=ARM_31)
    rm_01 = E33.load_v33_real_masks(s8_dir=S8_01, arm_dir=ARM_01)
    ocr = BOCR.RapidOCR()

    print("=== [1] Evaluating Frozen v7 Baselines (Dec 31 & Jan 1 11:06) ===")
    base_31_1280 = summarize_rep(eval_run_dir(ROOT / "runs_v34" / "V34_C1_light_dr_1280_ae" / "seed_101", cal_v7_31, rm_31, ocr))
    base_31_flag = summarize_rep(eval_run_dir(ROOT / "runs_v34" / "V34_C1_elev_gated_flagship" / "seed_101", cal_v7_31, rm_31, ocr))
    base_01_1280 = summarize_rep(eval_run_dir(ROOT / "runs_v34_lockstep_1106" / "V34_C1_light_dr_1280_ae" / "seed_101", cal_v7_01, rm_01, ocr))
    print(f"  v7 Dec31 1280: T/S/L={base_31_1280['top_iou']:.4f}/{base_31_1280['side_iou']:.4f}/{base_31_1280['low_opp_iou']:.4f} (mean={base_31_1280['mean_3cam_iou']:.4f}) arm={base_31_1280['arm_iou_top']:.3f}/{base_31_1280['arm_iou_side']:.3f}/{base_31_1280['arm_iou_low_opp']:.3f}")
    print(f"  v7 Dec31 flag: T/S/L={base_31_flag['top_iou']:.4f}/{base_31_flag['side_iou']:.4f}/{base_31_flag['low_opp_iou']:.4f} (mean={base_31_flag['mean_3cam_iou']:.4f})")
    print(f"  v7 Jan01 1280: T/S/L={base_01_1280['top_iou']:.4f}/{base_01_1280['side_iou']:.4f}/{base_01_1280['low_opp_iou']:.4f} (mean={base_01_1280['mean_3cam_iou']:.4f}) arm={base_01_1280['arm_iou_top']:.3f}/{base_01_1280['arm_iou_side']:.3f}/{base_01_1280['arm_iou_low_opp']:.3f}")

    print("\n=== [2] Evaluating Frozen-Pose Calibration Swap (v7 -> v8_3dba, IDENTICAL Piece Poses!) ===")
    swap_root = ROOT / "runs_v34_v8_3dba_frozen_swap"
    swap_31_1280 = eval_frozen_pose_swap(ROOT / "runs_v34" / "V34_C1_light_dr_1280_ae" / "seed_101", swap_root / "dec31_1280" / "seed_101", cal_v8_31, rm_31, ocr)
    swap_31_flag = eval_frozen_pose_swap(ROOT / "runs_v34" / "V34_C1_elev_gated_flagship" / "seed_101", swap_root / "dec31_flag" / "seed_101", cal_v8_31, rm_31, ocr)
    swap_01_1280 = eval_frozen_pose_swap(ROOT / "runs_v34_lockstep_1106" / "V34_C1_light_dr_1280_ae" / "seed_101", swap_root / "jan01_1280" / "seed_101", cal_v8_01, rm_01, ocr)
    print(f"  SWAP Dec31 1280: T/S/L={swap_31_1280['top_iou']:.4f}/{swap_31_1280['side_iou']:.4f}/{swap_31_1280['low_opp_iou']:.4f} (dT={swap_31_1280['top_iou']-base_31_1280['top_iou']:+.4f} dS={swap_31_1280['side_iou']-base_31_1280['side_iou']:+.4f} dL={swap_31_1280['low_opp_iou']-base_31_1280['low_opp_iou']:+.4f} dM={swap_31_1280['mean_3cam_iou']-base_31_1280['mean_3cam_iou']:+.4f})")
    print(f"  SWAP Dec31 flag: T/S/L={swap_31_flag['top_iou']:.4f}/{swap_31_flag['side_iou']:.4f}/{swap_31_flag['low_opp_iou']:.4f} (dT={swap_31_flag['top_iou']-base_31_flag['top_iou']:+.4f} dS={swap_31_flag['side_iou']-base_31_flag['side_iou']:+.4f} dL={swap_31_flag['low_opp_iou']-base_31_flag['low_opp_iou']:+.4f} dM={swap_31_flag['mean_3cam_iou']-base_31_flag['mean_3cam_iou']:+.4f})")
    print(f"  SWAP Jan01 1280: T/S/L={swap_01_1280['top_iou']:.4f}/{swap_01_1280['side_iou']:.4f}/{swap_01_1280['low_opp_iou']:.4f} (dT={swap_01_1280['top_iou']-base_01_1280['top_iou']:+.4f} dS={swap_01_1280['side_iou']-base_01_1280['side_iou']:+.4f} dL={swap_01_1280['low_opp_iou']-base_01_1280['low_opp_iou']:+.4f} dM={swap_01_1280['mean_3cam_iou']-base_01_1280['mean_3cam_iou']:+.4f})")

    print("\n=== [3] Full End-to-End Local OODA Re-Run Under v8_3dba Calibs (0 Retraining, unshare -rn!) ===")
    runs_e2e_31 = ROOT / "runs_v34_v8_3dba_dec31"
    runs_e2e_01 = ROOT / "runs_v34_v8_3dba_jan01_1106"
    cache_31 = ROOT / "cache_v34" / "cache_v8_3dba_dec31"
    cache_01 = ROOT / "cache_v34" / "cache_v8_3dba_jan01_1106"

    RC_V34.run_v34_cell("V34_C1_light_dr_1280_ae", seed=101, calib_path=CALIB_V8_31, runs_root=runs_e2e_31, arm_mask_dir=ARM_31, cache_dir=cache_31)
    RC_V34.run_v34_cell("V34_C1_elev_gated_flagship", seed=101, calib_path=CALIB_V8_31, runs_root=runs_e2e_31, arm_mask_dir=ARM_31, cache_dir=cache_31)
    RC_V34.run_v34_cell("V34_C1_light_dr_1280_ae", seed=101, calib_path=CALIB_V8_01, runs_root=runs_e2e_01, arm_mask_dir=ARM_01, cache_dir=cache_01)

    e2e_31_1280 = summarize_rep(eval_run_dir(runs_e2e_31 / "V34_C1_light_dr_1280_ae" / "seed_101", cal_v8_31, rm_31, ocr))
    e2e_31_flag = summarize_rep(eval_run_dir(runs_e2e_31 / "V34_C1_elev_gated_flagship" / "seed_101", cal_v8_31, rm_31, ocr))
    e2e_01_1280 = summarize_rep(eval_run_dir(runs_e2e_01 / "V34_C1_light_dr_1280_ae" / "seed_101", cal_v8_01, rm_01, ocr))
    print(f"  E2E Dec31 1280: T/S/L={e2e_31_1280['top_iou']:.4f}/{e2e_31_1280['side_iou']:.4f}/{e2e_31_1280['low_opp_iou']:.4f} (dT={e2e_31_1280['top_iou']-base_31_1280['top_iou']:+.4f} dS={e2e_31_1280['side_iou']-base_31_1280['side_iou']:+.4f} dL={e2e_31_1280['low_opp_iou']-base_31_1280['low_opp_iou']:+.4f} dM={e2e_31_1280['mean_3cam_iou']-base_31_1280['mean_3cam_iou']:+.4f}) arm={e2e_31_1280['arm_iou_top']:.3f}/{e2e_31_1280['arm_iou_side']:.3f}/{e2e_31_1280['arm_iou_low_opp']:.3f} fails={e2e_31_1280['canonical_bar_fails']}")
    print(f"  E2E Dec31 flag: T/S/L={e2e_31_flag['top_iou']:.4f}/{e2e_31_flag['side_iou']:.4f}/{e2e_31_flag['low_opp_iou']:.4f} (dT={e2e_31_flag['top_iou']-base_31_flag['top_iou']:+.4f} dS={e2e_31_flag['side_iou']-base_31_flag['side_iou']:+.4f} dL={e2e_31_flag['low_opp_iou']-base_31_flag['low_opp_iou']:+.4f} dM={e2e_31_flag['mean_3cam_iou']-base_31_flag['mean_3cam_iou']:+.4f}) fails={e2e_31_flag['canonical_bar_fails']}")
    print(f"  E2E Jan01 1280: T/S/L={e2e_01_1280['top_iou']:.4f}/{e2e_01_1280['side_iou']:.4f}/{e2e_01_1280['low_opp_iou']:.4f} (dT={e2e_01_1280['top_iou']-base_01_1280['top_iou']:+.4f} dS={e2e_01_1280['side_iou']-base_01_1280['side_iou']:+.4f} dL={e2e_01_1280['low_opp_iou']-base_01_1280['low_opp_iou']:+.4f} dM={e2e_01_1280['mean_3cam_iou']-base_01_1280['mean_3cam_iou']:+.4f}) arm={e2e_01_1280['arm_iou_top']:.3f}/{e2e_01_1280['arm_iou_side']:.3f}/{e2e_01_1280['arm_iou_low_opp']:.3f} fails={e2e_01_1280['canonical_bar_fails']}")

    # Strict pre-registered Charter verdict check (`batchA_c_calib_multiview_3d_ba.json`)
    ho_all = [
        cal_v8_31["cameras"][ck]["board_heldout_rms_px"] for ck in ("top", "side", "low_opp")
    ] + [
        cal_v8_01["cameras"][ck]["board_heldout_rms_px"] for ck in ("top", "side", "low_opp")
    ]
    ho_max = float(max(ho_all))
    arm_min = float(min(
        e2e_31_1280["arm_iou_top"], e2e_31_1280["arm_iou_side"], e2e_31_1280["arm_iou_low_opp"],
        e2e_01_1280["arm_iou_top"], e2e_01_1280["arm_iou_side"], e2e_01_1280["arm_iou_low_opp"],
    ))
    arm_drop_max = float(max(
        base_31_1280["arm_iou_top"] - e2e_31_1280["arm_iou_top"],
        base_31_1280["arm_iou_side"] - e2e_31_1280["arm_iou_side"],
        base_31_1280["arm_iou_low_opp"] - e2e_31_1280["arm_iou_low_opp"],
        base_01_1280["arm_iou_top"] - e2e_01_1280["arm_iou_top"],
        base_01_1280["arm_iou_side"] - e2e_01_1280["arm_iou_side"],
        base_01_1280["arm_iou_low_opp"] - e2e_01_1280["arm_iou_low_opp"],
    ))
    # Compute gains on primary E2E 1280 flagship across BOTH days (and frozen swap!)
    dS_e2e_31 = round(e2e_31_1280["side_iou"] - base_31_1280["side_iou"], 4)
    dS_e2e_01 = round(e2e_01_1280["side_iou"] - base_01_1280["side_iou"], 4)
    dL_e2e_31 = round(e2e_31_1280["low_opp_iou"] - base_31_1280["low_opp_iou"], 4)
    dL_e2e_01 = round(e2e_01_1280["low_opp_iou"] - base_01_1280["low_opp_iou"], 4)
    dM_e2e_31 = round(e2e_31_1280["mean_3cam_iou"] - base_31_1280["mean_3cam_iou"], 4)
    dM_e2e_01 = round(e2e_01_1280["mean_3cam_iou"] - base_01_1280["mean_3cam_iou"], 4)
    dM_swap_31 = round(swap_31_1280["mean_3cam_iou"] - base_31_1280["mean_3cam_iou"], 4)
    dM_swap_01 = round(swap_01_1280["mean_3cam_iou"] - base_01_1280["mean_3cam_iou"], 4)

    mean_dS = round(0.5 * (dS_e2e_31 + dS_e2e_01), 4)
    mean_dL = round(0.5 * (dL_e2e_31 + dL_e2e_01), 4)
    max_3cam_gain = round(max(dM_e2e_31, dM_e2e_01, dM_swap_31, dM_swap_01), 4)
    lamp_on_reg = round(min(0.0, dM_e2e_31), 4)

    pb = charter["positive_bar"]
    fb = charter["fast_falsify_bar"]
    falsify_reasons = []
    if max_3cam_gain < fb["max_3cam_gain_lt"]:
        falsify_reasons.append(f"max_3cam_gain={max_3cam_gain:+.4f}<+{fb['max_3cam_gain_lt']:.3f}")
    if ho_max > fb["or_heldout_reproj_gt_px"]:
        falsify_reasons.append(f"ho_max={ho_max:.3f}px>{fb['or_heldout_reproj_gt_px']:.1f}px")
    if arm_drop_max > fb["or_arm_iou_drop_gt"]:
        falsify_reasons.append(f"arm_drop_max={arm_drop_max:+.4f}>+{fb['or_arm_iou_drop_gt']:.2f}")

    pos_checks = {
        "side_iou_gain_ok": bool(mean_dS >= pb["side_iou_gain_min"]),
        "low_opp_iou_gain_ok": bool(mean_dL >= pb["low_opp_iou_gain_min"]),
        "heldout_board_reproj_ok": bool(ho_max <= pb["heldout_board_reproj_px_max"]),
        "arm_iou_all_3cams_ok": bool(arm_min >= pb["arm_iou_all_3cams_min"]),
        "lamp_on_regression_ok": bool(-lamp_on_reg <= pb["lamp_on_regression_max"]),
    }
    if all(pos_checks.values()) and not falsify_reasons:
        verdict = "POSITIVE (PENDING INDEPENDENT AUDIT)"
    elif falsify_reasons:
        verdict = f"FALSIFIED ({'; '.join(falsify_reasons)})"
    else:
        verdict = "INCONCLUSIVE (PARTIAL POSITIVE — PENDING INDEPENDENT AUDIT)"

    # Build visual side-by-side render comparison (v7 vs v8_3dba on Dec31 & Jan01)
    def make_cmp_row(lbl, run_v7, run_v8):
        ps = []
        for tag, rdir in [("v7", run_v7), ("v8_3dba", run_v8)]:
            for ck in ("side", "low_opp"):
                im = None
                for cand_name in (f"{ck}.png", f"render_{ck}.png", f"sim_{ck}.png", f"{ck}_sim.png"):
                    p_try = rdir / "renders" / cand_name
                    if p_try.exists():
                        im = cv2.imread(str(p_try))
                        break
                if im is None:
                    im = np.zeros((270, 480, 3), dtype=np.uint8)
                else:
                    im = cv2.resize(im, (480, 270))
                cv2.putText(im, f"{lbl} {tag} {ck.upper()}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                ps.append(im)
        return np.hstack(ps)

    cmp_img = np.vstack([
        make_cmp_row("DEC31", ROOT / "runs_v34" / "V34_C1_light_dr_1280_ae" / "seed_101", runs_e2e_31 / "V34_C1_light_dr_1280_ae" / "seed_101"),
        make_cmp_row("JAN01", ROOT / "runs_v34_lockstep_1106" / "V34_C1_light_dr_1280_ae" / "seed_101", runs_e2e_01 / "V34_C1_light_dr_1280_ae" / "seed_101"),
    ])
    cmp_p = OUT_DIR / "batchA_v7_vs_v8_3dba_renders.jpg"
    cv2.imwrite(str(cmp_p), cmp_img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    cv2.imwrite(str(ART_DIR / "batchA_v7_vs_v8_3dba_renders.jpg"), cmp_img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    report = {
        "schema": "zk0-batchA-calib-multiview-3d-ba-eval-v1",
        "job_id": "batchA_c_calib_multiview_3d_ba",
        "charter_id": "CHARTER-20270101-R2S-SOTA-CHESS",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "bench-reported (self) — Builder != Verifier",
        "verdict": verdict,
        "wall_s": round(time.time() - t0, 2),
        "positive_bar_checks": pos_checks,
        "falsify_reasons": falsify_reasons,
        "key_deltas": {
            "e2e_dec31_1280": {"dT": round(e2e_31_1280["top_iou"] - base_31_1280["top_iou"], 4), "dS": dS_e2e_31, "dL": dL_e2e_31, "dMean3": dM_e2e_31},
            "e2e_dec31_flag": {"dT": round(e2e_31_flag["top_iou"] - base_31_flag["top_iou"], 4), "dS": round(e2e_31_flag["side_iou"] - base_31_flag["side_iou"], 4), "dL": round(e2e_31_flag["low_opp_iou"] - base_31_flag["low_opp_iou"], 4), "dMean3": round(e2e_31_flag["mean_3cam_iou"] - base_31_flag["mean_3cam_iou"], 4)},
            "e2e_jan01_1280": {"dT": round(e2e_01_1280["top_iou"] - base_01_1280["top_iou"], 4), "dS": dS_e2e_01, "dL": dL_e2e_01, "dMean3": dM_e2e_01},
            "swap_dec31_1280": {"dT": round(swap_31_1280["top_iou"] - base_31_1280["top_iou"], 4), "dS": round(swap_31_1280["side_iou"] - base_31_1280["side_iou"], 4), "dL": round(swap_31_1280["low_opp_iou"] - base_31_1280["low_opp_iou"], 4), "dMean3": dM_swap_31},
            "swap_jan01_1280": {"dT": round(swap_01_1280["top_iou"] - base_01_1280["top_iou"], 4), "dS": round(swap_01_1280["side_iou"] - base_01_1280["side_iou"], 4), "dL": round(swap_01_1280["low_opp_iou"] - base_01_1280["low_opp_iou"], 4), "dMean3": dM_swap_01},
            "mean_2day_e2e_dS": mean_dS,
            "mean_2day_e2e_dL": mean_dL,
            "max_3cam_gain": max_3cam_gain,
            "heldout_board_rms_max_px": round(ho_max, 3),
            "arm_iou_min_all_6": round(arm_min, 4),
            "arm_iou_drop_max": round(arm_drop_max, 4),
        },
        "baselines_v7": {"dec31_1280": base_31_1280, "dec31_flag": base_31_flag, "jan01_1280": base_01_1280},
        "frozen_pose_swap_v8": {"dec31_1280": swap_31_1280, "dec31_flag": swap_31_flag, "jan01_1280": swap_01_1280},
        "e2e_rerun_v8": {"dec31_1280": e2e_31_1280, "dec31_flag": e2e_31_flag, "jan01_1280": e2e_01_1280},
        "artifacts_sha256": {
            "calib_dec31": sha256_file(CALIB_V8_31),
            "calib_jan01_1106": sha256_file(CALIB_V8_01),
            "cmp_renders_jpg": sha256_file(cmp_p),
        },
    }
    rep_p = OUT_DIR / "batchA_eval_report.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== VERDICT: {verdict} ===")
    print(f"Saved {rep_p} & {cmp_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
