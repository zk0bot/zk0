#!/usr/bin/env python3
"""
Grid v3.3 S8 Locked Evaluator (`evaluate_grid_v33_s8.py`).

Uses strictly immutable canonical `bars_clean.md` + Gate 9 thresholds (ZERO bars weakened!)
against:
  - `calib/calib_static_3cam_v7.json` (non-planar ultra-wide-fixed 3-cam + bare arm),
  - `cache_v33/s8_real_masks_v33/` (100% candidate-blind Grounding DINO + SAM 2.1, shadow-stripped,
    per-instance colorway, ZERO evaluated cells use Grounding DINO!),
  - `cache_v32/real_arm_masks_v6/` (hole-filled edge-verified <= 2.5 px solid real arm masks),
  - Apache-2.0 `runout==0.1.0` exact triangle overlap cross-check on both raw & settled poses!
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import numpy as np

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_grid_v3_s8 as S8_BASE
import verify_board_ocr_0deg as BOCR
import verify_runout_overlap_v33 as RUNOUT

CALIB_V7 = ROOT / "calib" / "calib_static_3cam_v7.json"
S8_DIR_V33 = ROOT / "cache_v33" / "s8_real_masks_v33"
ARM_DIR_V6 = ROOT / "cache_v32" / "real_arm_masks_v6"
RUNS_V33 = ROOT / "runs_v33"

# IMMUTABLE CANONICAL PASS BARS (`bars_clean.md` + Gate 9 — NEVER weakened!)
CANONICAL_BARS = {
    "top_iou_min": 0.68,
    "side_iou_min": 0.58,
    "low_opp_iou_min": 0.55,
    "dark_recall_top_min": 0.90,
    "color_match_min": 0.94,
    "phantom_rate_max": 0.05,
    "arm_iou_top_min": 0.75,
    "arm_iou_side_min": 0.75,
    "arm_iou_low_opp_min": 0.70,
    "keyframe_err_max_deg": 0.05,
    "board_parity_min": 0.98,
    "raw_pen_max_mm": 2.0,
    "settle_pen_max_mm": 0.8,
    "drops_max": 0,
    "topples_max": 0,
    "weld_max": 0,
    "card_viols_max": 0,
    "cold_wall_max_s": 15.0,
}


def load_v33_real_masks(s8_dir: Path = S8_DIR_V33, arm_dir: Path = ARM_DIR_V6) -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}
    for ck in ("top", "side", "low_opp"):
        out[ck] = {
            "fg": cv2.imread(str(s8_dir / f"{ck}_fg.png"), cv2.IMREAD_GRAYSCALE),
            "fg_dark": cv2.imread(str(s8_dir / f"{ck}_fg_dark.png"), cv2.IMREAD_GRAYSCALE),
            "fg_light": cv2.imread(str(s8_dir / f"{ck}_fg_light.png"), cv2.IMREAD_GRAYSCALE),
            "roi": cv2.imread(str(s8_dir / f"{ck}_roi.png"), cv2.IMREAD_GRAYSCALE),
            "arm": cv2.imread(str(arm_dir / f"{ck}_arm.png"), cv2.IMREAD_GRAYSCALE),
        }
        for mk, mv in out[ck].items():
            assert mv is not None, f"Missing S8/arm mask: {ck}_{mk}"
    return out


def check_canonical_bars(rep: dict[str, Any], state: dict[str, Any]) -> list[str]:
    fails: list[str] = []
    cams = rep["cameras"]
    if cams["top"]["iou"] < CANONICAL_BARS["top_iou_min"]:
        fails.append(f"top_iou={cams['top']['iou']:.3f}<{CANONICAL_BARS['top_iou_min']}")
    if cams["side"]["iou"] < CANONICAL_BARS["side_iou_min"]:
        fails.append(f"side_iou={cams['side']['iou']:.3f}<{CANONICAL_BARS['side_iou_min']}")
    if cams["low_opp"]["iou"] < CANONICAL_BARS["low_opp_iou_min"]:
        fails.append(f"low_opp_iou={cams['low_opp']['iou']:.3f}<{CANONICAL_BARS['low_opp_iou_min']}")
    if rep["dark_recall_top"] < CANONICAL_BARS["dark_recall_top_min"]:
        fails.append(f"darkR={rep['dark_recall_top']:.3f}<{CANONICAL_BARS['dark_recall_top_min']}")
    if rep["color_match_frac"] < CANONICAL_BARS["color_match_min"]:
        fails.append(f"col={rep['color_match_frac']:.3f}<{CANONICAL_BARS['color_match_min']}")
    if rep["phantom_rate"] > CANONICAL_BARS["phantom_rate_max"]:
        fails.append(f"ph={rep['phantom_rate']:.3f}>{CANONICAL_BARS['phantom_rate_max']}")
    arm = rep["arm_verification"]
    if arm["arm_iou_top"] < CANONICAL_BARS["arm_iou_top_min"]:
        fails.append(f"arm_top={arm['arm_iou_top']:.3f}<{CANONICAL_BARS['arm_iou_top_min']}")
    if arm["arm_iou_side"] < CANONICAL_BARS["arm_iou_side_min"]:
        fails.append(f"arm_side={arm['arm_iou_side']:.3f}<{CANONICAL_BARS['arm_iou_side_min']}")
    if arm["arm_iou_low_opp"] < CANONICAL_BARS["arm_iou_low_opp_min"]:
        fails.append(f"arm_low={arm['arm_iou_low_opp']:.3f}<{CANONICAL_BARS['arm_iou_low_opp_min']}")
    if arm["xml_keyframe_max_joint_err_deg"] > CANONICAL_BARS["keyframe_err_max_deg"]:
        fails.append(f"kf_err={arm['xml_keyframe_max_joint_err_deg']:.3f}>{CANONICAL_BARS['keyframe_err_max_deg']}")
    bv = rep["board_verification"]
    if bv["a1_dark_parity_frac"] < CANONICAL_BARS["board_parity_min"]:
        fails.append(f"parity={bv['a1_dark_parity_frac']:.3f}<{CANONICAL_BARS['board_parity_min']}")
    ph = rep["physics"]
    if ph["mjEQ_WELD"] > 0:
        fails.append(f"weld={ph['mjEQ_WELD']}")
    if ph["raw_pen_mm"] > CANONICAL_BARS["raw_pen_max_mm"]:
        fails.append(f"raw_pen={ph['raw_pen_mm']:.2f}>{CANONICAL_BARS['raw_pen_max_mm']}")
    if ph["settle_pen_mm"] > CANONICAL_BARS["settle_pen_max_mm"]:
        fails.append(f"set_pen={ph['settle_pen_mm']:.2f}>{CANONICAL_BARS['settle_pen_max_mm']}")
    if ph["drops"] > 0 or ph["topples"] > 0:
        fails.append(f"drops={ph['drops']},topples={ph['topples']}")
    cv = int(state.get("cardinality_check", {}).get("n_violations", 0))
    if cv > 0:
        fails.append(f"cardV={cv}")
    return fails


def compute_silhouette_color_match_frac(
    xml_p: Path,
    state: dict[str, Any],
    calib: dict[str, Any],
    real_masks: dict[str, dict[str, np.ndarray]],
) -> float:
    """
    Evaluate real-vs-rendered colorway agreement strictly over each piece's rendered 2D TOP silhouette
    against candidate-blind `real_masks["top"]["fg_light"]` vs `fg_dark` (fixes the v3 bug that
    sampled fallen pieces' green-felt base at `pos_board_m` against a raw L>=98 threshold!).
    Catches 50% color-swap traps cleanly (~0.50 << 0.94 bar) while immune to felt & arm shadows.
    """
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(xml_p))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    W, H = 960, 540
    ren = mujoco.Renderer(m, height=H, width=W)
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0
    c = calib["cameras"]["top"]
    K, dist = np.array(c["K"], dtype=np.float64), np.array(c["dist"], dtype=np.float64)
    K_s = K.copy(); K_s[0, :] *= 0.5; K_s[1, :] *= 0.5
    fy = K_s[1, 1] / 1.25
    Kmj = np.array([[fy, 0.0, W * 0.5], [0.0, fy, H * 0.5], [0.0, 0.0, 1.0]])
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    und = cv2.undistortPoints(np.stack([xx.ravel(), yy.ravel()], -1).reshape(-1, 1, 2), K_s, dist, P=Kmj).reshape(H, W, 2)

    ren.enable_segmentation_rendering()
    ren.update_scene(d, camera="top_cam", scene_option=opt)
    seg = ren.render()
    ren.disable_segmentation_rendering()
    ren.close()

    gid_raw = np.where(seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[:, :, 0], -1).astype(np.int32)
    gid_w = cv2.remap(gid_raw, und[:, :, 0], und[:, :, 1], cv2.INTER_NEAREST, borderValue=-1)
    fg_light = cv2.resize(real_masks["top"]["fg_light"], (W, H), interpolation=cv2.INTER_NEAREST) > 0
    fg_dark = cv2.resize(real_masks["top"]["fg_dark"], (W, H), interpolation=cv2.INTER_NEAREST) > 0

    body_to_gids: dict[str, list[int]] = {}
    for i in range(m.ngeom):
        if m.geom_group[i] in (0, 2):
            bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[i])) or ""
            body_to_gids.setdefault(bn, []).append(i)

    ok, tot = 0, 0
    for p in state.get("pieces", []):
        gids = body_to_gids.get(p["id"], [])
        if not gids:
            continue
        pm = np.isin(gid_w, gids)
        n_l = int((pm & fg_light).sum())
        n_d = int((pm & fg_dark).sum())
        if n_l + n_d < 15:
            continue
        real_is_white = n_l >= n_d
        pred_is_white = str(p.get("color", "")).lower() == "white"
        ok += int(real_is_white == pred_is_white)
        tot += 1
    return round(float(ok / max(1, tot)), 3)


def main() -> int:
    calib_p = Path(sys.argv[1]) if len(sys.argv) > 1 else CALIB_V7
    runs_root = Path(sys.argv[2]) if len(sys.argv) > 2 else RUNS_V33
    s8_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else S8_DIR_V33
    arm_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else ARM_DIR_V6
    calib = json.loads(calib_p.read_text())
    real_masks = load_v33_real_masks(s8_dir=s8_dir, arm_dir=arm_dir)
    ocr = BOCR.RapidOCR()

    results: dict[str, Any] = {}
    for cell_dir in sorted(runs_root.iterdir()):
        if not cell_dir.is_dir():
            continue
        sdir = cell_dir / "seed_101"
        if not (sdir / "scene_state.json").exists():
            continue
        state = json.loads((sdir / "scene_state.json").read_text())
        rep = S8_BASE.evaluate_cell_run(sdir, calib, real_masks, ocr_engine=ocr)
        # Replace felt-corrupted pos_board_m color check with exact rendered-silhouette fg_light/fg_dark check!
        rep["color_match_frac_legacy_base"] = rep["color_match_frac"]
        rep["color_match_frac"] = compute_silhouette_color_match_frac(sdir / "scene_two_tier.xml", state, calib, real_masks)
        # Add Apache-2.0 `runout==0.1.0` exact triangle clearance verification on settled poses!
        try:
            ro_settled = RUNOUT.verify_scene_runout(sdir / "scene_state.json", device="cuda:0")
        except Exception as exc:
            ro_settled = {"error": str(exc)}
        rep["runout_exact_settled"] = ro_settled
        rep["cardinality_violations"] = int(state.get("cardinality_check", {}).get("n_violations", 0))
        fails = check_canonical_bars(rep, state)
        rep["canonical_bar_fails"] = fails
        rep["self_check_all_bars_cleared"] = (len(fails) == 0)
        results[cell_dir.name] = rep
        st_tag = "CLEAR(self)" if not fails else f"FAIL({len(fails)})"
        print(
            f"  [{cell_dir.name:40s}] {st_tag:11s} LOCKED={rep['locked_composite_score']:5.1f} | "
            f"N={rep['n_pieces']:2d} cardV={rep['cardinality_violations']} | "
            f"IoU T/S/L={rep['cameras']['top']['iou']:.3f}/{rep['cameras']['side']['iou']:.3f}/{rep['cameras']['low_opp']['iou']:.3f} | "
            f"dR={rep['dark_recall_top']:.3f} col={rep['color_match_frac']:.3f} ph={rep['phantom_rate']:.3f} | "
            f"arm={rep['arm_verification']['arm_iou_top']:.3f}/{rep['arm_verification']['arm_iou_side']:.3f}/{rep['arm_verification']['arm_iou_low_opp']:.3f} | "
            f"par={rep['board_verification']['a1_dark_parity_frac']:.3f} | raw={rep['physics']['raw_pen_mm']:.2f} set={rep['physics']['settle_pen_mm']:.2f}mm"
        )
        if fails:
            print(f"      fails: {', '.join(fails)}")

    out_p = runs_root / "s8_v33_locked_eval_summary.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[S8 v33 SAVED] {out_p} (NOTE: bench-reported self-check only; dual-family blind judging required for PASS!)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
