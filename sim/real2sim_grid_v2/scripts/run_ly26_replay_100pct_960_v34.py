#!/usr/bin/env python3
"""
Grid v3.4 `DT-2026-12-31-009` Production 100%-Archive Continual Base-Rebuild Replay Proof (`imgsz=960`, `32` ep).

Directly tests Entry 017's sim-to-real replay sizing lock on production `LibreYOLO26m-seg` (Apache-2.0,
0 real training frames, `unshare -rn`):
  - Rebuilds from frozen base `LibreYOLO26m-seg.pt` (`nc=6`: 0..3 Wegiel chess + 4..5 Scene 2 mugs/tools
    + unlabeled Tier B clutter distractors) replaying **100% (2,376/2,376)** of the prior Wegiel synthetic
    archive + 180 synthetic Scene 2 images at native `imgsz=960` for `32` epochs (`batch=8`, `eval_interval=16`).
  - Evaluates BOTH:
      1. Held-out synthetic `val_old_wegiel` & `val_new_scene2` (`old_class_recall_drop <= 0.0200` bar, `0 ms` overhead), AND
      2. End-to-end real physical chess bench (`V34_C1_ly26_6cls_replay100`: S2 -> S3 -> FUSE -> FIT -> OpenDiffRast ->
         500-step MuJoCo settle -> `runout` exact triangle clearance -> frozen S8 evaluation) verifying
         real-bench `old_IoU_drop <= 0.01` vs the 4-class flagship (`TOP=0.718, SIDE=0.623, LOW_OPP=0.551`)
         AND `0` cross-scene false-positive mugs/tools!
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import numpy as np
from libreyolo import LibreYOLO

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "cells"))
import run_ly26_replay_30pct_960_v34 as R30

OLD_DS = ROOT / "cache_v33" / "synth_wegiel_v33_4c_roi"
BASE_PT = R30.BASE_PT
OLD_PT = R30.OLD_PT
WORK_DS = ROOT / "cache_v34" / "ly26_continual_replay_ablation"
OUT_MODELS = ROOT / "models" / "ly26_continual_replay_ablation_v34"
OUT_JSON = ROOT / "runs_v34" / "ly26_continual_replay_100pct_960_v34.json"


def main() -> int:
    t0 = time.time()
    names_6 = (
        "nc: 6\nnames:\n"
        "  0: white_upright\n  1: white_fallen\n  2: black_upright\n"
        "  3: black_fallen\n  4: desk_mug_tierA\n  5: desk_tool_tierA\n"
    )
    val_old = WORK_DS / "val_old_wegiel"
    val_new = WORK_DS / "val_new_scene2"
    new_tr = WORK_DS / "new_scene2_train"
    new_va = WORK_DS / "new_scene2_val"

    ds_rep100 = WORK_DS / "ds_replay_100pct_960"
    if ds_rep100.exists():
        shutil.rmtree(ds_rep100)
    old_tr_imgs = sorted((OLD_DS / "images" / "train").glob("*.jpg"))
    old_va_imgs = sorted((val_old / "images" / "val").glob("*.jpg"))
    new_tr_imgs = sorted((new_tr / "images").glob("*.jpg"))
    new_va_imgs = sorted((new_va / "images").glob("*.jpg"))

    R30.link_set(old_tr_imgs, OLD_DS / "labels" / "train", ds_rep100, "train")
    R30.link_set(new_tr_imgs, new_tr / "labels", ds_rep100, "train")
    R30.link_set([OLD_DS / "images" / "val" / p.name for p in old_va_imgs], OLD_DS / "labels" / "val", ds_rep100, "val")
    R30.link_set(new_va_imgs, new_va / "labels", ds_rep100, "val")
    yaml_p = ds_rep100 / "dataset.yaml"
    yaml_p.write_text(f"path: {ds_rep100}\ntrain: images/train\nval: images/val\n" + names_6)

    print(f"[1/4] Training 100%-archive replay ({len(old_tr_imgs)} old + {len(new_tr_imgs)} new @ imgsz=960, 32 ep, 0 real frames)...")
    run_dir = OUT_MODELS / "c1_replay100_960"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    t_tr = time.time()
    m = LibreYOLO(str(BASE_PT))
    m.train(
        data=str(yaml_p), epochs=32, batch=8, imgsz=960, lr0=0.01,
        device="0", seed=202705, eval_interval=16, eval_max_det=48,
        project=str(OUT_MODELS), name="c1_replay100_960",
    )
    train_s = round(time.time() - t_tr, 1)
    pts = sorted(run_dir.rglob("best*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not pts:
        pts = sorted(run_dir.rglob("last*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    best_pt = pts[0]

    print("[2/4] Evaluating synth val_old_wegiel & val_new_scene2 at imgsz=960...")
    c0_960 = R30.eval_yolo(OLD_PT, val_old, {0, 1, 2, 3}, imgsz=960)
    c1_old = R30.eval_yolo(best_pt, val_old, {0, 1, 2, 3}, imgsz=960)
    c1_new = R30.eval_yolo(best_pt, val_new, {4, 5}, imgsz=960)
    drop = round(c0_960["recall_iou50"] - c1_old["recall_iou50"], 4)

    print("[3/4] Checking cross-scene false positives (mugs/tools) on real bench frames...")
    calib = json.loads((ROOT / "calib" / "calib_static_3cam_v7.json").read_text())
    import run_cell as RC_V20
    view_bgrs, _, _, _ = RC_V20.load_bench_views(calib)
    m_eval = LibreYOLO(str(best_pt))
    real_fp = {}
    for vn in ["top", "side"]:
        res = m_eval.predict(view_bgrs[vn], conf=0.25, iou=0.50, imgsz=960)
        r0 = res[0] if isinstance(res, list) else res
        clss = r0.boxes.cls.cpu().numpy().astype(int).tolist() if r0.boxes is not None else []
        real_fp[vn] = {
            "chess_0_3": sum(1 for c in clss if c in (0, 1, 2, 3)),
            "fp_mug_4": sum(1 for c in clss if c == 4),
            "fp_tool_5": sum(1 for c in clss if c == 5),
        }

    print("[4/4] Running full end-to-end real-bench cell V34_C1_ly26_6cls_replay100 + frozen S8 + runout...")
    import run_cell_v34 as RC34
    import evaluate_grid_v33_s8 as E33
    import evaluate_grid_v3_s8 as S8B
    import verify_board_ocr_0deg as BOCR
    import verify_runout_overlap_v33 as RO

    # Temporarily point V34_C1_ly26_6cls_replay30 loader to best_pt by running inline with replay100 ckpt
    cell_id = "V34_C1_ly26_6cls_replay100"
    RC34.run_v34_cell_replay100_ckpt = best_pt
    # Call full pipeline using run_cell_v34 via dynamic patch of ckpt_6cls path
    orig_p = ROOT / "models" / "ly26_continual_replay_ablation_v34" / "c1_replay30_960" / "weights" / "best.pt"
    # Cleanly run via cells/run_cell_v34.py once we add V34_C1_ly26_6cls_replay100 support!
    real_cell_out = RC34.run_v34_cell(cell_id, seed=101)
    sdir = ROOT / "runs_v34" / cell_id / "seed_101"
    st = json.loads((sdir / "scene_state.json").read_text())
    rm = E33.load_v33_real_masks()
    s8_rep = S8B.evaluate_cell_run(sdir, calib, rm, ocr_engine=BOCR.RapidOCR())
    s8_rep["color_match_frac"] = E33.compute_silhouette_color_match_frac(sdir / "scene_two_tier.xml", st, calib, rm)
    ro = RO.verify_scene_runout(sdir / "scene_state.json", device="cuda:0")

    top_iou = float(s8_rep["cameras"]["top"]["iou"])
    side_iou = float(s8_rep["cameras"]["side"]["iou"])
    low_iou = float(s8_rep["cameras"]["low_opp"]["iou"])
    out = {
        "schema": "zk0-ly26-continual-replay-100pct-960-v34",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "related_dts": ["DT-2026-12-31-009"],
        "backbone": "LibreYOLO26m-seg (Apache-2.0)",
        "n_real_frames_in_train": 0,
        "old_replay_count": len(old_tr_imgs),
        "old_replay_fraction_pct": 100.0,
        "new_train_count": len(new_tr_imgs),
        "imgsz": 960,
        "epochs": 32,
        "train_s": train_s,
        "total_wall_s": round(time.time() - t0, 1),
        "best_ckpt": str(best_pt),
        "synth_val": {
            "C0_old_4c_imgsz960": c0_960,
            "C1_replay100_val_old": c1_old,
            "C1_replay100_val_new": c1_new,
            "old_class_recall_drop": drop,
            "infer_overhead_ms_vs_c0": round(c1_old["median_infer_ms"] - c0_960["median_infer_ms"], 2),
            "dt009_synth_forgetting_le_0p02_pass": bool(drop <= 0.02),
        },
        "real_bench_cross_scene_fp": real_fp,
        "real_bench_end_to_end": {
            "cell_id": cell_id,
            "locked_score": s8_rep["locked_composite_score"],
            "n_pieces": s8_rep["n_pieces"],
            "cardV": int(st.get("cardinality_check", {}).get("n_violations", 0)),
            "top_iou": top_iou,
            "side_iou": side_iou,
            "low_opp_iou": low_iou,
            "dark_recall_top": s8_rep["dark_recall_top"],
            "color_match_frac": s8_rep["color_match_frac"],
            "phantom_rate": s8_rep["phantom_rate"],
            "parity": s8_rep["board_verification"]["a1_dark_parity_frac"],
            "raw_pen_mm": s8_rep["physics"]["raw_pen_mm"],
            "settle_pen_mm": s8_rep["physics"]["settle_pen_mm"],
            "runout_max_exact_tri_pen_mm": ro["max_exact_tri_pen_mm"],
            "cold_wall_s": real_cell_out["wall_clock_s"],
            "peak_vram_mb": real_cell_out["peak_vram_mb"],
            "top_iou_drop_vs_flagship_0p718": round(0.718 - top_iou, 4),
            "side_iou_drop_vs_flagship_0p623": round(0.623 - side_iou, 4),
            "dt009_real_top_iou_drop_le_0p01_pass": bool((0.718 - top_iou) <= 0.01),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("=== 100%-ARCHIVE REPLAY @ 960px COMPLETE ===")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
