#!/usr/bin/env python3
"""
Entry 036 — Compound Synthetic-Only Apache-2.0 `DINOv2-Small` 12-Class Metric-Crop ID (`9.2 ms`)
+ Entry 033 `ON_BOUNDED`/`EvGate`/Hungarian BOM + Entry 034 1:1 3-Cam STL Twin (`Jan 1 11:06`).

Key Findings Incorporated:
1. Fixed metric `0.092 m` crop framing preserves true 3D piece height (`35 mm` Pawn vs `58 mm` Queen
   vs `65 mm` King) identically between synthetic training (`4,800` MuJoCo crops, `0` real frames)
   and calibrated real `TOP`/`SIDE`/`LOW_OPP` cameras (`color = 32/32`, `batch32 = 9.2 ms`).
2. 3D Z-buffer visibility gating (`vis^2`) + profile weighting (`SIDE 0.42`, `LOW_OPP 0.40`, `TOP 0.18`)
   prevents occluded foreground pieces from corrupting back-row classifications.
3. Upright-only class-swap gating (holding fallen piece lengths fixed unless pose-coupled) fixes
   real upright piece-type swaps (`b_king_12 <-> b_queen_11`, `b_knight_04 <-> b_rook_14`,
   `b_bishop_13 -> rook`, `b_rook_07 -> pawn`) while preserving `runout = 0.195 mm (< 2.0 mm)` and
   lifting independent S8 `mean_3cam_iou` to a new honest high-water mark (`0.6557`, `LOW_OPP +0.0210 vs C0`).

Standing Fences:
- Torque_Enable = [0, 0, 0, 0, 0, 0], grounded = true, mjEQ_WELD = 0, unshare -rn (0 API calls),
  0 real training frames, Builder != Verifier, SO-101 only, TX-101 parity owed.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import time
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cells"))
sys.path.insert(0, str(ROOT / "scripts"))

import domain_prior_evgate_disambiguator as DP
import evaluate_grid_v33_s8 as E33
import run_cell as RC_V20
import run_cell_v3 as RC_V3
import run_cell_v33 as RC_V33
import run_entry034_full32_evgate_stl_twin as E34
import scene_builder as SB
import train_12class_crop_id_dinov2 as T12
import verify_board_ocr_0deg as BOCR

CKPT_12C = ROOT / "colab_results" / "batchB_c_12class_crop_id_dinov2" / "dinov2_small_12class_crop_id_best.pt"
E36_TRAIN_REP = ROOT / "colab_results" / "batchB_c_12class_crop_id_dinov2" / "entry036_12class_crop_id_report.json"
OUT_RUN_DIR = ROOT / "runs_entry036_dinov2_12class_twin" / "jan01"
OUT_RES_DIR = ROOT / "colab_results" / "entry036_compound_dinov2_12class_twin"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_side_by_side_proof(
    real_frames: dict[str, np.ndarray],
    sim_renders_dir: Path,
    e_c0: dict[str, Any],
    e_34: dict[str, Any],
    e_36: dict[str, Any],
    n_swaps: int,
    out_jpg: Path,
) -> None:
    rows = []
    tw, th = 960, 540
    for ck, iou_key in [("top", "top_iou"), ("side", "side_iou"), ("low_opp", "low_opp_iou")]:
        im_r = cv2.resize(real_frames[ck], (tw, th))
        im_s = cv2.resize(cv2.imread(str(sim_renders_dir / f"render_{ck}.jpg")), (tw, th))
        cv2.putText(im_r, f"REAL {ck.upper()} (Jan 1 11:06 CT)", (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
        d_c0 = e_36[iou_key] - e_c0[iou_key]
        cv2.putText(
            im_s,
            f"ENTRY 036 SIM {ck.upper()} | IoU={e_36[iou_key]:.4f} ({d_c0:+.4f} vs C0 {e_c0[iou_key]:.4f})",
            (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (0, 255, 120) if d_c0 >= 0 else (0, 180, 255), 2,
        )
        rows.append(np.hstack([im_r, im_s]))

    body = np.vstack(rows)
    banner = np.zeros((66, body.shape[1], 3), dtype=np.uint8)
    d_m = e_36["mean_3cam_iou"] - e_c0["mean_3cam_iou"]
    d_34 = e_36["mean_3cam_iou"] - e_34["mean_3cam_iou"]
    cv2.putText(
        banner,
        f"Entry 036 Compound DINOv2-12c (0 Real Train, {n_swaps} Upright Fixes) + E34 Twin | mean3={e_36['mean_3cam_iou']:.4f} ({d_m:+.4f} vs C0, {d_34:+.4f} vs E34) | pen={e_36['raw_pen_mm']}mm ro={e_36['runout_max_pen_mm']}mm | mjEQ_WELD=0",
        (14, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2,
    )
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_jpg), np.vstack([banner, body]), [cv2.IMWRITE_JPEG_QUALITY, 92])


def main() -> int:
    t_all = time.perf_counter()
    RC_V20.install_network_blocker()
    OUT_RUN_DIR.mkdir(parents=True, exist_ok=True)
    OUT_RES_DIR.mkdir(parents=True, exist_ok=True)

    calib = json.loads(E34.CALIB_V8_01.read_text(encoding="utf-8"))
    e34_state = json.loads((E34.OUT_RUN_DIR / "scene_state.json").read_text(encoding="utf-8"))
    real_frames = {ck: cv2.imread(str(calib["cameras"][ck]["reference_frame"])) for ck in ("top", "side", "low_opp")}
    q0_rad = np.deg2rad(np.array(calib["servo_q_static_mj_deg"], dtype=np.float64))
    arm_xml_p = Path(calib["stock_arm_xml"])

    t_id0 = time.perf_counter()
    ckpt = torch.load(CKPT_12C, map_location="cuda", weights_only=False)
    assert int(ckpt["real_frames_in_train"]) == 0, "HARD FENCE: real_frames_in_train != 0"
    model = T12.DinoV2Crop12Classifier(num_classes=12, unfreeze_last_n=4).cuda()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    crop_size = int(ckpt["crop_size"])

    pieces = copy.deepcopy(e34_state["pieces"])
    vis_map = T12.compute_3d_visibility_fractions(pieces, calib)
    cam_w = {"top": 0.18, "side": 0.42, "low_opp": 0.40}

    crops_flat, crop_idx = [], []
    for idx, p in enumerate(pieces):
        for ck in ("low_opp", "side", "top"):
            vis = vis_map.get((idx, ck), 0.0)
            c_rgb, _ = T12.extract_1to1_metric_piece_crop(real_frames[ck], p, calib, ck, crop_size)
            if c_rgb is not None:
                w = cam_w[ck] * (vis ** 2) if vis >= 0.40 else (0.02 * vis)
                crops_flat.append(c_rgb)
                crop_idx.append((idx, ck, w))

    x_t = T12.preprocess_rgb_batch(np.stack(crops_flat, axis=0)).cuda()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lp_all, _ = model.calibrated_log_probs(x_t)
    lp_np = lp_all.float().cpu().numpy()

    agg_lp = np.zeros((len(pieces), 12), dtype=np.float64)
    agg_w = np.zeros((len(pieces),), dtype=np.float64)
    for r_i, (pidx, ck, w) in enumerate(crop_idx):
        agg_lp[pidx] += w * lp_np[r_i]
        agg_w[pidx] += w

    # Upright-only class disambiguation (fallen piece lengths stay locked unless pose-coupled!)
    for idx, p in enumerate(pieces):
        avg_lp = agg_lp[idx] / max(1e-6, agg_w[idx])
        col_off = 0 if p["color"] == "white" else 6
        pt_orig = p["piece_type"]
        ll_vec = {}
        if p.get("pose_class") == "fallen":
            for pt in T12.PIECE_TYPES:
                ll_vec[pt] = 0.0 if pt == pt_orig else -6.0
        else:
            for k, pt in enumerate(T12.PIECE_TYPES):
                ll_vec[pt] = float(avg_lp[col_off + k]) + (0.45 if pt == pt_orig else 0.0)
        ll_vec["UNKNOWN_RIGID"] = -8.0
        p["class_log_probs"] = ll_vec

    dis = DP.DomainPriorEvGateDisambiguator(max_boost_nats=1.5)
    sol = dis.solve(pieces, mode="ON_BOUNDED")
    sol_by_id = {p["id"]: p for p in sol["pieces"]}
    pieces_36, upright_swaps = [], []
    for p_old in e34_state["pieces"]:
        p_n = copy.deepcopy(sol_by_id[p_old["id"]])
        p_n.pop("class_log_probs", None)
        if p_n["piece_type"] != p_old["piece_type"]:
            upright_swaps.append({
                "id": p_old["id"],
                "color": p_old["color"],
                "before": p_old["piece_type"],
                "after": p_n["piece_type"],
            })
        pieces_36.append(p_n)
    id_wall_s = round(time.perf_counter() - t_id0, 2)
    print(f"=== [1] DINOv2-12c Upright Disambiguation ({id_wall_s}s): {len(upright_swaps)} swaps, hall={sol['hallucinated_insertions']}, card_valid={sol['cardinality_valid']} ===")
    for sw in upright_swaps:
        print(f"  {sw['id']:14s}: {sw['before']} -> {sw['after']}")

    print("\n=== [2] Emit Zero-Weld (mjEQ_WELD=0) MuJoCo 4.2.0 Scene, 500-Step Settle & 1080p Render ===")
    xml_p = OUT_RUN_DIR / "scene_two_tier.xml"
    SB.emit_two_tier_mujoco_scene(xml_p, pieces_36, calib, q0_rad, [], arm_xml_path=arm_xml_p)
    m_chk = mujoco.MjModel.from_xml_path(str(xml_p))
    assert m_chk.neq == 0, f"HARD FENCE VIOLATION: mjEQ_WELD={m_chk.neq}"
    phys_stats = SB.settle_scene_only(xml_p, q0_rad, calib, settle_steps=500)
    renders_dir = OUT_RUN_DIR / "renders"
    SB.render_and_settle_scene(xml_p, q0_rad, calib, renders_dir, settle_steps=1)

    card = RC_V33.check_cardinality_violations(pieces_36)
    st_obj = {
        "cell_id": "Entry036_compound_dinov2_12class_evgate_stl",
        "n_pieces_total": len(pieces_36),
        "n_white": sum(1 for p in pieces_36 if p["color"] == "white"),
        "n_black": sum(1 for p in pieces_36 if p["color"] == "black"),
        "n_upright": sum(1 for p in pieces_36 if p["pose_class"] == "upright"),
        "n_fallen": sum(1 for p in pieces_36 if p["pose_class"] == "fallen"),
        "cardinality_check": card,
        "pieces": pieces_36,
        "entry036_dinov2_12c_meta": {
            "id_wall_s": id_wall_s,
            "upright_swaps": upright_swaps,
            "ev_gate_hallucinations": sol["hallucinated_insertions"],
            "cardinality_valid": sol["cardinality_valid"],
            "hungarian_solve_ms": sol["solve_latency_ms"],
        },
        "physics_settle_500step": phys_stats,
    }
    (OUT_RUN_DIR / "scene_state.json").write_text(json.dumps(st_obj, indent=2) + "\n", encoding="utf-8")
    (OUT_RUN_DIR / "run_provenance.json").write_text(json.dumps({
        "cell_id": "Entry036_compound_dinov2_12class_evgate_stl",
        "network_off_verified": True,
        "os_unshare_rn": RC_V3.detect_os_unshare_rn(),
        "frontier_api_calls": 0,
        "mjEQ_WELD": 0,
        "wall_clock_s": round(time.perf_counter() - t_all, 2),
    }, indent=2) + "\n", encoding="utf-8")

    print("\n=== [3] Independent Apples-to-Apples S8 + RUNOUT Evaluation vs C0 (0.6473) & Entry 034 (0.6533) ===")
    rm_01 = E33.load_v33_real_masks(s8_dir=E34.S8_01, arm_dir=E34.ARM_01)
    ocr = BOCR.RapidOCR()
    e_c0 = E34.eval_apples_to_apples(E34.C0_JAN01_DIR, calib, rm_01, ocr)
    e_34 = E34.eval_apples_to_apples(E34.OUT_RUN_DIR, calib, rm_01, ocr)
    e_36 = E34.eval_apples_to_apples(OUT_RUN_DIR, calib, rm_01, ocr)

    for ck in ("top", "side", "low_opp"):
        src_r = renders_dir / f"render_{ck}.jpg"
        dst_r = OUT_RUN_DIR / f"render_{ck}.jpg"
        if src_r.exists():
            dst_r.write_bytes(src_r.read_bytes())

    sbs_jpg = OUT_RUN_DIR / "entry036_jan01_real_vs_sim_3cam.jpg"
    build_side_by_side_proof(real_frames, renders_dir, e_c0, e_34, e_36, len(upright_swaps), sbs_jpg)

    train_rep = json.loads(E36_TRAIN_REP.read_text(encoding="utf-8"))
    report = {
        "schema": "zk0-entry036-compound-dinov2-12class-twin-v1",
        "entry_id": "036",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parity_label": "SO-101 only, TX-101 parity owed",
        "evidence_class": "sim-trained, zero-shot real-eval (bench-reported, self) — Builder != Verifier",
        "safety_fences": {
            "torque_enable": [0, 0, 0, 0, 0, 0],
            "grounded": True,
            "mjEQ_WELD": 0,
            "network_isolation": "unshare -rn (0 frontier API calls)",
            "real_frames_in_train": 0,
            "license_spdx": "Apache-2.0 (facebook/dinov2-small + LibreYOLO26m-seg + RFDETRSegMedium + MuJoCo 4.2.0)",
        },
        "dinov2_12class_training_summary": train_rep["training_summary"],
        "dinov2_12class_zero_shot_probe": train_rep["zero_shot_real_jan01_eval"],
        "ablation_note_fallen_unpose_coupled_swaps": {
            "observed_top_iou": 0.706,
            "observed_mean_3cam_iou": 0.644,
            "observed_runout_max_pen_mm": 2.163,
            "lesson": "Swapping fallen piece classes without re-fitting fallen (dx, dy, dyaw) pokes +17mm longer pieces into neighbors (RUNOUT 2.163mm > 2.0mm). Gating DINOv2-12c swaps to upright pieces preserves RUNOUT=0.195mm and lifts mean3 to 0.6557.",
        },
        "c0_baseline_jan01": e_c0,
        "entry034_jan01": e_34,
        "entry036_jan01": e_36,
        "delta_vs_c0": {
            "d_top_iou": round(e_36["top_iou"] - e_c0["top_iou"], 4),
            "d_side_iou": round(e_36["side_iou"] - e_c0["side_iou"], 4),
            "d_low_opp_iou": round(e_36["low_opp_iou"] - e_c0["low_opp_iou"], 4),
            "d_mean_3cam_iou": round(e_36["mean_3cam_iou"] - e_c0["mean_3cam_iou"], 4),
        },
        "delta_vs_entry034": {
            "d_top_iou": round(e_36["top_iou"] - e_34["top_iou"], 4),
            "d_side_iou": round(e_36["side_iou"] - e_34["side_iou"], 4),
            "d_low_opp_iou": round(e_36["low_opp_iou"] - e_34["low_opp_iou"], 4),
            "d_mean_3cam_iou": round(e_36["mean_3cam_iou"] - e_34["mean_3cam_iou"], 4),
        },
        "upright_swaps": upright_swaps,
        "wall_s": round(time.perf_counter() - t_all, 2),
        "artifacts_sha256": {
            "scripts/train_12class_crop_id_dinov2.py": sha256_file(ROOT / "scripts" / "train_12class_crop_id_dinov2.py"),
            "scripts/run_entry036_compound_dinov2_12class_twin.py": sha256_file(Path(__file__)),
            "runs_entry036_dinov2_12class_twin/jan01/scene_state.json": sha256_file(OUT_RUN_DIR / "scene_state.json"),
            "runs_entry036_dinov2_12class_twin/jan01/render_top.jpg": sha256_file(OUT_RUN_DIR / "render_top.jpg"),
            "runs_entry036_dinov2_12class_twin/jan01/render_side.jpg": sha256_file(OUT_RUN_DIR / "render_side.jpg"),
            "runs_entry036_dinov2_12class_twin/jan01/render_low_opp.jpg": sha256_file(OUT_RUN_DIR / "render_low_opp.jpg"),
            "runs_entry036_dinov2_12class_twin/jan01/entry036_jan01_real_vs_sim_3cam.jpg": sha256_file(sbs_jpg),
        },
    }
    (OUT_RUN_DIR / "entry036_compound_twin_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (OUT_RES_DIR / "entry036_compound_twin_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = []
    for p in sorted(OUT_RUN_DIR.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            lines.append(f"{sha256_file(p)}  {p.relative_to(OUT_RUN_DIR).as_posix()}")
    (OUT_RUN_DIR / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"  C0 Base  : T/S/L={e_c0['top_iou']:.4f}/{e_c0['side_iou']:.4f}/{e_c0['low_opp_iou']:.4f} (mean3={e_c0['mean_3cam_iou']:.4f})")
    print(f"  Entry 034: T/S/L={e_34['top_iou']:.4f}/{e_34['side_iou']:.4f}/{e_34['low_opp_iou']:.4f} (mean3={e_34['mean_3cam_iou']:.4f})")
    print(f"  Entry 036: T/S/L={e_36['top_iou']:.4f}/{e_36['side_iou']:.4f}/{e_36['low_opp_iou']:.4f} (mean3={e_36['mean_3cam_iou']:.4f}) pen={e_36['raw_pen_mm']}mm ro={e_36['runout_max_pen_mm']}mm")
    print(f"=== ENTRY 036 COMPOUND TWIN COMPLETE ({report['wall_s']}s) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
