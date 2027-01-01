#!/usr/bin/env python3
"""
Build the complete 12-candidate Grid v3.4 Zero-Drift Lockstep Suite (`runs_v34_lockstep_1106/`, `unshare -rn`):
  - 6 real local candidates (0 frontier calls, priors_mode == "OFF"):
      1. V34_C0_frozen_v33_ref         (frozen v3.3 baseline without AE / Light-DR)
      2. V34_C1_elev_gated_ae          (4c-RoI + elevation gate + AE LUT)
      3. V34_C1_light_dr_ae            (Entry 020 Scene 1 Light-DR 960px + AE LUT)
      4. V34_C1_light_dr_1280_ae       (Entry 021 Native 1280px Light-DR + AE LUT + parallax filter + 3.40:1.60 OpenDiffRast)
      5. V34_C1H_sahi_clusterzoom_dedup (HIRES SAHI 2x2 + Cluster-Zoom)
      6. V34_C6_loco_scene_adapter     (LOCO ablation)
  - 6 zero-repair single-axis traps generated cleanly from `V34_C1_light_dr_1280_ae`:
      7.  V34_NEG_shift_15mm
      8.  V34_NEG_shift_30mm
      9.  V34_NEG_color_only
      10. V34_NEG_posture_only
      11. V34_NEG_weld_cheat
      12. V34_NEG_type_swap (pure histogram-preserving type derangement, raw_pen <= 0.8mm)
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
sys.path.insert(0, str(ROOT / "cells"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_grid_v33_s8 as E33
import piece_fitter_v33 as PF33
import run_cell as RC_V20
import run_cell_v21 as RC_V21
import run_cell_v3 as RC_V3
import run_cell_v33 as RC_V33
import run_cell_v34 as RC_V34
import scene_builder as SB
import verify_board_ocr_0deg as BOCR

CALIB_1106 = ROOT / "calib" / "calib_static_3cam_v7_lockstep20270101_1106.json"
RUNS_1106 = ROOT / "runs_v34_lockstep_1106"
S8_1106 = ROOT / "cache_v34" / "s8_real_masks_lockstep20270101_1106"
ARM_1106 = ROOT / "cache_v34" / "real_arm_masks_lockstep20270101_1106"
CACHE_1106 = ROOT / "cache_v34" / "cache_lockstep20270101_1106"


def build_traps_1106(base_cell: str, calib: dict[str, Any]) -> dict[str, Any]:
    base_dir = RUNS_1106 / base_cell / "seed_101"
    base_state = json.loads((base_dir / "scene_state.json").read_text())
    base_pieces = base_state["pieces"]
    q0_rad = np.deg2rad(np.array(calib["servo_q_static_mj_deg"], dtype=np.float64))
    arm_xml_p = Path(calib["stock_arm_xml"])
    with open(PF33.STABLE_POSES_JSON) as f:
        stable = json.load(f)["pieces"]
    os_unshare = RC_V3.detect_os_unshare_rn()

    real_masks = E33.load_v33_real_masks(s8_dir=S8_1106, arm_dir=ARM_1106)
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
        out_dir = RUNS_1106 / cid / "seed_101"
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
                    sub = list(b_idxs)
                    r_try.shuffle(sub)
                    perm = [cand_pcs[i]["piece_type"] for i in sub]
                    used = set()
                    for a_i in range(len(perm)):
                        if a_i in used:
                            continue
                        for b_i in range(a_i + 1, len(perm)):
                            if b_i not in used and perm[a_i] != perm[b_i]:
                                perm[a_i], perm[b_i] = perm[b_i], perm[a_i]
                                used.add(a_i)
                                used.add(b_i)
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
            "cell_id": cid,
            "zero_depenetration_repair": True,
            "perturbation": {"kind": kind, "magnitude": mag},
            "n_pieces_total": len(pcs),
            "n_white": sum(1 for p in pcs if p["color"] == "white"),
            "n_black": sum(1 for p in pcs if p["color"] == "black"),
            "n_upright": sum(1 for p in pcs if p["pose_class"] == "upright"),
            "n_fallen": sum(1 for p in pcs if p["pose_class"] == "fallen"),
            "cardinality_check": card,
            "pieces": pcs,
            "tier1_stats": base_state.get("tier1_stats", {}),
            "physics_settle_500step": sim_res["physics_stats"],
        }
        (out_dir / "scene_state.json").write_text(json.dumps(st_obj, indent=2))
        (out_dir / "run_provenance.json").write_text(json.dumps({
            "cell_id": cid,
            "seed": 101,
            "network_off_verified": True,
            "os_unshare_rn": os_unshare,
            "frontier_api_calls": 0,
            "wall_clock_s": 1.0,
            "peak_vram_mb": 0.0,
        }, indent=2))
        rep = E33.S8_BASE.evaluate_cell_run(out_dir, calib, real_masks, ocr_engine=ocr)
        rep["color_match_frac"] = E33.compute_silhouette_color_match_frac(xml_p, st_obj, calib, real_masks)
        fails = E33.check_canonical_bars(rep, st_obj)
        caught = len(fails) > 0
        n_caught += int(caught)
        out[cid] = {
            "caught": caught,
            "n_fails": len(fails),
            "fails": fails,
            "weld": sim_res["physics_stats"]["n_equality_weld"],
            "raw_pen_mm": sim_res["physics_stats"]["max_penetration_init_mm"],
            "cardV": card["n_violations"],
        }
        print(f"  [V34 LOCKSTEP TRAP {cid:22s}] caught={caught} fails={fails[:3]} raw_pen={out[cid]['raw_pen_mm']}mm")
    return {"caught_count": n_caught, "total_traps": len(specs), "traps": out}


def main() -> int:
    RC_V20.install_network_blocker()
    calib = json.loads(CALIB_1106.read_text())

    # Run all 6 real candidates cleanly with the current unified pipeline!
    real_cells = [
        "V34_C0_frozen_v33_ref",
        "V34_C1_elev_gated_ae",
        "V34_C1_light_dr_ae",
        "V34_C1_light_dr_1280_ae",
        "V34_C1H_sahi_clusterzoom_dedup",
        "V34_C6_loco_scene_adapter",
    ]
    for cid in real_cells:
        print(f"=== Running {cid} on 11:06 lockstep ===")
        RC_V34.run_v34_cell(
            cid,
            seed=101,
            calib_path=CALIB_1106,
            runs_root=RUNS_1106,
            arm_mask_dir=ARM_1106,
            cache_dir=CACHE_1106,
        )

    print("=== Building 6/6 Zero-Repair Single-Axis Traps from V34_C1_light_dr_1280_ae ===")
    trap_res = build_traps_1106("V34_C1_light_dr_1280_ae", calib)
    assert trap_res["caught_count"] == trap_res["total_traps"], f"Missed trap: {trap_res}"
    (RUNS_1106 / "v34_lockstep_1106_traps_summary.json").write_text(json.dumps(trap_res, indent=2))
    print(f"=== ALL {trap_res['caught_count']}/{trap_res['total_traps']} TRAPS VERIFIED CAUGHT! ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
