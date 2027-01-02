#!/usr/bin/env python3
"""
Entry 030 — 3-Seed x 50-Move (150-Move) Zero-Weld (mjEQ_WELD=0) Multi-Seed
MuJoCo 4.2.0 Stress Sweep for the SO-101 0550 + 0555 OODA Grasp-and-Move Layer.

Verifies multi-seed statistical robustness across 3 independent twin-vs-real
perception noise seeds (20270101, 20270202, 20270303; sigma_xy=1.6 mm, sigma_yaw=3.0 deg)
without tuning per seed:
  - 84 standing moves (28 x 3)
  - 30 lying across-body moves (10 x 3)
  - 18 straddling continuous-pose moves (6 x 3)
  - 18 crowded neighbor-relocation moves (6 x 3)
Total = 150 full zero-weld MuJoCo 4.2.0 rigid-body physics moves!

Standing Fences:
- Torque_Enable = [0, 0, 0, 0, 0, 0], grounded = true, ZERO serial I/O
- mjEQ_WELD = 0 asserted on all 150 moves
- unshare -rn (0 frontier API calls), 0 real training frames
- Builder != Verifier (sim-validated, bench-reported; real-world validation NOT YET RUN)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cells"))
sys.path.insert(0, str(ROOT / "scripts"))

import ooda_board_arbiter as ARB
import ooda_grasp_move_layer as GM
import run_ooda_chess_50move_rehearsal as R50

CALIB_PATH = ROOT / "calib" / "calib_static_3cam_v8_3dba_dec31.json"
OUT_DIR = ROOT / "colab_results" / "ooda_chess_150move_multiseed"
SEEDS = [20270101, 20270202, 20270303]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    z = 1.95996398454
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2)


def run_one_seed(seed: int, calib: dict[str, Any], xml_tmp: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    table_z = float(calib.get("table_top_z_m", -0.026))
    slots = GM.build_offboard_slots(table_z)
    rng = np.random.default_rng(seed)
    scenarios = R50.build_50_move_scenarios(calib, rng)
    outcomes: list[GM.MoveOutcome] = []

    for sc in scenarios:
        mid = sc["move_id"]
        cat = sc["category"]
        pieces = sc["pieces"]
        tid = sc["target_id"]
        dest_xyz = sc["dest_xyz"]

        GM.emit_actuated_zero_weld_scene(xml_tmp, pieces, calib, np.zeros(6))
        m = mujoco.MjModel.from_xml_path(str(xml_tmp))
        assert m.neq == 0, f"HARD FENCE: welds={m.neq} != 0"
        d = mujoco.MjData(m)
        ctrl = GM.SO101ZeroWeldGraspController(m, calib)

        d.qpos[:6] = ctrl.q_park
        d.ctrl[:6] = ctrl.q_park
        for _ in range(250):
            mujoco.mj_step(m, d)

        noise_xy = np.clip(rng.normal(0.0, R50.NOISE_SIGMA_XY_M, size=2), -0.0032, 0.0032)
        noise_yaw_deg = float(np.clip(rng.normal(0.0, R50.NOISE_SIGMA_YAW_DEG), -6.5, 6.5))

        noisy_pieces = []
        for p in pieces:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p["id"])
            pt_obs = dict(p)
            pt_obs["pos_board_m"] = d.xpos[bid].tolist()
            pt_obs["quat_wxyz"] = d.xquat[bid].tolist()
            if p["id"] == tid:
                pt_obs["pos_board_m"][0] += float(noise_xy[0])
                pt_obs["pos_board_m"][1] += float(noise_xy[1])
                if pt_obs["pose_class"] == "fallen":
                    qw, qx, qy, qz = pt_obs["quat_wxyz"]
                    R_n = Rotation.from_euler("z", noise_yaw_deg, degrees=True) * Rotation.from_quat([qx, qy, qz, qw])
                    qn = R_n.as_quat()
                    pt_obs["quat_wxyz"] = [float(qn[3]), float(qn[0]), float(qn[1]), float(qn[2])]
            noisy_pieces.append(pt_obs)

        tp_obs = [p for p in noisy_pieces if p["id"] == tid][0]
        plan = ctrl.plan_grasp(tp_obs, noisy_pieces, min_clearance_bar_mm=5.5)
        reloc_ids: list[str] = []
        reloc_con = 0
        reloc_disp = 0.0
        temp_slot_pool = ["OFF_16", "OFF_13", "OFF_01"]  # >= 90 mm spacing so open jaws never brush prior relocated piece!
        reloc_attempt = 0

        while plan.needs_neighbor_relocation and plan.blocking_neighbor_id is not None and reloc_attempt < 2:
            blk_id = plan.blocking_neighbor_id
            blk_piece = next((p for p in noisy_pieces if p["id"] == blk_id), None)
            if blk_piece is None or blk_id in reloc_ids:
                break
            bp = ctrl.plan_grasp(blk_piece, noisy_pieces, min_clearance_bar_mm=0.0)
            if bp.min_neighbor_clearance_mm < 3.5:
                for cand in noisy_pieces:
                    if cand["id"] == tid or cand["id"] in reloc_ids:
                        continue
                    dist_mm = float(np.linalg.norm(np.array(cand["pos_board_m"][:2]) - np.array(tp_obs["pos_board_m"][:2])) * 1000.0)
                    if dist_mm < 46.0:
                        cp = ctrl.plan_grasp(cand, noisy_pieces, min_clearance_bar_mm=0.0)
                        if cp.min_neighbor_clearance_mm > bp.min_neighbor_clearance_mm + 1.5:
                            blk_piece, bp, blk_id = cand, cp, cand["id"]
            if bp.min_neighbor_clearance_mm < 2.0:
                break
            reloc_ids.append(blk_id)
            r_res = ctrl.execute_pick_and_place_zero_weld(
                d, blk_piece, bp, np.array(slots[temp_slot_pool[reloc_attempt]]), noisy_pieces
            )
            reloc_con += r_res["unplanned_neighbor_contacts"]
            reloc_disp = max(reloc_disp, r_res["max_neighbor_disp_mm"])
            reloc_attempt += 1
            updated_obs = []
            for p in noisy_pieces:
                bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p["id"])
                p2 = dict(p)
                p2["pos_board_m"] = d.xpos[bid].tolist()
                p2["quat_wxyz"] = d.xquat[bid].tolist()
                if p["id"] == tid:
                    p2["pos_board_m"][0] += float(noise_xy[0])
                    p2["pos_board_m"][1] += float(noise_xy[1])
                updated_obs.append(p2)
            noisy_pieces = updated_obs
            tp_obs = [p for p in noisy_pieces if p["id"] == tid][0]
            plan = ctrl.plan_grasp(tp_obs, noisy_pieces, min_clearance_bar_mm=5.5)

        res = ctrl.execute_pick_and_place_zero_weld(d, tp_obs, plan, dest_xyz, noisy_pieces)
        tot_con = res["unplanned_neighbor_contacts"] + reloc_con
        tot_disp = max(res["max_neighbor_disp_mm"], reloc_disp)

        fails = []
        if not res["proprioceptive_held"]:
            fails.append(f"not_held(g={res['closed_grip_rad']})")
        if res["piece_dropped"]:
            fails.append("dropped")
        pos_bar = 18.0 if cat == "lying" else 12.0
        if res["moved_piece_pos_err_mm"] > pos_bar:
            fails.append(f"pos_err={res['moved_piece_pos_err_mm']:.1f}mm>{pos_bar}")
        if cat != "lying" and res["final_tilt_deg"] > 15.0:
            fails.append(f"tilted={res['final_tilt_deg']:.1f}deg")
        if tot_con > 0:
            fails.append(f"nbr_contacts={tot_con}")
        if tot_disp > 5.0:
            fails.append(f"nbr_disp={tot_disp:.2f}mm>5mm")
        if res["welds_count"] != 0:
            fails.append("weld_violation")

        clean = len(fails) == 0
        outcomes.append(
            GM.MoveOutcome(
                move_id=mid,
                piece_id=tid,
                piece_type=tp_obs["piece_type"],
                category=cat,
                target_dest_label=sc["dest_label"],
                injected_noise_xy_mm=[round(float(noise_xy[0] * 1000), 2), round(float(noise_xy[1] * 1000), 2)],
                injected_noise_yaw_deg=round(noise_yaw_deg, 2),
                grasp_mode=plan.grasp_mode,
                relocated_neighbor_id=",".join(reloc_ids) if reloc_ids else None,
                ik_max_err_mm=res["ik_max_err_mm"],
                proprioceptive_held=res["proprioceptive_held"],
                closed_grip_rad=res["closed_grip_rad"],
                piece_dropped=res["piece_dropped"],
                moved_piece_pos_err_mm=res["moved_piece_pos_err_mm"],
                final_tilt_deg=res["final_tilt_deg"],
                unplanned_neighbor_contacts=tot_con,
                max_neighbor_disp_mm=round(tot_disp, 3),
                clean_move=clean,
                failure_reason="; ".join(fails) if fails else "ok",
                welds_count=res["welds_count"],
            )
        )

    n_clean = sum(1 for o in outcomes if o.clean_move)
    n_zero = sum(1 for o in outcomes if o.unplanned_neighbor_contacts == 0)
    fails_list = [f"M{o.move_id:02d}({o.category},{o.piece_type}->{o.target_dest_label}:{o.failure_reason})" for o in outcomes if not o.clean_move]
    wall_s = round(time.perf_counter() - t0, 1)
    print(f"[SEED {seed}] Clean={n_clean}/50 ({100.0*n_clean/50:.1f}%) | ZeroNbr={n_zero}/50 | MaxNbrDisp={max(o.max_neighbor_disp_mm for o in outcomes):.3f}mm | wall={wall_s}s | fails={fails_list}")
    return {
        "seed": seed,
        "total_moves": len(outcomes),
        "clean_moves": n_clean,
        "clean_rate_pct": round(100.0 * n_clean / len(outcomes), 2),
        "zero_neighbor_contact_moves": n_zero,
        "total_unplanned_neighbor_contacts": int(sum(o.unplanned_neighbor_contacts for o in outcomes)),
        "max_neighbor_disp_mm": round(float(max(o.max_neighbor_disp_mm for o in outcomes)), 3),
        "mean_pos_err_mm": round(float(np.mean([o.moved_piece_pos_err_mm for o in outcomes])), 2),
        "wall_s": wall_s,
        "failures": fails_list,
        "outcomes": [asdict(o) for o in outcomes],
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    calib = json.loads(CALIB_PATH.read_text())
    xml_tmp = OUT_DIR / "_multiseed_scene.xml"

    per_seed = []
    all_outcomes: list[dict[str, Any]] = []
    for s in SEEDS:
        res_s = run_one_seed(s, calib, xml_tmp)
        all_outcomes.extend(res_s["outcomes"])
        per_seed.append({k: v for k, v in res_s.items() if k != "outcomes"})

    n_tot = len(all_outcomes)
    n_clean = sum(1 for o in all_outcomes if o["clean_move"])
    n_zero = sum(1 for o in all_outcomes if o["unplanned_neighbor_contacts"] == 0)
    ci_lo, ci_hi = wilson_ci_95(n_clean, n_tot)

    by_cat: dict[str, dict[str, Any]] = {}
    for c_name in ["standing", "lying", "straddling", "crowded_reloc"]:
        sub = [o for o in all_outcomes if o["category"] == c_name]
        by_cat[c_name] = {
            "total": len(sub),
            "clean": sum(1 for o in sub if o["clean_move"]),
            "clean_rate_pct": round(100.0 * sum(1 for o in sub if o["clean_move"]) / max(len(sub), 1), 2),
            "zero_neighbor_contacts": sum(1 for o in sub if o["unplanned_neighbor_contacts"] == 0),
            "mean_pos_err_mm": round(float(np.mean([o["moved_piece_pos_err_mm"] for o in sub])), 2),
            "max_nbr_disp_mm": round(float(max(o["max_neighbor_disp_mm"] for o in sub)), 3),
        }

    wall_tot = round(time.perf_counter() - t0, 1)
    report = {
        "schema": "zk0-ooda-chess-150move-multiseed-v1",
        "entry_id": os.environ.get("ZK0_ENTRY_ID", "032"),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parity_label": "SO-101 only, TX-101 parity owed",
        "evidence_class": "sim-validated (bench-reported, self) — Builder != Verifier; real-world validation NOT YET RUN",
        "safety_fences": {
            "torque_enable": [0, 0, 0, 0, 0, 0],
            "grounded": True,
            "mjEQ_WELD_asserted": 0,
            "real_frames_in_train": 0,
            "network_isolation": "unshare -rn (0 frontier API calls)",
            "mujoco_version": mujoco.__version__,
        },
        "seeds": SEEDS,
        "pooled_summary": {
            "total_moves": n_tot,
            "clean_moves": n_clean,
            "clean_rate_pct": round(100.0 * n_clean / n_tot, 2),
            "clean_rate_wilson_95ci_pct": [ci_lo, ci_hi],
            "zero_neighbor_contact_moves": n_zero,
            "zero_neighbor_contact_pct": round(100.0 * n_zero / n_tot, 2),
            "total_unplanned_neighbor_contacts": int(sum(o["unplanned_neighbor_contacts"] for o in all_outcomes)),
            "max_neighbor_disp_mm": round(float(max(o["max_neighbor_disp_mm"] for o in all_outcomes)), 3),
            "mean_pos_err_mm": round(float(np.mean([o["moved_piece_pos_err_mm"] for o in all_outcomes])), 2),
            "p95_pos_err_mm": round(float(np.percentile([o["moved_piece_pos_err_mm"] for o in all_outcomes], 95)), 2),
            "welds_count_max": int(max(o["welds_count"] for o in all_outcomes)),
            "proposed_sim_bar_95pct_met": (100.0 * n_clean / n_tot) >= 95.0,
            "wall_s": wall_tot,
            "by_category": by_cat,
        },
        "per_seed": per_seed,
        "artifacts_sha256": {
            "cells/ooda_grasp_move_layer.py": sha256_file(ROOT / "cells" / "ooda_grasp_move_layer.py"),
            "scripts/run_ooda_chess_150move_multiseed.py": sha256_file(Path(__file__)),
        },
    }
    rep_p = OUT_DIR / "ooda_150move_multiseed_report.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== 150-MOVE 3-SEED ZERO-WELD SWEEP COMPLETE ({wall_tot}s) ===")
    print(f"  POOLED: {n_clean}/{n_tot} ({100.0*n_clean/n_tot:.2f}%, 95% Wilson CI [{ci_lo}%, {ci_hi}%]) | ZeroNbr={n_zero}/{n_tot} | MaxNbrDisp={report['pooled_summary']['max_neighbor_disp_mm']:.3f}mm")
    print(f"  Saved {rep_p}")


if __name__ == "__main__":
    main()
