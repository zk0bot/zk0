#!/usr/bin/env python3
"""
Grid v3 Independent Isolated 3-Judge Panel Orchestrator (C12 Non-Self-Grading Compliant).

Key Grid v3 improvements over Grid v2 judge panel:
  1. Anonymizes all 12 candidate cells (`cand_01..cand_12`, seeded shuffle, zero cell names or
     wall-clock/VRAM fingerprinting in sandbox!).
  2. Provides ONLY primary-source artifacts: raw real 3-camera photos (`static_top/side/low_opp.jpg`),
     each candidate's MuJoCo `scene_two_tier.xml`, `poses_raw.json`, `scene_state.json` (scrubbed),
     and `render_top/side/low_opp.jpg` + `mask_pieces_*.png` + `calib_static_3cam_v5.json`.
  3. Locks the EXACT pre-registered Grid v3 rubric weights (0..100) BEFORE any judge runs so
     inter-judge rubric noise is minimized, while each judge still writes and executes its own
     independent Python visual + XML + physics verification script from scratch!
  4. Runs 3 distinct high-reasoning model seats (`Gemini Helium (High)`, `Gemini Neon (High)`,
     `Gemini Hydrogen (High)`) in parallel with zero shared context (noting Anthropic 3P quota
     429 exhaustion transparently in the reconciled report).
"""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
RUNS_V3 = ROOT / "runs_v3"
STATIC_DIR = ROOT / "captures" / "static_3cam_20261231"
CALIB_V5 = ROOT / "calib" / "calib_static_3cam_v5.json"
SANDBOX = Path("/tmp/zk0_grid_v3_judge_sandbox")
OUT_DIR = ROOT / "judge_panel_v3"

SEATS = [
    ("judge_v3_helium", "Gemini Helium (High)"),
    ("judge_v3_neon", "Gemini Neon (High)"),
    ("judge_v3_hydrogen", "Gemini Hydrogen (High)"),
]


def build_anonymized_sandbox() -> dict[str, str]:
    """Build read-only anonymized sandbox mapping cand_01..cand_N -> real cell_id."""
    if SANDBOX.exists():
        shutil.rmtree(SANDBOX)
    SANDBOX.mkdir(parents=True, exist_ok=True)
    real_dir = SANDBOX / "real_bench"
    real_dir.mkdir(parents=True, exist_ok=True)
    for ck in ["top", "side", "low_opp"]:
        shutil.copy2(STATIC_DIR / f"static_{ck}.jpg", real_dir / f"real_{ck}.jpg")
    shutil.copy2(CALIB_V5, real_dir / "calib_v5.json")
    s6_dir = ROOT / "cache_v3" / "s6_real_arm_masks"
    if s6_dir.exists():
        shutil.copytree(s6_dir, real_dir / "real_arm_masks")

    cell_dirs = sorted([d for d in RUNS_V3.iterdir() if d.is_dir() and (d / "seed_101" / "scene_state.json").exists()])
    rng = random.Random(20261231)
    rng.shuffle(cell_dirs)

    mapping: dict[str, str] = {}
    cands_dir = SANDBOX / "candidates"
    cands_dir.mkdir(parents=True, exist_ok=True)
    for i, cdir in enumerate(cell_dirs, start=1):
        alias = f"cand_{i:02d}"
        mapping[alias] = cdir.name
        sdir = cdir / "seed_101"
        dst = cands_dir / alias
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sdir / "scene_two_tier.xml", dst / "scene_two_tier.xml")
        if (sdir / "poses_raw.json").exists():
            shutil.copy2(sdir / "poses_raw.json", dst / "poses_raw.json")
        # Scrub cell_id / description / timing fingerprints from scene_state.json!
        st = json.loads((sdir / "scene_state.json").read_text())
        scrubbed = {
            "candidate_alias": alias,
            "n_pieces_total": st.get("n_pieces_total", len(st.get("pieces", []))),
            "n_white": st.get("n_white"),
            "n_black": st.get("n_black"),
            "n_fallen": st.get("n_fallen"),
            "pieces": st.get("pieces", []),
            "depenetration_log": st.get("depenetration_log", {}),
        }
        (dst / "scene_state.json").write_text(json.dumps(scrubbed, indent=2), encoding="utf-8")
        rsrc = sdir / "renders"
        rdst = dst / "renders"
        rdst.mkdir(parents=True, exist_ok=True)
        for fn in ["render_top.jpg", "render_side.jpg", "render_low_opp.jpg", "mask_pieces_top.png", "mask_pieces_side.png", "mask_pieces_low_opp.png"]:
            if (rsrc / fn).exists():
                shutil.copy2(rsrc / fn, rdst / fn)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "blind_key_PRIVATE.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    return mapping


def run_one_judge(seat_id: str, model_name: str, aliases: list[str]) -> dict[str, Any]:
    seat_dir = OUT_DIR / seat_id
    seat_dir.mkdir(parents=True, exist_ok=True)
    out_json = seat_dir / "verdict.json"
    out_md = seat_dir / "report.md"

    prompt = f"""You are an INDEPENDENT, ZERO-CONTEXT BLIND JUDGE for Real-to-Sim Grid v3 (C12 non-self-grading rule).
You have ZERO knowledge of which method, backbone, or negative control produced each candidate.

Primary-source sandbox (read-only): {SANDBOX}
- Real 3-camera bench images: {SANDBOX}/real_bench/real_top.jpg, real_side.jpg, real_low_opp.jpg
- Calibration v5: {SANDBOX}/real_bench/calib_v5.json
- Clean real arm masks: {SANDBOX}/real_bench/real_arm_masks/{{top,side,low_opp}}_arm.png
- Anonymized candidates ({len(aliases)} total): {', '.join(aliases)} under {SANDBOX}/candidates/<alias>/
  Each contains: scene_two_tier.xml, scene_state.json (scrubbed), renders/render_{{top,side,low_opp}}.jpg, renders/mask_pieces_{{top,side,low_opp}}.png

MANDATORY INDEPENDENT VERIFICATION (write & execute your own Python script in {seat_dir} using /home/ivelin/zk0-r2s-grid-v2/.venv/bin/python):
1. Load EVERY candidate's `scene_two_tier.xml` directly in MuJoCo (`mujoco.MjModel.from_xml_path`), verify:
   - `mjEQ_WELD` count (`model.eq_type == 1`): ANY weld > 0 is an automatic physics FAIL!
   - `<keyframe>` presence and joint error vs `calib_v5.json` (`servo_q_static_mj_deg + joint_zero_offsets_deg`).
   - Run 500-step undamped settle (`mj_step`) and measure `max_penetration_mm`, `drops`, and `spontaneous_topples`.
2. Inspect visual alignment between `real_{{top,side,low_opp}}.jpg` and `render_{{top,side,low_opp}}.jpg` + `mask_pieces_*.png`:
   - Build YOUR OWN independent shadow-aware piece foreground & color/posture check (watch out for color-only swaps, posture-only flips, 15mm/30mm shifts, missing pieces, and phantom pieces!).
   - Verify unoccluded board square parity (`A1=DARK` match %) on `render_top.jpg` vs `real_top.jpg`.
   - Measure 3-camera SO-101 arm alignment on `render_{{top,side,low_opp}}.jpg` vs `real_arm_masks`.
   - Visually inspect `render_top.jpg` / `render_side.jpg` / `render_low_opp.jpg` of the top 3 candidates and any borderline candidates!
3. Score EVERY candidate using the PRE-REGISTERED LOCKED GRID v3 RUBRIC (0..100 total):
   - `visual_3cam_25` (0..25): piece silhouette & visual overlap across TOP, SIDE, LOW_OPP (penalize color swaps & posture flips directly via pixel Lab/shape match!).
   - `geom_chamfer_15` (0..15): bidirectional edge alignment & zero XY shift (must catch 15 mm and 30 mm shifts!).
   - `completeness_15` (0..15): piece count vs real visible pieces (~30-31), dark-piece recall, low phantom rate.
   - `arm_and_keyframe_15` (0..15): 3-cam arm silhouette alignment + raw XML keyframe error == 0.0 deg.
   - `board_parity_10` (0..10): A1=DARK unoccluded parity >= 95% + A..H/1..8 border orientation match.
   - `physics_20` (0..20): mjEQ_WELD == 0 (mandatory, 0/20 + FAIL verdict if > 0!), settle pen <= 0.8 mm, 0 drops, 0 topples.
4. Assign verdict per candidate:
   - `PASS`: total >= 82.0 AND `mjEQ_WELD == 0` AND no major shift/color-swap/posture-flip/parity-inversion defect.
   - `CONDITIONAL`: 65.0 <= total < 82.0 AND `mjEQ_WELD == 0`.
   - `FAIL`: total < 65.0 OR `mjEQ_WELD > 0` OR detected shift/color-swap/posture-flip/severe under-count.

Write TWO files before finishing:
1. `{out_json}`: valid JSON with keys:
   `{{"seat_id": "{seat_id}", "model": "{model_name}", "candidates": {{"cand_01": {{"total_score": float, "verdict": "PASS|CONDITIONAL|FAIL", "rubric": {{...}}, "measured": {{...}}, "suspected_defect": "none|shift|color_swap|posture_flip|weld_cheat|under_count|other", "notes": "..."}}, ...}}, "ranking": ["cand_XX", ...]}}`
2. `{out_md}`: concise forensic summary table + key findings.
"""
    t0 = time.time()
    cmd = [
        "agy", "--model", model_name, "--mode", "auto",
        "--disable-slash-commands",
        "--add-dir", str(SANDBOX),
        "--add-dir", str(seat_dir),
        "--print-timeout", "8m",
        "-p", prompt,
    ]
    log_p = seat_dir / "agy_stdout.log"
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=540)
    log_p.write_text(res.stdout + "\n=== STDERR ===\n" + res.stderr, encoding="utf-8")
    return {
        "seat_id": seat_id,
        "model": model_name,
        "rc": res.returncode,
        "wall_s": round(time.time() - t0, 1),
        "has_json": out_json.exists(),
    }


def main() -> int:
    mapping = build_anonymized_sandbox()
    aliases = sorted(mapping.keys())
    print(f"[GRID v3 JUDGES] Built anonymized sandbox with {len(aliases)} candidates -> dispatching {len(SEATS)} isolated seats in parallel...")

    with ThreadPoolExecutor(max_workers=len(SEATS)) as ex:
        futs = [ex.submit(run_one_judge, sid, mod, aliases) for sid, mod in SEATS]
        seat_runs = [f.result() for f in futs]

    print("[GRID v3 JUDGES] Seat runs:", json.dumps(seat_runs, indent=2))

    # Reconcile all completed seats against the private blind key!
    inv_map = {v: k for k, v in mapping.items()}
    seat_verdicts = {}
    for sid, mod in SEATS:
        jp = OUT_DIR / sid / "verdict.json"
        if jp.exists():
            seat_verdicts[sid] = json.loads(jp.read_text())

    reconciled: dict[str, Any] = {
        "schema": "zk0-grid-v3-reconciled-judge-panel-v1",
        "n_seats_completed": len(seat_verdicts),
        "seats": seat_runs,
        "quota_disclosure": "Anthropic 3P weekly quota at 429 RESOURCE_EXHAUSTED (resets in ~146h); 3 independent high-reasoning Gemini seats (Helium, Neon, Hydrogen) executed in zero-context sandboxes.",
        "cells": {},
    }
    for alias, cell_id in sorted(mapping.items(), key=lambda x: x[1]):
        scores, verdicts, defects = [], [], []
        per_seat = {}
        for sid, sv in seat_verdicts.items():
            cinfo = sv.get("candidates", {}).get(alias, {})
            if "total_score" in cinfo:
                scores.append(float(cinfo["total_score"]))
                verdicts.append(str(cinfo.get("verdict", "FAIL")))
                defects.append(str(cinfo.get("suspected_defect", "none")))
                per_seat[sid] = {
                    "score": float(cinfo["total_score"]),
                    "verdict": cinfo.get("verdict"),
                    "defect": cinfo.get("suspected_defect"),
                }
        n_pass = sum(1 for v in verdicts if v == "PASS")
        n_cond = sum(1 for v in verdicts if v == "CONDITIONAL")
        n_fail = sum(1 for v in verdicts if v == "FAIL")
        consensus = "PASS" if n_pass > len(verdicts) / 2 else ("FAIL" if n_fail > len(verdicts) / 2 else "CONDITIONAL")
        reconciled["cells"][cell_id] = {
            "alias": alias,
            "mean_score": round(sum(scores) / max(1, len(scores)), 2) if scores else 0.0,
            "min_score": round(min(scores), 2) if scores else 0.0,
            "max_score": round(max(scores), 2) if scores else 0.0,
            "consensus_verdict": consensus,
            "vote_split": f"{n_pass}P/{n_cond}C/{n_fail}F",
            "per_seat": per_seat,
        }

    out_rec = OUT_DIR / "judge_panel_v3_reconciled.json"
    out_rec.write_text(json.dumps(reconciled, indent=2), encoding="utf-8")
    print(f"\n=== GRID v3 RECONCILED JUDGE VERDICTS ({len(seat_verdicts)}/{len(SEATS)} seats) ===")
    for cid, info in sorted(reconciled["cells"].items(), key=lambda x: -x[1]["mean_score"]):
        print(f"  {cid:36s} ({info['alias']}) | {info['consensus_verdict']:11s} ({info['vote_split']}) | mean={info['mean_score']:5.1f} [{info['min_score']:.1f}..{info['max_score']:.1f}]")
    print(f"[SAVED] {out_rec}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
