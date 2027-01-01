#!/usr/bin/env python3
"""
Isolated 3-Seat Cross-Family Panel for AUDIT_ADDENDUM_20261231_1540.md:
1. Grid v2 Results Significance (bootstrap / paired tests / inter-judge noise on C1-C4 ~3 pt spread)
2. Shared Root-Cause Ranking (27/31 pieces, mask IoU < 0.65/0.55, TOP arm outline offset, missing A1-H8 labels)
3. Grid v3 Architecture & Plan (fix shared bottlenecks FIRST, then MECE/DRY/quick-fail successive halving)
4. Pre-Registered Grid v3 Pass Bars ("perfect cell" contract locked before running)

Seats (zero shared context, own Python code, read-only raw primary sources):
  - addendum_claude_opus   -> claude-opus-5-5-high
  - addendum_gemini_helium -> gemini-helium-high
  - addendum_claude_sonnet -> claude-sonnet-5-5-high
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
FLEET = Path("/home/ivelin/fleet-board")
SANDBOX = Path("/tmp/zk0_grid_v2_addendum_sandbox")
OUT_DIR = ROOT / "audit_addendum_panel"
VENV_PY = "/home/ivelin/zk0-r2s-grid-v2/.venv/bin/python"


def build_sandbox() -> None:
    if SANDBOX.exists():
        shutil.rmtree(SANDBOX)
    for sub in ["docs", "judges", "raw_bench", "cells_code", "v2_outputs"]:
        (SANDBOX / sub).mkdir(parents=True)

    # Docs & specs
    for src, dst in [
        (ROOT / "AUDIT_ADDENDUM_20261231_1540.md", SANDBOX / "docs" / "AUDIT_ADDENDUM_20261231_1540.md"),
        (ROOT / "RESULTS_v2.md", SANDBOX / "docs" / "RESULTS_v2.md"),
        (ROOT / "METRIC_DEFINITIONS_v2.md", SANDBOX / "docs" / "METRIC_DEFINITIONS_v2.md"),
        (ROOT / "LICENSES.md", SANDBOX / "docs" / "LICENSES.md"),
        (ROOT / "2026-model-gap-scan.md", SANDBOX / "docs" / "2026-model-gap-scan.md"),
        (ROOT / "builder_metrics_v2.json", SANDBOX / "docs" / "builder_metrics_v2.json"),
        (FLEET / "board" / "attachments" / "REPORT_20261231_GRID_V2_CELL_AUDIT.md", SANDBOX / "docs" / "REPORT_20261231_GRID_V2_CELL_AUDIT.md"),
        (ROOT / "runs" / "glimmer_3t_ooda_log.json", SANDBOX / "docs" / "glimmer_3t_ooda_log.json"),
        (ROOT / "calib" / "bump_events.jsonl", SANDBOX / "docs" / "bump_events.jsonl"),
    ]:
        if src.exists():
            shutil.copy2(src, dst)

    # All 3 isolated judge outputs + reconciled JSON
    jp = ROOT / "judge_panel"
    for src, dst in [
        (jp / "judge_panel_reconciled.json", SANDBOX / "judges" / "judge_panel_reconciled.json"),
        (jp / "judge_claude_opus" / "verdict_judge_claude_opus.json", SANDBOX / "judges" / "verdict_judge_claude_opus.json"),
        (jp / "judge_claude_opus" / "report_judge_claude_opus.md", SANDBOX / "judges" / "report_judge_claude_opus.md"),
        (jp / "judge_claude_opus" / "judge_raw_metrics.json", SANDBOX / "judges" / "opus_raw_metrics.json"),
        (jp / "judge_gemini_helium" / "verdict_judge_gemini_helium.json", SANDBOX / "judges" / "verdict_judge_gemini_helium.json"),
        (jp / "judge_gemini_helium" / "report_judge_gemini_helium.md", SANDBOX / "judges" / "report_judge_gemini_helium.md"),
        (jp / "judge_claude_sonnet" / "verdict_judge_claude_sonnet.json", SANDBOX / "judges" / "verdict_judge_claude_sonnet.json"),
        (jp / "judge_claude_sonnet" / "report_judge_claude_sonnet.md", SANDBOX / "judges" / "report_judge_claude_sonnet.md"),
    ]:
        if src.exists():
            shutil.copy2(src, dst)

    # Raw 3-static-cam bench data + calib + stock arm XML
    st_dir = ROOT / "captures" / "static_3cam_20261231"
    for fname in ["static_top.jpg", "static_side.jpg", "static_low_opp.jpg", "static_manifest.json"]:
        if (st_dir / fname).exists():
            shutil.copy2(st_dir / fname, SANDBOX / "raw_bench" / fname)
    shutil.copy2(ROOT / "calib" / "calib_static_3cam_v3.json", SANDBOX / "raw_bench" / "calib_static_3cam_v3.json")

    # Pipeline code
    for src in [
        ROOT / "cells" / "run_cell.py",
        ROOT / "cells" / "scene_builder.py",
        ROOT / "cells" / "piece_fitter_6dof.py",
        ROOT / "scripts" / "calibrate_static_3cam.py",
        ROOT / "scripts" / "bump_guard.py",
    ]:
        if src.exists():
            shutil.copy2(src, SANDBOX / "cells_code" / src.name)

    # Grid v2 candidate outputs (C1..C4 seed_101 renders + scene_state + XML)
    for cid in [
        "V2_C1_mapanything_3cam_owlv2_sam2",
        "V2_C2_rfdetr_seg_3cam_mapanything_6dof",
        "V2_C3_moge1_kornia_rfdetr_6dof",
        "V2_C4_calibfree_mapanything_rfdetr",
    ]:
        sdir = ROOT / "runs" / cid / "seed_101"
        ddir = SANDBOX / "v2_outputs" / cid
        if sdir.exists():
            ddir.mkdir(parents=True)
            for fn in ["scene_state.json", "run_provenance.json", "scene_two_tier.xml"]:
                if (sdir / fn).exists():
                    shutil.copy2(sdir / fn, ddir / fn)
            if (sdir / "renders").exists():
                shutil.copytree(sdir / "renders", ddir / "renders")

    print(f"Built read-only addendum audit sandbox at {SANDBOX}")


def build_prompt(seat_id: str, model_slug: str, out_md: Path, out_json: Path) -> str:
    return f"""You are an INDEPENDENT, ADVERSARIAL robotics real-to-sim systems auditor ({seat_id}, running on {model_slug}).
You have ZERO shared context with the builder or any other seat. You coach and audit ONLY (3T doctrine: never part of any cell).

READ-ONLY PRIMARY-SOURCE SANDBOX: `{SANDBOX}`
- `docs/AUDIT_ADDENDUM_20261231_1540.md` (the exact founder directive you are executing)
- `docs/RESULTS_v2.md`, `docs/builder_metrics_v2.json`, `docs/REPORT_20261231_GRID_V2_CELL_AUDIT.md`, `docs/METRIC_DEFINITIONS_v2.md`, `docs/LICENSES.md`, `docs/2026-model-gap-scan.md`
- `judges/` (all 3 independent Grid v2 judge verdicts, reports, `judge_panel_reconciled.json`, and `opus_raw_metrics.json`)
- `raw_bench/` (`static_top.jpg`, `static_side.jpg`, `static_low_opp.jpg`, `static_manifest.json`, `calib_static_3cam_v3.json`)
- `cells_code/` (`run_cell.py`, `scene_builder.py`, `piece_fitter_6dof.py`, `calibrate_static_3cam.py`, `bump_guard.py`)
- `v2_outputs/` (`V2_C1..V2_C4` `scene_state.json`, `scene_two_tier.xml`, and full-res `renders/`)

CRITICAL REQUIREMENTS:
Write and execute YOUR OWN Python statistical & diagnostic verification script inside `{out_md.parent}/` using `{VENV_PY}` (has `numpy`, `scipy`, `cv2`, `mujoco`, `PIL`) against the raw primary data in `{SANDBOX}`! Never invent numbers — every statistic, pixel offset, bootstrap p-value, and piece-cluster count MUST come from your own executed code!

Deliver TWO files inside `{out_md.parent}/`:
1. `{out_md}` — concise, rigorous audit report covering ALL 4 items in `AUDIT_ADDENDUM_20261231_1540.md`:
   - **Section 1: Statistical Significance of Grid v2 Results (`C1–C4` within ~3 points):**
     Run bootstrap resampling (10,000 draws), Friedman/Kendall's W rank concordance, Spearman rank correlations across the 3 judges (`Opus`, `Helium`, `Sonnet`), paired difference CIs (`C2-C1`, `C2-C3`, `C2-C4`), and per-metric signal-to-noise analysis (judge variance vs cell variance; check why Opus/Helium ranked C1 #1 while Sonnet ranked C2 #1 and failed C1). State unambiguously whether `C2 > C1 > C3 > C4` is statistically significant or indistinguishable within judge noise, and what separates `C1–C4` (clearly significant vs `C0` and `NEG_A/NEG_B`) from each other!
   - **Section 2: Root-Cause Analysis & Ranking of Shared Failures Across ALL Cells:**
     Inspect the actual raw images, renders, `calib_static_3cam_v3.json`, `scene_builder.py`, and `V2_C1..V2_C4` outputs with your script to diagnose and **quantitatively rank** SHARED upstream bottlenecks vs CELL-SPECIFIC causes for all 4 shared failures:
       (a) ~27/31 pieces found (exactly WHICH ~4 pieces/regions are missed in `C1..C4`? Is it detector training data, `cluster_radius_m`, `min_single_view_score`, or occlusion?)
       (b) Mask IoU below 0.65/0.55 (how much is real piece misalignment/type/color error vs crude Lab-residual raw foreground mask artifacts vs MuJoCo albedo/shadow mismatch?)
       (c) Arm outline offset in `TOP` camera (measure the EXACT pixel/mm offset of the rendered yellow arm vs real white SO-101 arm in `TOP`, `SIDE`, `LOW_OPP`! Diagnose whether it is `T_armbase_to_board` fit error, joint zero-offset / gravity droop, or camera calibration!)
       (d) Missing `A1–H8` labels & checkerboard parity audit (verify actual `A1..H8` square parity in raw `static_top.jpg` vs `render_top.jpg` directly in pixels — did Sonnet's "inverted parity" claim come from a real bug or a coordinate-convention mismatch?)
     Output a ranked Pareto table: Rank 1..N, bottleneck, shared vs cell-specific, measured impact, exact fix.
   - **Section 3: Grid v3 Architecture & Execution Plan (Fix Shared Bottlenecks FIRST -> Successive Halving):**
     Design **Grid v3** explicitly separating:
       - **Phase 0 (Shared Infrastructure Gate — MUST PASS before ANY v3 cell runs!):** exact fixes for the ranked shared bottlenecks (arm registration `S6`, board `A1..H8` + parity lock `S1`, sealed held-out eval split & non-circular mask/evaluator `S8`, content-addressed MECE/DRY cache, strict `SO(3)` + `unshare -rn`).
       - **Phase 1–3 (Successive Halving Around Top Cells):** exact cell slate (MECE, DRY, quick-fail Tier-0/1/2, compounding ratchet, license-clean Apache-2.0/MIT/BSD only, 100% local at inference).
   - **Section 4: Pre-Registered Grid v3 Pass Bars ("Perfect Cell" Contract Locked BEFORE Running):**
     Exact, unambiguous, machine-checkable numeric bars for every dimension:
       - Piece completeness & accuracy (`31/31` or exact `|ΔN|` tolerance, dark-piece stratum recall, zero phantoms, upright/fallen & color & type accuracy)
       - Multi-view visual mask IoU (calibrated evaluator without crude Lab artifacts!) & contour Chamfer px across `TOP`, `SIDE`, and `LOW_OPP` (plus leave-one-camera-out sealed view!)
       - Arm silhouette IoU & edge px alignment across ALL 3 cameras (`TOP`, `SIDE`, `LOW_OPP`)
       - Undamped 500-step physics (`mjEQ_WELD=0`, raw & post-depen penetration, median settle drift, 0 drops/topples)
       - Near-real-time latency (cold boot & warm incremental OODA refresh seconds)
       - 100% local open-source at inference (`unshare -rn`, `0` frontier calls, permissive SPDX allowlist)
       - Camera/table bump recovery (before/after held-out RMS `<= 3.0 px`, fail-closed block if unrecovered, recovery time)
       - Mandatory negative-control catch rate (100% across dose-response & single-axis controls) + positive synthetic round-trip bar.

2. `{out_json}` — strict JSON matching:
   {{
     "seat_id": "{seat_id}",
     "model": "{model_slug}",
     "v2_c1_c4_spread_significant": <bool>,
     "v2_significance_stats": {{
       "kendall_w_c1_c4": <float>,
       "friedman_p_c1_c4": <float>,
       "c2_minus_c1_mean_pts": <float>,
       "c2_minus_c1_ci95": [<float>, <float>],
       "between_judge_std_pts": <float>,
       "between_cell_std_c1_c4_pts": <float>,
       "c1_c4_vs_neg_and_c0_significant": <bool>
     }},
     "board_parity_actually_inverted": <bool>,
     "arm_offset_top_measured_px": <float>,
     "ranked_root_causes": [
       {{"rank": 1, "cause": "...", "scope": "SHARED|CELL_SPECIFIC", "failure_explained": "...", "measured_evidence": "...", "fix": "..."}}
     ],
     "v3_phase0_gates": ["..."],
     "v3_preregistered_pass_bars": {{
       "piece_count_abs_err_max": <int>,
       "dark_piece_recall_min": <float>,
       "phantom_rate_max": <float>,
       "top_mask_iou_min": <float>,
       "side_mask_iou_min": <float>,
       "low_opp_mask_iou_min": <float>,
       "arm_silhouette_iou_all3_min": <float>,
       "physics_eq_weld_exact": 0,
       "physics_raw_max_pen_mm": <float>,
       "physics_settle_max_pen_mm": <float>,
       "cold_refresh_max_s": <float>,
       "warm_ooda_refresh_max_s": <float>,
       "bump_recovery_heldout_rms_max_px": <float>,
       "bump_recovery_max_s": <float>,
       "neg_control_catch_rate_exact": 1.0,
       "pos_roundtrip_recall_min": <float>
     }},
     "executive_summary": "<3-5 sentence verdict>"
   }}

Do NOT access any files outside `{SANDBOX}` and `{out_md.parent}` (except `{VENV_PY}` and MuJoCo asset STLs referenced in XML). Execute your script, verify `{out_json}` parses cleanly, and finish.
"""


def main() -> None:
    build_sandbox()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    seats = [
        ("addendum_claude_opus", "claude-opus-5-5-high"),
        ("addendum_gemini_helium", "gemini-helium-high"),
        ("addendum_claude_sonnet", "claude-sonnet-5-5-high"),
    ]

    procs = []
    for seat_id, model_slug in seats:
        wdir = OUT_DIR / seat_id
        if wdir.exists():
            shutil.rmtree(wdir)
        wdir.mkdir(parents=True)
        out_md = wdir / f"report_{seat_id}.md"
        out_json = wdir / f"verdict_{seat_id}.json"
        prompt = build_prompt(seat_id, model_slug, out_md, out_json)
        (wdir / "prompt.txt").write_text(prompt, encoding="utf-8")
        log_f = open(wdir / "run.log", "w")
        cmd = [
            "/home/ivelin/.local/bin/agy",
            "--model", model_slug,
            "--mode", "auto",
            "--dangerously-skip-permissions",
            "--disable-slash-commands",
            "--add-dir", str(SANDBOX),
            "--add-dir", str(wdir),
            "--print-timeout", "12m",
            "-p", prompt,
        ]
        p = subprocess.Popen(cmd, cwd=str(wdir), stdout=log_f, stderr=subprocess.STDOUT)
        procs.append((seat_id, model_slug, p, wdir, out_md, out_json, log_f, time.time()))
        print(f"Spawned isolated addendum seat {seat_id} ({model_slug}, PID {p.pid})")

    status = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seats": {}}
    for seat_id, model_slug, p, wdir, out_md, out_json, log_f, t0 in procs:
        rc = p.wait(timeout=780)
        log_f.close()
        dt = round(time.time() - t0, 1)
        parsed = None
        if out_json.exists():
            try:
                parsed = json.loads(out_json.read_text())
            except Exception as e:
                print(f"[WARN] {seat_id} JSON parse error: {e}")
        status["seats"][seat_id] = {
            "model": model_slug, "rc": rc, "elapsed_s": dt,
            "md": str(out_md) if out_md.exists() else None,
            "json": str(out_json) if out_json.exists() else None,
            "parsed": parsed is not None,
        }
        print(f"Addendum seat {seat_id} ({model_slug}): rc={rc}, elapsed={dt}s, parsed={parsed is not None}")

    (OUT_DIR / "addendum_panel_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
