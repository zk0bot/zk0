#!/usr/bin/env python3
"""
Independent 3-Seat Cross-Family Expert Panel Audit of Real-to-Sim Grid v2 Cell Selection
per Ivelin's Directive (2026-12-31 15:16 CT, AUDIT_DIRECTIVE_20261231_1520.md):
MECE, DRY, quick-fail, compounding positive signals, near-real-time OODA refresh.

Seats (zero shared context, read-only primary-source sandbox):
  1. audit_claude_opus   -> claude-opus-5-5-high
  2. audit_gemini_helium -> gemini-helium-high
  3. audit_claude_sonnet -> claude-sonnet-5-5-high
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
FLEET = Path("/home/ivelin/fleet-board")
SANDBOX = Path("/tmp/zk0_grid_v2_cell_audit_sandbox")
OUT_DIR = ROOT / "cell_audit_panel"


def build_sandbox() -> None:
    if SANDBOX.exists():
        shutil.rmtree(SANDBOX)
    SANDBOX.mkdir(parents=True)

    files_to_copy = [
        (ROOT / "cells" / "run_cell.py", "run_cell.py"),
        (ROOT / "scripts" / "run_all_grid_v2_cells.sh", "run_all_grid_v2_cells.sh"),
        (ROOT / "METRIC_DEFINITIONS_v2.md", "METRIC_DEFINITIONS_v2.md"),
        (ROOT / "LICENSES.md", "LICENSES.md"),
        (ROOT / "2026-model-gap-scan.md", "2026-model-gap-scan.md"),
        (FLEET / "board" / "attachments" / "REPORT_20261230_SOTA_3D_MODELS_RTX3090.md", "REPORT_20261230_SOTA_3D_MODELS_RTX3090.md"),
        (FLEET / "inbox" / "grok" / "20261231-1605-MUSE-R2S-GRID-SEARCH-THOROUGHNESS-REVIEW.md", "GRID_V1_C0_C9_REVIEW_1605.md"),
        (FLEET / "inbox" / "pop-os-agy" / "20261231-1945-zeeko-grid-v2-local-cells-wristcam.md", "GRID_V2_DIRECTIVE_1945.md"),
        (ROOT / "AUDIT_DIRECTIVE_20261231_1520.md", "AUDIT_DIRECTIVE_20261231_1520.md"),
    ]
    for src, dst_name in files_to_copy:
        if src.exists():
            shutil.copy2(src, SANDBOX / dst_name)
        else:
            print(f"[WARN] Missing source file: {src}")
    print(f"Prepared read-only audit sandbox at {SANDBOX} ({len(list(SANDBOX.iterdir()))} files)")


def build_prompt(seat_id: str, model_slug: str, out_md: Path, out_json: Path) -> str:
    return f"""You are an INDEPENDENT expert robotics & real-to-sim systems auditor ({seat_id}, running on {model_slug}).
You have ZERO shared context with the builder or any other panel seat. You audit and recommend ONLY (3T doctrine: coach, never player inside any cell).

READ-ONLY PRIMARY-SOURCE SANDBOX: `{SANDBOX}`
Files provided:
- `AUDIT_DIRECTIVE_20261231_1520.md` (the exact founder audit mandate)
- `run_cell.py` and `run_all_grid_v2_cells.sh` (current Grid v2 cell code and sweep harness)
- `METRIC_DEFINITIONS_v2.md` (pre-registered Grid v2 metric bars)
- `LICENSES.md` (primary-source license audit; ONLY Apache-2.0 / MIT / BSD / CC-BY allowed; NC/GPL/AGPL/custom DISQUALIFIED)
- `2026-model-gap-scan.md` (Dec 31 2026 SOTA gap scan + disqualified list)
- `REPORT_20261230_SOTA_3D_MODELS_RTX3090.md` (Dec 30 RTX 3090 SOTA 3D report)
- `GRID_V1_C0_C9_REVIEW_1605.md` and `GRID_V2_DIRECTIVE_1945.md` (Grid v1 C0-C9 results/misses and Grid v2 local-only requirements)

TARGET HARDWARE:
- Bench host `pop-os`: NVIDIA RTX 3090 24 GB VRAM (3 static 1920x1080 cameras: TOP, SIDE, LOW_OPP; SO-101 arm with passive servo telemetry; Wegiel Royal 30 known CAD STLs).
- Compute host `DGX Spark`: NVIDIA GB10 128 GB unified memory, ARM64 (for synthetic data gen / training / offline heavy sweeps; note ARM64 wheel compatibility caveats).

CRITICAL INSTRUCTIONS:
Read ALL primary sources in `{SANDBOX}` directly (especially `run_cell.py` and `run_all_grid_v2_cells.sh` — look closely at what is ACTUALLY implemented vs duplicated vs coupled!).
Return TWO files inside `{out_md.parent}`:
1. `{out_md}` — a crisp, authoritative, engineering-grade Markdown audit covering ALL 5 required sections:
   - **Section 1: MECE Stage Map & DRY Caching Architecture** — Define the exact 8 MECE stages: (S1) Camera calibration & bump refit, (S2) Scene geometry/depth, (S3) Object detection & segmentation, (S4) Piece identity (color + class + posture), (S5) Per-piece 6-DoF pose with known-mesh/CAD fit, (S6) Arm registration from proprioception, (S7) Physics/MuJoCo export with two-tier collision layer, (S8) Twin-vs-real verification. Diagnose current DRY/MECE violations in `run_cell.py` and specify the exact cached artifact contract (files + hashes) so every cell swaps ONLY ONE stage under test!
   - **Section 2: Keep / Cut / Add Per Cell** — Give explicit `KEEP` / `CUT` / `REFACTOR` / `ADD` verdicts for every current cell (`V2_C0..V2_C4`, `V2_NEG_A`, `V2_NEG_B`) plus specific missing 2026 license-clean local open-source candidates (referencing `2026-model-gap-scan.md` and `LICENSES.md`, e.g., RF-DETR-Seg-Medium / 24-class synthetic, GigaPose/MegaPose/CosyPose or RACE-6D pose head, PP-OCRv6 border orientation, TripoSG+CoACD for unknown Tier-1/surroundings props, MapAnything with known intrinsics/poses input, DA3-BASE comparison, etc.) and flag redundant or confounded cells!
   - **Section 3: Successive-Halving & Compounding Budget Plan** — Concrete Tier-0 (cheap single-frame/2-frame smoke screen, quick fail) -> Tier-1 (single-stage ablation on frozen upstream cache) -> Tier-2 (full multi-view + 2x rerun + physics + judge panel) ladder with exact GPU-minute budgets and promotion/kill thresholds so positive signals compound monotonically across stages.
   - **Section 4: Zero-Label Measurement & Negative-Control Design** — Sealed held-out camera/frame splits, metrics grounded purely in proprioception (arm FK silhouette), physical invariants (contact/settle/gravity/non-penetration), cross-camera & frame-to-frame temporal consistency, and twin forward-prediction vs real post-action outcome (ZERO human labels, ZERO staged setups), plus a stronger negative-control suite (catching shifts, ID/color swaps, posture flips, scale errors, and physics-weld cheats).
   - **Section 5: Near-Real-Time OODA Latency Roadmap** — Stage-by-stage cold-start vs warm-start latency breakdown on RTX 3090 (caching static calibration, static surroundings/Tier-1, unchanged pieces via change-detection ROI, compiled TensorRT/ONNX/bf16 RF-DETR-Seg, warm-started 6-DoF pose tracking) with an explicit target **seconds-per-OODA-refresh** (cold boot vs incremental refresh after a move).

2. `{out_json}` — strict JSON summary matching:
   {{
     "seat_id": "{seat_id}",
     "model": "{model_slug}",
     "mece_stages": ["S1_...", "S2_...", "S3_...", "S4_...", "S5_...", "S6_...", "S7_...", "S8_..."],
     "dry_violations_found": ["..."],
     "cell_verdicts": {{
       "V2_C0_classical_3cam_ba": {{"action": "KEEP|CUT|REFACTOR", "reason": "..."}},
       "V2_C1_mapanything_3cam_owlv2_sam2": {{"action": "KEEP|CUT|REFACTOR", "reason": "..."}},
       "V2_C2_rfdetr_seg_3cam_mapanything_6dof": {{"action": "KEEP|CUT|REFACTOR", "reason": "..."}},
       "V2_C3_moge1_kornia_rfdetr_6dof": {{"action": "KEEP|CUT|REFACTOR", "reason": "..."}},
       "V2_C4_calibfree_mapanything_rfdetr": {{"action": "KEEP|CUT|REFACTOR", "reason": "..."}},
       "V2_NEG_A_shifted_1sq": {{"action": "KEEP|CUT|REFACTOR", "reason": "..."}},
       "V2_NEG_B_shuffled_ids": {{"action": "KEEP|CUT|REFACTOR", "reason": "..."}}
     }},
     "recommended_additions": [
       {{"cell_id": "...", "stage_tested": "S...", "stack": "...", "license": "...", "why": "..."}}
     ],
     "target_cold_refresh_s": <float>,
     "target_warm_ooda_refresh_s": <float>,
     "executive_summary": "<3-5 sentence verdict>"
   }}

Do NOT access any files outside `{SANDBOX}` and `{out_md.parent}`. Verify `{out_json}` parses cleanly as valid JSON before finishing.
"""


def main() -> None:
    build_sandbox()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    seats = [
        ("audit_claude_opus", "claude-opus-5-5-high"),
        ("audit_gemini_helium", "gemini-helium-high"),
        ("audit_claude_sonnet", "claude-sonnet-5-5-high"),
    ]

    procs = []
    for seat_id, model_slug in seats:
        wdir = OUT_DIR / seat_id
        if wdir.exists():
            shutil.rmtree(wdir)
        wdir.mkdir(parents=True)
        out_md = wdir / f"audit_{seat_id}.md"
        out_json = wdir / f"audit_{seat_id}.json"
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
            "--print-timeout", "10m",
            "-p", prompt,
        ]
        p = subprocess.Popen(cmd, cwd=str(wdir), stdout=log_f, stderr=subprocess.STDOUT)
        procs.append((seat_id, model_slug, p, wdir, out_md, out_json, log_f, time.time()))
        print(f"Spawned isolated audit seat {seat_id} ({model_slug}, PID {p.pid})")

    summary = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seats": {}}
    for seat_id, model_slug, p, wdir, out_md, out_json, log_f, t0 in procs:
        rc = p.wait(timeout=660)
        log_f.close()
        dt = round(time.time() - t0, 1)
        parsed = None
        if out_json.exists():
            try:
                parsed = json.loads(out_json.read_text())
            except Exception as e:
                print(f"[WARN] {seat_id} JSON parse error: {e}")
        summary["seats"][seat_id] = {
            "model": model_slug,
            "rc": rc,
            "elapsed_s": dt,
            "md": str(out_md) if out_md.exists() else None,
            "json": str(out_json) if out_json.exists() else None,
            "parsed": parsed is not None,
        }
        print(f"Audit seat {seat_id} ({model_slug}): rc={rc}, elapsed={dt}s, parsed={parsed is not None}")

    (OUT_DIR / "audit_panel_status.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
