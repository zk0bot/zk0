#!/usr/bin/env python3
"""Structural Tool-Selection Pre-Flight Gate (`No Heuristic Before SOTA Lookup`).

Enforces permissive licensing (MIT / Apache-2.0 / CC-BY-4.0), Apple Silicon zero-CUDA
portability, and SOTA-first perception selection across Python scripts and manifests.

Usage:
  python3 tool_selection_gate.py --check-script path/to/script.py [--waiver "reason"]
  python3 tool_selection_gate.py --check-manifest path/to/manifest.json
  python3 tool_selection_gate.py --self-test
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
PROJECT_DIR = HERE.parent
DEFAULT_REGISTRY = PROJECT_DIR / "knowledge" / "approved_tool_stack.json"


def load_registry(path: pathlib.Path = DEFAULT_REGISTRY) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def check_script_text(text: str, label: str, registry: dict[str, Any], waiver: str | None = None) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    low = text.lower()

    # 1. Hard-blocked non-permissive libraries & CUDA-only extensions
    for trap in registry.get("disqualified_traps", []):
        pat = trap["pattern"].lower()
        # Match as import / token, not inside comments explaining why it's banned
        active_lines = [
            ln for ln in text.splitlines()
            if not ln.lstrip().startswith("#") and pat in ln.lower()
        ]
        # Allow string literals inside audit/doc checks only when marked `disqualified` or `banned`
        real_hits = [ln for ln in active_lines if "disqualif" not in ln.lower() and "banned" not in ln.lower() and "trap" not in ln.lower()]
        if real_hits:
            findings.append({
                "severity": trap.get("severity", "hard_block"),
                "rule": f"disqualified_trap:{trap['pattern']}",
                "file": label,
                "reason": trap["reason"],
                "sample_line": real_hits[0].strip()[:120],
            })

    # 2. Deprecated heuristic checks (e.g., naive HSV segmentation without SOTA model or waiver)
    has_waiver = bool(waiver) or ("TOOL_SELECTION_WAIVER:" in text)
    for heur in registry.get("deprecated_heuristics", []):
        hit_pat = None
        for pat in heur.get("patterns", []):
            if pat.lower() in low:
                hit_pat = pat
                break
        if hit_pat:
            satisfied = has_waiver or any(tok in text for tok in heur.get("requires_one_of", []))
            if not satisfied:
                findings.append({
                    "severity": "heuristic_without_sota",
                    "rule": f"deprecated_heuristic:{heur['id']}",
                    "file": label,
                    "reason": heur["reason"],
                    "sample_line": hit_pat,
                })

    return findings


def check_manifest(manifest_path: pathlib.Path, registry: dict[str, Any]) -> list[dict[str, str]]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    findings: list[dict[str, str]] = []
    allow = set(registry.get("license_allowlist", ["MIT", "Apache-2.0", "CC-BY-4.0"]))
    lic = data.get("license_spdx") or data.get("license")
    if lic and lic not in allow:
        findings.append({
            "severity": "hard_block",
            "rule": "license_allowlist",
            "file": str(manifest_path),
            "reason": f"License '{lic}' not in strict allowlist {sorted(allow)}.",
            "sample_line": str(lic),
        })
    if data.get("cuda_extensions_required") is True or data.get("cuda_required") is True:
        findings.append({
            "severity": "hard_block",
            "rule": "cuda_portability",
            "file": str(manifest_path),
            "reason": "Mandatory CUDA breaks Apple Silicon M16/M24 portability.",
            "sample_line": "cuda_required=True",
        })
    return findings


def run_self_test(registry: dict[str, Any]) -> int:
    print("=== tool_selection_gate.py --self-test ===")
    ok = True

    # Test 1: Banned AGPL ultralytics must FAIL
    f_agpl = check_script_text("from ultralytics import YOLO\nmodel = YOLO('yolov8n.pt')\n", "synthetic_yolo.py", registry)
    t1 = any(x["rule"] == "disqualified_trap:ultralytics" for x in f_agpl)
    print(f"  [{'PASS' if t1 else 'FAIL'}] blocks AGPL-3.0 ultralytics import")
    ok &= t1

    # Test 2: CUDA-only nvdiffrast must FAIL
    f_cuda = check_script_text("import nvdiffrast.torch as dr\n", "synthetic_cuda.py", registry)
    t2 = any(x["rule"] == "disqualified_trap:nvdiffrast" for x in f_cuda)
    print(f"  [{'PASS' if t2 else 'FAIL'}] blocks CUDA-only nvdiffrast")
    ok &= t2

    # Test 3: Real v3 naive HSV benchmark must FAIL
    v3_path = PROJECT_DIR / "sim_twin" / "benchmark_2view_v3.py"
    if v3_path.exists():
        f_v3 = check_script_text(v3_path.read_text(encoding="utf-8"), str(v3_path.name), registry)
        t3 = any(x["rule"] == "deprecated_heuristic:naive_hsv_segmentation" for x in f_v3)
        print(f"  [{'PASS' if t3 else 'FAIL'}] rejects benchmark_2view_v3.py (naive HSV, no SOTA segmenter/waiver)")
        ok &= t3
    else:
        print("  [SKIP] benchmark_2view_v3.py not present")

    # Test 4: Real v4 SAM 2.1 benchmark must PASS
    v4_path = PROJECT_DIR / "sim_twin" / "benchmark_sam2_florence_v4.py"
    if v4_path.exists():
        f_v4 = check_script_text(v4_path.read_text(encoding="utf-8"), str(v4_path.name), registry)
        t4 = len(f_v4) == 0
        print(f"  [{'PASS' if t4 else 'FAIL'}] accepts benchmark_sam2_florence_v4.py (SAM 2.1 Hiera Tiny + permissive stack)")
        if f_v4:
            print("    unexpected findings:", f_v4)
        ok &= t4
    else:
        print("  [SKIP] benchmark_sam2_florence_v4.py not present")

    # Test 5: Waiver allows fallback explicitly
    f_w = check_script_text("mask = cv2.inRange(hsv, lo, hi)\n", "waived.py", registry, waiver="bench_id=v3_ref")
    t5 = len(f_w) == 0
    print(f"  [{'PASS' if t5 else 'FAIL'}] permits fallback only with explicit waiver")
    ok &= t5

    print(f"SELF-TEST RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Structural tool-selection pre-flight gate.")
    ap.add_argument("--registry", type=pathlib.Path, default=DEFAULT_REGISTRY)
    ap.add_argument("--check-script", type=pathlib.Path, nargs="+")
    ap.add_argument("--check-manifest", type=pathlib.Path, nargs="+")
    ap.add_argument("--waiver", type=str, default=None, help="Explicit logged benchmark waiver reason.")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    reg = load_registry(args.registry)
    if args.self_test:
        return run_self_test(reg)

    all_findings: list[dict[str, str]] = []
    for sp in args.check_script or []:
        all_findings.extend(check_script_text(sp.read_text(encoding="utf-8"), str(sp), reg, waiver=args.waiver))
    for mp in args.check_manifest or []:
        all_findings.extend(check_manifest(mp, reg))

    if all_findings:
        print(json.dumps({"status": "FAIL", "findings": all_findings}, indent=2))
        return 1
    print(json.dumps({"status": "PASS", "findings": []}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
