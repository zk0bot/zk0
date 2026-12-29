#!/usr/bin/env python3
"""Generic structural tool-selection pre-flight gate (No Heuristic Before SOTA Lookup).

Reads a project JSON registry defining `license_allowlist`, `disqualified_traps`, and
`deprecated_heuristics`, then checks target scripts or manifests and exits non-zero on
unwaived violations. Zero external dependencies (stdlib only).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import tempfile
from typing import Any


def load_registry(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def check_script_text(
    text: str, label: str, registry: dict[str, Any], waiver: str | None = None
) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    low = text.lower()
    for trap in registry.get("disqualified_traps", []):
        pat = trap["pattern"].lower()
        hits = [
            ln for ln in text.splitlines()
            if not ln.lstrip().startswith("#")
            and pat in ln.lower()
            and "disqualif" not in ln.lower()
            and "banned" not in ln.lower()
        ]
        if hits:
            findings.append({
                "severity": trap.get("severity", "hard_block"),
                "rule": f"disqualified_trap:{trap['pattern']}",
                "file": label,
                "reason": trap["reason"],
                "sample_line": hits[0].strip()[:120],
            })
    has_waiver = bool(waiver) or ("TOOL_SELECTION_WAIVER:" in text)
    for heur in registry.get("deprecated_heuristics", []):
        hit_pat = next((p for p in heur.get("patterns", []) if p.lower() in low), None)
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
            "reason": f"License '{lic}' is outside allowlist {sorted(allow)}.",
            "sample_line": str(lic),
        })
    return findings


def run_self_test() -> int:
    sample_reg = {
        "license_allowlist": ["MIT", "Apache-2.0", "CC-BY-4.0"],
        "disqualified_traps": [{"pattern": "example_agpl_pkg", "reason": "license trap", "severity": "hard_block"}],
        "deprecated_heuristics": [
            {
                "id": "naive_threshold",
                "patterns": ["cv2.inRange"],
                "requires_one_of": ["Sam2Model", "TOOL_SELECTION_WAIVER:"],
                "reason": "Use vetted segmentation model or logged waiver.",
            }
        ],
    }
    ok = True
    ok &= bool(check_script_text("import example_agpl_pkg\n", "a.py", sample_reg))
    ok &= bool(check_script_text("m = cv2.inRange(hsv, lo, hi)\n", "b.py", sample_reg))
    ok &= not check_script_text("from transformers import Sam2Model\nm = cv2.inRange(x,0,1)\n", "c.py", sample_reg)
    ok &= not check_script_text("# TOOL_SELECTION_WAIVER: ref\nm = cv2.inRange(x,0,1)\n", "d.py", sample_reg)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump({"license_spdx": "AGPL-3.0"}, tf)
        tpath = pathlib.Path(tf.name)
    try:
        ok &= bool(check_manifest(tpath, sample_reg))
    finally:
        tpath.unlink(missing_ok=True)
    print(f"SELF-TEST: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Generic tool-selection pre-flight gate.")
    ap.add_argument("--registry", type=pathlib.Path)
    ap.add_argument("--check-script", type=pathlib.Path, nargs="+")
    ap.add_argument("--check-manifest", type=pathlib.Path, nargs="+")
    ap.add_argument("--waiver", type=str, default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    if not args.registry:
        ap.error("--registry is required unless --self-test is passed")
    reg = load_registry(args.registry)
    findings: list[dict[str, str]] = []
    for sp in args.check_script or []:
        findings.extend(check_script_text(sp.read_text(encoding="utf-8"), str(sp), reg, waiver=args.waiver))
    for mp in args.check_manifest or []:
        findings.extend(check_manifest(mp, reg))
    print(json.dumps({"status": "FAIL" if findings else "PASS", "findings": findings}, indent=2))
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
