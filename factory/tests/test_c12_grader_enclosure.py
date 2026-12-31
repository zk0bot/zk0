"""Tests for the C12 grader enclosure (infrastructure-only; no metric logic)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GRADER_DIR = REPO_ROOT / "factory" / "grader"
if str(GRADER_DIR) not in sys.path:
    sys.path.insert(0, str(GRADER_DIR))

import enclosure_check as ec  # noqa: E402

SAMPLE_SHA = "a" * 64
OTHER_SHA = "b" * 64


def _valid_verdict(**overrides):
    doc = {
        "schema_version": "1.0.0",
        "claim_id": "claim-001",
        "scene_id": "scene-alpha",
        "arm_scope": "SO-101",
        "input_bundle_sha256": SAMPLE_SHA,
        "metric_registry_version": "1.0.0",
        "metric_definitions_used": ["rigid_3d_pinhole_reprojection_px"],
        "held_out_pose_count": 3,
        "builder": {"family": "gemini", "seat": "bench-seat", "host": "bench-host"},
        "signer": {
            "family": "claude",
            "model": "opus-5.5-high",
            "seat": "grader-seat",
            "host": "grader-host",
            "signature_ref": "commit:deadbeef",
        },
        "independent_raw_frame_code": True,
        "known_answer_negative_controls_passed": True,
        "disqualifying_flaws": [],
        "binding_status": "BINDING",
        "all_pass": True,
        "grader_commit_sha": "deadbeef1234",
        "created_utc": "2026-12-31T05:15:00Z",
    }
    doc.update(overrides)
    return doc


def test_repo_enclosure_lock_and_firewall_pass():
    assert ec.verify_lock(GRADER_DIR, GRADER_DIR / "LOCK.json") == []
    assert ec.scan_import_firewall(GRADER_DIR) == []


def test_schemas_parse_cleanly():
    verdict_schema = json.loads((GRADER_DIR / "schemas" / "verdict.schema.json").read_text())
    registry_schema = json.loads((GRADER_DIR / "schemas" / "metric_registry.schema.json").read_text())
    assert verdict_schema["additionalProperties"] is False
    assert registry_schema["additionalProperties"] is False
    neg_enum = registry_schema["properties"]["required_negative_controls"]["items"]["enum"]
    assert "epipolar_1dof_proxy_rejected" in neg_enum
    assert "whole_frame_masks_object_region_rejected" in neg_enum


def test_lock_detects_tampering_and_unlisted_file(tmp_path: Path):
    (tmp_path / "README.md").write_text("original", encoding="utf-8")
    lock = {
        "schema_version": "1.0.0",
        "files": {"README.md": ec.sha256_file(tmp_path / "README.md")},
    }
    (tmp_path / "LOCK.json").write_text(json.dumps(lock), encoding="utf-8")
    assert ec.verify_lock(tmp_path, tmp_path / "LOCK.json") == []

    # Tamper
    (tmp_path / "README.md").write_text("tampered", encoding="utf-8")
    errs = ec.verify_lock(tmp_path, tmp_path / "LOCK.json")
    assert any("SHA-256 mismatch" in e for e in errs)

    # Restore and add unlisted file
    (tmp_path / "README.md").write_text("original", encoding="utf-8")
    (tmp_path / "referee").mkdir()
    (tmp_path / "referee" / "rogue.py").write_text("x = 1\n", encoding="utf-8")
    errs = ec.verify_lock(tmp_path, tmp_path / "LOCK.json")
    assert any("Unlisted file" in e for e in errs)


def test_import_firewall_blocks_builder_imports(tmp_path: Path):
    ref_dir = tmp_path / "referee"
    ref_dir.mkdir()
    (ref_dir / "bad_referee.py").write_text("import ooda.visual_clearance_gate\n", encoding="utf-8")
    (ref_dir / "bad_from.py").write_text("from factory.loaders import canonical_v56_loader\n", encoding="utf-8")
    (ref_dir / "clean.py").write_text("import math\nimport json\n", encoding="utf-8")

    violations = ec.scan_import_firewall(tmp_path)
    assert len(violations) == 2
    assert any("bad_referee.py" in v and "ooda.visual_clearance_gate" in v for v in violations)
    assert any("bad_from.py" in v and "factory.loaders" in v for v in violations)


def test_fail_closed_when_verdict_missing():
    res = ec.resolve_status_label("claim-001", SAMPLE_SHA, None)
    assert res["display_label"] == ec.FAIL_CLOSED_LABEL
    assert res["verified"] is False
    assert res["binding_status"] is None
    assert res["all_pass"] is None


@pytest.mark.parametrize(
    "override",
    [
        {"input_bundle_sha256": OTHER_SHA},
        {"claim_id": "other-claim"},
        {"held_out_pose_count": 1},
        {"independent_raw_frame_code": False},
        {"known_answer_negative_controls_passed": False},
        {
            "signer": {
                "family": "gemini",
                "model": "other-gemini",
                "seat": "grader-seat",
                "host": "grader-host",
                "signature_ref": "commit:deadbeef",
            }
        },
        {
            "signer": {
                "family": "claude",
                "model": "opus-5.5-high",
                "seat": "bench-seat",
                "host": "grader-host",
                "signature_ref": "commit:deadbeef",
            }
        },
        {
            "signer": {
                "family": "claude",
                "model": "opus-5.5-high",
                "seat": "grader-seat",
                "host": "bench-host",
                "signature_ref": "commit:deadbeef",
            }
        },
        {"disqualifying_flaws": ["epipolar_1dof_proxy_used"]},
    ],
)
def test_fail_closed_rejects_invalid_or_same_family_verdicts(override):
    res = ec.resolve_status_label("claim-001", SAMPLE_SHA, _valid_verdict(**override))
    assert res["display_label"] == ec.FAIL_CLOSED_LABEL
    assert res["verified"] is False
    assert res["binding_status"] is None


def test_valid_independent_verdict_resolves_binding():
    res_pass = ec.resolve_status_label("claim-001", SAMPLE_SHA, _valid_verdict(all_pass=True))
    assert res_pass["verified"] is True
    assert res_pass["binding_status"] == "BINDING"
    assert res_pass["all_pass"] is True
    assert res_pass["display_label"] == "VERIFIED PASS (BINDING)"

    res_fail = ec.resolve_status_label("claim-001", SAMPLE_SHA, _valid_verdict(all_pass=False))
    assert res_fail["verified"] is True
    assert res_fail["binding_status"] == "BINDING"
    assert res_fail["all_pass"] is False
    assert res_fail["display_label"] == "VERIFIED FAIL (BINDING)"
