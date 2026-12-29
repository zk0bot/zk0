"""Offline pure-CPU unit tests for zk0-asset-index-v1 registry CLI, schema, and tool gate."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import types

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
CANONICAL_REGISTRY = (
    REPO_ROOT
    / "plugins"
    / "zk0-operator"
    / "skills"
    / "zk0-certified-asset-and-privacy-gate"
    / "scripts"
    / "asset_registry.py"
)
SCHEMA_PATH = (
    REPO_ROOT
    / "plugins"
    / "zk0-operator"
    / "skills"
    / "zk0-certified-asset-and-privacy-gate"
    / "references"
    / "robot_embodiment_schema.json"
)
SHIM_REGISTRY = REPO_ROOT / "ooda" / "asset_registry.py"
TOOL_GATE = REPO_ROOT / "ooda" / "tool_selection_gate.py"


def _load_module(name: str, path: pathlib.Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_shim_exports_match_canonical() -> None:
    canon = _load_module("test_canon_asset_reg", CANONICAL_REGISTRY)
    shim = _load_module("test_shim_asset_reg", SHIM_REGISTRY)
    assert shim.DEFAULT_EMBEDDING_INDEX_SPEC == canon.DEFAULT_EMBEDDING_INDEX_SPEC
    assert shim.ALLOWED_SPDX_LICENSES == canon.ALLOWED_SPDX_LICENSES
    assert callable(shim.package_asset)
    assert callable(shim.resolve_asset)
    assert callable(shim.verify_asset_hashes)


def test_license_allowlist_and_embedding_spec() -> None:
    ar = _load_module("test_ar_lic", CANONICAL_REGISTRY)
    for ok_lic in ("MIT", "Apache-2.0", "CC-BY-4.0"):
        ar.check_license_permissive(ok_lic)
    for bad_lic in ("CC-BY-NC-4.0", "AGPL-3.0", "BSD-3-Clause"):
        with pytest.raises(ar.AssetRegistryError):
            ar.check_license_permissive(bad_lic)

    spec = ar.DEFAULT_EMBEDDING_INDEX_SPEC
    assert spec["default_model_id"] == "facebook/dinov2-small"
    assert spec["dim"] == 384
    assert spec["dtype"] == "float16"
    assert spec["zero_cuda"] is True


def test_view_hint_and_continuous_bounds() -> None:
    ar = _load_module("test_ar_views", CANONICAL_REGISTRY)
    assert ar._classify_view_tag("stl_dark_side_000") == "side"
    assert ar._classify_view_tag("stl_light_oblique_090") == "oblique"
    assert ar._classify_view_tag("stl_dark_top_045") == "top"
    assert ar._classify_view_tag("stl_light_fallen_210") == "fallen"
    assert ar._classify_view_tag("real_crop_custom") == "unknown"

    assert ar._view_weight("side", "side") == pytest.approx(1.0)
    assert ar._view_weight("unknown", "side") == pytest.approx(1.0)
    assert ar._view_weight("top", "side") == pytest.approx(0.78)

    assert ar._continuous_bounds_score([20.0, 20.0, 36.0], [20.0, 20.0, 36.0]) == pytest.approx(1.0)
    assert ar._continuous_bounds_score([18.0, 18.0, 32.0], [20.0, 20.0, 36.0]) < 1.0


def test_robot_embodiment_roundtrip_and_tamper_detection(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ar = _load_module("test_ar_rt", CANONICAL_REGISTRY)
    assets_dir = tmp_path / "assets"
    monkeypatch.setattr(ar, "ASSETS_DIR", assets_dir)
    monkeypatch.setattr(ar, "INDEX_PATH", assets_dir / "index.json")

    dummy_xml = tmp_path / "dummy_arm.xml"
    dummy_xml.write_text("<mujoco model='dummy'/>\n", encoding="utf-8")

    meta = ar.package_asset(
        asset_id="dummy_arm",
        version="1.0.0",
        category="robot_embodiment",
        title="Dummy Test Arm",
        trust_tier="T1_ESTIMATE",
        license_spdx="Apache-2.0",
        files_to_copy=[(dummy_xml, "mjcf/dummy_arm.xml", "mujoco_mjcf")],
        intrinsic={
            "dof": 6,
            "joints": ["j1", "j2", "j3", "j4", "j5", "j6"],
            "gripper": {"type": "parallel_jaw", "tcp_site": "tcp"},
        },
        extrinsic_required_runtime=["base_mount_world_xyz_m", "air_close_gripper_tare"],
    )

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    for req_key in schema["required"]:
        assert req_key in meta, f"Missing schema-required field: {req_key}"
    for intr_key in schema["properties"]["intrinsic"]["required"]:
        assert intr_key in meta["intrinsic"], f"Missing intrinsic field: {intr_key}"

    res = ar.resolve_asset("dummy_arm", min_tier="T1_ESTIMATE")
    assert res["trust_tier"] == "T1_ESTIMATE"
    assert res["meta"]["category"] == "robot_embodiment"

    miss = ar.resolve_asset("unknown_mug_not_indexed")
    assert miss["trust_tier"] == "T0_UNTRUSTED"

    # Tampering with packaged file must fail SHA-256 verification closed
    pkg_xml = assets_dir / "dummy_arm@1.0.0" / "mjcf" / "dummy_arm.xml"
    pkg_xml.write_text("<mujoco model='tampered'/>\n", encoding="utf-8")
    with pytest.raises(ar.AssetRegistryError):
        ar.verify_asset_hashes("dummy_arm")


def test_tool_selection_gate_blocks_disallowed() -> None:
    gate = _load_module("test_tool_gate", TOOL_GATE)
    registry = {
        "license_allowlist": ["MIT", "Apache-2.0", "CC-BY-4.0"],
        "disqualified_traps": [
            {"pattern": "ultralytics", "severity": "hard_block", "reason": "AGPL-3.0 copyleft"}
        ],
        "deprecated_heuristics": [
            {
                "id": "naive_hsv_seg",
                "patterns": ["cv2.inRange"],
                "requires_one_of": ["Sam2Model", "SAM2"],
                "reason": "Use SAM 2.1 or explicit TOOL_SELECTION_WAIVER",
            }
        ],
    }
    bad_agpl = gate.check_script_text("import ultralytics\n", "bad.py", registry)
    assert any(f["rule"] == "disqualified_trap:ultralytics" for f in bad_agpl)

    bad_hsv = gate.check_script_text("mask = cv2.inRange(hsv, lo, hi)\n", "bad_hsv.py", registry)
    assert any(f["rule"] == "deprecated_heuristic:naive_hsv_seg" for f in bad_hsv)

    waived_hsv = gate.check_script_text(
        "# TOOL_SELECTION_WAIVER: unit test\nmask = cv2.inRange(hsv, lo, hi)\n",
        "ok_hsv.py",
        registry,
    )
    assert waived_hsv == []


def test_out_of_set_bounds_rejects_to_t0() -> None:
    ar = _load_module("test_ar_oos", CANONICAL_REGISTRY)
    assert ar._bounds_match([140.0, 12.0, 12.0], [20.0, 20.0, 36.0], tol=0.22) is False
    assert ar._bounds_match([32.0, 8.0, 2.0], [18.0, 18.0, 32.0], tol=0.22) is False
    assert ar._bounds_match([25.0, 25.0, 25.0], [18.0, 18.0, 32.0], tol=0.22) is False
    assert ar._bounds_match([20.5, 19.5, 35.0], [20.0, 20.0, 36.0], tol=0.22) is True
