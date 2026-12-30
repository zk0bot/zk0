"""Tests for F4.2 / V-2: Check 5 parses videos[cam].relpath and fails closed on missing video paths."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

GATE = Path(__file__).resolve().parents[1] / "gates" / "audit_manifest_curation_gate_v5.py"
LOADER = Path(__file__).resolve().parents[1] / "loaders" / "canonical_v56_loader.py"
RULINGS = Path(__file__).resolve().parents[1] / "contracts" / "rulings_registry.json"

sys.path.insert(0, str(GATE.parent))
import audit_manifest_curation_gate_v5 as G  # noqa: E402


def test_iter_row_video_paths_extracts_videos_relpath_and_resolves_media_root(tmp_path: Path) -> None:
    row = {
        "videos": {
            "frontcam": {"relpath": "media/seg1/frontcam.mp4"},
            "topcam": {"relpath": "media/seg1/topcam.mp4"},
            "wristcam": {"path": str(tmp_path / "abs_wrist.mp4")},
        }
    }
    got = G._iter_row_video_paths(row, media_root=str(tmp_path))
    assert str(tmp_path / "media/seg1/frontcam.mp4") in got
    assert str(tmp_path / "media/seg1/topcam.mp4") in got
    assert str(tmp_path / "abs_wrist.mp4") in got
    assert len(got) == 3


def test_check5_fails_closed_when_row_lacks_video_paths(tmp_path: Path) -> None:
    prompt = "Approach the red wooden block on the mat with your open gripper until fingertips straddle it."
    man = tmp_path / "man.jsonl"
    man.write_text(json.dumps({
        "seg_id": "s1", "seal_ref": "seal1", "leg0_verdict": "PASS", "leg2_verdict": "PASS",
        "prompt": prompt, "canonical_label": "approach", "task": "block_stack",
        "source_class": "born_sim", "native_cam_width": 640, "native_cam_height": 480,
        "state_dim": 6, "state_hz": 20.0, "action_hz": 20.0, "fps": 20.0,
        "upscaled_from_below_vga": False, "v53_segment_key": "k1",
    }) + "\n")
    sp = tmp_path / "sp.json"; sp.write_text(json.dumps({"s1": prompt}))
    cfg = tmp_path / "cfg.json"; cfg.write_text(json.dumps({"resize_imgs_with_padding": [640, 480], "state_dim": 6, "fps": 20.0, "chunk_size": 50, "tokenizer_max_length": 512}))
    inv = tmp_path / "inv.json"; inv.write_text(json.dumps({"model_input_channels": [{"name": "frontcam", "classification": "REAL_COMPATIBLE", "hardware_source": "usb_cam"}]}))
    astats = tmp_path / "astats.json"; astats.write_text(json.dumps({"loader_sha256": "0" * 64, "manifest_sha256": "0" * 64, "per_source_class_action_state_table": {}}))
    out = tmp_path / "out.json"
    p = subprocess.run([
        sys.executable, str(GATE),
        "--manifest", str(man), "--sealed-prompts", str(sp),
        "--model-config-json", str(cfg), "--channel-inventory-json", str(inv),
        "--action-stats-json", str(astats), "--canonical-loader-path", str(LOADER),
        "--rulings-registry-json", str(RULINGS), "--out-json", str(out),
    ], capture_output=True, text=True)
    rep = json.loads(out.read_text())
    c5 = rep["checks"]["5_payload_integrity"]
    assert p.returncode == 2
    assert c5["pass"] is False
    assert c5["missing_video_paths"] == 1
    assert c5["mp4_probed"] == 0
