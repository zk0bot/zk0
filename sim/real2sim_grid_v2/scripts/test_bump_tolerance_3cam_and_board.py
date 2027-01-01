#!/usr/bin/env python3
"""
3-Camera + Fail-Closed Bump Tolerance Stress Suite (`test_bump_tolerance_3cam_and_board.py`).

Tests real `scripts/bump_guard.py` (`LoFTR` + groove-masked saddles + exact planar `SOLVEPNP_IPPE` + LM)
against `calib/calib_static_3cam_v7.json` across 5 scenarios (`unshare -rn`, 0 network, 0 torque):
  1. Clean baseline (0 bumps -> `any_bump_detected == False`, `allow_real_motion == True`).
  2. Rigid physical knock on `top` (+1.2, -1.8, +3.5 deg) -> detected STALE -> RECOVERED_ONLINE <= 3.0 px!
  3. Rigid physical knock on `side` (+1.5, -2.0, +4.0 deg) -> detected STALE -> RECOVERED_ONLINE <= 3.0 px!
  4. Rigid physical knock on `low_opp` (+1.5, -2.5, +4.5 deg) -> detected STALE -> RECOVERED_ONLINE <= 3.0 px!
  5. Fail-closed unrecoverable camera blackout/occlusion trap -> MUST hard-block `allow_real_motion == False`!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
sys.path.insert(0, str(ROOT / "scripts"))
import bump_guard as BG

CALIB_V7 = ROOT / "calib" / "calib_static_3cam_v7.json"
OUT_JSON = ROOT / "runs_v34" / "bump_tolerance_3cam_stress_v34.json"


def synth_rigid_knock(img: np.ndarray, K: np.ndarray, dist: np.ndarray, euler_deg: list[float]) -> np.ndarray:
    H_im, W_im = img.shape[:2]
    und = cv2.undistort(img, K, dist)
    R_bump = Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()
    H_bump = K @ R_bump @ np.linalg.inv(K)
    rot_und = cv2.warpPerspective(und, H_bump, (W_im, H_im), borderMode=cv2.BORDER_REPLICATE)
    yy, xx = np.mgrid[0:H_im, 0:W_im].astype(np.float32)
    pts = np.stack([xx.ravel(), yy.ravel()], axis=-1).reshape(-1, 1, 2)
    und_pts = cv2.undistortPoints(pts, K, dist, P=K).reshape(H_im, W_im, 2)
    return cv2.remap(rot_und, und_pts[:, :, 0], und_pts[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def main() -> int:
    t0 = time.time()
    calib = json.loads(CALIB_V7.read_text())
    ref_imgs = {ck: cv2.imread(calib["cameras"][ck]["reference_frame"]) for ck in ["top", "side", "low_opp"]}
    assert all(im is not None for im in ref_imgs.values())

    # Redirect bump log to isolated test log so we don't pollute live calib/bump_events.jsonl
    BG.BUMP_LOG_PATH = ROOT / "runs_v34" / "bump_events_stress_test.jsonl"
    if BG.BUMP_LOG_PATH.exists():
        BG.BUMP_LOG_PATH.unlink()

    scenarios: dict[str, Any] = {}

    # 1. Clean baseline
    r_clean = BG.check_and_absorb_bumps(dict(ref_imgs), calib_path=CALIB_V7, drift_thresh_px=3.0, write_updated_calib=False)
    scenarios["01_clean_baseline"] = {
        "allow_real_motion": r_clean["allow_real_motion"],
        "any_bump_detected": r_clean["any_bump_detected"],
        "cam_statuses": {k: v["status"] for k, v in r_clean["cameras"].items()},
        "pass": bool(r_clean["allow_real_motion"] and not r_clean["any_bump_detected"]),
    }

    # 2-4. Rigid knock on each camera independently
    knocks = {
        "top": [1.2, -1.8, 3.5],
        "side": [1.5, -2.0, 4.0],
        "low_opp": [1.5, -2.5, 4.5],
    }
    for idx, (ck, eul) in enumerate(knocks.items(), 2):
        live = dict(ref_imgs)
        K = np.array(calib["cameras"][ck]["K"], dtype=np.float64)
        dist = np.array(calib["cameras"][ck]["dist"], dtype=np.float64)
        live[ck] = synth_rigid_knock(ref_imgs[ck], K, dist, eul)
        rep = BG.check_and_absorb_bumps(live, calib_path=CALIB_V7, drift_thresh_px=3.0, write_updated_calib=False)
        ce = rep["cameras"][ck]
        ok = bool(
            ce.get("bumped") is True
            and ce.get("status") == "RECOVERED_ONLINE"
            and ce.get("after_heldout_rms_px", 99.0) <= 3.0
            and rep["allow_real_motion"] is True
        )
        scenarios[f"0{idx}_knock_{ck}"] = {
            "injected_euler_deg": eul,
            "status": ce.get("status"),
            "before_rms_px": ce.get("before_rms_px"),
            "after_heldout_rms_px": ce.get("after_heldout_rms_px"),
            "delta_cam_rot_deg": ce.get("delta_cam_rot_deg"),
            "allow_real_motion": rep["allow_real_motion"],
            "pass": ok,
        }

    # 5. Fail-closed unrecoverable blackout/occlusion trap on side camera
    live_blk = dict(ref_imgs)
    live_blk["side"] = np.zeros_like(ref_imgs["side"])
    r_blk = BG.check_and_absorb_bumps(live_blk, calib_path=CALIB_V7, drift_thresh_px=3.0, write_updated_calib=False)
    scenarios["05_fail_closed_blackout_trap"] = {
        "side_status": r_blk["cameras"]["side"].get("status"),
        "allow_real_motion": r_blk["allow_real_motion"],
        "block_reasons": r_blk["block_reasons"],
        "pass": bool(r_blk["allow_real_motion"] is False),
    }

    n_pass = sum(1 for s in scenarios.values() if s["pass"])
    out = {
        "schema": "zk0-bump-tolerance-3cam-stress-v34",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "calib": str(CALIB_V7),
        "elapsed_s": round(time.time() - t0, 2),
        "scenarios_passed": f"{n_pass}/{len(scenarios)}",
        "all_pass": bool(n_pass == len(scenarios)),
        "scenarios": scenarios,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"=== 3-CAM BUMP TOLERANCE STRESS SUITE ({out['scenarios_passed']}, {out['elapsed_s']}s) ===")
    for k, v in scenarios.items():
        print(f"  {k:30s}: pass={v['pass']} | {v}")
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
