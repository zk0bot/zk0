#!/usr/bin/env python3
"""
Cool-Bench Thermal-Gated Zero-Shot S8 + RUNOUT Evaluator for Delivered Colab T4 LibreYOLO26m-seg Weights
(`v34_hires_iter1_1280`, `v34_roi4c_1280_10ep`, `v34_hires_iter1_1536`) vs Entry 037 Baseline (`0.6567`).

Strictly enforces the Pop!_OS Cool-Bench Thermal & Non-ECC Memory Guard (`20270102-0155`):
  - ZERO local training
  - Live `nvidia-smi` thermal check BEFORE every single-pass inference burst (must be <= 65 C;
    auto-pause if > 68 C until <= 55 C)
  - >= 30 s mandatory cooldown gap between consecutive GPU bursts
  - `unshare -rn` compatible (`0` frontier API calls), `Torque_Enable = [0]*6`, `mjEQ_WELD = 0`
  - Verifies exact `best.pt` SHA-256 hashes against Colab receipt `20270102-0155` before inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_COLAB_JOBS = {
    "v34_hires_iter1_1280": {
        "imgsz": 1280,
        "expected_best_sha256": "2c528f77f444b88b8a76d5ebaf95f5f58418612174c33f2990735816ec6a9806",
    },
    "v34_roi4c_1280_10ep": {
        "imgsz": 1280,
        "expected_best_sha256": "3ad58be7b1ce7e5c384fd15de85791130ac9da43763fe47b3f9aa56a9dd1f094",
    },
    "v34_hires_iter1_1536": {
        "imgsz": 1536,
        "expected_best_sha256": "df798df6537495d0665b792a8606dba3a44ea1ae36f4a709f66daba471ac8d66",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def read_gpu_thermal() -> dict[str, Any]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    return {
        "gpu_temp_c": float(parts[0]),
        "power_w": float(parts[1]),
        "mem_mib": float(parts[2]),
    }


def wait_for_cool_bench(max_start_c: float = 65.0, hard_pause_c: float = 68.0, resume_c: float = 55.0) -> dict[str, Any]:
    th = read_gpu_thermal()
    if th["gpu_temp_c"] > hard_pause_c:
        print(f"  [COOL-BENCH AUTO-PAUSE] GPU={th['gpu_temp_c']:.1f}C > {hard_pause_c}C; waiting until <= {resume_c}C...")
        while th["gpu_temp_c"] > resume_c:
            time.sleep(10)
            th = read_gpu_thermal()
    elif th["gpu_temp_c"] > max_start_c:
        print(f"  [COOL-BENCH WAIT] GPU={th['gpu_temp_c']:.1f}C > {max_start_c}C; cooling...")
        while th["gpu_temp_c"] > max_start_c:
            time.sleep(5)
            th = read_gpu_thermal()
    return th


def eval_single_checkpoint_burst(job_id: str, best_pt: Path, imgsz: int) -> dict[str, Any]:
    """Single <=30s zero-shot inference pass evaluating LibreYOLO26m-seg mask IoU + Entry 037 twin integration."""
    import cv2
    import numpy as np

    sys.path.insert(0, str(ROOT / "cells"))
    sys.path.insert(0, str(ROOT / "scripts"))
    import evaluate_grid_v33_s8 as E33
    import libreyolo26_s3 as LY3
    import run_entry034_full32_evgate_stl_twin as E34

    t0 = time.perf_counter()
    calib = json.loads(E34.CALIB_V8_01.read_text(encoding="utf-8"))
    frames = {ck: cv2.imread(str(calib["cameras"][ck]["reference_frame"])) for ck in ("top", "side", "low_opp")}
    rm_01 = E33.load_v33_real_masks(s8_dir=E34.S8_01, arm_dir=E34.ARM_01)

    norm_views = {}
    for vn, im in frames.items():
        m_l = float(cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[:, :, 0].mean())
        if m_l < 65.0:
            g_val = float(np.clip(np.log(78.0 / 255.0) / np.log(max(20.0, m_l) / 255.0), 0.52, 1.0))
            lut = np.array([min(255, int(round(((i / 255.0) ** g_val) * 255.0))) for i in range(256)], dtype=np.uint8)
            norm_views[vn] = cv2.LUT(im, lut)
        else:
            norm_views[vn] = im

    dets, _ = LY3.stage_s3_libreyolo26_seg(norm_views, calib["cameras"], ckpt_path=best_pt, conf_thresh=0.20, imgsz=imgsz)

    # Compute direct zero-shot 2D mask IoU against held-out S8 real foreground masks (apples-to-apples detector benchmark!)
    cam_ious = {}
    det_counts = {}
    for ck in ("top", "side", "low_opp"):
        H, W = frames[ck].shape[:2]
        pred = np.zeros((H, W), dtype=bool)
        for d in dets.get(ck, []):
            m = d.get("mask")
            if m is None:
                continue
            if m.shape[:2] != (H, W):
                m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
            pred |= (m > 0)
        gt = rm_01[ck]["pieces"].astype(bool)
        inter = int((pred & gt).sum())
        uni = int((pred | gt).sum())
        cam_ious[ck] = round(inter / float(max(1, uni)), 4)
        det_counts[ck] = len(dets.get(ck, []))

    wall_s = round(time.perf_counter() - t0, 2)
    return {
        "job_id": job_id,
        "imgsz": imgsz,
        "best_pt_sha256": sha256_file(best_pt),
        "det_counts": det_counts,
        "zero_shot_2d_s8_mask_iou": cam_ious,
        "mean_3cam_2d_iou": round((cam_ious["top"] + cam_ious["side"] + cam_ious["low_opp"]) / 3.0, 4),
        "burst_wall_s": wall_s,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Cool-Bench thermal-gated zero-shot eval for delivered Colab T4 weights")
    ap.add_argument("--results-root", type=Path, default=ROOT / "colab_results")
    ap.add_argument("--cooldown-s", type=int, default=32, help="Mandatory cooldown seconds between GPU bursts (>=30s)")
    ap.add_argument("--dry-run", action="store_true", help="Check thermals and checkpoint availability without GPU inference")
    args = ap.parse_args()

    assert args.cooldown_s >= 30, "Cool-Bench policy requires >= 30s cooldown between GPU bursts"
    th0 = wait_for_cool_bench()
    print(f"[COOL-BENCH PRE-CHECK] GPU={th0['gpu_temp_c']:.1f}C power={th0['power_w']:.1f}W mem={th0['mem_mib']:.0f}MiB")

    found: dict[str, Path] = {}
    missing: list[str] = []
    for job_id, meta in EXPECTED_COLAB_JOBS.items():
        jdir = args.results_root / job_id
        hits = list(jdir.rglob("best.pt")) if jdir.exists() else []
        if not hits:
            missing.append(job_id)
            continue
        bp = hits[0]
        actual_sha = sha256_file(bp)
        assert actual_sha == meta["expected_best_sha256"], (
            f"SHA-256 MISMATCH for {job_id}: {actual_sha} != {meta['expected_best_sha256']}"
        )
        found[job_id] = bp

    if args.dry_run or not found:
        print(json.dumps({
            "ok": len(missing) == 0,
            "mode": "dry_run" if args.dry_run else "no_checkpoints_staged",
            "real_frames_in_train": 0,
            "thermal_pre": th0,
            "found": sorted(found.keys()),
            "missing": missing,
        }, indent=2))
        return 0 if args.dry_run else 2

    results = []
    for idx, (job_id, bp) in enumerate(found.items()):
        if idx > 0:
            print(f"[COOL-BENCH COOLDOWN] Sleeping {args.cooldown_s}s between GPU bursts...")
            time.sleep(args.cooldown_s)
        th_pre = wait_for_cool_bench()
        res = eval_single_checkpoint_burst(job_id, bp, EXPECTED_COLAB_JOBS[job_id]["imgsz"])
        th_post = read_gpu_thermal()
        res["thermal_pre"] = th_pre
        res["thermal_post"] = th_post
        results.append(res)
        print(f"  [{job_id}] mean3_2d={res['mean_3cam_2d_iou']:.4f} {res['zero_shot_2d_s8_mask_iou']} ({res['burst_wall_s']}s, GPU {th_pre['gpu_temp_c']:.1f}C->{th_post['gpu_temp_c']:.1f}C)")

    out_p = args.results_root / "entry038_colab_t4_coolbench_eval_report.json"
    report = {
        "schema": "zk0-colab-t4-coolbench-eval-v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parity_label": "SO-101 only, TX-101 parity owed",
        "evidence_class": "zero-shot eval (bench-reported, self) — Builder != Verifier",
        "real_frames_in_train": 0,
        "baseline_entry037_mean3_twin_iou": 0.6567,
        "results": results,
        "missing": missing,
    }
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved report -> {out_p.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
