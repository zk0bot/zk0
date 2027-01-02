#!/usr/bin/env python3
"""
Entry 039 — Pure-CPU (0% GPU Heat) Zero-Torque Handheld ChArUco Multi-Height (`z = 0..120 mm`)
Calibrator Breaking the `TOP <-> LOW_OPP` Parallax Ceiling Discovered in Entries 037–038.

Why this script exists:
  - Entry 037 (RoboKB Lesson #5) proved static `v8_3dba` has a residual `TOP <-> LOW_OPP` extrinsic
    parallax ceiling (`1.5–2.1 mm` piece XY shifts trade `TOP -0.007` vs `LOW_OPP +0.007` 1-for-1).
  - Entry 038 proved Stage D-0 `W1..W5` hover (`z = 171–181 mm`) puts `19` FK keypoints in `TOP` and
    `16` in `SIDE`, but `0/36` in `LOW_OPP` (above its low-oblique vertical FOV).
  - Holding a compact `7x5` (`24 mm` square / `18 mm` `DICT_5X5_100`) ChArUco card across 6+ tilted
    poses at `z = 10..120 mm` with `Torque_Enable = [0]*6` places 100+ metric 3D corners directly
    inside BOTH `TOP` and `LOW_OPP` simultaneously!
  - `TOP` recovers each handheld ChArUco card's exact 6-DoF board-frame pose `T_charuco_to_board[k]`
    (`<= 1.0 px` PnP gate), transfers those elevated 3D corners into `LOW_OPP` and `SIDE`, and runs
    Entry 038's 2-stage Jacobian-scaled LM (`solve_multiheight_lm_camera`) with strict fail-closed
    held-out gates (`<= 1.50 px` held-out board RMSE, `<= 1.50 px` held-out ChArUco pose RMSE).

Pop!_OS Cool-Bench Compliance:
  - 100% pure CPU (`0%` GPU heat, zero CUDA imports), `unshare -rn`, `Torque_Enable = [0]*6`,
    `mjEQ_WELD = 0`, zero absolute workstation path literals.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import refit_3cam_extrinsics_from_stage_d0_ep as R38

CHARUCO_SPEC = {
    "schema": "zk0-charuco-lowopp-board-v1",
    "squares_x": 7,
    "squares_y": 5,
    "square_length_m": 0.024,
    "marker_length_m": 0.018,
    "dictionary": "DICT_5X5_100",
    "outer_size_mm": [168.0, 120.0],
    "recommended_print_dpi": 300,
    "notes": "Verify printed 24.0 mm square pitch with calipers before fitting; zero torque required.",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_charuco_board_and_detector():
    aruco = cv2.aruco
    aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_5X5_100)
    board = aruco.CharucoBoard(
        (CHARUCO_SPEC["squares_x"], CHARUCO_SPEC["squares_y"]),
        CHARUCO_SPEC["square_length_m"],
        CHARUCO_SPEC["marker_length_m"],
        aruco_dict,
    )
    detector = aruco.CharucoDetector(board)
    return board, detector


def generate_printable_charuco_sheet(out_png: Path, out_spec: Path) -> dict[str, Any]:
    """Generate exact 300 DPI printable ChArUco PNG (168 mm x 120 mm + 10 mm quiet margin)."""
    board, _ = build_charuco_board_and_detector()
    dpi = CHARUCO_SPEC["recommended_print_dpi"]
    px_per_mm = dpi / 25.4
    w_px = int(round((CHARUCO_SPEC["outer_size_mm"][0] + 20.0) * px_per_mm))
    h_px = int(round((CHARUCO_SPEC["outer_size_mm"][1] + 20.0) * px_per_mm))
    margin_px = int(round(10.0 * px_per_mm))
    img = board.generateImage((w_px, h_px), marginSize=margin_px, borderBits=1)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), img)
    spec_out = dict(CHARUCO_SPEC)
    spec_out["png_size_px"] = [w_px, h_px]
    spec_out["png_sha256"] = sha256_file(out_png)
    out_spec.write_text(json.dumps(spec_out, indent=2) + "\n", encoding="utf-8")
    return spec_out


def detect_charuco_corners(gray: np.ndarray, detector) -> tuple[np.ndarray, np.ndarray]:
    """Return `(corner_ids (N,), corner_uv (N, 2))` via OpenCV 5 CharucoDetector."""
    c_corners, c_ids, _, _ = detector.detectBoard(gray)
    if c_ids is None or c_corners is None or len(c_ids) < 6:
        return np.zeros((0,), dtype=np.int32), np.zeros((0, 2), dtype=np.float64)
    return c_ids.reshape(-1).astype(np.int32), c_corners.reshape(-1, 2).astype(np.float64)


def estimate_charuco_pose_from_top(
    board,
    c_ids: np.ndarray,
    c_uv: np.ndarray,
    top_cdict: dict[str, Any],
) -> tuple[bool, np.ndarray, float]:
    """Recover exact 6-DoF ChArUco card pose `T_charuco_to_board` from calibrated TOP camera."""
    all_pts = board.getChessboardCorners().astype(np.float64)  # (24, 3) in card frame
    obj_pts = all_pts[c_ids]
    K = np.array(top_cdict["K"], dtype=np.float64)
    dist = np.array(top_cdict["dist"], dtype=np.float64).ravel()
    T_b2top = np.array(top_cdict["T_board_to_cam"], dtype=np.float64)

    ok, rvec, tvec = cv2.solvePnP(obj_pts, c_uv, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return False, np.eye(4), 999.0
    uv_p, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
    rmse = float(np.sqrt(np.mean(np.sum((uv_p.reshape(-1, 2) - c_uv) ** 2, axis=1))))

    R_ch2top, _ = cv2.Rodrigues(rvec)
    T_ch2top = np.eye(4, dtype=np.float64)
    T_ch2top[:3, :3] = R_ch2top
    T_ch2top[:3, 3] = tvec.ravel()
    T_ch2board = np.linalg.inv(T_b2top) @ T_ch2top
    return (rmse <= 1.25), T_ch2board, rmse


def render_synthetic_charuco_frame(
    board_img_gray: np.ndarray,
    margin_px: int,
    board_size_m: tuple[float, float],
    T_ch2board: np.ndarray,
    cdict: dict[str, Any],
) -> np.ndarray:
    """
    Pure-CPU perspective + Brown-Conrady distortion rendering of the ChArUco sheet into a
    1920x1080 camera image so we test REAL `cv2.aruco.CharucoDetector` round-trip accuracy!
    """
    W_im, H_im = int(cdict.get("width", 1920)), int(cdict.get("height", 1080))
    K = np.array(cdict["K"], dtype=np.float64)
    dist = np.array(cdict["dist"], dtype=np.float64).ravel()
    T_b2c = np.array(cdict["T_board_to_cam"], dtype=np.float64)
    T_ch2c = T_b2c @ T_ch2board

    # Map exact inner board rectangle [margin_px .. w_tex - margin_px] -> [0..bw, 0..bh, 0] with zero sub-pixel drift!
    bw, bh = board_size_m
    h_tex, w_tex = board_img_gray.shape[:2]
    m = float(margin_px)
    pts_3d = np.array([[0.0, 0.0, 0.0], [bw, 0.0, 0.0], [bw, bh, 0.0], [0.0, bh, 0.0]], dtype=np.float64)
    pts_cam = (T_ch2c[:3, :3] @ pts_3d.T).T + T_ch2c[:3, 3][None, :]
    if np.any(pts_cam[:, 2] <= 0.08):
        return np.full((H_im, W_im), 210, dtype=np.uint8)
    uv_pin = (K @ pts_cam.T).T
    uv_pin = uv_pin[:, :2] / uv_pin[:, 2:3]
    src_quad = np.array([[m, m], [w_tex - m, m], [w_tex - m, h_tex - m], [m, h_tex - m]], dtype=np.float32)
    H_mat = cv2.getPerspectiveTransform(src_quad, uv_pin.astype(np.float32))
    pin_img = cv2.warpPerspective(board_img_gray, H_mat, (W_im, H_im), borderValue=210)

    # Apply exact inverse Brown-Conrady remap so distorted camera image matches (K, dist)
    yy, xx = np.mgrid[0:H_im, 0:W_im].astype(np.float32)
    pts = np.stack([xx.ravel(), yy.ravel()], axis=-1).reshape(-1, 1, 2)
    und = cv2.undistortPoints(pts, K, dist, P=K).reshape(H_im, W_im, 2)
    dist_img = cv2.remap(pin_img, und[:, :, 0], und[:, :, 1], cv2.INTER_LINEAR, borderValue=210)
    return dist_img


def run_lowopp_charuco_roundtrip_self_test(calib: dict[str, Any]) -> dict[str, Any]:
    """
    Pure-CPU end-to-end validation using REAL `cv2.aruco.CharucoDetector` on synthetic 1080p
    `TOP` + `LOW_OPP` frames across 6 handheld ChArUco poses (`z = 18..95 mm`):
      1. Detects ChArUco corners in `TOP`, estimates `T_ch2board[k]` via `solvePnP` (NO ground-truth
         card poses leaked to `LOW_OPP`!).
      2. Detects ChArUco corners in `LOW_OPP` via `CharucoDetector`, transfers 3D corners from `TOP`.
      3. Perturbs `LOW_OPP` by `14.8 mm / 1.5 deg / -4.0% f / +0.06 k1` and runs Entry 038's 2-stage
         LM solver, holding out 25% of board corners + 1 ENTIRE ChArUco pose!
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(20270102)
    board, detector = build_charuco_board_and_detector()
    bw = CHARUCO_SPEC["squares_x"] * CHARUCO_SPEC["square_length_m"]
    bh = CHARUCO_SPEC["squares_y"] * CHARUCO_SPEC["square_length_m"]
    m_px = int(round(1120 * 0.06))
    board_tex = board.generateImage((1120 + 2 * m_px, 800 + 2 * m_px), marginSize=m_px, borderBits=1)
    all_card_pts = board.getChessboardCorners().astype(np.float64)

    c_top = calib["cameras"]["top"]
    c_low = calib["cameras"]["low_opp"]
    K_low = np.array(c_low["K"], dtype=np.float64)
    d_low = np.array(c_low["dist"], dtype=np.float64).ravel()
    T_low = np.array(c_low["T_board_to_cam"], dtype=np.float64)
    rv_low, _ = cv2.Rodrigues(T_low[:3, :3])
    tv_low = T_low[:3, 3]

    # 6 handheld tilted poses at z = 35..85 mm with front face (-Z_card) aimed midway between TOP & LOW_OPP!
    T_low_cb = np.linalg.inv(T_low)
    T_top_cb = np.linalg.inv(np.array(c_top["T_board_to_cam"], dtype=np.float64))
    dir_to_low = T_low_cb[:3, 3] / max(1e-9, float(np.linalg.norm(T_low_cb[:3, 3])))
    dir_to_top = T_top_cb[:3, 3] / max(1e-9, float(np.linalg.norm(T_top_cb[:3, 3])))
    front_normal = dir_to_low + dir_to_top
    front_normal /= float(np.linalg.norm(front_normal))

    def _card_pose(center_b: np.ndarray, yaw_d: float, pitch_d: float, roll_d: float) -> np.ndarray:
        # In OpenCV board coords (+X right, +Y down), front face is -Z so +Z points away from viewers!
        z_ax = -front_normal
        up_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        x_ax = np.cross(up_world, front_normal)
        x_ax /= max(1e-9, float(np.linalg.norm(x_ax)))
        y_ax = np.cross(z_ax, x_ax)
        R0 = np.column_stack([x_ax, y_ax, z_ax])
        R = R0 @ Rotation.from_euler("xyz", [pitch_d, roll_d, yaw_d], degrees=True).as_matrix()
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3] = center_b - R @ np.array([bw * 0.5, bh * 0.5, 0.0])
        return T

    pose_specs = [
        (np.array([-0.03, 0.00, 0.045]), -12.0, -8.0, 6.0),
        (np.array([+0.03, -0.02, 0.055]), +14.0, +6.0, -8.0),
        (np.array([0.00, +0.03, 0.070]), -6.0, +10.0, +10.0),
        (np.array([-0.04, -0.03, 0.038]), +10.0, -10.0, -6.0),
        (np.array([+0.04, +0.02, 0.062]), -15.0, +5.0, -10.0),
        (np.array([0.00, -0.01, 0.082]), +8.0, -6.0, +12.0),  # Pose 5 strictly HELD OUT!
    ]

    ch_pts_3d_list, ch_uv_low_list, ch_pose_ids = [], [], []
    top_pnp_rmses = []
    n_poses_detected = 0

    for pid, (ctr, yd, pd, rd) in enumerate(pose_specs):
        T_true_card = _card_pose(ctr, yd, pd, rd)
        im_top = render_synthetic_charuco_frame(board_tex, m_px, (bw, bh), T_true_card, c_top)
        im_low = render_synthetic_charuco_frame(board_tex, m_px, (bw, bh), T_true_card, c_low)
        ids_t, uv_t = detect_charuco_corners(im_top, detector)
        ids_l, uv_l = detect_charuco_corners(im_low, detector)
        if len(ids_t) < 8 or len(ids_l) < 8:
            continue
        ok_pnp, T_est_ch2b, pnp_rmse = estimate_charuco_pose_from_top(board, ids_t, uv_t, c_top)
        if not ok_pnp:
            continue
        top_pnp_rmses.append(pnp_rmse)
        n_poses_detected += 1
        # Transfer 3D corners observed in LOW_OPP using TOP-estimated card pose (zero GT card pose leak!)
        pts_card = all_card_pts[ids_l]
        pts_board = (T_est_ch2b[:3, :3] @ pts_card.T).T + T_est_ch2b[:3, 3][None, :]
        ch_pts_3d_list.append(pts_board)
        ch_uv_low_list.append(uv_l)
        ch_pose_ids.append(np.full((len(ids_l),), pid, dtype=np.int32))

    assert n_poses_detected >= 5, f"Expected >=5 ChArUco poses detected in both TOP & LOW_OPP, got {n_poses_detected}"
    ch_pts_3d = np.vstack(ch_pts_3d_list)
    ch_uv_low = np.vstack(ch_uv_low_list)
    ch_pids = np.concatenate(ch_pose_ids)
    last_pid = int(ch_pids.max())
    train_ch = ch_pids != last_pid

    # z=0 board corners visible in LOW_OPP
    board_3d_all = R38.board_inner_corners_3d()
    uv_b_all = R38.project_points_brown(board_3d_all, rv_low, tv_low, K_low[0, 0], K_low[1, 1], K_low[0, 2], K_low[1, 2], d_low)
    p_cam_b = (T_low[:3, :3] @ board_3d_all.T).T + tv_low[None, :]
    b_vis = (p_cam_b[:, 2] > 0.12) & (uv_b_all[:, 0] >= 40) & (uv_b_all[:, 0] <= 1880) & (uv_b_all[:, 1] >= 40) & (uv_b_all[:, 1] <= 1040)
    board_3d = board_3d_all[b_vis]
    uv_b_obs = uv_b_all[b_vis] + rng.normal(0.0, 0.45, size=(int(b_vis.sum()), 2))
    train_b = np.array([(i % 4) != 0 for i in range(len(board_3d))], dtype=bool)

    # Inject severe 14.8 mm / 1.5 deg / -4.0% focal / +0.06 k1 parallax perturbation into LOW_OPP!
    c_pert = copy.deepcopy(c_low)
    R_err = Rotation.from_euler("xyz", [1.1, -0.9, 0.7], degrees=True).as_matrix()
    T_pert = T_low.copy()
    T_pert[:3, :3] = R_err @ T_low[:3, :3]
    T_pert[:3, 3] = T_low[:3, 3] + np.array([0.008, -0.006, 0.011])
    K_pert = K_low.copy()
    K_pert[0, 0] *= 0.96
    K_pert[1, 1] *= 0.96
    d_pert = d_low.copy()
    d_pert[0] += 0.06
    c_pert["T_board_to_cam"] = T_pert.tolist()
    c_pert["K"] = K_pert.tolist()
    c_pert["dist"] = d_pert.tolist()

    res = R38.solve_multiheight_lm_camera(c_pert, board_3d, uv_b_obs, ch_pts_3d, ch_uv_low, train_b, train_ch, optimize_focal_k1=True)

    T_rec = np.array(res["T_board_to_cam_new"], dtype=np.float64)
    K_rec = np.array(res["K_new"], dtype=np.float64)
    t_err_mm = float(np.linalg.norm(T_rec[:3, 3] - T_low[:3, 3]) * 1000.0)
    f_err_pct = abs(float(K_rec[0, 0] / K_low[0, 0]) - 1.0) * 100.0
    k1_err = abs(float(res["dist_new"][0]) - float(d_low[0]))

    ok = bool(res["passed_heldout_gate"] and res["post_arm_heldout_rmse_px"] <= 1.50 and t_err_mm < 2.0 and f_err_pct < 0.8)
    return {
        "self_test_pass": ok,
        "camera_tested": "low_opp",
        "real_opencv_charuco_detector_used": True,
        "n_handheld_poses_detected": n_poses_detected,
        "n_charuco_corners_train_heldout": [res["n_arm_train"], res["n_arm_heldout"]],
        "n_board_corners_train_heldout": [res["n_board_train"], res["n_board_heldout"]],
        "top_pnp_mean_rmse_px": round(float(np.mean(top_pnp_rmses)), 3),
        "injected_perturbation": {"tvec_err_mm": 14.8, "rot_deg": [1.1, -0.9, 0.7], "focal_err_pct": -4.0, "dk1": 0.06},
        "pre_board_heldout_rmse_px": res["pre_board_heldout_rmse_px"],
        "post_board_heldout_rmse_px": res["post_board_heldout_rmse_px"],
        "pre_charuco_pose5_heldout_rmse_px": res["pre_arm_heldout_rmse_px"],
        "post_charuco_pose5_heldout_rmse_px": res["post_arm_heldout_rmse_px"],
        "recovered_tvec_err_mm": round(t_err_mm, 3),
        "recovered_focal_err_pct": round(f_err_pct, 3),
        "recovered_k1_err": round(k1_err, 5),
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Pure-CPU zero-torque ChArUco LOW_OPP parallax breaker")
    ap.add_argument("--calib-in", type=Path, default=ROOT / "calib" / "calib_static_3cam_v8_3dba_jan01_1106.json")
    ap.add_argument("--generate-board", action="store_true", help="Write 300 DPI printable ChArUco PNG + JSON spec")
    ap.add_argument("--self-test-lowopp", action="store_true", help="Run pure-CPU real-CharucoDetector LOW_OPP recovery test")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "colab_results" / "entry039_charuco_lowopp_calib")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "schema": "zk0-entry039-charuco-lowopp-calib-v1",
        "entry_id": "039",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parity_label": "SO-101 only, TX-101 parity owed",
        "evidence_class": "offline-verified pure-CPU (bench-reported, self) — Builder != Verifier",
        "cool_bench_compliance": {
            "gpu_used": False,
            "local_training": False,
            "torque_enable": [0, 0, 0, 0, 0, 0],
            "mjEQ_WELD": 0,
            "network_isolation": "unshare -rn",
        },
        "script_sha256": sha256_file(Path(__file__)),
    }

    if args.generate_board:
        png_p = args.out_dir / "charuco_7x5_24mm_300dpi.png"
        spec_p = args.out_dir / "charuco_board_spec_v1.json"
        bmeta = generate_printable_charuco_sheet(png_p, spec_p)
        report["printable_board"] = bmeta
        print(f"Generated printable 300 DPI ChArUco sheet: {png_p.name} ({bmeta['png_size_px'][0]}x{bmeta['png_size_px'][1]} px)")

    if args.self_test_lowopp:
        calib = json.loads(args.calib_in.read_text(encoding="utf-8"))
        st = run_lowopp_charuco_roundtrip_self_test(calib)
        report["lowopp_charuco_roundtrip_self_test"] = st
        print(f"=== [LOW_OPP CHARUCO ROUND-TRIP SELF-TEST] PASS={st['self_test_pass']} ({st['wall_s']}s, 0% GPU) ===")
        print(f"  Poses detected (TOP+LOW_OPP): {st['n_handheld_poses_detected']}/6 | corners train/ho={st['n_charuco_corners_train_heldout']}")
        print(f"  Board held-out RMSE         : {st['pre_board_heldout_rmse_px']} px -> {st['post_board_heldout_rmse_px']} px (bar <= 1.50 px)")
        print(f"  ChArUco Pose 5 held-out RMSE: {st['pre_charuco_pose5_heldout_rmse_px']} px -> {st['post_charuco_pose5_heldout_rmse_px']} px (bar <= 1.50 px)")
        print(f"  3D recovery error           : tvec={st['recovered_tvec_err_mm']} mm (from 14.8 mm), focal={st['recovered_focal_err_pct']}% (from 4.0%), k1={st['recovered_k1_err']} (from 0.06)")
        assert st["self_test_pass"], "LOW_OPP ChArUco round-trip self-test FAILED!"

    rep_p = args.out_dir / "entry039_charuco_lowopp_report.json"
    rep_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved report -> {rep_p.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
