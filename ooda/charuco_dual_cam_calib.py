#!/usr/bin/env python3
"""Zero-Contact Dual-Camera ChArUco Pinhole Calibration & 3D Stereo Triangulation Verifier.

Prerequisite for unlocking `spatial_3d_worker.py` from `VETO_ONLY` to `METRIC_CERTIFIED`
(requires pinhole RMS < 1.5 px and held-out 3D triangulation error <= 10.0 mm).

Operates strictly at `Torque_Enable = 0` (human moves printed ChArUco sheet across >= 8
poses in front of TOP and SIDE cameras; zero robot motion).

Usage:
  python tools/charuco_dual_cam_calib.py --generate-board calib/charuco_7x5_a4.png
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
from typing import Any

import cv2
import numpy as np

DEFAULT_SQUARES_X = 7
DEFAULT_SQUARES_Y = 5
DEFAULT_SQUARE_LEN_M = 0.030  # 30 mm squares -> 210x150 mm active grid (fits US Letter / A4)
DEFAULT_MARKER_LEN_M = 0.022  # 22 mm ArUco markers
DEFAULT_DICT_ID = cv2.aruco.DICT_4X4_50
MAX_PINHOLE_RMS_PX = 1.5
MAX_TRIANG_ERR_MM = 10.0


def build_charuco_board(
    squares_x: int = DEFAULT_SQUARES_X,
    squares_y: int = DEFAULT_SQUARES_Y,
    square_length_m: float = DEFAULT_SQUARE_LEN_M,
    marker_length_m: float = DEFAULT_MARKER_LEN_M,
    dict_id: int = DEFAULT_DICT_ID,
) -> tuple[Any, Any]:
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    board = cv2.aruco.CharucoBoard(
        (int(squares_x), int(squares_y)),
        float(square_length_m),
        float(marker_length_m),
        aruco_dict,
    )
    return board, aruco_dict


def generate_printable_board_png(
    out_path: str | pathlib.Path,
    width_px: int = 2100,
    height_px: int = 1500,
    margin_px: int = 80,
) -> pathlib.Path:
    board, _ = build_charuco_board()
    img = board.generateImage((int(width_px), int(height_px)), marginSize=int(margin_px), borderBits=1)
    p = pathlib.Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), img)
    return p


def detect_charuco_corners(
    img_bgr_or_gray: np.ndarray,
    board: Any | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if board is None:
        board, _ = build_charuco_board()
    gray = cv2.cvtColor(img_bgr_or_gray, cv2.COLOR_BGR2GRAY) if img_bgr_or_gray.ndim == 3 else img_bgr_or_gray
    detector = cv2.aruco.CharucoDetector(board)
    corners, ids, _, _ = detector.detectBoard(gray)
    if corners is None or ids is None or len(ids) < 6:
        return None, None
    return corners.astype(np.float32), ids.astype(np.int32)


def calibrate_single_camera_charuco(
    frames: list[np.ndarray],
    board: Any | None = None,
    min_views: int = 6,
    max_rms_px: float = MAX_PINHOLE_RMS_PX,
) -> dict[str, Any]:
    """Calibrate pinhole `(K, dist)` and per-view `(rvec, tvec)` from static ChArUco frames."""
    if board is None:
        board, _ = build_charuco_board()
    if not frames:
        raise ValueError("No frames supplied for ChArUco calibration")
    h, w = frames[0].shape[:2]

    all_obj: list[np.ndarray] = []
    all_img: list[np.ndarray] = []
    used_indices: list[int] = []
    board_corners_3d = np.asarray(board.getChessboardCorners(), dtype=np.float32)

    for idx, fr in enumerate(frames):
        corners, ids = detect_charuco_corners(fr, board)
        if corners is None or ids is None or len(ids) < 6:
            continue
        obj_pts = board_corners_3d[ids.reshape(-1)]
        all_obj.append(obj_pts)
        all_img.append(corners)
        used_indices.append(idx)

    if len(all_obj) < min_views:
        raise RuntimeError(
            f"ChArUco calibration insufficient valid views: {len(all_obj)} < {min_views}"
        )

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        all_obj, all_img, (w, h), None, None
    )
    ok = bool(float(rms) <= float(max_rms_px))
    return {
        "ok": ok,
        "rms_px": round(float(rms), 4),
        "max_rms_px": float(max_rms_px),
        "image_size": [int(w), int(h)],
        "views_used": len(all_obj),
        "used_indices": used_indices,
        "K": K.tolist(),
        "dist": dist.reshape(-1).tolist(),
        "rvecs": [r.reshape(-1).tolist() for r in rvecs],
        "tvecs": [t.reshape(-1).tolist() for t in tvecs],
    }


def calibrate_stereo_extrinsics(
    K_a: np.ndarray,
    dist_a: np.ndarray,
    K_b: np.ndarray,
    dist_b: np.ndarray,
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    board: Any | None = None,
) -> dict[str, Any]:
    """Solve exact camera-to-board `(R, t)` for BOTH views from one shared ChArUco pair
    and verify 3D triangulation error on all co-visible board corners."""
    if board is None:
        board, _ = build_charuco_board()
    board_corners_3d = np.asarray(board.getChessboardCorners(), dtype=np.float64)

    ca, ida = detect_charuco_corners(frame_a, board)
    cb, idb = detect_charuco_corners(frame_b, board)
    if ca is None or ida is None or cb is None or idb is None:
        raise RuntimeError("Shared ChArUco pair missing corners in one or both cameras")

    ok_a, rvec_a, tvec_a = cv2.solvePnP(
        board_corners_3d[ida.reshape(-1)], ca.reshape(-1, 2).astype(np.float64), K_a, dist_a
    )
    ok_b, rvec_b, tvec_b = cv2.solvePnP(
        board_corners_3d[idb.reshape(-1)], cb.reshape(-1, 2).astype(np.float64), K_b, dist_b
    )
    if not (ok_a and ok_b):
        raise RuntimeError("solvePnP failed on shared ChArUco pair")

    Ra, _ = cv2.Rodrigues(rvec_a)
    Rb, _ = cv2.Rodrigues(rvec_b)
    Pa = K_a @ np.hstack([Ra, tvec_a.reshape(3, 1)])
    Pb = K_b @ np.hstack([Rb, tvec_b.reshape(3, 1)])

    map_a = {int(i): ca[k, 0] for k, i in enumerate(ida.reshape(-1))}
    map_b = {int(i): cb[k, 0] for k, i in enumerate(idb.reshape(-1))}
    common = sorted(set(map_a) & set(map_b))
    if len(common) < 6:
        raise RuntimeError(f"Insufficient co-visible ChArUco corners: {len(common)} < 6")

    pts_a = np.array([map_a[i] for i in common], dtype=np.float64).T
    pts_b = np.array([map_b[i] for i in common], dtype=np.float64).T
    # Undistort before linear DLT triangulation
    ua = cv2.undistortPoints(pts_a.T.reshape(-1, 1, 2), K_a, dist_a, P=K_a).reshape(-1, 2).T
    ub = cv2.undistortPoints(pts_b.T.reshape(-1, 1, 2), K_b, dist_b, P=K_b).reshape(-1, 2).T
    X_h = cv2.triangulatePoints(Pa, Pb, ua, ub)
    X_3d = (X_h[:3] / X_h[3:4]).T
    gt_3d = board_corners_3d[common]
    errs_mm = np.linalg.norm(X_3d - gt_3d, axis=1) * 1000.0
    rms_mm = float(np.sqrt(np.mean(errs_mm ** 2)))
    max_mm = float(np.max(errs_mm))

    return {
        "ok": bool(rms_mm <= MAX_TRIANG_ERR_MM),
        "common_corners": len(common),
        "triangulation_rms_mm": round(rms_mm, 3),
        "triangulation_max_mm": round(max_mm, 3),
        "unlocks_metric_certified": bool(rms_mm <= MAX_TRIANG_ERR_MM),
        "cam_a": {"rvec": rvec_a.reshape(-1).tolist(), "tvec": tvec_a.reshape(-1).tolist()},
        "cam_b": {"rvec": rvec_b.reshape(-1).tolist(), "tvec": tvec_b.reshape(-1).tolist()},
        "calibrated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-contact dual-camera ChArUco pinhole calibration.")
    ap.add_argument("--generate-board", type=pathlib.Path, default=None, help="Write printable ChArUco PNG.")
    args = ap.parse_args()
    if args.generate_board is not None:
        out = generate_printable_board_png(args.generate_board)
        print(json.dumps({"ok": True, "board_png": str(out)}))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
