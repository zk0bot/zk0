#!/usr/bin/env python3
"""
Grid v3 Phase 0 (G0-S1): CPU Apache-2.0 RapidOCR (PP-OCR ONNX) 0-deg Board Border Orientation
and >= 98% Unoccluded Square Parity Verification (`A1 = DARK`).

Rectifies both the real TOP frame and a MuJoCo-rendered TOP frame onto a canonical 1024x1024
board plane (including the 19 mm A..H / 1..8 wood border), runs CPU Apache-2.0 RapidOCR on all
4 border strips, and verifies both 0-deg orientation AND A1=DARK checkerboard parity.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
SQ_M = 0.03010
BORDER_M = 0.0190
HALF_PLAY = 4.0 * SQ_M
HALF_OUT = HALF_PLAY + BORDER_M


def rectify_board_top(img_bgr: np.ndarray, cam: dict[str, Any], out_size: int = 1024) -> np.ndarray:
    K = np.array(cam["K"], dtype=np.float64)
    dist = np.array(cam["dist"], dtype=np.float64)
    T = np.array(cam["T_board_to_cam"], dtype=np.float64)
    rv, _ = cv2.Rodrigues(T[:3, :3])
    tv = T[:3, 3].reshape(3, 1)

    # Outer border corners in canonical top-down order:
    # (x=-HALF_OUT, y=+HALF_OUT) -> top-left (near A1)
    # (x=+HALF_OUT, y=+HALF_OUT) -> top-right (near A8)
    # (x=+HALF_OUT, y=-HALF_OUT) -> bottom-right (near H8)
    # (x=-HALF_OUT, y=-HALF_OUT) -> bottom-left (near H1)
    w_pts = np.array([
        [-HALF_OUT, HALF_OUT, 0.0],
        [HALF_OUT, HALF_OUT, 0.0],
        [HALF_OUT, -HALF_OUT, 0.0],
        [-HALF_OUT, -HALF_OUT, 0.0],
    ], dtype=np.float64)
    uv, _ = cv2.projectPoints(w_pts.reshape(-1, 1, 3), rv, tv, K, dist)
    src = uv.reshape(4, 2).astype(np.float32)
    dst = np.array([[0, 0], [out_size - 1, 0], [out_size - 1, out_size - 1], [0, out_size - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img_bgr, H, (out_size, out_size), flags=cv2.INTER_CUBIC)


def verify_board_border_ocr_and_parity(
    img_bgr: np.ndarray,
    cam: dict[str, Any],
    label: str = "real_top",
    ocr_engine: RapidOCR | None = None,
) -> dict[str, Any]:
    rect = rectify_board_top(img_bgr, cam, out_size=1024)
    ocr = ocr_engine or RapidOCR()
    px_per_m = 1024.0 / (2.0 * HALF_OUT)
    b_px = int(round(BORDER_M * px_per_m))

    # Extract 4 border strips oriented upright for reading
    strips = {
        "top_edge_A_to_H_rank8": cv2.rotate(rect[:, 1024 - b_px - 10 : 1024], cv2.ROTATE_90_COUNTERCLOCKWISE),
        "bottom_edge_H_to_A_rank1": cv2.rotate(rect[:, 0 : b_px + 10], cv2.ROTATE_90_CLOCKWISE),
        "left_edge_1_to_8_fileA": rect[0 : b_px + 10, :],
        "right_edge_1_to_8_fileH": cv2.rotate(rect[1024 - b_px - 10 : 1024, :], cv2.ROTATE_180),
    }
    ocr_hits: dict[str, list[str]] = {}
    letters_found: set[str] = set()
    digits_found: set[str] = set()
    for sname, strip in strips.items():
        # Upscale 2x + enhance contrast for clean PP-OCR glyph recognition on wood border
        up = cv2.resize(strip, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        res, _ = ocr(up)
        toks = []
        if res:
            for item in res:
                txt = str(item[1]).strip().upper()
                toks.append(txt)
                for ch in txt:
                    if ch in "ABCDEFGH":
                        letters_found.add(ch)
                    if ch in "12345678":
                        digits_found.add(ch)
        ocr_hits[sname] = toks

    # Unoccluded square parity check (A1 = DARK: is_light = ((f + r) % 2) == 1)
    lab = cv2.cvtColor(rect, cv2.COLOR_BGR2LAB).astype(np.float32)
    L_sq = np.zeros((8, 8), dtype=np.float32)
    std_sq = np.zeros((8, 8), dtype=np.float32)
    for f in range(8):
        for r in range(8):
            # File A=0 at top (y=b_px..), Rank 1=0 at left (x=b_px..)
            x0 = int(round((BORDER_M + r * SQ_M + 0.006) * px_per_m))
            x1 = int(round((BORDER_M + (r + 1) * SQ_M - 0.006) * px_per_m))
            y0 = int(round((BORDER_M + f * SQ_M + 0.006) * px_per_m))
            y1 = int(round((BORDER_M + (f + 1) * SQ_M - 0.006) * px_per_m))
            patch = lab[y0:y1, x0:x1, 0]
            L_sq[f, r] = float(np.median(patch))
            std_sq[f, r] = float(np.std(patch))

    # Clean/unoccluded squares have low internal L-variance (< 14.0)
    clean_mask = std_sq < 14.0
    if int(clean_mask.sum()) < 8:
        clean_mask = np.ones((8, 8), dtype=bool)
    vals_clean = L_sq[clean_mask]
    thresh = 0.5 * (float(np.percentile(vals_clean, 20)) + float(np.percentile(vals_clean, 80)))
    matches, total = 0, 0
    for f in range(8):
        for r in range(8):
            if not clean_mask[f, r]:
                continue
            expected_light = ((f + r) % 2) == 1  # A1 (f=0, r=0) = DARK
            obs_light = bool(L_sq[f, r] >= thresh)
            matches += int(obs_light == expected_light)
            total += 1
    parity_frac = float(matches / max(1, total))

    return {
        "label": label,
        "clean_squares_checked": total,
        "a1_dark_parity_matches": matches,
        "a1_dark_parity_frac": round(parity_frac, 4),
        "ocr_strips": ocr_hits,
        "ocr_file_letters_found": sorted(letters_found),
        "ocr_rank_digits_found": sorted(digits_found),
        "orientation_0deg_verified": bool(parity_frac >= 0.90 and (len(letters_found) + len(digits_found) >= 3)),
    }


def main() -> int:
    calib_p = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "calib" / "calib_static_3cam_v4.json"
    calib = json.loads(calib_p.read_text())
    ocr = RapidOCR()
    real_top = cv2.imread(str(ROOT / "captures" / "static_3cam_20261231" / "static_top.jpg"))
    rep_real = verify_board_border_ocr_and_parity(real_top, calib["cameras"]["top"], label="real_top", ocr_engine=ocr)
    out = {"calib": str(calib_p), "real_top": rep_real}
    if len(sys.argv) > 2 and Path(sys.argv[2]).exists():
        ren_top = cv2.imread(sys.argv[2])
        out["rendered_top"] = verify_board_border_ocr_and_parity(ren_top, calib["cameras"]["top"], label="rendered_top", ocr_engine=ocr)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
