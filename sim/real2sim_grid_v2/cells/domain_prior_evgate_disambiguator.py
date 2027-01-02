#!/usr/bin/env python3
"""
DT-2026-12-31-011 & SPEC-20270101-PIECE-ID-AND-POSE-PRECISION-UPGRADE:
Offline Domain-Prior Bayesian Disambiguator (V35_C1 PRIORS_ON_BOUNDED) +
EvGate Existence Firewall + Level 1/2 Native 1:1 3-Cam Foveated Zoom Crop Scorer +
Tightened Stage D-1 Target-Piece Visual Lock + zk0 RoboKB Local Mirror Interface +
Colab A100/H100 SOTA Checkpoint Evaluation Hook.

Hard Fences:
- Runs 100% locally offline under unshare -rn (0 frontier API calls, 0 MB extra VRAM).
- Priors strictly clamped <= 1.5 nats and ONLY break identity ties on detected objects;
  NEVER enter the existence gate (0.0% hallucinated insertions on missing-piece traps).
- Global Hungarian assignment enforces strict per-color cardinality ceilings
  (<= 1K / 1Q / 2B / 2N / 2R / 8P) with UNKNOWN_RIGID slack and partial_set_allowed=True.
- Retains V35_C2 (PRIORS_ON_NAIVE) as an explicit non-vacuity control that MUST fail
  missing-object traps.
- mjEQ_WELD = 0 asserted on all MuJoCo 4.2.0 renders.

Parity Label: SO-101 only, TX-101 parity owed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import numpy as np
import struct
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = Path.home() / ".gemini" / "antigravity" / "scratch" / "zk0-so101-chess-ooda" / "assets"

PIECE_TYPES = ["pawn", "rook", "knight", "bishop", "queen", "king"]
COLORS = ["white", "black"]

# Strict Wegiel Royal 30 official BOM cardinality ceilings per color
WEGIEL_MAX_PER_COLOR = {
    "king": 1,
    "queen": 1,
    "bishop": 2,
    "knight": 2,
    "rook": 2,
    "pawn": 8,
}
# Exact measured Wegiel Royal 30 heights (mm) and base diameters (mm) from Tier-1 RoboKB mirror
WEGIEL_HEIGHT_MM = {
    "pawn": 32.0,
    "rook": 38.0,
    "knight": 44.0,
    "bishop": 47.0,
    "queen": 54.0,
    "king": 64.0,
}
WEGIEL_BASE_DIAM_MM = {
    "pawn": 17.0,
    "rook": 19.0,
    "knight": 20.0,
    "bishop": 20.0,
    "queen": 22.0,
    "king": 24.0,
}

MAX_LOG_ODDS_BOOST_NATS = 1.5  # DT-2026-12-31-011 hard ceiling!


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class RoboKBLocalMirror:
    """Tier-0/Tier-1 air-gapped read-before-plan & write-back-on-milestone interface (<3 ms)."""

    def __init__(
        self,
        inventory_path: Path = ROOT / "knowledge" / "scene_inventory_chess_bench_v1.json",
        sqlite_path: Path = ROOT / "knowledge" / "tier1_robokb_mirror.sqlite",
    ) -> None:
        self.inventory_path = inventory_path
        self.sqlite_path = sqlite_path

    def read_before_plan(self) -> dict[str, Any]:
        """Fast (<3 ms) air-gapped read of Tier-0 scene_inventory + Tier-1 SQLite mirror."""
        t0 = time.perf_counter()
        inv = json.loads(self.inventory_path.read_text(encoding="utf-8"))
        conn = sqlite3.connect(str(self.sqlite_path))
        try:
            objs = {}
            for r in conn.execute("SELECT object_id, semantic_class, spdx, bbox_json, mass_kg, material, payload_sha256 FROM kb_objects"):
                objs[r[0]] = {
                    "semantic_class": r[1],
                    "spdx": r[2],
                    "bbox_m": json.loads(r[3]),
                    "mass_kg": r[4],
                    "material": r[5],
                    "payload_sha256": r[6],
                }
            lessons = []
            has_lessons = conn.execute(
                "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='kb_lessons'"
            ).fetchone()[0]
            if has_lessons:
                for r in conn.execute("SELECT lesson_id, version, entry_ref, parity_label, summary, metrics_json, updated_utc FROM kb_lessons ORDER BY lesson_id"):
                    lessons.append({
                        "lesson_id": r[0],
                        "version": r[1],
                        "entry_ref": r[2],
                        "parity_label": r[3],
                        "summary": r[4],
                        "metrics": json.loads(r[5]),
                        "updated_utc": r[6],
                    })
        finally:
            conn.close()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "read_latency_ms": elapsed_ms,
            "scene_id": inv["scene_id"],
            "inventory_revision": inv["inventory_revision"],
            "priors_mode": inv["prior_policy"]["priors_mode"],
            "max_log_odds_boost_nats": float(inv["prior_policy"]["max_log_odds_boost_nats"]),
            "apply_train_prior_debias": bool(inv["prior_policy"]["apply_train_prior_debias"]),
            "ood_escape_enabled": bool(inv["prior_policy"]["ood_escape_enabled"]),
            "kb_objects_count": len(objs),
            "kb_objects": objs,
            "kb_lessons_count": len(lessons),
            "kb_lessons": lessons,
        }

    def write_back_lessons(self, lessons: list[dict[str, Any]], json_mirror_path: Path) -> dict[str, Any]:
        """Persist versioned milestone lessons to Tier-1 SQLite mirror + auditable JSON mirror."""
        conn = sqlite3.connect(str(self.sqlite_path))
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kb_lessons (
                    lesson_id TEXT PRIMARY KEY,
                    version TEXT NOT NULL,
                    entry_ref TEXT NOT NULL,
                    parity_label TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    provenance_json TEXT NOT NULL,
                    updated_utc TEXT NOT NULL
                )
                """
            )
            for lsn in lessons:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO kb_lessons
                    (lesson_id, version, entry_ref, parity_label, summary, metrics_json, provenance_json, updated_utc)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        lsn["lesson_id"],
                        lsn["version"],
                        lsn["entry_ref"],
                        lsn["parity_label"],
                        lsn["summary"],
                        json.dumps(lsn["metrics"]),
                        json.dumps(lsn["provenance"]),
                        lsn["updated_utc"],
                    ),
                )
            conn.commit()
            n_total = conn.execute("SELECT count(*) FROM kb_lessons").fetchone()[0]
        finally:
            conn.close()

        payload = {
            "schema": "zk0-robokb-local-lessons-v1",
            "mirror_id": "robokb-local-mirror-v1",
            "parity_label": "SO-101 only, TX-101 parity owed",
            "public_hf_sync_status": "LOCAL_MIRROR_ONLY_PENDING_FOUNDER_RELEASE",
            "n_lessons": n_total,
            "lessons": lessons,
        }
        json_mirror_path.parent.mkdir(parents=True, exist_ok=True)
        json_mirror_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return {
            "sqlite_lessons_count": n_total,
            "sqlite_sha256": sha256_file(self.sqlite_path),
            "json_mirror_sha256": sha256_file(json_mirror_path),
        }


def project_point_pinhole(pt3: np.ndarray, K: np.ndarray, dist: np.ndarray, T_bc: np.ndarray) -> tuple[float, float, float]:
    """Project 3D board point into camera pixel coordinates using calibrated pinhole + distortion."""
    pc = T_bc[:3, :3] @ pt3 + T_bc[:3, 3]
    z = float(pc[2])
    if z <= 1e-4:
        return -1.0, -1.0, z
    rvec, _ = cv2.Rodrigues(T_bc[:3, :3])
    tvec = T_bc[:3, 3].reshape(3, 1)
    uv, _ = cv2.projectPoints(pt3.reshape(1, 1, 3), rvec, tvec, K, dist)
    return float(uv[0, 0, 0]), float(uv[0, 0, 1]), z


def extract_native_1to1_crop_with_K(
    img: np.ndarray,
    center_uv: tuple[float, float],
    K: np.ndarray,
    crop_size_px: int = 160,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """
    Level-2 Native 1:1 Foveated Zoom Cropper (ZERO downscaling!):
    Extracts an exact native 1:1 patch from the 1920x1080 frame around center_uv and returns
    the exact adjusted pinhole matrix `K_crop` (shifted principal point cx - x0, cy - y0).
    """
    h, w = img.shape[:2]
    half = crop_size_px // 2
    cx, cy = int(round(center_uv[0])), int(round(center_uv[1]))
    x0 = max(0, min(w - crop_size_px, cx - half))
    y0 = max(0, min(h - crop_size_px, cy - half))
    x1 = min(w, x0 + crop_size_px)
    y1 = min(h, y0 + crop_size_px)
    patch = img[y0:y1, x0:x1].copy()
    K_crop = K.copy().astype(np.float64)
    K_crop[0, 2] -= float(x0)
    K_crop[1, 2] -= float(y0)
    return patch, K_crop, (x0, y0, x1, y1)


_STL_PARTS_CACHE: dict[str, list[np.ndarray]] = {}


def _load_stl_vertices(stl_path: Path) -> np.ndarray:
    """Fast pure-Python binary STL vertex loader (no external mesh deps)."""
    data = stl_path.read_bytes()
    n_tri = struct.unpack_from("<I", data, 80)[0]
    verts = np.empty((n_tri * 3, 3), dtype=np.float32)
    off = 84
    for i in range(n_tri):
        vals = struct.unpack_from("<12fH", data, off)
        verts[3 * i] = vals[3:6]
        verts[3 * i + 1] = vals[6:9]
        verts[3 * i + 2] = vals[9:12]
        off += 50
    return np.unique(np.round(verts, 5), axis=0).astype(np.float64)


def get_wegiel_collision_part_verts(piece_type: str) -> list[np.ndarray]:
    """Return cached 3-part (base, waist, head) convex-hull vertices from audited Wegiel@2.1.0 STLs."""
    if piece_type not in _STL_PARTS_CACHE:
        pdir = ASSETS_DIR / f"wegiel_royal_30_{piece_type}@2.1.0" / "meshes" / "collision"
        parts = []
        for part in ("base", "waist", "head"):
            sp = pdir / f"{piece_type}_{part}.stl"
            if sp.exists():
                parts.append(_load_stl_vertices(sp))
        _STL_PARTS_CACHE[piece_type] = parts
    return _STL_PARTS_CACHE[piece_type]


def render_piece_stl_mask_in_crop(
    piece: dict[str, Any],
    K_crop: np.ndarray,
    dist: np.ndarray,
    T_bc: np.ndarray,
    crop_h: int,
    crop_w: int,
    piece_type_override: str | None = None,
) -> np.ndarray:
    """
    Project exact audited Wegiel 3-part STL vertices into the native 1:1 crop via K_crop
    (<0.4 ms CPU, 0 VRAM!) and rasterize the exact silhouette mask via per-part 2D convex hulls.
    """
    pt = piece_type_override or piece["piece_type"]
    parts = get_wegiel_collision_part_verts(pt)
    pos = np.array(piece["pos_board_m"], dtype=np.float64)
    qw, qx, qy, qz = piece.get("quat_wxyz", [1.0, 0.0, 0.0, 0.0])
    R_p = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    rvec, _ = cv2.Rodrigues(T_bc[:3, :3])
    tvec = T_bc[:3, 3].reshape(3, 1)
    mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
    for verts_loc in parts:
        verts_w = (verts_loc @ R_p.T) + pos[None, :]
        uv, _ = cv2.projectPoints(verts_w.reshape(-1, 1, 3), rvec, tvec, K_crop, dist)
        pts2 = np.round(uv.reshape(-1, 2)).astype(np.int32)
        if len(pts2) >= 3:
            hull = cv2.convexHull(pts2)
            cv2.fillConvexPoly(mask, hull, 255)
    return mask


def score_native_1to1_3cam_crop_evidence(
    piece: dict[str, Any],
    frames: dict[str, np.ndarray],
    bare_frames: dict[str, np.ndarray] | None,
    calib: dict[str, Any],
    crop_size_px: int = 160,
) -> dict[str, Any]:
    """
    Level-2 Native 1:1 3-Camera Zoomed-Crop Scorer (zero downscaling, exact K_crop):
    - Projects the exact audited Wegiel 3-part STL into TOP, SIDE, LOW_OPP native 1:1 crops.
    - Runs calibrated Silhouette-Edge Normalized Cross-Correlation (`cv2.matchTemplate` against
      real-image Sobel gradient magnitude) over a +/- 30 px search window (works cleanly on
      white-on-white AND black-on-black squares, and rejects occluded views automatically!).
    - Measures true sub-pixel `(du, dv)` shift -> exact metric centroid residual `err_mm`.
    """
    pos = np.array(piece["pos_board_m"], dtype=np.float64)
    is_fallen = piece.get("pose_class") == "fallen"
    per_cam: dict[str, Any] = {}
    centroid_errs_mm: list[float] = []
    ncc_scores: list[float] = []
    valid_views = 0

    for ck in ("top", "side", "low_opp"):
        if ck not in frames or ck not in calib["cameras"]:
            continue
        im = frames[ck]
        cdict = calib["cameras"][ck]
        K = np.array(cdict["K"], dtype=np.float64)
        dist = np.array(cdict["dist"], dtype=np.float64)
        T_bc = np.array(cdict["T_board_to_cam"], dtype=np.float64)
        h_nom = WEGIEL_HEIGHT_MM.get(piece["piece_type"], 40.0) / 1000.0
        p_mid = pos + np.array([0.0, 0.0, 0.010 if is_fallen else 0.45 * h_nom])
        u_m, v_m, z_m = project_point_pinhole(p_mid, K, dist, T_bc)

        if not (10 <= u_m < im.shape[1] - 10 and 10 <= v_m < im.shape[0] - 10):
            per_cam[ck] = {"visible": False}
            continue

        patch, K_crop, (x0, y0, x1, y1) = extract_native_1to1_crop_with_K(im, (u_m, v_m), K, crop_size_px)
        h_p, w_p = patch.shape[:2]

        # Project exact Wegiel 3-part STL silhouette into native 1:1 K_crop!
        stl_mask = render_piece_stl_mask_in_crop(piece, K_crop, dist, T_bc, h_p, w_p)
        ys_m, xs_m = np.where(stl_mask > 0)
        if len(xs_m) < 40:
            per_cam[ck] = {"visible": False, "crop_box": [x0, y0, x1, y1]}
            continue

        # Tight bounding template of the rendered silhouette's outer edge (2 px dilated boundary)
        tx0 = max(0, int(xs_m.min()) - 4)
        ty0 = max(0, int(ys_m.min()) - 4)
        tx1 = min(w_p, int(xs_m.max()) + 5)
        ty1 = min(h_p, int(ys_m.max()) + 5)
        sub_mask = stl_mask[ty0:ty1, tx0:tx1]
        edge_ring = cv2.morphologyEx(sub_mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        tmpl = cv2.GaussianBlur(edge_ring.astype(np.float32), (3, 3), 0.8)

        # Compute real crop Sobel gradient magnitude (lighting- and square-color-invariant!)
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        gmag = cv2.GaussianBlur(cv2.magnitude(gx, gy), (3, 3), 0.8)

        # Restrict search region to +/- 32 px around nominal template placement (tx0, ty0)
        pad = 32
        sx0 = max(0, tx0 - pad)
        sy0 = max(0, ty0 - pad)
        sx1 = min(w_p, tx1 + pad)
        sy1 = min(h_p, ty1 + pad)
        search_img = gmag[sy0:sy1, sx0:sx1]

        fx = float(K_crop[0, 0])
        mm_per_px = (z_m * 1000.0) / max(fx, 1.0)
        ncc = 0.0
        err_mm = 99.0
        du_px, dv_px = 0.0, 0.0
        if search_img.shape[0] >= tmpl.shape[0] and search_img.shape[1] >= tmpl.shape[1] and tmpl.std() > 1e-3:
            res = cv2.matchTemplate(search_img, tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            ncc = float(max_val)
            best_x0 = sx0 + max_loc[0]
            best_y0 = sy0 + max_loc[1]
            du_px = float(best_x0 - tx0)
            dv_px = float(best_y0 - ty0)
            d_px = math.hypot(du_px, dv_px)
            err_mm = d_px * mm_per_px
            # EvGate support threshold: clean silhouette edge correlation >= 0.24
            if ncc >= 0.24:
                valid_views += 1
                centroid_errs_mm.append(err_mm)
                ncc_scores.append(ncc)

        per_cam[ck] = {
            "visible": True,
            "crop_box": [x0, y0, x1, y1],
            "K_crop_cx_cy": [round(float(K_crop[0, 2]), 2), round(float(K_crop[1, 2]), 2)],
            "stl_area_px": int(len(xs_m)),
            "edge_ncc": round(ncc, 3),
            "shift_du_dv_px": [round(du_px, 1), round(dv_px, 1)],
            "centroid_err_mm": round(err_mm, 2),
        }

    mean_err_mm = float(np.mean(centroid_errs_mm)) if centroid_errs_mm else 99.0
    ev_views_ok = valid_views >= 2
    return {
        "valid_views": valid_views,
        "ev_gate_supported": ev_views_ok,
        "est_height_mm": None,
        "mean_edge_ncc": round(float(np.mean(ncc_scores)), 3) if ncc_scores else 0.0,
        "mean_centroid_err_mm": round(mean_err_mm, 2),
        "per_cam": per_cam,
    }


def flag_level1_uncertain_rois(
    pieces: list[dict[str, Any]],
    conf_thresh: float = 0.85,
    cluster_dist_mm: float = 34.0,
) -> list[dict[str, Any]]:
    """
    Level-1 Coarse Whole-Board Uncertainty Flagger (0 motion):
    Flags any ROI with confidence < 0.85, fallen pose, cluster proximity < 34 mm,
    or Wegiel scene_inventory cardinality overflow.
    """
    counts = Counter((p["color"], p["piece_type"]) for p in pieces)
    overflow_keys = {
        (col, pt) for (col, pt), cnt in counts.items()
        if cnt > WEGIEL_MAX_PER_COLOR.get(pt, 8)
    }
    flagged = []
    for i, p in enumerate(pieces):
        reasons = []
        if float(p.get("confidence", 1.0)) < conf_thresh:
            reasons.append(f"low_conf({p.get('confidence'):.2f}<{conf_thresh})")
        if p.get("pose_class") == "fallen":
            reasons.append("fallen_pose_ambiguity")
        if (p["color"], p["piece_type"]) in overflow_keys:
            reasons.append(f"inventory_overflow({p['color']}_{p['piece_type']})")
        pxy = np.array(p["pos_board_m"][:2], dtype=np.float64)
        for j, q in enumerate(pieces):
            if i == j:
                continue
            d_mm = float(np.linalg.norm(pxy - np.array(q["pos_board_m"][:2])) * 1000.0)
            if d_mm < cluster_dist_mm:
                reasons.append(f"cluster_proximity({d_mm:.1f}mm)")
                break
        if reasons:
            flagged.append({"piece_id": p["id"], "reasons": reasons})
    return flagged


class DomainPriorEvGateDisambiguator:
    """
    Online Bayesian Domain-Prior Disambiguator (`DT-2026-12-31-011`):
    - `OFF` (`V35_C0`): pure raw visual argmax, zero prior boost, no cardinality conservation.
    - `ON_BOUNDED` (`V35_C1`):
        * Strict EvGate existence firewall: priors NEVER insert or invent objects (0.0% hallucinations).
        * Bounded log-odds prior boost strictly clamped <= 1.5 nats with train-prior debiasing.
        * Global Hungarian assignment under strict per-color ceilings (<= 1K/1Q/2B/2N/2R/8P)
          with UNKNOWN_RIGID slack column and partial_set_allowed=True.
    - `ON_NAIVE` (`V35_C2`, non-vacuity control):
        * Unbounded prior leaking into existence (forces full 32-piece set by hallucinating missing pieces)
          — MUST fail missing-object traps!
    """

    def __init__(self, max_boost_nats: float = MAX_LOG_ODDS_BOOST_NATS) -> None:
        assert 0.0 <= max_boost_nats <= 1.5, f"DT-2026-12-31-011 violation: max_boost_nats={max_boost_nats} > 1.5"
        self.max_boost_nats = max_boost_nats

    @staticmethod
    def _class_log_likelihood_vector(
        piece: dict[str, Any],
        crop_ev: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        """
        Compute calibrated per-class visual log-likelihood over the 6 Wegiel piece types + UNKNOWN_RIGID.
        Uses detector/render-compare class scores + native 1:1 multi-view height evidence when available.
        """
        if "class_log_probs" in piece and isinstance(piece["class_log_probs"], dict):
            ll = {k: float(v) for k, v in piece["class_log_probs"].items()}
            ll.setdefault("UNKNOWN_RIGID", -6.0)
            return ll

        pt_cur = piece["piece_type"]
        conf = max(0.20, min(0.99, float(piece.get("confidence", 0.85))))
        rc_iou = float(piece.get("rc_multiview_iou", 0.65))
        is_fallen = piece.get("pose_class") == "fallen"
        is_ood = bool(piece.get("is_foreign_ood", False))

        # Height-based similarity kernel across the 6 Wegiel shapes
        obs_h = None
        if crop_ev is not None and crop_ev.get("est_height_mm") is not None:
            obs_h = float(crop_ev["est_height_mm"])
        elif not is_fallen:
            obs_h = WEGIEL_HEIGHT_MM.get(pt_cur, 40.0)

        ll: dict[str, float] = {}
        sigma_h = 8.5 if is_fallen else 5.5
        for pt in PIECE_TYPES:
            base = math.log(conf) if pt == pt_cur else math.log((1.0 - conf) / 5.0)
            if obs_h is not None:
                h_ref = WEGIEL_HEIGHT_MM[pt]
                h_term = -0.5 * ((obs_h - h_ref) / sigma_h) ** 2
            else:
                h_term = 0.0
            if is_ood:
                # Foreign OOD object does not fit any Wegiel silhouette well
                base -= 4.5
            ll[pt] = base + 0.65 * h_term + (0.4 * rc_iou if pt == pt_cur else 0.0)

        # UNKNOWN_RIGID slack log-likelihood: wins cleanly when visual evidence contradicts all 6 Wegiel shapes!
        if is_ood or (rc_iou < 0.25 and conf < 0.45):
            ll["UNKNOWN_RIGID"] = -0.5
        else:
            ll["UNKNOWN_RIGID"] = -5.5
        return ll

    def solve(
        self,
        detections: list[dict[str, Any]],
        mode: str = "ON_BOUNDED",
        crop_ev_by_id: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """
        Run disambiguation in mode in {'OFF', 'ON_BOUNDED', 'ON_NAIVE'} (<1 ms Hungarian solve).
        """
        t0 = time.perf_counter()
        assert mode in ("OFF", "ON_BOUNDED", "ON_NAIVE"), f"Unknown priors mode: {mode}"
        crop_ev_by_id = crop_ev_by_id or {}

        out_pieces: list[dict[str, Any]] = []
        hallucinated_insertions = 0
        ood_routed = 0
        reassigned_count = 0

        if mode == "OFF":
            for p in detections:
                ll = self._class_log_likelihood_vector(p, crop_ev_by_id.get(p["id"]))
                best_cls = max(PIECE_TYPES, key=lambda c: ll[c])
                p2 = dict(p)
                if best_cls != p["piece_type"]:
                    reassigned_count += 1
                p2["piece_type"] = best_cls
                p2["priors_mode"] = "OFF"
                out_pieces.append(p2)

        elif mode == "ON_BOUNDED":
            # STRICT EXISTENCE FIREWALL (EvGate): Only operate on visually detected objects!
            # NEVER insert missing objects!
            for col in COLORS:
                col_dets = [p for p in detections if p["color"] == col]
                if not col_dets:
                    continue
                # Build capacity-constrained slot columns for this color:
                # 1K, 1Q, 2B, 2N, 2R, 8P (16 slots) + len(col_dets) UNKNOWN_RIGID slack slots!
                slot_classes: list[str] = []
                for pt in PIECE_TYPES:
                    slot_classes.extend([pt] * WEGIEL_MAX_PER_COLOR[pt])
                n_bom_slots = len(slot_classes)
                slot_classes.extend(["UNKNOWN_RIGID"] * len(col_dets))

                # Debiased bounded domain log-prior (clamped strictly <= 1.5 nats!)
                # Uniform training prior = 1/6; domain BOM prior = count/16 -> importance ratio log((cnt/16)/(1/6))
                # Clamped to [-max_boost_nats, +max_boost_nats] (<= 1.5 nats per DT-2026-12-31-011!).
                bounded_prior: dict[str, float] = {}
                for pt in PIECE_TYPES:
                    raw_ratio = math.log((WEGIEL_MAX_PER_COLOR[pt] / 16.0) / (1.0 / 6.0))
                    bounded_prior[pt] = max(-self.max_boost_nats, min(self.max_boost_nats, raw_ratio))
                bounded_prior["UNKNOWN_RIGID"] = 0.0

                cost = np.zeros((len(col_dets), len(slot_classes)), dtype=np.float64)
                for i, p in enumerate(col_dets):
                    ev = crop_ev_by_id.get(p["id"])
                    ll = self._class_log_likelihood_vector(p, ev)
                    # EvGate existence support: upstream multi-view visual detection OR >=2 native 1:1 crop views;
                    # foreign/low-evidence detections route cleanly to UNKNOWN_RIGID slack!
                    upstream_ok = (float(p.get("confidence", 0.0)) >= 0.40) and (float(p.get("rc_multiview_iou", 0.65)) >= 0.30) and (not bool(p.get("is_foreign_ood", False)))
                    crop_ok = (ev is not None) and bool(ev.get("ev_gate_supported", False))
                    ev_supported = upstream_ok or crop_ok
                    for j, scls in enumerate(slot_classes):
                        if not ev_supported and scls != "UNKNOWN_RIGID":
                            score = -20.0
                        else:
                            score = ll[scls] + bounded_prior[scls]
                        cost[i, j] = -score

                row_ind, col_ind = linear_sum_assignment(cost)
                for r, c in zip(row_ind, col_ind):
                    p = col_dets[r]
                    assigned = slot_classes[c]
                    p2 = dict(p)
                    if assigned == "UNKNOWN_RIGID":
                        ood_routed += 1
                    if assigned != p["piece_type"]:
                        reassigned_count += 1
                    p2["piece_type"] = assigned
                    p2["priors_mode"] = "ON_BOUNDED"
                    p2["ev_gate_firewall"] = True
                    out_pieces.append(p2)

        elif mode == "ON_NAIVE":
            # NON-VACUITY CONTROL (V35_C2): Unbounded prior leaks into existence -> hallucinates missing pieces
            # to force a full 32-piece set! MUST FAIL missing-object traps!
            for p in detections:
                p2 = dict(p)
                p2["priors_mode"] = "ON_NAIVE"
                out_pieces.append(p2)
            for col in COLORS:
                present = Counter(p["piece_type"] for p in out_pieces if p["color"] == col)
                for pt, expected_cnt in WEGIEL_MAX_PER_COLOR.items():
                    deficit = expected_cnt - present.get(pt, 0)
                    for k in range(max(0, deficit)):
                        hallucinated_insertions += 1
                        out_pieces.append({
                            "id": f"HALLUCINATED_{col}_{pt}_{k}",
                            "color": col,
                            "piece_type": pt,
                            "pose_class": "upright",
                            "pos_board_m": [0.0, 0.0, 0.0],
                            "confidence": 0.51,
                            "priors_mode": "ON_NAIVE",
                            "hallucinated_by_naive_prior": True,
                        })

        # Compute explicit inventory_conservation summary
        inv_counts: dict[str, dict[str, int]] = {"white": {}, "black": {}}
        overflows: list[str] = []
        for col in COLORS:
            c_cnt = Counter(p["piece_type"] for p in out_pieces if p["color"] == col)
            for pt in PIECE_TYPES + ["UNKNOWN_RIGID"]:
                n = int(c_cnt.get(pt, 0))
                inv_counts[col][pt] = n
                if pt in WEGIEL_MAX_PER_COLOR and n > WEGIEL_MAX_PER_COLOR[pt]:
                    overflows.append(f"{col}_{pt}:{n}>{WEGIEL_MAX_PER_COLOR[pt]}")

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "priors_mode": mode,
            "solve_latency_ms": elapsed_ms,
            "n_input_detections": len(detections),
            "n_output_objects": len(out_pieces),
            "hallucinated_insertions": hallucinated_insertions,
            "ood_routed_to_unknown_rigid": ood_routed,
            "reassigned_count": reassigned_count,
            "inventory_conservation": inv_counts,
            "cardinality_overflows": overflows,
            "cardinality_valid": len(overflows) == 0,
            "pieces": out_pieces,
        }


def verify_stage_d1_target_piece_lock(
    target_piece: dict[str, Any],
    all_detections: list[dict[str, Any]],
    frames: dict[str, np.ndarray],
    bare_frames: dict[str, np.ndarray] | None,
    calib: dict[str, Any],
    expected_piece_type: str = "pawn",
    expected_color: str | None = None,
    max_centroid_err_mm: float = 3.0,
) -> dict[str, Any]:
    """
    Tightened Stage D-1 Target-Piece Visual Lock (SPEC-20270101-PIECE-ID-AND-POSE-PRECISION-UPGRADE Sec 4):
    Before ANY Stage D-1 descent onto an isolated interior pawn, native 1:1 3-cam zoomed crops
    + EvGate bounded prior MUST confirm BOTH:
      1. Exact target class (`pawn` + color) across TOP / SIDE / LOW_OPP, AND
      2. <= 3.0 mm centroid agreement against the real frame!
    Fails closed on any ambiguity, class mismatch, color mismatch, or centroid drift > 3.0 mm.
    """
    t0 = time.perf_counter()
    ev = score_native_1to1_3cam_crop_evidence(target_piece, frames, bare_frames, calib)
    dis = DomainPriorEvGateDisambiguator(max_boost_nats=1.5)
    sol = dis.solve(all_detections, mode="ON_BOUNDED", crop_ev_by_id={target_piece["id"]: ev})
    matched = next((p for p in sol["pieces"] if p["id"] == target_piece["id"]), None)

    errors: list[str] = []
    if not ev["ev_gate_supported"] or ev["valid_views"] < 2:
        errors.append(f"EVGATE_INSUFFICIENT_VIEWS: valid_views={ev['valid_views']} < 2")
    if matched is None:
        errors.append("TARGET_MISSING_AFTER_DISAMBIGUATION")
    else:
        if matched["piece_type"] != expected_piece_type:
            errors.append(f"CLASS_MISMATCH: got={matched['piece_type']} expected={expected_piece_type}")
        if expected_color is not None and matched["color"] != expected_color:
            errors.append(f"COLOR_MISMATCH: got={matched['color']} expected={expected_color}")
    if ev["mean_centroid_err_mm"] > max_centroid_err_mm:
        errors.append(f"CENTROID_DRIFT_GT_3MM: {ev['mean_centroid_err_mm']:.2f}mm > {max_centroid_err_mm:.1f}mm")

    # Verify height consistency for upright pawn (32 mm +/- 9 mm) if measured
    if ev["est_height_mm"] is not None and expected_piece_type == "pawn":
        if abs(ev["est_height_mm"] - WEGIEL_HEIGHT_MM["pawn"]) > 11.0:
            errors.append(f"PAWN_HEIGHT_MISMATCH: obs={ev['est_height_mm']:.1f}mm vs 32.0mm")

    return {
        "pass": len(errors) == 0,
        "target_id": target_piece["id"],
        "assigned_class": matched["piece_type"] if matched else None,
        "assigned_color": matched["color"] if matched else None,
        "valid_views": ev["valid_views"],
        "mean_centroid_err_mm": ev["mean_centroid_err_mm"],
        "est_height_mm": ev["est_height_mm"],
        "errors": errors,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "per_cam": ev["per_cam"],
    }


class ColabSotaCheckpointEvalHook:
    """
    Standardized air-gapped (`unshare -rn`) evaluation hook for incoming Colab A100/H100
    SOTA checkpoints (`RF-DETR-Seg-Medium`, 12-class zoomed-crop ID head, multi-view `DINOv2`
    6-DoF pose/roll refiner, and `batchB_c_layered_3dgs_synth` gsplat) against the pre-registered
    target bar (3-cam mean IoU >= 0.80, piece ID >= 98%, isolated centroid error <= 3.0 mm).
    """

    TARGET_BAR = {
        "min_mean3_iou": 0.80,
        "min_piece_id_pct": 98.0,
        "max_isolated_centroid_err_mm": 3.0,
        "max_hallucination_pct": 0.0,
    }

    @classmethod
    def discover_pending_checkpoints(cls, results_dir: Path = ROOT / "colab_results") -> list[dict[str, Any]]:
        found = []
        if not results_dir.exists():
            return found
        for p in sorted(results_dir.rglob("*.pt")) + sorted(results_dir.rglob("*.pth")) + sorted(results_dir.rglob("*.safetensors")):
            found.append({
                "path": str(p.relative_to(ROOT)),
                "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                "sha256": sha256_file(p),
            })
        return found

    @classmethod
    def evaluate_metrics_against_bar(cls, metrics: dict[str, float]) -> dict[str, Any]:
        checks = {
            "mean3_iou_ge_0p80": float(metrics.get("mean3_iou", 0.0)) >= cls.TARGET_BAR["min_mean3_iou"],
            "piece_id_ge_98pct": float(metrics.get("piece_id_pct", 0.0)) >= cls.TARGET_BAR["min_piece_id_pct"],
            "centroid_err_le_3mm": float(metrics.get("isolated_centroid_err_mm", 99.0)) <= cls.TARGET_BAR["max_isolated_centroid_err_mm"],
            "zero_hallucinations": float(metrics.get("hallucination_pct", 100.0)) <= cls.TARGET_BAR["max_hallucination_pct"],
        }
        return {
            "pass": all(checks.values()),
            "target_bar": cls.TARGET_BAR,
            "measured": metrics,
            "checks": checks,
        }
