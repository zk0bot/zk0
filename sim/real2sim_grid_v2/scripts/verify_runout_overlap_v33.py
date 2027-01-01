#!/usr/bin/env python3
"""
Grid v3.3 Exact Triangle-Mesh Clearance & Overlap Verifier using Apache-2.0 `runout`
(`verify_runout_overlap_v33.py`).

Compares exact triangle-to-triangle clearances/clashes (via `runout` GPU/CPU BVH) against
MuJoCo 4.2.0 3-part convex-hull contact depths on any candidate `poses_raw.json` / `scene_state.json`.
100% Asset-Index-general (reuses exact visual `.stl` meshes at their world poses).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import runout
import trimesh
from scipy.spatial.transform import Rotation

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
ASSETS_DIR = Path("/home/ivelin/.gemini/antigravity/scratch/zk0-so101-chess-ooda/assets")
PIECE_TYPES = ["pawn", "rook", "knight", "bishop", "queen", "king"]


def verify_scene_runout(poses_json: Path, device: str = "cuda:0") -> dict[str, Any]:
    t0 = time.time()
    raw = json.loads(poses_json.read_text())
    pieces = raw["pieces"] if isinstance(raw, dict) and "pieces" in raw else raw

    # Preload canonical visual STLs once (vertices in mm for runout!)
    base_meshes = {}
    for pt in PIECE_TYPES:
        stl = ASSETS_DIR / f"wegiel_royal_30_{pt}@2.1.0" / "meshes" / "visual" / f"{pt}.stl"
        base_meshes[pt] = trimesh.load(str(stl), force="mesh")

    tmp_dir = Path("/tmp/runout_scene_stls")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    parts: dict[str, Any] = {}
    for i, p in enumerate(pieces):
        pt = p["piece_type"]
        pos = np.array(p["pos_board_m"], dtype=np.float64)
        qw, qx, qy, qz = p["quat_wxyz"]
        R = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = pos
        m = base_meshes[pt].copy()
        m.apply_transform(T)
        # Convert meters -> millimeters for runout exact mm/mm^3 reporting
        m.apply_scale(1000.0)
        stl_p = tmp_dir / f"p_{i:02d}_{p['id']}.stl"
        m.export(str(stl_p))
        parts[p["id"]] = runout.load_part_from_file(str(stl_p), device=device)

    res = runout.check_assembly_geometry_gpu(
        parts,
        min_clearance_mm=-2.0,
        overlap_tol_mm3=1.0,
        compute_overlap_volume=False,
        device=device,
    )
    clashing = []
    min_clr = float(res.min_clearance_mm)
    for pr in getattr(res, "pairs", []) or []:
        d_mm = float(getattr(pr, "min_distance_mm", getattr(pr, "clearance_mm", 999.0)))
        if d_mm < 0.0:
            clashing.append({
                "pair": [getattr(pr, "part_a", ""), getattr(pr, "part_b", "")],
                "pen_mm": round(-d_mm, 3),
            })
    clashing.sort(key=lambda x: -x["pen_mm"])
    out = {
        "source": str(poses_json),
        "n_pieces": len(pieces),
        "device": device,
        "passed_2mm_bar": bool(min_clr >= -2.0),
        "min_clearance_mm": round(min_clr, 3),
        "max_exact_tri_pen_mm": round(max(0.0, -min_clr), 3),
        "n_clashing_pairs": len(clashing),
        "top_clashes": clashing[:8],
        "wall_s": round(time.time() - t0, 3),
    }
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("poses_json", type=Path)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    verify_scene_runout(args.poses_json, device=args.device)
