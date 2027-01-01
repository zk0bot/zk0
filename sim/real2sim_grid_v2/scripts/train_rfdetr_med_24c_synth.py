#!/usr/bin/env python3
"""
Grid v2.1 P1 (Unanimous 3/3 Audit Panel Priority #1):
Generate 900 dense-pile domain-randomized synthetic MuJoCo Wegiel Royal 30 scenes
(780 train / 120 val, ZERO real bench photos touched, exact @2.1.0 STLs reused!)
covering TOP, SIDE, and LOW_OPP grazing camera viewpoints + tight piece clusters +
board-ROI crops, and fine-tune Apache-2.0 RFDETRSegMedium (35.7M) on 24 classes:
  (white | black) x (pawn | rook | knight | bishop | queen | king) x (upright | fallen)

Note: Uses base Apache-2.0 RFDETRSegMedium only (strictly excludes PML-1.0 rfdetr[plus]).
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
ASSETS_DIR = Path("/home/ivelin/.gemini/antigravity/scratch/zk0-so101-chess-ooda/assets")
STABLE_POSES_JSON = Path("/home/ivelin/.gemini/antigravity/scratch/zk0-so101-chess-ooda/knowledge/wegiel_stable_poses_v1.json")
DATASET_DIR = ROOT / "synth_rfdetr_med_24c_dataset"
MODEL_OUT_DIR = ROOT / "models" / "rfdetr_seg_med_24c_wegiel_synth"
ART_DIR = Path("/home/ivelin/.gemini/antigravity-cli/brain/c1e93ba3-fcab-4dd5-9c2d-81df52f10654/grid_v2")

SQ_M = 0.03010
COLORS = ["white", "black"]
PIECE_TYPES = ["pawn", "rook", "knight", "bishop", "queen", "king"]
POSTURES = ["upright", "fallen"]
BASE_RADII = {"pawn": 0.0095, "rook": 0.0105, "knight": 0.0105, "bishop": 0.0105, "queen": 0.0115, "king": 0.0120}

# 24 deterministic classes: 0..23
CLASS_NAMES = [f"{c}_{pt}_{po}" for c in COLORS for pt in PIECE_TYPES for po in POSTURES]
CLASS_TO_ID = {n: i for i, n in enumerate(CLASS_NAMES)}


def build_base_synth_xml() -> str:
    mesh_lines = []
    for pt in PIECE_TYPES:
        stl = ASSETS_DIR / f"wegiel_royal_30_{pt}@2.1.0" / "meshes" / "visual" / f"{pt}.stl"
        mesh_lines.append(f'    <mesh name="m_{pt}" file="{stl}" />')

    board_geoms = []
    board_w = 8 * SQ_M
    border_w = 0.025
    total_w = board_w + 2 * border_w
    board_geoms.append(
        f'    <geom name="board_slab" type="box" pos="0 0 -0.008" size="{total_w*0.5:.4f} {total_w*0.5:.4f} 0.0075" rgba="0.30 0.16 0.08 1" />'
    )
    board_geoms.append(
        f'    <geom name="board_border_top" type="box" pos="0 0 -0.0004" size="{total_w*0.5:.4f} {total_w*0.5:.4f} 0.0004" rgba="0.52 0.36 0.22 1" />'
    )
    board_geoms.append(
        f'    <geom name="board_grooves" type="box" pos="0 0 -0.0002" size="{board_w*0.5 + 0.002:.4f} {board_w*0.5 + 0.002:.4f} 0.00025" rgba="0.05 0.03 0.02 1" />'
    )
    sq_half = SQ_M * 0.465
    for f in range(8):
        for r in range(8):
            cx = (r - 3.5) * SQ_M
            cy = (3.5 - f) * SQ_M
            is_light = ((f + r) % 2) == 0
            rgba = "0.72 0.58 0.41 1" if is_light else "0.19 0.08 0.04 1"
            board_geoms.append(
                f'    <geom name="sq_{f}_{r}" type="box" pos="{cx:.5f} {cy:.5f} 0.0" size="{sq_half:.5f} {sq_half:.5f} 0.0003" rgba="{rgba}" />'
            )

    slot_types = (["pawn"] * 8 + ["rook"] * 2 + ["knight"] * 2 + ["bishop"] * 2 + ["queen"] + ["king"]) * 2
    slot_colors = ["white"] * 16 + ["black"] * 16
    piece_bodies = []
    for idx, (pt, col) in enumerate(zip(slot_types, slot_colors)):
        rgba = "0.79 0.66 0.48 1" if col == "white" else "0.12 0.07 0.05 1"
        rad = BASE_RADII[pt] * 0.88
        piece_bodies.append(
            f'    <body name="p_{idx:02d}_{col}_{pt}" mocap="true" pos="2.0 2.0 -1.0">\n'
            f'      <geom name="g_{idx:02d}_mesh" type="mesh" mesh="m_{pt}" rgba="{rgba}" contype="0" conaffinity="0" />\n'
            f'      <geom name="g_{idx:02d}_felt" type="cylinder" pos="0 0 0.0006" size="{rad:.4f} 0.0006" rgba="0.10 0.36 0.22 1" contype="0" conaffinity="0" />\n'
            f'    </body>'
        )

    return f"""<mujoco model="wegiel_synth_24c_gen">
  <visual>
    <global offwidth="768" offheight="576" />
    <headlight ambient="0.28 0.28 0.28" diffuse="0.52 0.52 0.50" specular="0.18 0.18 0.18" />
  </visual>
  <asset>
{chr(10).join(mesh_lines)}
  </asset>
  <worldbody>
    <light name="l0" pos="0.1 0.1 0.8" dir="-0.1 -0.1 -1" diffuse="0.72 0.70 0.66" specular="0.25 0.25 0.25" castshadow="true" />
    <light name="l1" pos="-0.4 0.3 0.5" dir="0.5 -0.4 -0.7" diffuse="0.34 0.34 0.38" specular="0.12 0.12 0.12" castshadow="false" />
    <camera name="cam" pos="0 0 0.6" quat="1 0 0 0" fovy="50" />
    <geom name="table" type="box" pos="0 0 -0.025" size="0.80 0.60 0.010" rgba="0.05 0.05 0.06 1" />
    <geom name="floor" type="plane" pos="0 0 -0.40" size="2 2 0.1" rgba="0.22 0.25 0.30 1" />
    <geom name="distractor_cube" type="box" pos="0.13 -0.18 -0.0025" size="0.0125 0.0125 0.0125" rgba="0.85 0.85 0.84 1" />
    <geom name="distractor_sticker" type="box" pos="-0.21 0.07 -0.0148" size="0.048 0.055 0.0003" rgba="0.78 0.80 0.84 1" />
{chr(10).join(board_geoms)}
{chr(10).join(piece_bodies)}
  </worldbody>
</mujoco>
"""


def mask_to_coco_polygons(bin_mask: np.ndarray) -> tuple[list[list[float]], list[float], float]:
    cnts, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    segs = []
    ys, xs = np.where(bin_mask > 0)
    if len(xs) < 25:
        return [], [0, 0, 0, 0], 0.0
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    bbox = [float(x0), float(y0), float(x1 - x0 + 1), float(y1 - y0 + 1)]
    area = float(len(xs))
    for c in cnts:
        if cv2.contourArea(c) < 10.0:
            continue
        eps = 0.007 * cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(approx) >= 3:
            segs.append(approx.astype(float).ravel().tolist())
    return segs, bbox, area


def look_at_quat_wxyz(cam_pos: np.ndarray, target: np.ndarray, roll_deg: float = 0.0) -> np.ndarray:
    fwd = target - cam_pos
    fwd /= (np.linalg.norm(fwd) + 1e-9)
    up_ref = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(fwd, up_ref))) > 0.96:
        up_ref = np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, up_ref)
    right /= (np.linalg.norm(right) + 1e-9)
    up = np.cross(right, fwd)
    # MuJoCo camera looks along -Z, +X right, +Y up
    R_cam = np.column_stack([right, up, -fwd])
    R_roll = Rotation.from_euler("z", roll_deg, degrees=True).as_matrix()
    q_xyzw = Rotation.from_matrix(R_cam @ R_roll).as_quat()
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])


def generate_dataset(n_train: int = 780, n_val: int = 120, seed: int = 2027) -> None:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    random.seed(seed)
    with open(STABLE_POSES_JSON) as f:
        stable = json.load(f)["pieces"]

    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
    for split in ["train", "valid", "test"]:
        (DATASET_DIR / split).mkdir(parents=True, exist_ok=True)

    model = mujoco.MjModel.from_xml_string(build_base_synth_xml())
    data = mujoco.MjData(model)
    W, H = 768, 576
    renderer = mujoco.Renderer(model, height=H, width=W)

    slot_types = (["pawn"] * 8 + ["rook"] * 2 + ["knight"] * 2 + ["bishop"] * 2 + ["queen"] + ["king"]) * 2
    slot_colors = ["white"] * 16 + ["black"] * 16
    slots = []
    for idx, (pt, col) in enumerate(zip(slot_types, slot_colors)):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"p_{idx:02d}_{col}_{pt}")
        mid = model.body_mocapid[bid]
        g_mesh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"g_{idx:02d}_mesh")
        g_felt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"g_{idx:02d}_felt")
        slots.append({"idx": idx, "type": pt, "color": col, "bid": bid, "mid": mid, "g_mesh": g_mesh, "g_felt": g_felt})

    light_sq_gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"sq_{f}_{r}") for f in range(8) for r in range(8) if (f + r) % 2 == 0]
    dark_sq_gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"sq_{f}_{r}") for f in range(8) for r in range(8) if (f + r) % 2 == 1]
    table_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam")
    categories = [{"id": i, "name": n, "supercategory": "chess_piece"} for i, n in enumerate(CLASS_NAMES)]

    def render_split(split_name: str, count: int, start_img_id: int) -> dict:
        images_meta = []
        annos = []
        ann_id = start_img_id * 100 + 1

        for i in range(count):
            img_id = start_img_id + i
            # Domain-randomize lighting, wood albedos, dark-on-dark contrast
            w_scale = float(rng.uniform(0.80, 1.18))
            d_scale = float(rng.uniform(0.65, 1.25))
            model.light_pos[0] = [rng.uniform(-0.4, 0.5), rng.uniform(-0.4, 0.5), rng.uniform(0.55, 1.05)]
            model.light_diffuse[0] = np.clip(np.array([0.72, 0.70, 0.66]) * rng.uniform(0.65, 1.25), 0.2, 1.0)
            model.light_diffuse[1] = np.clip(np.array([0.34, 0.34, 0.38]) * rng.uniform(0.50, 1.30), 0.1, 0.8)
            for gid in light_sq_gids:
                model.geom_rgba[gid, :3] = np.clip(np.array([0.71, 0.57, 0.40]) * w_scale * rng.uniform(0.95, 1.05), 0.1, 0.95)
            for gid in dark_sq_gids:
                model.geom_rgba[gid, :3] = np.clip(np.array([0.19, 0.08, 0.04]) * d_scale * rng.uniform(0.92, 1.08), 0.03, 0.42)
            model.geom_rgba[table_gid, :3] = np.clip(np.array([0.05, 0.05, 0.06]) * rng.uniform(0.6, 1.8), 0.02, 0.16)

            # Reset all 32 slots out of view
            for sl in slots:
                data.mocap_pos[sl["mid"]] = [2.5, 2.5, -1.5]
                data.mocap_quat[sl["mid"]] = [1, 0, 0, 0]

            # Dynamic count (10..32 pieces), explicitly biasing 65% of scenes toward DENSE PILES + CLUTTER!
            n_active = int(rng.integers(14, 33))
            chosen = rng.choice(len(slots), size=n_active, replace=False)
            dense_pile_mode = (rng.random() < 0.65)
            pile_centers = [
                np.array([rng.uniform(-0.09, 0.09), rng.uniform(-0.09, 0.09)]),
                np.array([rng.uniform(-0.09, 0.09), rng.uniform(-0.09, 0.09)]),
            ]
            placed_xy = []
            active_meta = {}

            for si in chosen:
                sl = slots[int(si)]
                pt, col = sl["type"], sl["color"]
                # Color jitter per piece
                if col == "white":
                    model.geom_rgba[sl["g_mesh"], :3] = np.clip(np.array([0.79, 0.66, 0.48]) * rng.uniform(0.84, 1.15), 0.45, 0.96)
                else:
                    model.geom_rgba[sl["g_mesh"], :3] = np.clip(np.array([0.12, 0.07, 0.05]) * rng.uniform(0.65, 1.45), 0.03, 0.28)

                is_fallen = bool(rng.random() < rng.uniform(0.25, 0.55))
                posture = "fallen" if is_fallen else "upright"
                st = stable[pt][posture]
                # Try placing without excessive overlap; allow TIGHT 17-22mm spacing in dense piles!
                min_sep = 0.0175 if dense_pile_mode else 0.023
                xy = None
                for _ in range(35):
                    if dense_pile_mode and rng.random() < 0.60:
                        pc = pile_centers[int(rng.integers(0, len(pile_centers)))]
                        cand = pc + rng.normal(0.0, 0.038, size=2)
                    elif rng.random() < 0.12:
                        # Off-board apron piece!
                        side_a = int(rng.integers(0, 4))
                        u_a = rng.uniform(-0.15, 0.15)
                        v_a = rng.uniform(0.148, 0.185) * (1 if side_a % 2 == 0 else -1)
                        cand = np.array([v_a, u_a]) if side_a < 2 else np.array([u_a, v_a])
                    else:
                        cand = rng.uniform(-0.125, 0.125, size=2)
                    if all(np.linalg.norm(cand - p) >= min_sep for p in placed_xy):
                        xy = cand
                        break
                if xy is None:
                    continue
                placed_xy.append(xy)
                on_board = (abs(xy[0]) <= 4.0 * SQ_M + 0.022) and (abs(xy[1]) <= 4.0 * SQ_M + 0.022)
                z_surf = 0.0 if on_board else -0.015
                z_pos = z_surf + float(st["z_above_board_m"])
                yaw_rad = float(rng.uniform(-math.pi, math.pi))
                q0 = st["quat_wxyz"]
                R_base = Rotation.from_quat([q0[1], q0[2], q0[3], q0[0]]).as_matrix()
                R_yaw = Rotation.from_euler("z", yaw_rad).as_matrix()
                q_xyzw = Rotation.from_matrix(R_yaw @ R_base).as_quat()
                data.mocap_pos[sl["mid"]] = [float(xy[0]), float(xy[1]), z_pos]
                data.mocap_quat[sl["mid"]] = [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]
                cid = CLASS_TO_ID[f"{col}_{pt}_{posture}"]
                active_meta[sl["g_mesh"]] = cid
                active_meta[sl["g_felt"]] = cid

            # Camera viewpoint distribution matching TOP (40%), SIDE (30%), LOW_OPP grazing (30%) + tight ROI zoom!
            v_r = rng.random()
            if v_r < 0.40:
                # TOP overhead (full board or zoomed ROI tile, rolled -180..+180 deg)
                cam_pos = np.array([rng.uniform(-0.18, 0.22), rng.uniform(-0.16, 0.16), rng.uniform(0.32, 0.52)])
                tgt = np.array([rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), 0.01])
                roll = float(rng.uniform(-180, 180))
                fovy = float(rng.uniform(34, 52))
            elif v_r < 0.70:
                # SIDE oblique
                ang = float(rng.uniform(-math.pi, math.pi))
                rad = float(rng.uniform(0.28, 0.44))
                cam_pos = np.array([rad * math.cos(ang), rad * math.sin(ang), rng.uniform(0.20, 0.34)])
                tgt = np.array([rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04), 0.02])
                roll = float(rng.uniform(-12, 12))
                fovy = float(rng.uniform(38, 56))
            else:
                # LOW_OPP board-height grazing view!
                ang = float(rng.uniform(-math.pi, math.pi))
                rad = float(rng.uniform(0.22, 0.34))
                cam_pos = np.array([rad * math.cos(ang), rad * math.sin(ang), rng.uniform(0.06, 0.13)])
                tgt = np.array([rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04), 0.025])
                roll = float(rng.uniform(-8, 8))
                fovy = float(rng.uniform(30, 46))

            model.cam_pos[cam_id] = cam_pos
            model.cam_quat[cam_id] = look_at_quat_wxyz(cam_pos, tgt, roll_deg=roll)
            model.cam_fovy[cam_id] = fovy
            mujoco.mj_forward(model, data)

            # Render RGB + mild sensor noise/gamma jitter
            renderer.disable_segmentation_rendering()
            renderer.update_scene(data, camera="cam")
            rgb = renderer.render().astype(np.float32)
            gamma = float(rng.uniform(0.84, 1.18))
            rgb = np.clip(((rgb / 255.0) ** gamma) * 255.0 + rng.normal(0.0, 2.5, size=rgb.shape), 0, 255).astype(np.uint8)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            # Render exact per-geom segmentation masks
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera="cam")
            seg = renderer.render()[:, :, 0]
            renderer.disable_segmentation_rendering()

            fname = f"{split_name}_{i:04d}.jpg"
            cv2.imwrite(str(DATASET_DIR / split_name / fname), bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            images_meta.append({"id": img_id, "file_name": fname, "width": W, "height": H})

            # Group mesh + felt geom masks per slot
            for sl in slots:
                if sl["g_mesh"] not in active_meta:
                    continue
                m = ((seg == sl["g_mesh"]) | (seg == sl["g_felt"])).astype(np.uint8) * 255
                segs, bbox, area = mask_to_coco_polygons(m)
                if not segs or area < 45.0:
                    continue
                annos.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": active_meta[sl["g_mesh"]],
                    "segmentation": segs,
                    "area": area,
                    "bbox": bbox,
                    "iscrowd": 0,
                })
                ann_id += 1

        coco = {"images": images_meta, "annotations": annos, "categories": categories}
        (DATASET_DIR / split_name / "_annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")
        print(f"[SYNTH 24c {split_name}] {len(images_meta)} images, {len(annos)} piece instances ({time.time()-t0:.1f}s)")
        return coco

    render_split("train", n_train, 1)
    val_coco = render_split("valid", n_val, 10001)
    # Mirror valid -> test for RF-DETR trainer expectation
    shutil.copytree(DATASET_DIR / "valid", DATASET_DIR / "test", dirs_exist_ok=True)
    print(f"[SYNTH 24c DONE] Dataset ready at {DATASET_DIR} in {time.time()-t0:.1f}s")


def train_rfdetr_medium_24c(epochs: int = 14) -> None:
    # Exact CPU scipy Hungarian matcher patch (bypasses Triton gcc -lcuda issue on RTX 3090!)
    import torch
    from scipy.optimize import linear_sum_assignment
    import rfdetr.models._assignment as _rf_asgn

    def _scipy_solve_to_indices(stacked: torch.Tensor):
        arr = np.nan_to_num(stacked.detach().float().cpu().numpy(), nan=1e6, posinf=1e6, neginf=-1e6)
        rows_l, cols_l = [], []
        for b in range(arr.shape[0]):
            r, c = linear_sum_assignment(arr[b])
            rows_l.append(torch.as_tensor(r, dtype=torch.int64, device="cpu"))
            cols_l.append(torch.as_tensor(c, dtype=torch.int64, device="cpu"))
        return torch.stack(rows_l, dim=0), torch.stack(cols_l, dim=0)

    _rf_asgn._solve_to_indices = _scipy_solve_to_indices

    from rfdetr import RFDETRSegMedium

    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model = RFDETRSegMedium()
    model.train(
        dataset_dir=str(DATASET_DIR),
        output_dir=str(MODEL_OUT_DIR),
        epochs=epochs,
        batch_size=8,
        grad_accum_steps=2,
        lr=1.5e-4,
        lr_encoder=4e-5,
        num_workers=4,
        use_ema=True,
        run_test=False,
        checkpoint_interval=7,
        seed=2027,
        progress_bar=False,
        compact_train_metrics=True,
    )
    print(f"[RFDETRSegMedium 24c TRAIN DONE] Finished in {time.time()-t0:.1f}s -> {MODEL_OUT_DIR}")


if __name__ == "__main__":
    if not (DATASET_DIR / "train" / "_annotations.coco.json").exists():
        generate_dataset(n_train=780, n_val=120, seed=2027)
    train_rfdetr_medium_24c(epochs=14)
