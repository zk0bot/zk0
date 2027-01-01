#!/usr/bin/env python3
"""
Grid v3.5 — Dedicated Scene 2 (`so101-cluttered-desk-scene2`) Synthetic Dataset & `LibreYOLO26m-seg` Specialist.

Strictly enforces:
  - Entry 018 One-Adapter-Per-Familiar-Scene rule (100% isolated Scene 2 specialist, ZERO mixing with Scene 1 chess weights!).
  - `n_real_frames_in_train == 0` (`unshare -rn`, `HF_HUB_OFFLINE=1`).
  - `DT-2026-12-31-011` Anti-Bias Training: randomizes object presence independently (mug WITH coaster, mug WITHOUT coaster,
    driver WITH/WITHOUT bolts, darkened shadow trials, unlabeled OOD distractors) so the visual detector learns pure
    visual evidence and NEVER bakes co-occurrence bias into weights!
  - Trains 5 classes (`0: coaster, 1: mug, 2: fastener_bolt, 3: hex_driver, 4: tier_b_obstacle`) from frozen Apache-2.0
    `LibreYOLO26m-seg.pt` (`20` epochs @ `imgsz=960`, `batch=8`).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import mujoco
import numpy as np
from libreyolo import LibreYOLO
from scipy.spatial.transform import Rotation

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
sys.path.insert(0, str(ROOT / "scripts"))
import run_v35_scene2_dryrun as V35D

CALIB_V7 = ROOT / "calib" / "calib_static_3cam_v7.json"
DST_DS = ROOT / "cache_v35" / "synth_scene2_cluttered_desk_v35"
BASE_PT = Path("/home/ivelin/.cache/huggingface/hub/models--LibreYOLO--LibreYOLO26m-seg/snapshots/ec7536494e2ba6c50623b97331bbf9b7cc9f7782/LibreYOLO26m-seg.pt")
OUT_DIR = ROOT / "models" / "libreyolo26m_seg_scene2_cluttered_desk_v35"

CLASS_MAP = {
    "ceramic_coaster_slate": 0,
    "coffee_mug_white": 1,
    "brass_bolt_m8": 2,
    "hex_driver_handle": 3,
}
CLASS_NAMES = {
    0: "coaster",
    1: "mug",
    2: "fastener_bolt",
    3: "hex_driver",
    4: "tier_b_obstacle",
}


def cam_xml_line(name: str, cam_d: dict[str, Any]) -> str:
    T = np.asarray(cam_d["T_board_to_cam"], dtype=np.float64)
    R_b2c, t_b2c = T[:3, :3], T[:3, 3]
    pos = -R_b2c.T @ t_b2c
    # OpenCV cam (+Z fwd, +Y down) -> MuJoCo cam (-Z fwd, +Y up)
    R_c2mj = np.diag([1.0, -1.0, -1.0])
    R_mj2b = R_b2c.T @ R_c2mj
    q_xyzw = Rotation.from_matrix(R_mj2b).as_quat()
    q_wxyz = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]
    K = np.asarray(cam_d["K"], dtype=np.float64)
    fy = float(K[1, 1])
    fovy = float(2.0 * math.degrees(math.atan2(1080.0 * 0.5, fy)))
    return (
        f'    <camera name="{name}" pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}" '
        f'quat="{q_wxyz[0]:.6f} {q_wxyz[1]:.6f} {q_wxyz[2]:.6f} {q_wxyz[3]:.6f}" fovy="{fovy:.3f}" />'
    )


def build_scene2_xml(
    calib: dict[str, Any],
    objs: list[dict[str, Any]],
    rng: np.random.Generator,
) -> tuple[str, dict[str, int]]:
    """Build a randomized Scene 2 MuJoCo XML + geom_name -> class_id map (-1 for unlabeled distractors)."""
    amb = float(rng.uniform(0.16, 0.42))
    dif = float(rng.uniform(0.38, 0.78))
    lx, ly, lz = float(rng.uniform(-0.45, 0.45)), float(rng.uniform(-0.45, 0.45)), float(rng.uniform(0.45, 0.90))
    tbl_v = float(rng.uniform(0.10, 0.28))
    tbl_rgba = f"{tbl_v:.3f} {tbl_v * float(rng.uniform(0.95, 1.05)):.3f} {tbl_v * float(rng.uniform(0.92, 1.08)):.3f} 1"

    cams_xml = "\n".join(cam_xml_line(f"cam_{ck}", calib["cameras"][ck]) for ck in ("top", "side", "low_opp"))
    body_lines = []
    geom_cls: dict[str, int] = {}

    for idx, o in enumerate(objs):
        oid = o["object_id"]
        dx, dy, dz = o["bbox_m"]
        px, py, pz = o["pos_xyz"]
        yaw = float(o.get("yaw_rad", 0.0))
        qw, qz = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
        rgba = [float(np.clip(c * float(rng.uniform(0.84, 1.16)), 0.02, 0.98)) for c in o["rgba"][:3]] + [1.0]
        gname = f"g_s2_{idx:02d}_{oid}"
        if o["shape"] == "cylinder":
            sz = f"{dx*0.5:.4f} {dz*0.5:.4f}"
            gtype = "cylinder"
        else:
            sz = f"{dx*0.5:.4f} {dy*0.5:.4f} {dz*0.5:.4f}"
            gtype = "box"
        body_lines.append(
            f'    <body name="b_s2_{idx:02d}" pos="{px:.4f} {py:.4f} {pz:.4f}" quat="{qw:.5f} 0 0 {qz:.5f}">\n'
            f'      <geom name="{gname}" type="{gtype}" size="{sz}" rgba="{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} 1" />\n'
            f'    </body>'
        )
        if o.get("unlabeled_distractor"):
            geom_cls[gname] = -1
        elif oid in CLASS_MAP:
            geom_cls[gname] = CLASS_MAP[oid]
        else:
            geom_cls[gname] = 4  # tier_b_obstacle

    xml = f"""<mujoco model="scene2_cluttered_desk_synth">
  <visual>
    <global offwidth="960" offheight="540" />
    <headlight ambient="{amb:.3f} {amb:.3f} {amb:.3f}" diffuse="{dif*0.5:.3f} {dif*0.5:.3f} {dif*0.5:.3f}" specular="0.12 0.12 0.12" />
  </visual>
  <worldbody>
    <light name="key" pos="{lx:.3f} {ly:.3f} {lz:.3f}" dir="{-lx*0.5:.3f} {-ly*0.5:.3f} -1.0" diffuse="{dif:.3f} {dif:.3f} {dif:.3f}" />
    <light name="fill" pos="{-lx*0.7:.3f} {ly*0.5:.3f} 0.70" dir="0 0 -1" diffuse="{dif*0.35:.3f} {dif*0.35:.3f} {dif*0.35:.3f}" />
    <geom name="desk_surface" type="box" pos="0 0 -0.020" size="0.80 0.80 0.020" rgba="{tbl_rgba}" />
{cams_xml}
{chr(10).join(body_lines)}
  </worldbody>
</mujoco>"""
    return xml, geom_cls


def sample_randomized_layout(base_objs: list[dict[str, Any]], rng: np.random.Generator) -> list[dict[str, Any]]:
    """Sample non-overlapping randomized Scene 2 layout with independent presence (zero co-occurrence baking!)."""
    placed: list[dict[str, Any]] = []
    # Only render Tier A + Tier B inside camera frustum (plus 0..2 random unlabeled OOD distractors)
    tier_a = [dict(o) for o in base_objs if o["tier"] == "F_A_INTERACTION"]
    tier_b = [dict(o) for o in base_objs if o["tier"] == "F_B_COLLISION_ONLY"]

    def fits(x: float, y: float, r: float, allow_ids: set[str] = set()) -> bool:
        for p in placed:
            if p["object_id"] in allow_ids:
                continue
            pr = 0.5 * math.hypot(p["bbox_m"][0], p["bbox_m"][1])
            if math.hypot(x - p["pos_xyz"][0], y - p["pos_xyz"][1]) < (r + pr + 0.012):
                return False
        return True

    coaster_xy = None
    # Independently sample each Tier A object with p=0.80 (breaks spurious correlation!)
    for o in tier_a:
        if o["object_id"] == "coffee_mug_white":
            continue
        if rng.random() > 0.82:
            continue
        r = 0.5 * math.hypot(o["bbox_m"][0], o["bbox_m"][1])
        for _ in range(40):
            x = float(rng.uniform(-0.16, 0.16))
            y = float(rng.uniform(-0.14, 0.14))
            if fits(x, y, r):
                o["pos_xyz"] = [x, y, o["bbox_m"][2] * 0.5]
                o["yaw_rad"] = float(rng.uniform(0.0, 2.0 * math.pi))
                placed.append(o)
                if o["object_id"] == "ceramic_coaster_slate":
                    coaster_xy = (x, y, o["bbox_m"][2])
                break

    # Place mug: 50% on coaster (if coaster present), 35% elsewhere on desk, 15% absent!
    mug_tpl = next(o for o in tier_a if o["object_id"] == "coffee_mug_white")
    u_mug = float(rng.random())
    if coaster_xy is not None and u_mug < 0.50:
        m = dict(mug_tpl)
        m["pos_xyz"] = [coaster_xy[0] + float(rng.uniform(-0.008, 0.008)), coaster_xy[1] + float(rng.uniform(-0.008, 0.008)), coaster_xy[2] + m["bbox_m"][2] * 0.5]
        m["yaw_rad"] = float(rng.uniform(0.0, 2.0 * math.pi))
        placed.append(m)
    elif u_mug < 0.85:
        m = dict(mug_tpl)
        r = 0.5 * math.hypot(m["bbox_m"][0], m["bbox_m"][1])
        for _ in range(40):
            x = float(rng.uniform(-0.15, 0.15))
            y = float(rng.uniform(-0.13, 0.13))
            if fits(x, y, r):
                m["pos_xyz"] = [x, y, m["bbox_m"][2] * 0.5]
                m["yaw_rad"] = float(rng.uniform(0.0, 2.0 * math.pi))
                placed.append(m)
                break

    # Add 0..2 extra brass bolts (testing partial/multi cardinality!)
    bolt_tpl = next(o for o in tier_a if o["object_id"] == "brass_bolt_m8")
    for _ in range(int(rng.integers(0, 3))):
        b = dict(bolt_tpl)
        r = 0.015
        for _ in range(30):
            x = float(rng.uniform(-0.16, 0.16))
            y = float(rng.uniform(-0.14, 0.14))
            if fits(x, y, r):
                b["pos_xyz"] = [x, y, b["bbox_m"][2] * 0.5]
                b["yaw_rad"] = float(rng.uniform(0.0, 2.0 * math.pi))
                placed.append(b)
                break

    # Place 4..8 Tier B obstacles around the workspace perimeter
    rng.shuffle(tier_b)
    for o in tier_b[: int(rng.integers(4, len(tier_b) + 1))]:
        r = 0.5 * math.hypot(o["bbox_m"][0], o["bbox_m"][1])
        for _ in range(40):
            x = float(rng.uniform(-0.22, 0.22))
            y = float(rng.uniform(-0.19, 0.19))
            if fits(x, y, r):
                o["pos_xyz"] = [x, y, o["bbox_m"][2] * 0.5]
                o["yaw_rad"] = float(rng.uniform(0.0, 2.0 * math.pi))
                placed.append(o)
                break

    # Place 0..2 UNLABELED OOD distractors (teaches negative background rejection!)
    for d_i in range(int(rng.integers(0, 3))):
        w = float(rng.uniform(0.025, 0.065))
        h = float(rng.uniform(0.020, 0.080))
        r = 0.5 * math.hypot(w, w)
        for _ in range(25):
            x = float(rng.uniform(-0.22, 0.22))
            y = float(rng.uniform(-0.19, 0.19))
            if fits(x, y, r):
                placed.append({
                    "object_id": f"ood_dist_{d_i}",
                    "shape": "cylinder" if rng.random() < 0.5 else "box",
                    "bbox_m": [w, w * float(rng.uniform(0.7, 1.3)), h],
                    "pos_xyz": [x, y, h * 0.5],
                    "yaw_rad": float(rng.uniform(0.0, 2.0 * math.pi)),
                    "rgba": [float(rng.uniform(0.15, 0.85)) for _ in range(3)] + [1.0],
                    "unlabeled_distractor": True,
                })
                break
    return placed


def generate_dataset(n_train_scenes: int = 340, n_val_scenes: int = 60) -> Path:
    t0 = time.time()
    calib = json.loads(CALIB_V7.read_text())
    w_reach = V35D.compute_so101_w_reach(calib)
    base_objs = V35D.build_scene2_objects(w_reach)

    if DST_DS.exists():
        shutil.rmtree(DST_DS)
    for sub in ("images/train", "labels/train", "images/val", "labels/val"):
        (DST_DS / sub).mkdir(parents=True, exist_ok=True)

    W, H = 960, 540
    rng = np.random.default_rng(20270105)
    counts = {"train": 0, "val": 0, "polys": 0}

    for split, n_sc in [("train", n_train_scenes), ("val", n_val_scenes)]:
        for sc_i in range(n_sc):
            objs = sample_randomized_layout(base_objs, rng)
            xml_str, geom_cls = build_scene2_xml(calib, objs, rng)
            m = mujoco.MjModel.from_xml_string(xml_str)
            d = mujoco.MjData(m)
            mujoco.mj_forward(m, d)
            gid_to_cls: dict[int, int] = {}
            for gname, cid in geom_cls.items():
                if cid < 0:
                    continue
                gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gname)
                if gid >= 0:
                    gid_to_cls[gid] = cid

            ren = mujoco.Renderer(m, height=H, width=W)
            for ck in ("top", "side", "low_opp"):
                cid_cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, f"cam_{ck}")
                ren.disable_segmentation_rendering()
                ren.update_scene(d, camera=cid_cam)
                rgb = ren.render()
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                # Photometric domain randomization (including dim/backlit lighting!)
                if split == "train" and rng.random() < 0.45:
                    gamma = float(rng.uniform(0.75, 1.85))
                    im = np.power(np.clip(bgr.astype(np.float32) / 255.0, 0.0, 1.0), gamma)
                    noise = rng.normal(0.0, float(rng.uniform(0.005, 0.020)), size=im.shape).astype(np.float32)
                    bgr = np.clip((im + noise) * 255.0, 0, 255).astype(np.uint8)

                ren.enable_segmentation_rendering()
                ren.update_scene(d, camera=cid_cam)
                seg = ren.render()
                gids = seg[:, :, 0]

                lbl_lines = []
                for gid, cls_id in gid_to_cls.items():
                    mask = (gids == gid).astype(np.uint8) * 255
                    if int((mask > 0).sum()) < 36:
                        continue
                    ctrs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if not ctrs:
                        continue
                    c = max(ctrs, key=cv2.contourArea)
                    if cv2.contourArea(c) < 32.0:
                        continue
                    eps = 0.008 * cv2.arcLength(c, True)
                    approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
                    if len(approx) < 3:
                        continue
                    coords = " ".join(f"{x / W:.5f} {y / H:.5f}" for x, y in approx)
                    lbl_lines.append(f"{cls_id} {coords}")
                    counts["polys"] += 1

                if not lbl_lines:
                    continue
                stem = f"s2_{split}_{sc_i:04d}_{ck}"
                cv2.imwrite(str(DST_DS / "images" / split / f"{stem}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
                (DST_DS / "labels" / split / f"{stem}.txt").write_text("\n".join(lbl_lines) + "\n", encoding="utf-8")
                counts[split] += 1
            ren.close()

    yaml_p = DST_DS / "dataset.yaml"
    names_yaml = "\n".join(f"  {k}: {v}" for k, v in CLASS_NAMES.items())
    yaml_p.write_text(
        f"path: {DST_DS}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names:\n{names_yaml}\n",
        encoding="utf-8",
    )
    print(f"[SCENE 2 SYNTH READY] train={counts['train']} val={counts['val']} polys={counts['polys']} (0 real frames!) in {time.time()-t0:.1f}s")
    return yaml_p


def main() -> int:
    t0 = time.time()
    yaml_p = generate_dataset(n_train_scenes=340, n_val_scenes=60)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[TRAIN Scene2 Specialist] Base={BASE_PT} | epochs=20 imgsz=960 batch=8 (unshare -rn, 0 real frames)")
    model = LibreYOLO(str(BASE_PT))
    res = model.train(
        data=str(yaml_p),
        epochs=20,
        batch=8,
        imgsz=960,
        device="0",
        seed=20270105,
        eval_interval=4,
        eval_max_det=32,
        project=str(OUT_DIR),
        name="run1",
    )
    cands = sorted(
        list(OUT_DIR.rglob("best*.pt")) + list(OUT_DIR.rglob("last*.pt")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    assert cands, f"No trained checkpoint under {OUT_DIR}"
    best_dst = OUT_DIR / "best_scene2_v35.pt"
    if cands[0] != best_dst:
        shutil.copy2(cands[0], best_dst)
    h = hashlib.sha256(best_dst.read_bytes()).hexdigest()
    summary = {
        "schema": "zk0-ly26-scene2-v35-v1",
        "scene_id": "so101-cluttered-desk-scene2",
        "one_adapter_per_scene_isolated": True,
        "real_frames_in_train": 0,
        "dataset_yaml": str(yaml_p),
        "best_ckpt": str(best_dst),
        "best_ckpt_sha256": h,
        "train_wall_s": round(time.time() - t0, 1),
        "train_res": str(res),
    }
    (OUT_DIR / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[TRAIN Scene2 Specialist DONE] {best_dst} sha256={h[:16]}... in {summary['train_wall_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
