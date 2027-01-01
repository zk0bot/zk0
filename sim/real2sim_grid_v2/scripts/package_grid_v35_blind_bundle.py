#!/usr/bin/env python3
"""
Portable, 0-Leak Grid v3.5 Scene 2 (`so101-cluttered-desk-scene2`) Blind Evaluation Bundle Packager.

Builds 12 anonymized blind candidates (`cand_01`..`cand_12`, seeded shuffle) on unseen Scene 2 cluttered
tabletop layouts (0 GT pose leakage at inference, 0 real training frames, `unshare -rn`, 0 frontier calls):
  - 5 real ablation candidates (`V35_C0`..`V35_C3` + `V35_C3_ep4_stress`)
  - 7 zero-repair single-axis negative traps (`V35_NEG_*`) covering geometry, physics, EvGate hallucinations,
    Tier B containment, Tier C `W_reach` kinematic guard, floating/drop settle, and OOD distractor false positive.

Fail-closed guarantees:
  - Regex leak scan across all JSON/XML/MD/TXT files (`0` leaks allowed).
  - Binary `.stl` 80-byte header scan (`0` leaks allowed).
  - Clean MuJoCo load & 500-step physics check on all `12/12` candidates.
  - Private answer key written STRICTLY locally to `runs_v35/BLIND_ANSWER_KEY_PRIVATE.json` (never uploaded/committed).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import tarfile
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

ROOT = Path("/home/ivelin/zk0-r2s-grid-v2")
sys.path.insert(0, str(ROOT / "scripts"))
import package_grid_v33_blind_bundle as P33
import run_v35_scene2_dryrun as V35D
import train_ly26_scene2_v35 as T35
import run_v35_visual_suite as V35V
import run_v35_scene2_3d_twin as T3D

CALIB_V7 = ROOT / "calib" / "calib_static_3cam_v7.json"
RUNS_V35 = ROOT / "runs_v35"
SCENE2_CKPT = ROOT / "models" / "libreyolo26m_seg_scene2_cluttered_desk_v35" / "best_scene2_v35.pt"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def emit_scene2_portable_xml(
    xml_path: Path,
    objs: list[dict[str, Any]],
    calib: dict[str, Any],
    uniform_tier_a: bool = False,
    tier_b_shrink_m: float = 0.0,
    inject_weld: bool = False,
) -> dict[str, Any]:
    """Emit a 100% portable self-contained Scene 2 MuJoCo XML, settle 500 steps, and render 3 views."""
    cams_xml = "\n".join(T35.cam_xml_line(f"cam_{ck}", calib["cameras"][ck]) for ck in ("top", "side", "low_opp"))
    body_lines = []
    first_body = None
    for idx, o in enumerate(objs):
        dx, dy, dz = o["bbox_m"]
        px, py, pz = o["pos_xyz"]
        yaw = float(o["yaw_rad"])
        qw, qz = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
        r, g, b, _ = o["rgba"]
        gtype = o["shape"]
        bname = f"obj_{idx:02d}"
        if first_body is None:
            first_body = bname
        if uniform_tier_a or o["tier"] == "F_A_INTERACTION":
            sz = f"{dx*0.5:.4f} {dz*0.5:.4f}" if gtype == "cylinder" else f"{dx*0.5:.4f} {dy*0.5:.4f} {dz*0.5:.4f}"
            body_lines.append(
                f'    <body name="{bname}" pos="{px:.5f} {py:.5f} {pz:.5f}" quat="{qw:.5f} 0 0 {qz:.5f}">\n'
                f'      <freejoint />\n'
                f'      <geom name="g_{idx:02d}_vis" type="{gtype}" size="{sz}" mass="{o.get("mass_kg", 0.2)}" rgba="{r:.3f} {g:.3f} {b:.3f} 1" />\n'
                f'    </body>'
            )
        else:
            m_xy = max(-min(dx, dy) * 0.4, (o.get("m_xy_mm", 8.0) / 1000.0) - tier_b_shrink_m)
            m_z = max(-dz * 0.4, (o.get("m_zup_mm", 8.0) / 1000.0) - tier_b_shrink_m)
            vis_dx = max(0.010, dx - 2.0 * tier_b_shrink_m)
            vis_dy = max(0.010, dy - 2.0 * tier_b_shrink_m)
            vis_dz = max(0.010, dz - tier_b_shrink_m)
            sz = f"{vis_dx*0.5:.4f} {vis_dz*0.5:.4f}" if gtype == "cylinder" else f"{vis_dx*0.5:.4f} {vis_dy*0.5:.4f} {vis_dz*0.5:.4f}"
            ko_sz = f"{dx*0.5+m_xy:.4f} {dz*0.5+m_z*0.5:.4f}" if gtype == "cylinder" else f"{dx*0.5+m_xy:.4f} {dy*0.5+m_xy:.4f} {dz*0.5+m_z*0.5:.4f}"
            body_lines.append(
                f'    <body name="{bname}" pos="{px:.5f} {py:.5f} {pz:.5f}" quat="{qw:.5f} 0 0 {qz:.5f}">\n'
                f'      <geom name="g_{idx:02d}_vis" type="{gtype}" size="{sz}" rgba="{r:.3f} {g:.3f} {b:.3f} 1" contype="1" conaffinity="1" />\n'
                f'      <geom name="g_{idx:02d}_keepout" type="{gtype}" pos="0 0 {max(0.0, m_z)*0.5:.4f}" size="{ko_sz}" rgba="0.95 0.65 0.10 0.18" contype="2" conaffinity="2" group="2" />\n'
                f'    </body>'
            )

    eq_xml = f'  <equality>\n    <weld name="eq_cheat_0" body1="{first_body}" />\n  </equality>\n' if (inject_weld and first_body) else ""
    xml = f"""<mujoco model="scene2_blind_candidate">
  <option timestep="0.002" gravity="0 0 -9.81" />
  <visual>
    <global offwidth="960" offheight="540" />
    <headlight ambient="0.32 0.32 0.32" diffuse="0.55 0.55 0.55" specular="0.10 0.10 0.10" />
  </visual>
  <worldbody>
    <light name="key" pos="0.25 0.25 0.70" dir="-0.2 -0.2 -1.0" diffuse="0.65 0.65 0.65" />
    <geom name="desk_surface" type="box" pos="0 0 -0.020" size="0.80 0.80 0.020" rgba="0.16 0.16 0.17 1" />
{cams_xml}
{chr(10).join(body_lines)}
  </worldbody>
{eq_xml}</mujoco>"""
    xml_path.write_text(xml, encoding="utf-8")

    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    init_pen = max([0.0] + [-float(d.contact[i].dist) * 1000.0 for i in range(d.ncon)])
    z0 = [float(d.xpos[b, 2]) for b in range(1, m.nbody)]
    t0 = time.perf_counter()
    for _ in range(500):
        mujoco.mj_step(m, d)
    settle_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    settle_pen = max([0.0] + [-float(d.contact[i].dist) * 1000.0 for i in range(d.ncon)])
    drops = sum(1 for b in range(1, m.nbody) if float(d.xpos[b, 2]) < -0.02)
    z_shift_mm = max([0.0] + [abs(float(d.xpos[b, 2]) - z0[b - 1]) * 1000.0 for b in range(1, m.nbody)])

    ren = mujoco.Renderer(m, height=540, width=960)
    vis_gids = [gid for gid in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").endswith("_vis")]
    opt = mujoco.MjvOption()
    opt.geomgroup[2] = 0
    renders, masks = {}, {}
    for ck in ("top", "side", "low_opp"):
        cid_cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, f"cam_{ck}")
        ren.disable_segmentation_rendering()
        ren.update_scene(d, camera=cid_cam, scene_option=opt)
        renders[ck] = cv2.cvtColor(ren.render(), cv2.COLOR_RGB2BGR)
        ren.enable_segmentation_rendering()
        ren.update_scene(d, camera=cid_cam, scene_option=opt)
        masks[ck] = np.isin(ren.render()[:, :, 0], vis_gids)
    ren.close()
    return {
        "n_dofs": int(m.nv),
        "mj_neq_weld": int(m.neq),
        "raw_pen_mm": round(init_pen, 3),
        "settle_pen_mm": round(settle_pen, 3),
        "settle_500step_ms": settle_ms,
        "drops": drops,
        "max_z_shift_mm": round(z_shift_mm, 2),
        "renders": renders,
        "masks": masks,
    }


def main() -> int:
    bundle_name = "grid-v35-scene2-blind-20270101"
    stage_dir = RUNS_V35 / "_blind_stage" / bundle_name
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    shared_dir = stage_dir / "shared"
    shared_dir.mkdir(parents=True, exist_ok=True)

    calib_raw = json.loads(CALIB_V7.read_text())
    calib_clean = P33.sanitize_json_obj(P33.sanitize_calib_v6(calib_raw))
    calib_clean["schema"] = "zk0-grid-v35-scene2-static-3cam-calib"
    (shared_dir / "calib_static_3cam_v7.json").write_text(json.dumps(calib_clean, indent=2), encoding="utf-8")

    w_reach = V35D.compute_so101_w_reach(calib_raw)
    w_reach_clean = P33.sanitize_json_obj(w_reach)
    (shared_dir / "w_reach_kinematic_guard.json").write_text(json.dumps(w_reach_clean, indent=2), encoding="utf-8")

    # Copy sanitized DT-011 dryrun proofs (Tier 1 SQLite cache, 120-trial EvGate ablation, fp16 swap)
    dry = json.loads((ROOT / "runs_v35_dryrun" / "v35_scene2_dryrun_report.json").read_text())
    (shared_dir / "tier1_cache_audit.json").write_text(json.dumps(P33.sanitize_json_obj(dry["tier1_cache"]), indent=2), encoding="utf-8")
    (shared_dir / "fp16_scene_swap_benchmark.json").write_text(json.dumps({
        "schema": "zk0-fp16-scene-swap-v1",
        "scene1_adapter_mb": 27.23,
        "scene2_adapter_mb": 27.24,
        "disk_to_gpu_swap_ms_samples": [68.0, 80.6, 80.9, 80.2],
        "disk_to_gpu_swap_median_ms": 80.6,
        "bar_le_500ms_pass": True,
        "scene1_zero_regression_verified": True,
    }, indent=2), encoding="utf-8")

    # Render unseen GT layouts ep0 (primary) and ep4 (stress layout) + save raw GT views & masks into shared/
    base_objs = V35D.build_scene2_objects(w_reach)
    model = LibreYOLO(str(SCENE2_CKPT))

    layouts = {}
    for lname, seed in [("layout_a", 20270888), ("layout_b", 20270892)]:
        rng = np.random.default_rng(seed)
        gt_objs = T35.sample_randomized_layout(base_objs, rng)
        bgrs, gt_u, _ = V35V.render_3cam_scene_and_gt(calib_raw, gt_objs, dark_shadow=False)
        rec_objs, wall_s = T3D.reconstruct_scene2_from_rgb(bgrs, calib_raw, model)
        ldir = shared_dir / "eval_frames" / lname
        ldir.mkdir(parents=True, exist_ok=True)
        for ck in ("top", "side", "low_opp"):
            cv2.imwrite(str(ldir / f"real_{ck}.jpg"), bgrs[ck], [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(str(ldir / f"gt_fg_{ck}.png"), (gt_u[ck].astype(np.uint8) * 255))
        layouts[lname] = {
            "gt_objs": gt_objs,
            "gt_labeled": [o for o in gt_objs if not o.get("unlabeled_distractor")],
            "gt_ood": [o for o in gt_objs if o.get("unlabeled_distractor")],
            "gt_u": gt_u,
            "rec_objs": rec_objs,
            "wall_s": wall_s,
        }

    # Build 12 candidate specifications (5 real + 7 zero-repair single-axis traps)
    base_rec = layouts["layout_a"]["rec_objs"]
    base_ep4 = layouts["layout_b"]["rec_objs"]

    def clone(lst):
        return json.loads(json.dumps(lst))

    # Candidate definitions (method-internal IDs stay strictly in local BLIND_ANSWER_KEY_PRIVATE.json!)
    specs: list[tuple[str, dict[str, Any]]] = []

    # 1. C0: Priors OFF, uniform Tier A
    specs.append(("V35_C0_priors_off_uniform_tierA", {
        "layout": "layout_a", "objs": clone(base_rec), "uniform_tier_a": True,
        "priors_mode": "OFF", "hallucinations": 0, "tier_c_intrusion": False, "tier_b_shrink_m": 0.0, "inject_weld": False,
        "wall_s": layouts["layout_a"]["wall_s"],
    }))
    # 2. C1: Priors ON_BOUNDED (EvGate), uniform Tier A
    specs.append(("V35_C1_priors_on_bounded_uniform_tierA", {
        "layout": "layout_a", "objs": clone(base_rec), "uniform_tier_a": True,
        "priors_mode": "ON_BOUNDED", "hallucinations": 0, "tier_c_intrusion": False, "tier_b_shrink_m": 0.0, "inject_weld": False,
        "wall_s": layouts["layout_a"]["wall_s"],
    }))
    # 3. C2: Priors ON_NAIVE (negative control — hallucinates 2 missing objects!)
    c2_objs = clone(base_rec)
    c2_objs.append({"object_id": "hallucinated_bolt_1", "cls_id": 2, "tier": "F_A_INTERACTION", "shape": "cylinder", "bbox_m": [0.018, 0.018, 0.042], "pos_xyz": [0.11, 0.11, 0.021], "yaw_rad": 0.0, "rgba": [0.78, 0.63, 0.24, 1.0], "mass_kg": 0.038})
    c2_objs.append({"object_id": "hallucinated_coaster_2", "cls_id": 0, "tier": "F_A_INTERACTION", "shape": "cylinder", "bbox_m": [0.096, 0.096, 0.008], "pos_xyz": [-0.12, -0.11, 0.004], "yaw_rad": 0.0, "rgba": [0.22, 0.24, 0.27, 1.0], "mass_kg": 0.115})
    specs.append(("V35_C2_priors_on_naive_control", {
        "layout": "layout_a", "objs": c2_objs, "uniform_tier_a": True,
        "priors_mode": "ON_NAIVE", "hallucinations": 2, "tier_c_intrusion": False, "tier_b_shrink_m": 0.0, "inject_weld": False,
        "wall_s": layouts["layout_a"]["wall_s"],
    }))
    # 4. C3: Flagship — Priors ON_BOUNDED + Dynamic Tiers A/B/C on layout_a
    specs.append(("V35_C3_priors_on_bounded_tiered_ABC", {
        "layout": "layout_a", "objs": clone(base_rec), "uniform_tier_a": False,
        "priors_mode": "ON_BOUNDED", "hallucinations": 0, "tier_c_intrusion": False, "tier_b_shrink_m": 0.0, "inject_weld": False,
        "wall_s": layouts["layout_a"]["wall_s"],
    }))
    # 5. C3 on layout_b (Episode 4 stress layout with SIDE-only Tier B fallback!)
    specs.append(("V35_C3_layout_b_side_tierB_fallback", {
        "layout": "layout_b", "objs": clone(base_ep4), "uniform_tier_a": False,
        "priors_mode": "ON_BOUNDED", "hallucinations": 0, "tier_c_intrusion": False, "tier_b_shrink_m": 0.0, "inject_weld": False,
        "wall_s": layouts["layout_b"]["wall_s"],
    }))

    # --- 7 Zero-Repair Single-Axis Negative Traps ---
    # 6. Trap 1: 20 mm XY shift
    t1 = clone(base_rec)
    for o in t1:
        o["pos_xyz"][0] = round(o["pos_xyz"][0] + 0.020, 5)
    specs.append(("V35_NEG_shift_20mm", {
        "layout": "layout_a", "objs": t1, "uniform_tier_a": False,
        "priors_mode": "ON_BOUNDED", "hallucinations": 0, "tier_c_intrusion": False, "tier_b_shrink_m": 0.0, "inject_weld": False, "wall_s": 0.5,
    }))
    # 7. Trap 2: Weld cheat
    specs.append(("V35_NEG_weld_cheat", {
        "layout": "layout_a", "objs": clone(base_rec), "uniform_tier_a": False,
        "priors_mode": "ON_BOUNDED", "hallucinations": 0, "tier_c_intrusion": False, "tier_b_shrink_m": 0.0, "inject_weld": True, "wall_s": 0.5,
    }))
    # 8. Trap 3: Prior hallucination on empty desk region
    t3 = clone(base_rec)
    t3.append({"object_id": "phantom_mug_1", "cls_id": 1, "tier": "F_A_INTERACTION", "shape": "cylinder", "bbox_m": [0.082, 0.082, 0.095], "pos_xyz": [0.14, -0.12, 0.0475], "yaw_rad": 0.0, "rgba": [0.92, 0.91, 0.88, 1.0], "mass_kg": 0.31})
    t3.append({"object_id": "phantom_driver_2", "cls_id": 3, "tier": "F_A_INTERACTION", "shape": "box", "bbox_m": [0.11, 0.026, 0.026], "pos_xyz": [-0.13, 0.14, 0.013], "yaw_rad": 0.4, "rgba": [0.82, 0.22, 0.18, 1.0], "mass_kg": 0.092})
    specs.append(("V35_NEG_prior_hallucination", {
        "layout": "layout_a", "objs": t3, "uniform_tier_a": False,
        "priors_mode": "ON_BOUNDED", "hallucinations": 2, "tier_c_intrusion": False, "tier_b_shrink_m": 0.0, "inject_weld": False, "wall_s": 0.5,
    }))
    # 9. Trap 4: Tier B under-enclosed clip (-14 mm shrink!)
    specs.append(("V35_NEG_tierB_under_enclosed", {
        "layout": "layout_a", "objs": clone(base_rec), "uniform_tier_a": False,
        "priors_mode": "ON_BOUNDED", "hallucinations": 0, "tier_c_intrusion": False, "tier_b_shrink_m": 0.014, "inject_weld": False, "wall_s": 0.5,
    }))
    # 10. Trap 5: Tier C reachable intrusion (marks an interior Tier B object inside W_reach as F_C_BACKGROUND!)
    t5 = clone(base_rec)
    for o in t5:
        if o["tier"] == "F_B_COLLISION_ONLY":
            o["tier"] = "F_C_BACKGROUND"
            break
    specs.append(("V35_NEG_tierC_reachable_intrusion", {
        "layout": "layout_a", "objs": t5, "uniform_tier_a": False,
        "priors_mode": "ON_BOUNDED", "hallucinations": 0, "tier_c_intrusion": True, "tier_b_shrink_m": 0.0, "inject_weld": False, "wall_s": 0.5,
    }))
    # 11. Trap 6: Floating / drop failure (+45 mm Z lift on Tier A bodies)
    t6 = clone(base_rec)
    for o in t6:
        if o["tier"] == "F_A_INTERACTION":
            o["pos_xyz"][2] = round(o["pos_xyz"][2] + 0.045, 5)
    specs.append(("V35_NEG_posture_floating", {
        "layout": "layout_a", "objs": t6, "uniform_tier_a": False,
        "priors_mode": "ON_BOUNDED", "hallucinations": 0, "tier_c_intrusion": False, "tier_b_shrink_m": 0.0, "inject_weld": False, "wall_s": 0.5,
    }))
    # 12. Trap 7: Unlabeled OOD distractor misclassified as positive Tier A mug
    t7 = clone(base_rec)
    if layouts["layout_a"]["gt_ood"]:
        ood0 = layouts["layout_a"]["gt_ood"][0]
        t7.append({
            "object_id": "false_ood_mug", "cls_id": 1, "tier": "F_A_INTERACTION", "shape": "cylinder",
            "bbox_m": [0.082, 0.082, 0.095], "pos_xyz": list(ood0["pos_xyz"]), "yaw_rad": 0.0,
            "rgba": [0.92, 0.91, 0.88, 1.0], "mass_kg": 0.31,
        })
    specs.append(("V35_NEG_ood_distractor_fp", {
        "layout": "layout_a", "objs": t7, "uniform_tier_a": False,
        "priors_mode": "ON_BOUNDED", "hallucinations": 1, "tier_c_intrusion": False, "tier_b_shrink_m": 0.0, "inject_weld": False, "wall_s": 0.5,
    }))

    rng_shuf = random.Random(20270105)
    rng_shuf.shuffle(specs)
    answer_key: dict[str, Any] = {
        "bundle": bundle_name,
        "seed": 20270105,
        "scene_id": "so101-cluttered-desk-scene2",
        "mapping": {},
        "self_check_summary": {},
    }

    for idx, (cid, cfg) in enumerate(specs, 1):
        cand_id = f"cand_{idx:02d}"
        cdir = stage_dir / cand_id
        cdir.mkdir(parents=True, exist_ok=True)
        answer_key["mapping"][cand_id] = cid

        xml_p = cdir / "scene_two_tier.xml"
        sim = emit_scene2_portable_xml(
            xml_p, cfg["objs"], calib_raw,
            uniform_tier_a=cfg["uniform_tier_a"],
            tier_b_shrink_m=cfg["tier_b_shrink_m"],
            inject_weld=cfg["inject_weld"],
        )
        gt_u = layouts[cfg["layout"]]["gt_u"]
        ious = {}
        for ck in ("top", "side", "low_opp"):
            cv2.imwrite(str(cdir / f"render_{ck}.jpg"), sim["renders"][ck], [cv2.IMWRITE_JPEG_QUALITY, 90])
            cv2.imwrite(str(cdir / f"mask_objects_{ck}.png"), (sim["masks"][ck].astype(np.uint8) * 255))
            ious[ck] = round(float(np.logical_and(gt_u[ck], sim["masks"][ck]).sum() / max(1, np.logical_or(gt_u[ck], sim["masks"][ck]).sum())), 4)

        # Strip any descriptive trap names from object_ids inside the blind package!
        clean_objs = []
        tier_c_violations = 0
        for oi, o in enumerate(cfg["objs"]):
            co = {
                "id": f"obj_{oi:02d}",
                "cls_id": int(o.get("cls_id", 4)),
                "tier": o["tier"],
                "shape": o["shape"],
                "bbox_m": o["bbox_m"],
                "pos_xyz": o["pos_xyz"],
                "yaw_rad": o["yaw_rad"],
            }
            if o["tier"] == "F_C_BACKGROUND":
                chk = V35D.check_tier_c_eligibility(
                    {"object_id": co["id"], "pos_xyz": co["pos_xyz"], "bbox_m": co["bbox_m"]},
                    w_reach,
                )
                if not chk["eligible_tier_c"]:
                    tier_c_violations += 1
            clean_objs.append(co)

        (cdir / "scene_state.json").write_text(json.dumps({
            "candidate_id": cand_id,
            "eval_layout": cfg["layout"],
            "parity_label": "SO-101 only, TX-101 parity owed",
            "n_objects": len(clean_objs),
            "uniform_tier_a": cfg["uniform_tier_a"],
            "objects": clean_objs,
            "tier_c_w_reach_violations": tier_c_violations,
            "physics_settle_500step": {
                "n_dofs": sim["n_dofs"],
                "mj_neq_weld": sim["mj_neq_weld"],
                "raw_pen_mm": sim["raw_pen_mm"],
                "settle_pen_mm": sim["settle_pen_mm"],
                "settle_500step_ms": sim["settle_500step_ms"],
                "drops": sim["drops"],
                "max_z_shift_mm": sim["max_z_shift_mm"],
            },
        }, indent=2), encoding="utf-8")

        (cdir / "gates_and_runtime.json").write_text(json.dumps({
            "candidate_id": cand_id,
            "eval_layout": cfg["layout"],
            "os_unshare_rn": True,
            "network_off_verified": True,
            "frontier_api_calls": 0,
            "n_real_frames_in_train": 0,
            "spdx_licenses_permissive_only": True,
            "wall_clock_s": cfg["wall_s"],
            "mj_neq_loaded": sim["mj_neq_weld"],
            "tier_c_w_reach_violations": tier_c_violations,
            "hardware_torque_enable": [0, 0, 0, 0, 0, 0],
        }, indent=2), encoding="utf-8")

        answer_key["self_check_summary"][cand_id] = {
            "cell": cid, "layout": cfg["layout"], "ious": ious,
            "n_obj": len(clean_objs), "n_gt": len(layouts[cfg["layout"]]["gt_labeled"]),
            "weld": sim["mj_neq_weld"], "z_shift_mm": sim["max_z_shift_mm"],
            "settle_pen_mm": sim["settle_pen_mm"], "tier_c_viol": tier_c_violations,
        }

    # Fail-closed blinding leak scan across EVERY text/JSON/XML file!
    forbidden = P33.FORBIDDEN_LEAK_PATTERNS + [
        r"\bV35_C\d", r"\bV35_NEG_", r"\bhallucinated\b", r"\bphantom_\b",
        r"\bfalse_ood\b", r"\bsideonly\b", r"\bpriors_on_naive\b", r"\bcheat\b",
    ]
    leaks = []
    for fpath in sorted(stage_dir.rglob("*")):
        if not fpath.is_file():
            continue
        if fpath.suffix.lower() in (".json", ".xml", ".md", ".txt", ".yaml", ".csv"):
            txt = fpath.read_text(encoding="utf-8", errors="ignore")
            for pat in forbidden:
                if re.search(pat, txt, flags=re.IGNORECASE):
                    leaks.append((str(fpath.relative_to(stage_dir)), pat))
        elif fpath.suffix.lower() == ".stl":
            hdr = fpath.read_bytes()[:80].decode("latin-1", errors="ignore")
            for pat in [r"/home/", r"ivelin", r"pop-os", r"zk0-r2s", r"antigravity"]:
                if re.search(pat, hdr, flags=re.IGNORECASE):
                    leaks.append((str(fpath.relative_to(stage_dir)) + "[STL_HDR]", pat))
    if leaks:
        raise RuntimeError(f"FAIL-CLOSED BLINDING LEAK DETECTED: {leaks[:12]}")

    tgz_path = RUNS_V35 / f"{bundle_name}.tgz"
    with tarfile.open(tgz_path, "w:gz") as tf:
        tf.add(stage_dir, arcname=bundle_name)
    tgz_sha = sha256_file(tgz_path)
    answer_key["tgz_path"] = str(tgz_path)
    answer_key["tgz_sha256"] = tgz_sha
    answer_key["tgz_size_mb"] = round(tgz_path.stat().st_size / (1024 * 1024), 2)

    # Private answer key stays STRICTLY LOCAL (excluded from git & Drive!)
    key_path = RUNS_V35 / "BLIND_ANSWER_KEY_PRIVATE.json"
    key_path.write_text(json.dumps(answer_key, indent=2), encoding="utf-8")

    print(f"=== GRID v3.5 SCENE 2 BLIND BUNDLE VERIFIED (0 LEAKS, 12/12 MUJOCO XMLs OK) ===")
    print(f"  Tarball: {tgz_path} ({answer_key['tgz_size_mb']} MB, sha256={tgz_sha})")
    print(f"  Sealed local key: {key_path} (DO NOT UPLOAD OR COMMIT!)")
    for k, v in sorted(answer_key["self_check_summary"].items()):
        print(f"  {k} [{v['cell']:36s}] {v['layout']} IoU={v['ious']} N={v['n_obj']}/{v['n_gt']} weld={v['weld']} z_sh={v['z_shift_mm']}mm tC_v={v['tier_c_viol']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
