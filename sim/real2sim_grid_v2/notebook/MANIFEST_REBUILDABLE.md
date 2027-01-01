# Rebuildable Caches & Model Weights Manifest (`MANIFEST_REBUILDABLE.md`)

Policy ([DT-2026-12-31-005](https://github.com/ivelin/fleet-knowledge-base/blob/main/traces/decisions.jsonl)): Do **not** upload `cache_*`, `models/`, or `.venv/` to Google Drive (`real2sim-lab-notebook`). Record their exact upstream sources, licenses, and deterministic rebuild commands here so any fresh machine can reproduce every grid run.

## 1. Local Hugging Face Model Weights (100% Allowlisted Permissive Licenses)

| Model | HF Repo ID | License (Verified) | Local Cache Path | Role in Real2Sim Grid |
|---|---|---|---|---|
| **MapAnything (Apache)** | `facebook/map-anything-apache` | Apache-2.0 | `~/.cache/huggingface/hub/models--facebook--map-anything-apache` | S2 multi-view feed-forward metric 3D reconstruction (posed & unposed) |
| **MoGe-1 ViT-L** | `Ruicheng/moge-vitl` | MIT | `~/.cache/huggingface/hub/models--Ruicheng--moge-vitl` | S2 monocular metric depth ablation (`C3`) |
| **SAM 2.1 Hiera Tiny** | `facebook/sam2.1-hiera-tiny` | Apache-2.0 | `~/.cache/huggingface/hub/models--facebook--sam2.1-hiera-tiny` | S4 open-vocab mask refinement & S8 candidate-blind mask refinement |
| **DINOv2 Small** | `facebook/dinov2-small` | Apache-2.0 | `~/.cache/huggingface/hub/models--facebook--dinov2-small` | S4/S5 masked clay-STL template gallery for asset-index-general piece-type recognition |
| **Grounding DINO Tiny** | `IDEA-Research/grounding-dino-tiny` | Apache-2.0 | `~/.cache/huggingface/hub/models--IDEA-Research--grounding-dino-tiny` | S8 candidate-blind open-vocab piece foreground reference masks (independent of C0–C6) |
| **OWLv2 Base Patch16 Ensemble** | `google/owlv2-base-patch16-ensemble` | Apache-2.0 | `~/.cache/huggingface/hub/models--google--owlv2-base-patch16-ensemble` | S3 open-vocab ablation (`C4`) |
| **Depth Anything V2 Small** | `depth-anything/Depth-Anything-V2-Small-hf` | Apache-2.0 | `~/.cache/huggingface/hub/models--depth-anything--Depth-Anything-V2-Small-hf` | Monocular relative depth prior |
| **RF-DETR Seg Medium (24c)** | Local checkpoint (`models/rfdetr_med_24c/`) | Apache-2.0 (`rfdetr` package) | `~/zk0-r2s-grid-v2/models/` | S3 fine-tuned chess-piece detector/segmenter (`C1/C2/C3/C5/C6`) |

## 2. Local Rebuildable Caches (`cache_v2/`, `cache_v3/`, `cache_v32/`)

| Cache Directory / File | Contents | Deterministic Rebuild Command (`unshare -rn`) |
|---|---|---|
| `cache_v3/` | Stage S2 (`MapAnything`, `MoGe-1`) pointclouds & Stage S3 (`RF-DETR-24c`, `OWLv2+SAM2`) detections keyed by `calib_sha256` + `input_sig` | Rebuilt automatically by `unshare -rn .venv/bin/python cells/run_cell_v32.py --cell ALL` |
| `cache_v32/real_arm_masks_v6/` | Calibrated 3-camera real arm silhouette masks (`top_arm.png`, `side_arm.png`, `low_opp_arm.png`) | `.venv/bin/python scripts/fit_s6_arm_and_masks_v6.py` |
| `cache_v32/s8_real_masks_v32/` | Candidate-blind Grounding DINO Tiny + SAM 2.1 real piece foreground masks (`*_fg.png`, `*_fg_dark.png`, `*_fg_light.png`, `real_fg_masks_audit_overlay.jpg`) | `unshare -rn .venv/bin/python scripts/build_clean_s8_masks_v32.py` |
| `cache_v32/dinov2_stl_gallery_v32.npz` | Multi-elevation clay-gray STL template embeddings (`facebook/dinov2-small`) | Rebuilt automatically by `MultiViewPieceFitterV32._load_or_build_stl_gallery()` |

## 3. Environment Rebuild
- Python `.venv`: `~/zk0-r2s-grid-v2/.venv` (`requirements_freeze.txt` archived in Drive `artifacts/requirements_freeze.txt`; includes `mujoco==4.2.0`, `torch`, `transformers`, `opencv-python-headless`, `trimesh`, `scipy`).
- Hardware read-only servo env: `/home/ivelin/anaconda3/envs/zk0/bin/python` (`feetech-servo-sdk`, `lerobot 0.3.3`, `placo`).
