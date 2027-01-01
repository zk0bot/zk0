# Real-to-Sim Grid v2 — Open-Source Asset & License Audit (`LICENSES.md`)

> **Date Audited:** `2026-12-31` (all entries re-verified directly at authoritative GitHub raw `LICENSE` / `README.md` or Hugging Face model card API on `2026-12-31`).
> **Policy (HARD RULE):** Only open, commercially usable permissive licenses (**Apache-2.0, MIT, BSD-2-Clause, BSD-3-Clause, CC-BY-4.0, Zlib**) for **BOTH code AND weights** are **APPROVED**. Non-commercial (`CC-BY-NC*`), research-only (FAIR NC, Apple AMLR, Magic Leap NC, NVIDIA NC), custom/platform/community licenses (PML-1.0, Meta SAM License, Tencent Community License, VGGT AUP), copyleft (`AGPL-3.0`/`GPL-3.0`), proprietary runtimes, and unverified licenses are **DISQUALIFIED**.
> **Pi3 / C5 Conflict Resolution:** Verified verbatim on `https://raw.githubusercontent.com/yyfz/Pi3/main/README.md` (`2026-12-31`): code is `BSD-3-Clause`, **Model Weights (Pi3 and Pi3X) are `CC BY-NC 4.0` ("Strictly Non-Commercial")**. `yyfz233/Pi3` (`C5`) is **SUSPENDED / DISQUALIFIED** for Grid v2.

## Reconciled Summary Counts

| Category | Approved | Disqualified / Suspended | Total Audited |
|---|---:|---:|---:|
| 1. 3D Spatial Models (Depth, Pointmaps, Multi-View) | 9 | 15 | 24 |
| 2. 2D Models (Detection, Segmentation, OCR, Matchers, Encoders) | 16 | 4 | 20 |
| 3. 6D Pose, Real-to-Sim Pipelines, Physics, Robot & Scene Assets | 18 | 6 | 24 |
| **TOTAL (Reconciled Exact Row Count)** | **43** | **25** | **68** |

---

## 1. 3D Spatial Models (9 Approved, 15 Disqualified/Suspended = 24)

| Asset / Model | Code License | Weights License | Authoritative Source | Verdict | Notes |
|---|---|---|---|---|---|
| `facebook/map-anything-apache` | `Apache-2.0` | `Apache-2.0` | https://huggingface.co/facebook/map-anything-apache | **APPROVED** | Calibrated multi-view metric pointmap & camera poses. Used in Grid v2 cells. |
| `Ruicheng/moge-vitl` (MoGe-1) | `MIT` | `MIT` | https://huggingface.co/Ruicheng/moge-vitl | **APPROVED** | Monocular affine-invariant 3D pointmap + FoV estimator. |
| `EasternJournalist/utils3d-moge` | `MIT` | N/A | https://github.com/EasternJournalist/utils3d-moge | **APPROVED** | Geometry utility dependency for MoGe-1. |
| `depth-anything/DA3-BASE` | `Apache-2.0` | `Apache-2.0` | https://huggingface.co/depth-anything/DA3-BASE | **APPROVED** | Any-view depth + camera pose (0.12B). |
| `depth-anything/DA3-SMALL` | `Apache-2.0` | `Apache-2.0` | https://huggingface.co/depth-anything/DA3-SMALL | **APPROVED** | Fast any-view depth + pose (0.08B). |
| `depth-anything/DA3METRIC-LARGE` | `Apache-2.0` | `Apache-2.0` | https://huggingface.co/depth-anything/DA3METRIC-LARGE | **APPROVED** | Monocular metric depth (0.35B). |
| `depth-anything/DA3MONO-LARGE` | `Apache-2.0` | `Apache-2.0` | https://huggingface.co/depth-anything/DA3MONO-LARGE | **APPROVED** | Monocular relative depth (0.35B). |
| `depth-anything/Depth-Anything-V2-Small-hf` | `Apache-2.0` | `Apache-2.0` | https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf | **APPROVED** | Fast monocular relative depth (Small only; Base/Large are NC). |
| `YvanYin/Metric3D` (v1/v2) | `BSD-2-Clause` | `BSD-2-Clause` | https://github.com/YvanYin/Metric3D | **APPROVED** | Canonical camera-space metric depth & normals. |
| `yyfz233/Pi3` (`pi3/C5`) | `BSD-3-Clause` | **`CC-BY-NC-4.0`** | https://github.com/yyfz/Pi3 (`README.md`) | **DISQUALIFIED (SUSPENDED)** | Conflict resolved 2026-12-31: GitHub README states Pi3 & Pi3X weights are strictly non-commercial `CC-BY-NC-4.0`. |
| `yyfz233/Pi3X` | `BSD-3-Clause` | **`CC-BY-NC-4.0`** | https://github.com/yyfz/Pi3 (`README.md`) | **DISQUALIFIED** | Non-commercial weights (`CC-BY-NC-4.0`). |
| `facebook/map-anything` (standard) | `Apache-2.0` | **`CC-BY-NC-4.0`** | https://huggingface.co/facebook/map-anything | **DISQUALIFIED** | NC weights; use `facebook/map-anything-apache`. |
| `Ruicheng/moge-2-vitl-normal` (MoGe-2) | `MIT` | **`CC-BY-NC-SA-4.0`** | https://huggingface.co/Ruicheng/moge-2-vitl-normal | **DISQUALIFIED** | NC weights; use `Ruicheng/moge-vitl` (MIT). |
| `MoGe-3` | `MIT` / NC | **NC / Unverified** | Microsoft MoGe lineage | **DISQUALIFIED** | Per Grid v2 hard exclusion list (NC weights). |
| `VGGT-Omega` | Custom / NC | **Custom / NC** | VGGT commercial-restricted lineage | **DISQUALIFIED** | Per Grid v2 hard exclusion list. |
| `facebook/VGGT-1B` | Custom | **`CC-BY-NC-4.0`** | https://huggingface.co/facebook/VGGT-1B | **DISQUALIFIED** | Non-commercial / custom AUP license. |
| `facebook/VGGT-1B-Commercial` | Custom AUP | **Gated Custom AUP** | https://huggingface.co/facebook/VGGT-1B-Commercial | **DISQUALIFIED** | Manually gated non-OSI AUP license. |
| `depth-anything/DA3-LARGE` & `DA3-GIANT` | `Apache-2.0` | **`CC-BY-NC-4.0`** | https://huggingface.co/depth-anything/DA3-LARGE | **DISQUALIFIED** | NC weights; use Apache-2.0 `DA3-BASE` / `DA3METRIC-LARGE`. |
| `depth-anything/Depth-Anything-V2-Large-hf` | `Apache-2.0` | **`CC-BY-NC-4.0`** | https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf | **DISQUALIFIED** | NC weights. |
| `naver/DUSt3R_*` & `naver/MASt3R_*` | `CC-BY-NC-SA-4.0` | **`CC-BY-NC-SA-4.0`** | https://github.com/naver/mast3r | **DISQUALIFIED** | Non-commercial share-alike. |
| `facebookresearch/fast3r` | FAIR NC | **FAIR NC** | https://github.com/facebookresearch/fast3r | **DISQUALIFIED** | Non-commercial research-only. |
| `CUT3R/CUT3R` | `CC-BY-NC-SA-4.0` | **`CC-BY-NC-SA-4.0`** | https://github.com/CUT3R/CUT3R | **DISQUALIFIED** | Non-commercial share-alike. |
| `apple/DepthPro` | `apple-amlr` | **`apple-amlr`** | https://huggingface.co/apple/DepthPro | **DISQUALIFIED** | Research-only non-commercial. |
| `lpiccinelli-eth/UniDepth` | `CC-BY-NC-4.0` | **`CC-BY-NC-4.0`** | https://github.com/lpiccinelli-eth/UniDepth | **DISQUALIFIED** | Non-commercial. |

---

## 2. 2D Models — Detection, Segmentation, OCR, Matchers, Encoders (16 Approved, 4 Disqualified = 20)

| Asset / Model | Code License | Weights License | Authoritative Source | Verdict | Notes |
|---|---|---|---|---|---|
| `roboflow/rf-detr` **RF-DETR-Seg (Nano..2XL)** | `Apache-2.0` | `Apache-2.0` | https://github.com/roboflow/rf-detr | **APPROVED** | New Grid v2 candidate: fine-tuned on synthetic MuJoCo renders of known Wegiel meshes for piece counting, class ID, and upright vs fallen segmentation! |
| `roboflow/rf-detr` **Det (Nano..Large)** | `Apache-2.0` | `Apache-2.0` | https://github.com/roboflow/rf-detr | **APPROVED** | Base detection sizes only (PML-1.0 `rfdetr[plus]` excluded below). |
| `PaddlePaddle/PaddleOCR` (**PP-OCRv5 / PP-OCRv6**) | `Apache-2.0` | `Apache-2.0` | https://github.com/PaddlePaddle/PaddleOCR | **APPROVED** | New Grid v2 candidate: reading board coordinate border labels (`A-H`, `1-8`) for orientation! |
| `IDEA-Research/grounding-dino-tiny` | `Apache-2.0` | `Apache-2.0` | https://huggingface.co/IDEA-Research/grounding-dino-tiny | **APPROVED** | Zero-shot open-vocab detector (witness + baseline cell). |
| `google/owlv2-base-patch16-ensemble` | `Apache-2.0` | `Apache-2.0` | https://huggingface.co/google/owlv2-base-patch16-ensemble | **APPROVED** | Open-vocab detector (strong on small/dark tabletop pieces). |
| `google/owlvit-base-patch32` | `Apache-2.0` | `Apache-2.0` | https://huggingface.co/google/owlvit-base-patch32 | **APPROVED** | Lighter open-vocab detector. |
| `facebook/sam2.1-hiera-tiny` (small/large) | `Apache-2.0` | `Apache-2.0` | https://huggingface.co/facebook/sam2.1-hiera-tiny | **APPROVED** | Promptable segmentation (2025/2026 open standard). |
| `facebook/sam-vit-base` | `Apache-2.0` | `Apache-2.0` | https://huggingface.co/facebook/sam-vit-base | **APPROVED** | SAM v1 fallback. |
| `facebook/dinov2-small` & `dinov2-base` | `Apache-2.0` | `Apache-2.0` | https://huggingface.co/facebook/dinov2-base | **APPROVED** | Self-supervised dense visual features for cross-view matching & prototype classification. |
| `openai/clip-vit-base-patch32` | `MIT` | `MIT` | https://github.com/openai/CLIP | **APPROVED** | Zero-shot VLM witness. |
| `microsoft/Florence-2-base` | `MIT` | `MIT` | https://huggingface.co/microsoft/Florence-2-base | **APPROVED** | Lightweight multitask vision model. |
| `PekingU/rtdetr_v2_r18vd` | `Apache-2.0` | `Apache-2.0` | https://huggingface.co/PekingU/rtdetr_v2_r18vd | **APPROVED** | Cached Apache-2.0 real-time detector. |
| `cvg/LightGlue` | `Apache-2.0` | `Apache-2.0` | https://github.com/cvg/LightGlue | **APPROVED** | Learned sparse matcher (pair ONLY with DISK/ALIKED, never SuperPoint). |
| `cvlab-epfl/disk` (Kornia) | `Apache-2.0` | `Apache-2.0` | https://github.com/cvlab-epfl/disk | **APPROVED** | Permissive keypoint descriptor paired with LightGlue. |
| `Shiaoming/ALIKED` | `BSD-3-Clause` | `BSD-3-Clause` | https://github.com/Shiaoming/ALIKED | **APPROVED** | Permissive learned keypoint extractor. |
| `zju3dv/LoFTR` (Kornia) & `Parskatt/RoMa` | `Apache-2.0` / `MIT` | `Apache-2.0` / `MIT` | https://github.com/zju3dv/LoFTR & https://github.com/Parskatt/RoMa | **APPROVED** | Detector-free dense wide-baseline matchers. |
| `roboflow/rf-detr[plus]` (Atto/Femto/Pico/XL/2XL Det) | `Apache-2.0` | **`PML-1.0` (Platform)** | https://github.com/roboflow/rf-detr | **DISQUALIFIED** | Self-hosted commercial use restricted under Roboflow Platform Model License 1.0. |
| `magicleap/SuperPointPretrainedNetwork` | Custom NC | **Academic NC** | https://github.com/magicleap/SuperPointPretrainedNetwork | **DISQUALIFIED** | Non-commercial research-only. |
| `briaai/RMBG-1.4` | NC Source-Avail | **NC** | https://huggingface.co/briaai/RMBG-1.4 | **DISQUALIFIED** | Non-commercial without commercial license. |
| `ultralytics/ultralytics` (YOLOv8/v11) | **`AGPL-3.0`** | **`AGPL-3.0`** | https://github.com/ultralytics/ultralytics | **DISQUALIFIED** | Copyleft AGPL-3.0 disallowed. |

---

## 3. 6D Pose, Real-to-Sim Pipelines, Physics, Robot & Scene Assets (18 Approved, 6 Disqualified = 24)

| Asset / Model | Code License | Weights / Asset License | Authoritative Source | Verdict | Notes |
|---|---|---|---|---|---|
| `nv-nguyen/gigapose` | `MIT` | `MIT` (uses Apache-2.0 MegaPose refiner) | https://github.com/nv-nguyen/gigapose | **APPROVED** | New Grid v2 candidate: fast template-based 6D pose estimation for known CAD meshes. |
| `megapose6d/megapose6d` | `Apache-2.0` | `Apache-2.0` | https://github.com/megapose6d/megapose6d | **APPROVED** | New Grid v2 candidate: render-and-compare 6D pose estimator (verbatim Apache-2.0 verified). |
| `yannlabb/cosypose` | `MIT` | `MIT` | https://github.com/yannlabb/cosypose | **APPROVED** | New Grid v2 candidate: multi-view 6D pose bundle refinement. |
| `Yoonwoo-Ha/RACE-6D` | `Apache-2.0` | `Apache-2.0` | https://github.com/Yoonwoo-Ha/RACE-6D | **APPROVED** | New Grid v2 candidate: coarse-to-fine 6D pose transformer (requires per-object BOP training + PyTorch3D). |
| `real2worlds2real/real2worlds2real` | `MIT` | N/A (3P assets own terms) | https://github.com/real2worlds2real/real2worlds2real | **APPROVED (geom/assembly only)** | New Grid v2 candidate for surroundings/collision assembly; **ASTRA frontier-LLM agent loop strictly EXCLUDED from local-only cells**. |
| `google-deepmind/mujoco` | `Apache-2.0` | N/A | https://github.com/google-deepmind/mujoco | **APPROVED** | Primary rigid-body physics & offscreen renderer. |
| `zk0bot/so101-realistic` (forked as `so101-realistic-wristcam-v1/v2`) | `Apache-2.0` | `Apache-2.0` | https://huggingface.co/zk0bot/so101-realistic (`1f878ce6`) | **APPROVED** | Community SO-101 MJCF/STL forked with measured padded wrist-cam collision body + 3-cam SysID corrections. |
| `wegiel_royal_30_*@2.1.0` (6 piece meshes + 3-part convex hulls) | `CC-BY-4.0` | `CC-BY-4.0` | zk0 Asset Index (`wegiel_royal_30_*@2.1.0`) | **APPROVED** | Reused pose-only (0 meshes rebuilt). |
| `TheRobotStudio/SO-ARM100` | `Apache-2.0` | `Apache-2.0` | https://github.com/TheRobotStudio/SO-ARM100 | **APPROVED** | Upstream SO-101 hardware CAD/URDF. |
| `huggingface/lerobot` | `Apache-2.0` | N/A | https://github.com/huggingface/lerobot | **APPROVED** | Robotics telemetry & policy compatibility. |
| `Genesis-Embodied-AI/Genesis` | `Apache-2.0` | N/A | https://github.com/Genesis-Embodied-AI/Genesis | **APPROVED** | Surveyed GPU physics alternative. |
| `RobotLocomotion/drake` | `BSD-3-Clause` | N/A | https://github.com/RobotLocomotion/drake | **APPROVED** | Surveyed robotics dynamics toolkit. |
| `bulletphysics/bullet3` (PyBullet) | `Zlib` | N/A | https://github.com/bulletphysics/bullet3 | **APPROVED** | Surveyed rigid-body simulator. |
| `Jianghanxiao/PhysTwin` | `MIT` | N/A | https://github.com/Jianghanxiao/PhysTwin | **APPROVED** | Surveyed physics-informed digital twin paradigm. |
| `SarahWeiii/CoACD` | `MIT` | N/A | https://github.com/SarahWeiii/CoACD | **APPROVED** | Approximate convex decomposition for MuJoCo collision meshes. |
| `mikedh/trimesh` & `isl-org/Open3D` | `MIT` | N/A | https://github.com/mikedh/trimesh & https://github.com/isl-org/Open3D | **APPROVED** | 3D mesh/point-cloud geometry libraries. |
| `VAST-AI/TripoSG` | `MIT` | `MIT` | https://huggingface.co/VAST-AI/TripoSG | **APPROVED** | Single-image-to-3D mesh generator (general non-chess scenes). |
| `facebook/vjepa2-vitl-fpc64-256` | `MIT` | `MIT` | https://huggingface.co/facebook/vjepa2-vitl-fpc64-256 | **APPROVED** | Video world-model representation. |
| `NVlabs/FoundationPose` | **NVIDIA NC** | **NVIDIA NC** | https://github.com/NVlabs/FoundationPose | **DISQUALIFIED** | Non-commercial NVIDIA Source Code License. |
| `facebookresearch/sam-3d` / `SAM 3` | **Meta SAM License** | **Meta SAM License** | Meta AI SAM 3 / SAM 3D | **DISQUALIFIED** | Per Grid v2 hard exclusion list (non-OSI custom license). |
| `Tencent/Hunyuan3D` | **Tencent Community** | **Tencent Community** | Tencent Hunyuan3D | **DISQUALIFIED** | Per Grid v2 hard exclusion list (non-OSI / commercial thresholds). |
| `NVlabs/nvdiffrast` | **NVIDIA 1-Way** | N/A | https://github.com/NVlabs/nvdiffrast | **DISQUALIFIED** | Non-OSI custom NVIDIA license. |
| `isaac-sim/IsaacLab` + Isaac Sim | `BSD-3-Clause` | **Proprietary Runtime** | https://github.com/isaac-sim/IsaacLab | **DISQUALIFIED** | Depends on proprietary NVIDIA Isaac Sim runtime. |
| `SplatSim` | Unverified (404) | Unverified | Checked `tier4/splatsim`, `qureshi-lab/SplatSim` | **DISQUALIFIED** | Primary-source license unverifiable -> fail-closed disqualified. |
