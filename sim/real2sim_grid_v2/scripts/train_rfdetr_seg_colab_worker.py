#!/usr/bin/env python3
"""
Portable Colab A100/H100/L4/T4 Worker for Apache-2.0 RF-DETR-Seg (`batchA_c_rfdetr_seg_1280` & `1536`).

Matches `colab_pack_pool.py` CLI contract:
  python3 scripts/train_rfdetr_seg_colab_worker.py --job-spec <spec.json> --out-dir <jdir>

Key features:
1. Fail-closed Apache-2.0 license fence: strictly allowlists base `rfdetr` segmentation classes
   (`rf-detr-seg-{nano,small,medium,large}`); rejects `plus` / `PML-1.0` variants immediately.
2. Fail-closed zero-real-frame fence: requires `real_frames_in_train == 0` in spec AND scans
   dataset filenames to block any real bench capture (`lockstep_*`, `real_*`, `captures/`).
3. Automatic YOLO-seg -> Roboflow COCO (`{train,valid,test}/_annotations.coco.json`) converter
   when `dataset_dir` is in YOLO polygon format (`dataset.yaml`/`data.yaml` + `images/` + `labels/`),
   emitting exact pixel polygons, Shoelace areas, bboxes, and `coco_conversion_manifest.json` with
   SHA-256 hashes. Zero hardcoded workstation paths (`--workspace-root` remapping supported).
4. Exact CPU `scipy.optimize.linear_sum_assignment` Hungarian matcher fallback for GPU VMs where
   Triton `-lcuda` linking is unavailable.
5. Supports `--convert-only` and `--dry-run` for fast offline verification under `unshare -rn`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ALLOWED_APACHE_MODELS = {
    "rf-detr-seg-nano": "RFDETRSegNano",
    "rf-detr-seg-small": "RFDETRSegSmall",
    "rf-detr-seg-medium": "RFDETRSegMedium",
    "rf-detr-seg-large": "RFDETRSegLarge",
}

FORBIDDEN_REAL_PATTERNS = re.compile(
    r"(lockstep_3cam|static_3cam|sweep_2026|bare_board_ref|real_|captures/|PRIVATE|BLIND_ANSWER_KEY)",
    re.IGNORECASE,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_portable_path(raw: str, workspace_root: Path) -> Path:
    p = Path(raw)
    if p.exists():
        return p
    rel = workspace_root / raw
    if rel.exists():
        return rel
    # Portable tail-match for relocated Colab bundles
    parts = Path(raw).parts
    for k in range(1, len(parts)):
        cand = workspace_root.joinpath(*parts[k:])
        if cand.exists():
            return cand
    return rel


def parse_yolo_yaml_names(yaml_path: Path) -> dict[int, str]:
    """Minimal zero-dependency YAML parser for `names:` dict or list (works without PyYAML too)."""
    text = yaml_path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text) or {}
        names = data.get("names", {})
        if isinstance(names, list):
            return {i: str(n) for i, n in enumerate(names)}
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
    except Exception:
        pass
    out: dict[int, str] = {}
    in_names = False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("names:"):
            in_names = True
            continue
        if in_names:
            m = re.match(r"^(\d+)\s*:\s*(.+)$", s)
            if m:
                out[int(m.group(1))] = m.group(2).strip().strip("'\"")
            elif s and not s.startswith("#"):
                in_names = False
    if not out:
        raise ValueError(f"Could not parse class names from {yaml_path}")
    return out


def polygon_area(xs: np.ndarray, ys: np.ndarray) -> float:
    return 0.5 * float(abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))))


def convert_yolo_seg_to_roboflow_coco(
    yolo_dir: Path,
    coco_out_dir: Path,
    copy_images: bool = False,
    max_images_per_split: int | None = None,
) -> dict[str, Any]:
    """
    Convert a YOLO-seg polygon dataset (`images/{train,val}`, `labels/{train,val}`, `dataset.yaml`)
    into a Roboflow COCO directory (`{train,valid,test}/_annotations.coco.json`).
    """
    t0 = time.perf_counter()
    yaml_p = yolo_dir / "dataset.yaml"
    if not yaml_p.exists():
        yaml_p = yolo_dir / "data.yaml"
    if not yaml_p.exists():
        raise FileNotFoundError(f"Missing dataset.yaml / data.yaml in {yolo_dir}")

    names_map = parse_yolo_yaml_names(yaml_p)
    categories = [
        {"id": int(cid), "name": str(cname), "supercategory": "object"}
        for cid, cname in sorted(names_map.items())
    ]

    split_map = [("train", "train"), ("val", "valid")]
    split_stats: dict[str, Any] = {}
    img_id_counter = 1
    ann_id_counter = 1

    for yolo_split, coco_split in split_map:
        img_dir = yolo_dir / "images" / yolo_split
        lbl_dir = yolo_dir / "labels" / yolo_split
        if not img_dir.exists():
            raise FileNotFoundError(f"Missing YOLO split image dir: {img_dir}")

        out_split = coco_out_dir / coco_split
        out_split.mkdir(parents=True, exist_ok=True)

        img_files = sorted(
            p for p in img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
        )
        if max_images_per_split is not None:
            img_files = img_files[:max_images_per_split]

        images_meta: list[dict[str, Any]] = []
        annos: list[dict[str, Any]] = []
        n_skipped_polys = 0
        class_counts: dict[str, int] = {cname: 0 for cname in names_map.values()}

        for img_p in img_files:
            if FORBIDDEN_REAL_PATTERNS.search(img_p.as_posix()):
                raise RuntimeError(f"FAIL_CLOSED ZERO-REAL-FRAME VIOLATION: forbidden image path {img_p.name}")

            # Fast header-only image dimension read via PIL (~50x faster than full decode on 3,600 JPEGs)
            try:
                with Image.open(img_p) as pil_im:
                    W, H = pil_im.size
            except Exception:
                im = cv2.imread(str(img_p))
                if im is None:
                    continue
                H, W = im.shape[:2]

            dst_img = out_split / img_p.name
            if not dst_img.exists():
                if copy_images:
                    shutil.copy2(img_p, dst_img)
                else:
                    os.symlink(img_p.resolve(), dst_img)

            cur_img_id = img_id_counter
            img_id_counter += 1
            images_meta.append({
                "id": cur_img_id,
                "file_name": img_p.name,
                "width": int(W),
                "height": int(H),
            })

            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            if not lbl_p.exists():
                continue
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                toks = line.strip().split()
                if len(toks) < 7 or (len(toks) - 1) % 2 != 0:
                    n_skipped_polys += 1
                    continue
                cid = int(float(toks[0]))
                if cid not in names_map:
                    n_skipped_polys += 1
                    continue
                coords = np.array([float(v) for v in toks[1:]], dtype=np.float64).reshape(-1, 2)
                xs = np.clip(coords[:, 0] * W, 0.0, float(W))
                ys = np.clip(coords[:, 1] * H, 0.0, float(H))
                area = polygon_area(xs, ys)
                x0, x1 = float(xs.min()), float(xs.max())
                y0, y1 = float(ys.min()), float(ys.max())
                bw, bh = x1 - x0, y1 - y0
                if area < 16.0 or bw < 2.0 or bh < 2.0:
                    n_skipped_polys += 1
                    continue
                poly_flat: list[float] = []
                for px, py in zip(xs, ys):
                    poly_flat.append(round(float(px), 2))
                    poly_flat.append(round(float(py), 2))
                annos.append({
                    "id": ann_id_counter,
                    "image_id": cur_img_id,
                    "category_id": cid,
                    "segmentation": [poly_flat],
                    "area": round(area, 2),
                    "bbox": [round(x0, 2), round(y0, 2), round(bw, 2), round(bh, 2)],
                    "iscrowd": 0,
                })
                ann_id_counter += 1
                class_counts[names_map[cid]] += 1

        coco_json = out_split / "_annotations.coco.json"
        coco_json.write_text(
            json.dumps({"images": images_meta, "annotations": annos, "categories": categories}),
            encoding="utf-8",
        )
        split_stats[coco_split] = {
            "n_images": len(images_meta),
            "n_annotations": len(annos),
            "n_skipped_polys": n_skipped_polys,
            "class_counts": class_counts,
            "annotations_sha256": sha256_file(coco_json),
        }

    # RF-DETR trainer expects `test/_annotations.coco.json`; mirror `valid` cleanly
    test_dir = coco_out_dir / "test"
    if test_dir.exists():
        shutil.rmtree(test_dir)
    shutil.copytree(coco_out_dir / "valid", test_dir, symlinks=True)

    manifest = {
        "schema": "zk0-rfdetr-coco-manifest-v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_format": "yolo-seg",
        "n_classes": len(categories),
        "categories": categories,
        "splits": split_stats,
        "zero_real_frames_verified": True,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    (coco_out_dir / "coco_conversion_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def validate_spec_and_fences(spec: dict[str, Any]) -> tuple[str, str, int]:
    """Enforce Apache-2.0 license fence, 0 real training frames, and div-by-64 resolution."""
    if int(spec.get("real_frames_in_train", -1)) != 0:
        raise RuntimeError(f"FAIL_CLOSED: real_frames_in_train must be 0, got {spec.get('real_frames_in_train')}")
    lic = str(spec.get("license_spdx", ""))
    if "Apache-2.0" not in lic and "MIT" not in lic:
        raise RuntimeError(f"FAIL_CLOSED: non-permissive license_spdx={lic!r}")
    targs = spec.get("train_args", {}) if isinstance(spec.get("train_args"), dict) else {}
    mf = str(targs.get("model_family", "rf-detr-seg-medium")).strip().lower()
    if "plus" in mf or "pml" in mf or mf not in ALLOWED_APACHE_MODELS:
        raise RuntimeError(
            f"FAIL_CLOSED LICENSE FENCE: model_family={mf!r} not in Apache-2.0 allowlist {sorted(ALLOWED_APACHE_MODELS)}"
        )
    imgsz = int(targs.get("imgsz", 1280))
    if imgsz % 64 != 0 or imgsz < 384:
        raise RuntimeError(f"FAIL_CLOSED: RF-DETR-Seg imgsz={imgsz} must be >= 384 and divisible by 64")
    return mf, ALLOWED_APACHE_MODELS[mf], imgsz


def prepare_coco_dataset(
    dataset_dir: Path,
    coco_cache_dir: Path,
    copy_images: bool = False,
    max_images_per_split: int | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Return ready Roboflow COCO directory, auto-converting from YOLO-seg if needed."""
    if (dataset_dir / "train" / "_annotations.coco.json").exists() and (dataset_dir / "valid" / "_annotations.coco.json").exists():
        # Fail-closed zero-real-frame scan on native Roboflow COCO branch as well!
        for sp in ("train", "valid", "test"):
            ann_p = dataset_dir / sp / "_annotations.coco.json"
            if ann_p.exists():
                ann_obj = json.loads(ann_p.read_text(encoding="utf-8"))
                for img_rec in ann_obj.get("images", []):
                    fn = str(img_rec.get("file_name", ""))
                    if FORBIDDEN_REAL_PATTERNS.search(fn):
                        raise RuntimeError(f"FAIL_CLOSED ZERO-REAL-FRAME VIOLATION in {sp} COCO: {fn}")
        meta = {
            "source_format": "roboflow-coco-native",
            "train_sha256": sha256_file(dataset_dir / "train" / "_annotations.coco.json"),
            "valid_sha256": sha256_file(dataset_dir / "valid" / "_annotations.coco.json"),
            "zero_real_frames_verified": True,
        }
        return dataset_dir, meta

    manifest_p = coco_cache_dir / "coco_conversion_manifest.json"
    if (
        max_images_per_split is None
        and manifest_p.exists()
        and (coco_cache_dir / "train" / "_annotations.coco.json").exists()
        and (coco_cache_dir / "valid" / "_annotations.coco.json").exists()
        and (coco_cache_dir / "test" / "_annotations.coco.json").exists()
    ):
        return coco_cache_dir, json.loads(manifest_p.read_text(encoding="utf-8"))

    manifest = convert_yolo_seg_to_roboflow_coco(
        dataset_dir, coco_cache_dir, copy_images=copy_images, max_images_per_split=max_images_per_split
    )
    return coco_cache_dir, manifest


def install_scipy_hungarian_fallback() -> None:
    """Install exact CPU scipy Hungarian matcher fallback for GPU VMs lacking Triton -lcuda."""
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Portable Apache-2.0 RF-DETR-Seg Colab worker (--job-spec / --out-dir)")
    ap.add_argument("--job-spec", type=Path, required=True, help="Path to colab_queue/batchA_c_rfdetr_seg_*.json")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for checkpoints & reports")
    ap.add_argument("--workspace-root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--coco-cache-dir", type=Path, default=None, help="Directory for auto-converted Roboflow COCO dataset")
    ap.add_argument("--copy-images", action="store_true", help="Copy instead of symlink images during COCO conversion")
    ap.add_argument("--convert-only", action="store_true", help="Only convert & validate COCO dataset, do not train")
    ap.add_argument("--dry-run", action="store_true", help="Validate spec, fences, and COCO schema without training")
    ap.add_argument("--dry-run-max-images", type=int, default=None, help="Optional cap per split during quick dry-run")
    args = ap.parse_args()

    spec: dict[str, Any] = json.loads(args.job_spec.read_text(encoding="utf-8"))
    model_family, model_cls_name, imgsz = validate_spec_and_fences(spec)
    job_id = str(spec.get("job_id") or args.job_spec.stem)
    targs: dict[str, Any] = spec.get("train_args", {})

    raw_ds = str(spec["dataset_dir"])
    dataset_dir = resolve_portable_path(raw_ds, args.workspace_root)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset dir not found: {raw_ds} (resolved {dataset_dir})")

    coco_cache_dir = args.coco_cache_dir or (args.workspace_root / "cache_v34" / f"{dataset_dir.name}_roboflow_coco")
    coco_dir, coco_meta = prepare_coco_dataset(
        dataset_dir,
        coco_cache_dir,
        copy_images=args.copy_images,
        max_images_per_split=args.dry_run_max_images if args.dry_run else None,
    )

    epochs = int(targs.get("epochs", 24))
    batch_size = int(targs.get("batch", 4))
    grad_accum = int(targs.get("grad_accum_steps", max(1, 16 // max(1, batch_size))))
    lr = float(targs.get("lr", 1e-4))
    lr_encoder = float(targs.get("lr_encoder", lr * 0.35))
    seed = int(targs.get("seed", 20270101))
    num_workers = int(targs.get("num_workers", 4))

    plan = {
        "schema": "zk0-rfdetr-seg-colab-worker-plan-v1",
        "job_id": job_id,
        "model_family": model_family,
        "rfdetr_class": model_cls_name,
        "license_spdx": "Apache-2.0",
        "real_frames_in_train": 0,
        "resolution": imgsz,
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum,
        "lr": lr,
        "lr_encoder": lr_encoder,
        "seed": seed,
        "coco_manifest": coco_meta,
    }

    if args.dry_run or args.convert_only:
        print(json.dumps({"ok": True, "mode": "convert_only" if args.convert_only else "dry_run", "plan": plan}, indent=2))
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "worker_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    install_scipy_hungarian_fallback()
    import rfdetr

    cls = getattr(rfdetr, model_cls_name)
    t_start = time.perf_counter()
    model = cls(resolution=imgsz)
    model.train(
        dataset_dir=str(coco_dir),
        output_dir=str(args.out_dir),
        resolution=imgsz,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum_steps=grad_accum,
        lr=lr,
        lr_encoder=lr_encoder,
        num_workers=num_workers,
        use_ema=True,
        run_test=False,
        checkpoint_interval=max(1, epochs // 3),
        seed=seed,
        progress_bar=False,
        compact_train_metrics=True,
    )

    summary = {
        "ok": True,
        "job_id": job_id,
        "rfdetr_class": model_cls_name,
        "resolution": imgsz,
        "epochs": epochs,
        "wall_s": round(time.perf_counter() - t_start, 2),
        "checkpoints": sorted(p.name for p in args.out_dir.glob("*.pth")),
        "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
