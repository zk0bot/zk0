#!/usr/bin/env python3
"""
Parameterized Offline Training Worker for Grid v3.4 LibreYOLO26m-seg Variants (Colab L4 / Local RTX 3090).
Training only, synthetic data only (0 real frames), zero HF pushes, zero arm motion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("WANDB_MODE", "disabled")

from libreyolo import LibreYOLO


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--init-ckpt", type=Path, required=True)
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr0", type=float, default=0.001)
    ap.add_argument("--seed", type=int, default=20270101)
    ap.add_argument("--eval-interval", type=int, default=4)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    t0 = time.time()
    assert args.init_ckpt.exists(), f"Missing init_ckpt: {args.init_ckpt}"
    ds_yaml = args.dataset_dir / "dataset.yaml"
    assert ds_yaml.exists(), f"Missing dataset.yaml: {ds_yaml}"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Rewrite portable dataset.yaml with resolved local path (for VM relocation)
    local_yaml = args.out_dir / "dataset_resolved.yaml"
    txt = ds_yaml.read_text(encoding="utf-8")
    lines = []
    for ln in txt.splitlines():
        if ln.strip().startswith("path:"):
            lines.append(f"path: {args.dataset_dir.resolve()}")
        else:
            lines.append(ln)
    local_yaml.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[{args.job_id}] START init={args.init_ckpt.name} imgsz={args.imgsz} ep={args.epochs} batch={args.batch} lr0={args.lr0} seed={args.seed}", flush=True)
    model = LibreYOLO(str(args.init_ckpt))
    res = model.train(
        data=str(local_yaml),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        lr0=args.lr0,
        device=args.device,
        seed=args.seed,
        eval_interval=args.eval_interval,
        eval_max_det=48,
        project=str(args.out_dir),
        name="run1",
    )

    best_cands = sorted(args.out_dir.rglob("best*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    last_cands = sorted(args.out_dir.rglob("last*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    best_dst = args.out_dir / "best.pt"
    last_dst = args.out_dir / "last.pt"
    if best_cands and best_cands[0] != best_dst:
        shutil.copy2(best_cands[0], best_dst)
    if last_cands and last_cands[0] != last_dst:
        shutil.copy2(last_cands[0], last_dst)

    summary = {
        "schema": "zk0-colab-ly26-result-v1",
        "job_id": args.job_id,
        "provenance_label": "bench-reported (Colab)",
        "real_frames_in_train": 0,
        "init_ckpt": str(args.init_ckpt.name),
        "init_ckpt_sha256": sha256_file(args.init_ckpt),
        "dataset_dir": str(args.dataset_dir.name),
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        "lr0": args.lr0,
        "seed": args.seed,
        "wall_s": round(time.time() - t0, 1),
        "best_pt_sha256": sha256_file(best_dst) if best_dst.exists() else None,
        "last_pt_sha256": sha256_file(last_dst) if last_dst.exists() else None,
        "train_res": str(res),
    }
    (args.out_dir / "result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{args.job_id}] DONE in {summary['wall_s']}s | best_sha={str(summary['best_pt_sha256'])[:16]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
