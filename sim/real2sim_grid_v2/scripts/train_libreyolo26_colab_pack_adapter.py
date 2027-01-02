#!/usr/bin/env python3
"""
CLI Adapter for `colab_pack_pool.py` -> `train_libreyolo26_colab_worker.py`.

Resolves the launch mismatch caught in `20270102-SUBAGENT-SOTA-110MS-AND-COLAB-PACK-AUDIT.md`:
  - `colab_pack_pool.py` invokes `<worker> --job-spec <spec.json> --out-dir <jdir>`
  - `train_libreyolo26_colab_worker.py` expects `--job-id --init-ckpt --dataset-dir --out-dir
    [--imgsz --epochs --batch --lr0 --seed --eval-interval --device]`.

Supports portable VM relocation (remaps workstation-local init_ckpt/dataset_dir paths via
`--workspace-root` or `--ckpt-dir` if the literal spec path does not exist on the Colab VM)
and `--dry-run` to validate command construction against all `colab_queue/*.json` specs!
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def resolve_portable_path(raw: str, workspace_root: Path, ckpt_fallback_dir: Path | None = None) -> Path:
    p = Path(raw)
    if p.exists():
        return p
    # Relative to workspace_root
    rel = workspace_root / raw
    if rel.exists():
        return rel
    # Portable tail-match for absolute paths relocated onto a Colab VM (e.g. v35_scene2_cluttered_desk_1280.json)
    parts = Path(raw).parts
    for k in range(1, len(parts)):
        cand = workspace_root.joinpath(*parts[k:])
        if cand.exists():
            return cand
    # Portable basename lookup under ckpt_fallback_dir or workspace_root/models
    if ckpt_fallback_dir is not None and (ckpt_fallback_dir / p.name).exists():
        return ckpt_fallback_dir / p.name
    for cand_dir in (workspace_root / "models", workspace_root / "checkpoints", workspace_root / "bundles"):
        if cand_dir.exists():
            hits = list(cand_dir.rglob(p.name))
            if hits:
                return hits[0]
    return rel


def build_worker_cmd(
    spec_path: Path,
    out_dir: Path,
    workspace_root: Path,
    device: str = "0",
    ckpt_fallback_dir: Path | None = None,
) -> list[str]:
    spec: dict[str, Any] = json.loads(spec_path.read_text(encoding="utf-8"))
    targs: dict[str, Any] = spec.get("train_args", {}) if isinstance(spec.get("train_args"), dict) else {}
    job_id = str(spec.get("job_id") or spec_path.stem)
    raw_ckpt = spec.get("init_ckpt") or spec.get("base_weights") or "LibreYOLO26m-seg.pt"
    if "@" in str(raw_ckpt) and not Path(str(raw_ckpt)).exists():
        # Convert HF repo@rev syntax (e.g. LibreYOLO/LibreYOLO26m-seg@ec7536...) to portable .pt filename
        repo_part = str(raw_ckpt).split("@", 1)[0].split("/")[-1]
        raw_ckpt = f"{repo_part}.pt"
    init_ckpt = resolve_portable_path(str(raw_ckpt), workspace_root, ckpt_fallback_dir)
    dataset_dir = resolve_portable_path(str(spec["dataset_dir"]), workspace_root, None)
    worker_py = Path(__file__).resolve().parent / "train_libreyolo26_colab_worker.py"

    def _get(k: str, default: Any) -> Any:
        return spec[k] if k in spec else targs.get(k, default)

    cmd = [
        sys.executable,
        str(worker_py),
        "--job-id", job_id,
        "--init-ckpt", str(init_ckpt),
        "--dataset-dir", str(dataset_dir),
        "--out-dir", str(out_dir),
        "--imgsz", str(int(_get("imgsz", 960))),
        "--epochs", str(int(_get("epochs", 28))),
        "--batch", str(int(_get("batch", 8))),
        "--lr0", str(float(_get("lr0", 0.001))),
        "--seed", str(int(_get("seed", 20270101))),
        "--eval-interval", str(int(_get("eval_interval", 4))),
        "--device", str(_get("device", device)),
    ]
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser(description="Adapter translating --job-spec for train_libreyolo26_colab_worker.py")
    ap.add_argument("--job-spec", type=Path, required=True, help="Path to colab_queue/<job>.json")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for job artifacts")
    ap.add_argument("--workspace-root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--ckpt-dir", type=Path, default=None, help="Optional fallback directory for portable checkpoint lookup")
    ap.add_argument("--device", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    ap.add_argument("--dry-run", action="store_true", help="Print translated command without launching training")
    args = ap.parse_args()

    cmd = build_worker_cmd(args.job_spec, args.out_dir, args.workspace_root, args.device, args.ckpt_dir)
    if args.dry_run:
        print(json.dumps({"ok": True, "spec": str(args.job_spec.name), "cmd": cmd}))
        return 0
    return subprocess.run(cmd, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
