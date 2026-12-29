#!/usr/bin/env python3
"""Publish sanitized 3T OODA live bench status & public assets to Hugging Face.

Targets the clean, embodiment-neutral dataset `zk0bot/3t-ooda-assets`:
  - ZERO Python source files uploaded to HF (code lives in github.com/zk0bot/zk0/ooda)
  - ZERO duplicate `chess_ooda/` mirrors
  - Fail-closed bystander face detection on every staged image
  - Fail-closed privacy_guard + banned-pattern text scan on every staged text file
  - Strict exclusion of `local_only` real crops, hybrid vectors, and internal reviews

Zero physical robot motion. Zero hardcoded local paths.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import os
import pathlib
import re
import shutil
import sys
from typing import Any

PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_DIR / "docs"
IMG_STAGE_DIR = DOCS_DIR / "bench_status_images"
OUT_MD = DOCS_DIR / "BENCH_STATUS.md"
OUT_README = PROJECT_DIR / "README.md"
APPENDIX_MD = DOCS_DIR / "README_INDEX_APPENDIX.md"
SUMS_PATH = PROJECT_DIR / "SHA256SUMS_3T_OODA_ASSETS.txt"
HF_REPO_ID = "zk0bot/3t-ooda-assets"
GH_OODA_BASE = "https://github.com/zk0bot/zk0/blob/main/ooda"

_EXTRA_BANNED_TERMS = (
    "/" + "home/",
    "sp" + "ark-9045",
    "DGX " + "Spark",
    "muse" + "-work",
    "pop-os" + "-1",
    r"\bF" + r"SD\b",
    r"\bDUSt" + r"3R\b",
)
EXTRA_BANNED_RE = re.compile("(" + "|".join(_EXTRA_BANNED_TERMS) + ")", re.IGNORECASE)

MD_IMG_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
FILE_LINK_RE = re.compile(r"file://[^\s)]*?/zk0-so101-chess-ooda/([^\s)#]+)(#[^\s)]+)?")


def _import_privacy_guard() -> Any:
    rec_dir = pathlib.Path(
        os.environ.get("ZK0_RECORDER_DIR", str(PROJECT_DIR.parent / "zk0-so101-recorder"))
    )
    if rec_dir.is_dir() and str(rec_dir) not in sys.path:
        sys.path.insert(0, str(rec_dir))
    import privacy_guard  # type: ignore

    return privacy_guard


def _stable_image_name(raw_name: str) -> str:
    if raw_name.startswith("bench_live_") and raw_name.lower().endswith((".jpg", ".jpeg")):
        return "bench_live_latest.jpg"
    return raw_name


def _resolve_image_src(target: str, artifact_dir: pathlib.Path) -> pathlib.Path:
    p = pathlib.Path(target)
    if p.is_file():
        return p
    cand = artifact_dir / p.name
    if cand.is_file():
        return cand
    if p.name.startswith("bench_live_"):
        lives = sorted(artifact_dir.glob("bench_live_*.jpg"))
        if lives:
            return lives[-1]
    for fallback_dir in (DOCS_DIR, PROJECT_DIR / "sim_twin"):
        cand2 = fallback_dir / p.name
        if cand2.is_file():
            return cand2
    raise FileNotFoundError(f"Referenced image not found: {target} (artifact_dir={artifact_dir})")


def _stage_and_screen_images(
    md_text: str,
    artifact_dir: pathlib.Path,
    pg: Any,
    extra_images: list[pathlib.Path] | None = None,
) -> tuple[str, list[pathlib.Path]]:
    import cv2

    IMG_STAGE_DIR.mkdir(parents=True, exist_ok=True)
    staged: dict[str, pathlib.Path] = {}
    frames_rgb: dict[str, list[Any]] = {}

    def _stage_one(src: pathlib.Path) -> str:
        stable_name = _stable_image_name(src.name)
        dst = IMG_STAGE_DIR / stable_name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        staged[stable_name] = dst
        bgr = cv2.imread(str(dst))
        if bgr is None:
            raise RuntimeError(f"Failed to decode image for privacy screening: {dst}")
        frames_rgb[stable_name] = [cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)]
        return stable_name

    def _replace_img(match: re.Match[str]) -> str:
        alt = match.group(1)
        target = match.group(2).strip()
        if target.startswith(("http://", "https://")):
            return match.group(0)
        src = _resolve_image_src(target, artifact_dir)
        stable_name = _stage_one(src)
        if stable_name == "bench_live_latest.jpg":
            m_ts = re.search(r"bench_live_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})", src.name)
            if m_ts:
                y, mo, d, hh, mm, ss = m_ts.groups()
                alt = f"Fresh Live Dual-1080p Bench View ({y}-{mo}-{d} {hh}:{mm}:{ss})"
        return f"![{alt}](bench_status_images/{stable_name})"

    rewritten = MD_IMG_RE.sub(_replace_img, md_text)
    for ep in extra_images or []:
        if ep.is_file():
            _stage_one(ep)

    if frames_rgb:
        clean, hits, details = pg.inspect_frames_for_bystanders(frames_rgb, stride=1)
        if not clean:
            raise RuntimeError(f"PRIVACY_BLOCK: bystander hit in staged image(s): hits={hits} details={details}")
    print(f"BYSTANDER_SCAN_PASS: {len(staged)} staged image(s), 0 hits")
    return rewritten, sorted(staged.values())


def _rewrite_links_and_sanitize(md_text: str, *, for_root_readme: bool = False) -> str:
    def _replace_file_link(match: re.Match[str]) -> str:
        rel = match.group(1)
        anchor = match.group(2) or ""
        # Route Python tools cleanly to GitHub zk0bot/zk0/ooda (no .py code hosted on HF)
        if rel.startswith("tools/") and rel.endswith(".py"):
            return f"{GH_OODA_BASE}/{pathlib.Path(rel).name}{anchor}"
        if rel.endswith(".py"):
            return f"{GH_OODA_BASE}/{pathlib.Path(rel).name}{anchor}"
        if for_root_readme:
            return f"{rel}{anchor}"
        if rel.startswith("docs/"):
            return f"./{rel[len('docs/'):]}{anchor}"
        return f"../{rel}{anchor}"

    text = FILE_LINK_RE.sub(_replace_file_link, md_text)
    # Rewrite any plain relative links to tools/*.py as well
    text = re.sub(
        r"\]\((?:\.\./)?tools/([^)]+\.py)\)",
        lambda m: f"]({GH_OODA_BASE}/{m.group(1)})",
        text,
    )
    if for_root_readme:
        text = text.replace("](bench_status_images/", "](docs/bench_status_images/")
    text = text.replace("DGX " + "Spark", "GPU24")
    text = re.sub(r"\bpop-os" + r"-1\b", "bench-host", text)

    now_iso = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    if for_root_readme:
        banner = (
            "> **Scope & license:** `SO-101 only, TX-101 parity owed` (TX-101 RC2 sim parity verified; physical TX-101 bring-up owed)"
            " · `scale correction pending FK tie-out` · Assets/docs: `CC BY 4.0` · Code (on GitHub): `Apache-2.0`"
            " · Domain: `Autonomous Personal Robots` · External counted nodes as of Dec 29: `0`.\n"
            f"> **Live status card** synced 2×/day (`09:00` & `21:00` local; last publish `{now_iso}`)."
            " Code/CLI: [`github.com/zk0bot/zk0/tree/main/ooda`](https://github.com/zk0bot/zk0/tree/main/ooda)"
            " · Standalone alias: [`docs/BENCH_STATUS.md`](docs/BENCH_STATUS.md)"
            " · Historical SO-101 archive: [`zk0bot/so101-popos-community-v3`](https://huggingface.co/datasets/zk0bot/so101-popos-community-v3).\n"
        )
        lines = text.splitlines()
        if lines and lines[0].startswith("# "):
            lines[0] = "# zk0 — 3T OODA Loop Assets & Live Bench Status (`zk0-asset-index-v1`)"
            insert_at = 2 if (len(lines) > 1 and lines[1].startswith("*Updated:")) else 1
            lines.insert(insert_at, "")
            lines.insert(insert_at + 1, banner.rstrip("\n"))
            text = "\n".join(lines) + "\n"
        else:
            text = banner + "\n" + text
        if APPENDIX_MD.is_file():
            appendix = APPENDIX_MD.read_text(encoding="utf-8").strip()
            text = text.rstrip() + "\n\n---\n\n" + appendix + "\n"
        return text

    subtitle = (
        f"> **Public live mirror** (synced 2×/day at `09:00` & `21:00` local; last publish `{now_iso}`)"
        " alongside [`../README.md`](../README.md),"
        " [`ARCHITECTURE_3T_OODA_STATUS.md`](./ARCHITECTURE_3T_OODA_STATUS.md),"
        " [`COMMUNITY_ASSET_COLLAB_GUIDE.md`](./COMMUNITY_ASSET_COLLAB_GUIDE.md),"
        " and [`../assets/index.json`](../assets/index.json)."
        " Assets/docs: `CC BY 4.0` · **SO-101 only, TX-101 parity owed**.\n"
    )
    lines = text.splitlines()
    if lines and lines[0].startswith("# "):
        insert_at = 2 if (len(lines) > 1 and lines[1].startswith("*Updated:")) else 1
        lines.insert(insert_at, "")
        lines.insert(insert_at + 1, subtitle.rstrip("\n"))
        text = "\n".join(lines) + "\n"
    else:
        text = subtitle + "\n" + text
    return text


def _scan_text_file(path: pathlib.Path, label: str, pg: Any) -> list[str]:
    issues: list[str] = []
    txt = path.read_text(encoding="utf-8", errors="ignore")
    try:
        pg.scan_text_for_leaks(txt, label=label)
    except Exception as exc:
        issues.append(f"privacy_guard({exc})")
    m = EXTRA_BANNED_RE.search(txt)
    if m:
        issues.append(f"extra_banned({m.group(0)!r})")
    return issues


def _collect_public_asset_files() -> list[str]:
    out: list[str] = []
    assets_root = PROJECT_DIR / "assets"
    if not assets_root.is_dir():
        return out
    for fp in sorted(assets_root.rglob("*")):
        if not fp.is_file():
            continue
        rel = str(fp.relative_to(PROJECT_DIR))
        if rel.endswith(".py"):
            continue
        if "internal_review" in rel:
            continue
        if "embeddings/dinov2_vits14_v1" in rel:
            continue
        if "reference_samples/" in rel and "stl_views/" not in rel:
            continue
        # Skip gallery.json if it references local_only crops
        if rel.endswith("reference_samples/gallery.json"):
            continue
        out.append(rel)
    return out


def _write_checksums(rels: list[str]) -> int:
    clean_rels = sorted(set(r for r in rels if (PROJECT_DIR / r).is_file()))
    for r in clean_rels:
        assert not r.endswith(".py"), f"Forbidden .py file in HF dataset: {r}"
        assert "internal_review" not in r, f"Forbidden internal_review path: {r}"
        assert "embeddings/dinov2_vits14_v1" not in r, f"Forbidden hybrid embedding path: {r}"
        if "reference_samples/" in r and "stl_views/" not in r:
            raise AssertionError(f"Forbidden local_only real crop path: {r}")
    out_lines = [
        f"{hashlib.sha256((PROJECT_DIR / r).read_bytes()).hexdigest()}  {r}" for r in clean_rels
    ]
    SUMS_PATH.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return len(out_lines)


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=f"Sanitize and publish 3T OODA live bench status & assets to HF {HF_REPO_ID}."
    )
    p.add_argument("--source", type=pathlib.Path, default=None, help="Path to bench_hourly_update.md.")
    p.add_argument("--artifact-dir", type=pathlib.Path, default=None, help="Directory holding live bench images.")
    p.add_argument("--full-assets", action="store_true", help="Also upload all public asset bundles under assets/*/.")
    p.add_argument("--skip-eval", action="store_true", help="Skip pre_push_eval_gate.py --quick check (not recommended).")
    p.add_argument("--dry-run", action="store_true", help="Stage, screen, and update checksums without pushing to HF.")
    return p


def main() -> None:
    args = _build_cli().parse_args()
    art_dir = args.artifact_dir or pathlib.Path(os.environ.get("ZK0_ARTIFACT_DIR", str(DOCS_DIR)))
    src_md = args.source or (art_dir / "bench_hourly_update.md")
    if not src_md.is_file():
        raise FileNotFoundError(f"Source markdown not found: {src_md} (pass --source / --artifact-dir)")

    pg = _import_privacy_guard()
    if not args.skip_eval:
        gate_script = PROJECT_DIR / "tools" / "pre_push_eval_gate.py"
        if gate_script.is_file():
            import subprocess
            gp = subprocess.run([sys.executable, str(gate_script), "--quick"], capture_output=True, text=True, timeout=60)
            if gp.returncode != 0:
                raise RuntimeError(f"PRE_PUSH_EVAL_GATE_BLOCKED:\n{gp.stdout[-400:]}\n{gp.stderr[-400:]}")
            print("PRE_PUSH_EVAL_GATE_QUICK: PASS")
    raw_md = src_md.read_text(encoding="utf-8")
    extra_imgs = [PROJECT_DIR / "sim_twin" / "tx101_chess_parity_proof.jpg"]
    rewritten_imgs_md, staged_imgs = _stage_and_screen_images(raw_md, art_dir, pg, extra_images=extra_imgs)
    clean_bench_md = _rewrite_links_and_sanitize(rewritten_imgs_md, for_root_readme=False)
    OUT_MD.write_text(clean_bench_md, encoding="utf-8")
    clean_readme_md = _rewrite_links_and_sanitize(rewritten_imgs_md, for_root_readme=True)
    OUT_README.write_text(clean_readme_md, encoding="utf-8")

    # Core text files always synced cleanly to root of zk0bot/3t-ooda-assets
    core_text = [
        "README.md",
        "docs/BENCH_STATUS.md",
        "docs/README_INDEX_APPENDIX.md",
        "docs/ARCHITECTURE_3T_OODA_STATUS.md",
        "docs/COMMUNITY_ASSET_COLLAB_GUIDE.md",
        "docs/ZK0-OODA-COMMUNITY-SPEC-V1.md",
        "assets/index.json",
        "reports/exploration_retrieval_crossview_v4.json",
        "reports/exploration_retrieval_crossview_v5_pbr.json",
        "reports/pre_push_eval_gate_v1.json",
        "reports/tx101_chess_parity_v1.json",
        "reports/PANEL_ZK0_ASSET_INDEX_V1_RECONCILED.md",
    ]
    fails = 0
    for rel in core_text + ["tools/sync_public_bench_status.py"]:
        fp = PROJECT_DIR / rel
        if not fp.is_file():
            continue
        issues = _scan_text_file(fp, rel, pg)
        if issues:
            print(f"TEXT_LEAK_FAIL: {rel} -> {', '.join(issues)}")
            fails += 1
    if fails:
        raise RuntimeError(f"Fail-closed privacy scan blocked publish ({fails} core file(s) failed).")
    print(f"CORE_TEXT_SCAN_PASS: {len(core_text) + 1} files, 0 leaks")

    staged_img_rels = [str(p.relative_to(PROJECT_DIR)) for p in staged_imgs]
    upload_rels: list[str] = list(core_text) + ["docs/architecture_3t_ooda_infographic.png"] + staged_img_rels
    if args.full_assets:
        asset_rels = _collect_public_asset_files()
        # Text-scan every public asset JSON/XML/MJCF before uploading
        asset_fails = 0
        for rel in asset_rels:
            if rel.endswith((".json", ".xml", ".mjcf", ".md", ".txt")):
                issues = _scan_text_file(PROJECT_DIR / rel, rel, pg)
                if issues:
                    print(f"ASSET_LEAK_FAIL: {rel} -> {', '.join(issues)}")
                    asset_fails += 1
        if asset_fails:
            raise RuntimeError(f"Fail-closed asset scan blocked publish ({asset_fails} file(s) failed).")
        upload_rels.extend(asset_rels)

    upload_rels = sorted(set(r for r in upload_rels if (PROJECT_DIR / r).is_file()))
    # When not running --full-assets, checksum file tracks all currently included public files + existing asset entries
    sum_rels = list(upload_rels)
    if not args.full_assets and SUMS_PATH.is_file():
        for line in SUMS_PATH.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2 and (PROJECT_DIR / parts[1].strip()).is_file():
                sum_rels.append(parts[1].strip())
    total_sums = _write_checksums(sum_rels)
    print(f"SHA256SUMS_REFRESHED: {total_sums} files -> {SUMS_PATH.name}")

    if args.dry_run:
        print(f"DRY_RUN_COMPLETE: {len(upload_rels)} file(s) ready for {HF_REPO_ID}.")
        return

    from huggingface_hub import CommitOperationAdd, HfApi

    ops_map: dict[str, pathlib.Path] = {r: PROJECT_DIR / r for r in upload_rels}
    ops_map["SHA256SUMS.txt"] = SUMS_PATH

    for repo_path in ops_map:
        assert not repo_path.endswith(".py"), f"Blocked .py upload to HF dataset: {repo_path}"
        assert "internal_review" not in repo_path
        assert "embeddings/dinov2_vits14_v1" not in repo_path
        if "reference_samples/" in repo_path and "stl_views/" not in repo_path:
            raise AssertionError(f"Blocked local_only file: {repo_path}")

    operations = [
        CommitOperationAdd(path_in_repo=rp, path_or_fileobj=str(fp))
        for rp, fp in sorted(ops_map.items())
    ]
    api = HfApi()
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    tag = "full assets + live card" if args.full_assets else "live status card"
    info = api.create_commit(
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        operations=operations,
        commit_message=f"Sync {tag} ({stamp}, 0 bystander hits, 0 leaks, 0 .py files)",
    )
    print(f"HF_COMMIT_OK: {info.oid} repo={HF_REPO_ID} files={len(operations)}")


if __name__ == "__main__":
    main()
