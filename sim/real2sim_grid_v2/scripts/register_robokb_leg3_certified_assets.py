#!/usr/bin/env python3
"""
Register Desk-SEALED Leg-3 Certified Assets (`V5.3 V-045` and `V5.4 V-048`) in the
canonical local RoboKB System of Record (`robokb-local-mirror-v1`:
`knowledge/tier1_robokb_mirror.sqlite` + `knowledge/robokb_certified_assets_v1.json`).

Standing Governance Fences (20270102-0500 / 20270102-0522 / 20270102-0558):
- Local KB SoR mirror ONLY (`robokb-local-mirror-v1`); ZERO public HF upload.
- One entry per asset (`asset_id` PRIMARY KEY), updated in place on new revisions (DRY).
- Strictly ONLY the 2 Desk-SEALED assets (`V-045`, `V-048`); ZERO unsealed/RECORD_ONLY/dry-run assets.
- Pure CPU/SQLite only, Torque_Enable=[0]*6, zero local workstation path literals in JSON/DB.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SQLITE_PATH = ROOT / "knowledge" / "tier1_robokb_mirror.sqlite"
JSON_PATH = ROOT / "knowledge" / "robokb_certified_assets_v1.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


SEALED_ASSETS: list[dict[str, Any]] = [
    {
        "entry_id": "robokb_leg3_zk0_dataset_v5_3_leg2_seal_v045",
        "asset_id": "zk0_dataset_v5_3_leg2_seal_v045",
        "seal_id": "V-045",
        "seal_date": "2026-12-30",
        "seal_status": "SEALED",
        "repo": "zk0bot/v5-freeze-v2-sealed-20261222",
        "revision": "3d0836210a6ec3e4d5a22c870aa71194fa201a57",
        "path": "v5_3_leg2_seal_20261230/",
        "manifest_file": "v5_3_leg2_seal_20261230/V5_3_LEG2_SEAL_SUMMARY.json",
        "manifest_sha256": "8883f5d94ffd73e40db4ab6307f82f5f3c085df625bc086bb8523b143c133489",
        "license": "cc-by-4.0 (confirmed on HF repo card metadata; internal/restricted custody note: public HF RoboKB publication remains separately gated)",
        "provenance": "1,014/1,030 admitted, 16 excluded no waiver; Leg 2 seal FINAL (Desk FINAL per 20261230-0612; Muse independent read-back 2026-12-30, 10/10 SHA-256 bit-exact)",
        "public_hf_sync_status": "LOCAL_MIRROR_ONLY_PENDING_FOUNDER_RELEASE",
    },
    {
        "entry_id": "robokb_leg3_zk0_dataset_v5_4_native_vga_v048",
        "asset_id": "zk0_dataset_v5_4_native_vga_v048",
        "seal_id": "V-048",
        "seal_date": "2026-12-30",
        "seal_status": "SEALED",
        "repo": "zk0bot/v5-freeze-v2-sealed-20261222",
        "revision": "9ea94c7973ccc859e41aeb64e4335a14fa9274df",
        "path": "v5_4_sealed_20261227/",
        "manifest_file": "v5_4_sealed_20261227/V5_4_UNIFIED_SEAL_MANIFEST_20261227.json",
        "manifest_sha256": "aeafb9021ccee04f2b719780386b2c1fbe06f5de148b7df19aeeea2419140cec",
        "license": "cc-by-4.0 (confirmed on HF repo card metadata; .mp4 media payloads remain local-only custody; public HF RoboKB publication remains separately gated)",
        "provenance": "1,550/1,550 segs (1,396 train + 154 Holdout-22 v2, 100% native >=640x480); manifests on HF, .mp4 payloads local-only custody; DGX read-back 2026-12-27 (report 20261227-1643) + Panel #189 Seat 3 media re-verification 2026-12-30",
        "public_hf_sync_status": "LOCAL_MIRROR_ONLY_PENDING_FOUNDER_RELEASE",
    },
]


def main() -> int:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    conn = sqlite3.connect(str(SQLITE_PATH))
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS kb_certified_assets (
                asset_id TEXT PRIMARY KEY,
                entry_id TEXT NOT NULL UNIQUE,
                seal_id TEXT NOT NULL,
                seal_date TEXT NOT NULL,
                seal_status TEXT NOT NULL,
                repo TEXT NOT NULL,
                revision TEXT NOT NULL,
                path TEXT NOT NULL,
                manifest_file TEXT NOT NULL,
                manifest_sha256 TEXT NOT NULL,
                license TEXT NOT NULL,
                provenance TEXT NOT NULL,
                public_hf_sync_status TEXT NOT NULL,
                updated_utc TEXT NOT NULL
            )
            """
        )
        for a in SEALED_ASSETS:
            assert len(a["manifest_sha256"]) == 64
            assert a["seal_status"] == "SEALED"
            conn.execute(
                """
                INSERT OR REPLACE INTO kb_certified_assets
                (asset_id, entry_id, seal_id, seal_date, seal_status, repo, revision, path,
                 manifest_file, manifest_sha256, license, provenance, public_hf_sync_status, updated_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    a["asset_id"],
                    a["entry_id"],
                    a["seal_id"],
                    a["seal_date"],
                    a["seal_status"],
                    a["repo"],
                    a["revision"],
                    a["path"],
                    a["manifest_file"],
                    a["manifest_sha256"],
                    a["license"],
                    a["provenance"],
                    a["public_hf_sync_status"],
                    now_utc,
                ),
            )
        conn.commit()
    finally:
        conn.close()

    # Read-back verification + latency timing (< 3 ms bar)
    t0 = time.perf_counter()
    ro = sqlite3.connect(f"file:{SQLITE_PATH}?mode=ro", uri=True)
    try:
        rows = ro.execute(
            """
            SELECT entry_id, asset_id, seal_id, seal_date, seal_status, repo, revision,
                   path, manifest_file, manifest_sha256, license, provenance, public_hf_sync_status, updated_utc
            FROM kb_certified_assets ORDER BY seal_id
            """
        ).fetchall()
        n_obj = ro.execute("SELECT count(*) FROM kb_objects").fetchone()[0]
        n_lsn = ro.execute("SELECT count(*) FROM kb_lessons").fetchone()[0]
    finally:
        ro.close()
    read_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    assets_out = []
    for r in rows:
        assets_out.append({
            "entry_id": r[0],
            "asset_id": r[1],
            "seal_id": r[2],
            "seal_date": r[3],
            "seal_status": r[4],
            "repo": r[5],
            "revision": r[6],
            "path": r[7],
            "manifest_file": r[8],
            "manifest_sha256": r[9],
            "license": r[10],
            "provenance": r[11],
            "public_hf_sync_status": r[12],
            "updated_utc": r[13],
        })

    assert len(assets_out) == 2
    assert read_ms < 3.0, f"Read latency {read_ms} ms >= 3.0 ms"

    payload = {
        "schema": "zk0-robokb-certified-assets-sor-v1",
        "mirror_id": "robokb-local-mirror-v1",
        "updated_utc": now_utc,
        "public_hf_sync_status": "LOCAL_MIRROR_ONLY_PENDING_FOUNDER_RELEASE",
        "n_certified_assets": len(assets_out),
        "excluded_non_sealed_assets": [
            "V5.6 v1.1 (NOT A SEAL)",
            "P4 V-047 (RECORD_ONLY)",
            "ep_000000 (dry-run)",
            "STEP-SCALE-5K s1 (unsealed)",
            "3t-ooda-assets (unsealed)",
        ],
        "assets": assets_out,
    }
    JSON_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "status": "REGISTERED_AND_VERIFIED",
        "mirror_id": "robokb-local-mirror-v1",
        "n_certified_assets": len(assets_out),
        "n_objects": n_obj,
        "n_lessons": n_lsn,
        "read_before_plan_ms": read_ms,
        "entry_ids": [a["entry_id"] for a in assets_out],
        "sqlite_sha256": sha256_file(SQLITE_PATH),
        "json_sha256": sha256_file(JSON_PATH),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
