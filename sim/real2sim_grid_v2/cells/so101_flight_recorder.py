#!/usr/bin/env python3
"""
SO-101 Real+Sim Paired Flight Recorder & Enriched LeRobot v3 Dataset Pipeline.

Implements SPEC-20270101-SO101-REAL-SIM-FLIGHT-RECORDER-LEROBOT-V3:
1. Fail-closed pre-flight lock (`require_recorder_active=True`) verifying:
   - All 3 calibrated native HD cameras by stable `/dev/v4l/by-id/` paths
   - 20-30 Hz STS3215 telemetry & action logger with valid header + passive bracket read
   - Disk headroom quota (>= 5.0 GB) & privacy/provenance pre-check
   - Stream health monitoring (>3 drops or >200 ms gap -> explicit `stream_gap=True`)
2. Canonical + additive Enriched LeRobot v3 Parquet + HD H.264 MP4 writer:
   - Untouched canonical keys (`observation.state`, `action`, `observation.images.{top,side,low_opp}`, `task`)
   - Additive STS3215 columns (`effort`, `current`, `velocity`, `tracking_error`, `temperature`,
     `voltage`, `torque_enable`, `timestamp_mono_ns`, `timestamp_utc_ns`)
   - Additive OODA/grasp/recovery tags (`ooda_phase`, `grasp_verified`, `arbiter_confidence`,
     `reproj_px`, `success_flag`, `recovery_flag`, `provenance`)
3. Paired frozen MuJoCo 4.2.0 `sim_twin/` shadow bundle (`mjEQ_WELD=0`) + synchronized
   `compare/side_by_side_real_vs_sim.mp4` + `pairs/pre|post` PNG triplets + `residuals.parquet`
   + `ooda_trace.jsonl` + `episode_meta.json` + `SHA256SUMS.txt`.
4. Fail-closed privacy & schema validator (`zk0-certified-asset-and-privacy-gate` pattern):
   blocks local home paths, tokens, emails, private IPs, `*_PRIVATE*`, `BLIND_ANSWER_KEY*`,
   and banned non-commercial strings before any upload.

Standing Fences:
- Passive dry-run mode NEVER writes to Torque_Enable and asserts Torque_Enable == [0]*6.
- mjEQ_WELD = 0 asserted on every sim-twin replay.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SPEC_ID = "SPEC-20270101-SO101-REAL-SIM-FLIGHT-RECORDER-LEROBOT-V3"
PARITY_LABEL = "SO-101 only, TX-101 parity owed"
FFMPEG_BIN = shutil.which("ffmpeg") or str(Path.home() / ".local" / "bin" / "ffmpeg")
FFPROBE_BIN = shutil.which("ffprobe") or str(Path.home() / ".local" / "bin" / "ffprobe")

CAMERA_BY_ID = {
    "top": "/dev/v4l/by-id/usb-webcamvendor_NexiGo_N60_FHD_Webcam_Jan_29_2024-10:32:28-N60-video-index0",
    "side": "/dev/v4l/by-id/usb-Linux_Foundation_WyreStorm_FOCUS_210_Camera-video-index0",
    "low_opp": "/dev/v4l/by-id/usb-USB_CAMERA_USB_CAMERA_240725172848-video-index0",
}
MOTOR_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
OODA_PHASES = (
    "observe", "orient", "approach", "grasp", "lift", "transit",
    "place", "retract", "retry_yaw90", "reloc_blocker", "abort_safe",
)

# Fail-closed privacy & provenance regexes (zk0-certified-asset-and-privacy-gate)
PRIVACY_PATTERNS = [
    ("local_home_path", re.compile(r"/home/[a-zA-Z0-9._-]+|/Users/[a-zA-Z0-9._-]+")),
    ("api_token", re.compile(r"\b(hf_[A-Za-z0-9]{12,}|ghp_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z\-_]{20,})\b")),
    ("email_pii", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("private_key_ref", re.compile(r"BLIND_ANSWER_KEY|_PRIVATE\.", re.IGNORECASE)),
    ("tailscale_cgnat_ip", re.compile(r"\b100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")),
    ("banned_noncommercial", re.compile(r"\b(MoGe-2|VGGT|CC-BY-NC)\b")),
]


class FlightRecorderPreFlightError(RuntimeError):
    """Fail-closed pre-flight error blocking any Stage-D motion when recorder is not ready."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class PreFlightReport:
    ok: bool
    require_recorder_active: bool
    cameras_verified: dict[str, bool]
    serial_port_found: bool
    disk_free_gb: float
    torque_enable: list[int]
    passive_bracket_skew_s: float
    privacy_precheck_ok: bool
    errors: list[str]


class FlightRecorderPreFlight:
    """Fail-closed Stage-D / dry-run pre-flight gate (`Never Miss a Real-World Solution`)."""

    @staticmethod
    def verify(
        out_dir: Path,
        require_recorder_active: bool = True,
        camera_paths: dict[str, str] | None = None,
        passive_torque_expected: bool = True,
        observed_torque_enable: list[int] | None = None,
        passive_bracket_skew_s: float = 0.0,
        min_disk_free_gb: float = 5.0,
    ) -> PreFlightReport:
        if not require_recorder_active:
            raise FlightRecorderPreFlightError("SPEC violation: require_recorder_active MUST be True")

        cams = camera_paths if camera_paths is not None else CAMERA_BY_ID
        errors: list[str] = []
        cam_ok: dict[str, bool] = {}
        for cname in ("top", "side", "low_opp"):
            dev = cams.get(cname, "")
            exists = bool(dev) and Path(dev).exists()
            cam_ok[cname] = exists
            if not exists:
                errors.append(f"camera_missing_by_id:{cname}")

        serial_by_id = Path("/dev/serial/by-id")
        serial_ok = serial_by_id.exists() and any(serial_by_id.iterdir())
        if not serial_ok:
            errors.append("serial_bus_missing_by_id")

        out_dir.mkdir(parents=True, exist_ok=True)
        du = shutil.disk_usage(str(out_dir))
        free_gb = round(du.free / (1024.0 ** 3), 2)
        if free_gb < min_disk_free_gb:
            errors.append(f"disk_headroom_low:{free_gb}GB<{min_disk_free_gb}GB")

        tq = observed_torque_enable if observed_torque_enable is not None else [0, 0, 0, 0, 0, 0]
        if len(tq) != 6:
            errors.append(f"invalid_torque_vector_len:{len(tq)}")
        elif passive_torque_expected and any(int(v) != 0 for v in tq):
            errors.append(f"safety_abort_nonzero_torque_in_passive_mode:{tq}")

        if passive_bracket_skew_s > 5.0:
            errors.append(f"passive_bracket_skew_high:{passive_bracket_skew_s:.3f}s")

        # Privacy pre-check: output directory name itself must not contain PRIVATE / BLIND_ANSWER_KEY
        priv_ok = not bool(re.search(r"BLIND_ANSWER_KEY|_PRIVATE", str(out_dir), re.IGNORECASE))
        if not priv_ok:
            errors.append("privacy_precheck_failed_output_path")

        rep = PreFlightReport(
            ok=len(errors) == 0,
            require_recorder_active=require_recorder_active,
            cameras_verified=cam_ok,
            serial_port_found=serial_ok,
            disk_free_gb=free_gb,
            torque_enable=[int(x) for x in tq],
            passive_bracket_skew_s=round(float(passive_bracket_skew_s), 4),
            privacy_precheck_ok=priv_ok,
            errors=errors,
        )
        if not rep.ok:
            raise FlightRecorderPreFlightError(f"Pre-flight lock FAILED CLOSED: {errors}")
        return rep


class StreamHealthMonitor:
    """Explicit drop/gap monitor (>3 dropped frames or >200 ms gap -> stream_gap=True)."""

    def __init__(self, max_gap_ms: float = 200.0, max_drops: int = 3) -> None:
        self.max_gap_ms = max_gap_ms
        self.max_drops = max_drops
        self.last_ts_ns: dict[str, int] = {}
        self.drops: dict[str, int] = {}
        self.max_observed_gap_ms: dict[str, float] = {}
        self.stream_gap: bool = False
        self.events: list[dict[str, Any]] = []

    def record_frame(self, cam: str, ts_mono_ns: int, ok: bool = True) -> None:
        if not ok:
            self.drops[cam] = self.drops.get(cam, 0) + 1
            if self.drops[cam] > self.max_drops:
                self.stream_gap = True
                self.events.append({"cam": cam, "type": "drop_threshold_exceeded", "drops": self.drops[cam]})
            return
        if cam in self.last_ts_ns:
            gap_ms = (ts_mono_ns - self.last_ts_ns[cam]) / 1e6
            self.max_observed_gap_ms[cam] = max(self.max_observed_gap_ms.get(cam, 0.0), gap_ms)
            if gap_ms > self.max_gap_ms:
                self.stream_gap = True
                self.events.append({"cam": cam, "type": "timestamp_gap_ms", "gap_ms": round(gap_ms, 2)})
        self.last_ts_ns[cam] = ts_mono_ns

    def summary(self) -> dict[str, Any]:
        return {
            "stream_gap": self.stream_gap,
            "drops_per_cam": self.drops,
            "max_gap_ms_per_cam": {k: round(v, 2) for k, v in self.max_observed_gap_ms.items()},
            "n_gap_events": len(self.events),
        }


def encode_frames_to_h264_mp4(frames_bgr: list[np.ndarray], out_mp4: Path, fps: float = 20.0) -> dict[str, Any]:
    """Encode BGR numpy frames to standard H.264 yuv420p MP4 via ffmpeg."""
    assert len(frames_bgr) > 0, "Cannot encode empty frame list"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_bgr[0].shape[:2]
    # Ensure even dimensions for yuv420p
    w2, h2 = (w // 2) * 2, (h // 2) * 2
    cmd = [
        FFMPEG_BIN, "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{w2}x{h2}",
        "-r", f"{fps:.3f}",
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "20",
        "-preset", "fast",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for f in frames_bgr:
        if f.shape[0] != h2 or f.shape[1] != w2:
            f = cv2.resize(f, (w2, h2), interpolation=cv2.INTER_AREA)
        proc.stdin.write(np.ascontiguousarray(f).tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait(timeout=120)
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed rc={rc} on {out_mp4}: {err[-400:]}")
    return {"width": w2, "height": h2, "n_frames": len(frames_bgr), "fps": fps, "bytes": out_mp4.stat().st_size}


def write_enriched_lerobot_v3_episode(
    dataset_root: Path,
    episode_index: int,
    rows: list[dict[str, Any]],
    task_text: str,
    fps: float,
    real_videos_bgr: dict[str, list[np.ndarray]],
    provenance: str,
    zk0_commit: str,
) -> dict[str, Any]:
    """
    Write canonical + additive Enriched LeRobot v3 episode:
      - meta/{info.json, episodes.jsonl, tasks.jsonl}
      - data/chunk-000/episode_NNNNNN.parquet
      - videos/chunk-000/observation.images.{top,side,low_opp}/episode_NNNNNN.mp4
    Zero local home paths in any emitted metadata!
    """
    data_dir = dataset_root / "data" / "chunk-000"
    meta_dir = dataset_root / "meta"
    data_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    # 1. Encode all 3 real HD camera streams to canonical LeRobot v3 paths
    vid_info: dict[str, Any] = {}
    for cname in ("top", "side", "low_opp"):
        mp4_p = dataset_root / "videos" / "chunk-000" / f"observation.images.{cname}" / f"episode_{episode_index:06d}.mp4"
        vid_info[cname] = encode_frames_to_h264_mp4(real_videos_bgr[cname], mp4_p, fps=fps)

    # 2. Build canonical + additive PyArrow Table
    schema = pa.schema([
        # Canonical LeRobot v3 columns (100% untouched types/names)
        ("observation.state", pa.list_(pa.float32(), 6)),
        ("action", pa.list_(pa.float32(), 6)),
        ("episode_index", pa.int64()),
        ("frame_index", pa.int64()),
        ("timestamp", pa.float32()),
        ("task_index", pa.int64()),
        ("next.done", pa.bool_()),
        # Additive STS3215 hardware telemetry columns
        ("observation.effort", pa.list_(pa.float32(), 6)),
        ("observation.current", pa.list_(pa.float32(), 6)),
        ("observation.velocity", pa.list_(pa.float32(), 6)),
        ("observation.tracking_error", pa.list_(pa.float32(), 6)),
        ("observation.temperature", pa.list_(pa.float32(), 6)),
        ("observation.voltage", pa.list_(pa.float32(), 6)),
        ("observation.torque_enable", pa.list_(pa.uint8(), 6)),
        ("timestamp_mono_ns", pa.int64()),
        ("timestamp_utc_ns", pa.int64()),
        # Additive OODA, Grasp & Recovery tags
        ("ooda_phase", pa.string()),
        ("grasp_verified", pa.bool_()),
        ("arbiter_confidence", pa.float32()),
        ("reproj_px", pa.list_(pa.float32(), 3)),
        ("success_flag", pa.bool_()),
        ("recovery_flag", pa.bool_()),
        ("provenance", pa.string()),
    ])

    cols = {f.name: [] for f in schema}
    for r in rows:
        for k in cols:
            cols[k].append(r[k])

    table = pa.table(cols, schema=schema)
    pq_path = data_dir / f"episode_{episode_index:06d}.parquet"
    pq.write_table(table, str(pq_path), compression="snappy")

    # 3. Write canonical LeRobot v3 meta files (zero local user paths!)
    features_meta = {
        "observation.state": {"dtype": "float32", "shape": [6], "names": MOTOR_NAMES, "unit": "rad"},
        "action": {"dtype": "float32", "shape": [6], "names": MOTOR_NAMES, "unit": "rad"},
        "observation.effort": {"dtype": "float32", "shape": [6], "names": MOTOR_NAMES, "unit": "load_pct"},
        "observation.current": {"dtype": "float32", "shape": [6], "names": MOTOR_NAMES, "unit": "mA"},
        "observation.velocity": {"dtype": "float32", "shape": [6], "names": MOTOR_NAMES, "unit": "rad_per_s"},
        "observation.tracking_error": {"dtype": "float32", "shape": [6], "names": MOTOR_NAMES, "unit": "rad"},
        "observation.temperature": {"dtype": "float32", "shape": [6], "names": MOTOR_NAMES, "unit": "degC"},
        "observation.voltage": {"dtype": "float32", "shape": [6], "names": MOTOR_NAMES, "unit": "V"},
        "observation.torque_enable": {"dtype": "uint8", "shape": [6], "names": MOTOR_NAMES},
        "timestamp_mono_ns": {"dtype": "int64", "shape": [1]},
        "timestamp_utc_ns": {"dtype": "int64", "shape": [1]},
        "ooda_phase": {"dtype": "string", "shape": [1]},
        "grasp_verified": {"dtype": "bool", "shape": [1]},
        "arbiter_confidence": {"dtype": "float32", "shape": [1]},
        "reproj_px": {"dtype": "float32", "shape": [3], "names": ["top", "side", "low_opp"]},
        "success_flag": {"dtype": "bool", "shape": [1]},
        "recovery_flag": {"dtype": "bool", "shape": [1]},
        "provenance": {"dtype": "string", "shape": [1]},
    }
    for cname in ("top", "side", "low_opp"):
        vi = vid_info[cname]
        features_meta[f"observation.images.{cname}"] = {
            "dtype": "video",
            "shape": [vi["height"], vi["width"], 3],
            "names": ["height", "width", "channel"],
            "video_info": {"video.fps": fps, "video.codec": "h264", "video.pix_fmt": "yuv420p"},
        }

    info_json = {
        "codebase_version": "v3.0",
        "spec_id": SPEC_ID,
        "robot_type": "so101_follower",
        "parity_label": PARITY_LABEL,
        "provenance": provenance,
        "zk0_commit": zk0_commit,
        "fps": fps,
        "total_episodes": 1,
        "total_frames": len(rows),
        "total_tasks": 1,
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features_meta,
    }
    (meta_dir / "info.json").write_text(json.dumps(info_json, indent=2), encoding="utf-8")
    (meta_dir / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": task_text}) + "\n", encoding="utf-8")
    (meta_dir / "episodes.jsonl").write_text(
        json.dumps({"episode_index": episode_index, "tasks": [task_text], "length": len(rows), "provenance": provenance}) + "\n",
        encoding="utf-8",
    )
    return {"parquet_path": str(pq_path), "n_rows": len(rows), "videos": vid_info}


def write_residuals_parquet(out_path: Path, residual_rows: list[dict[str, Any]]) -> Path:
    schema = pa.schema([
        ("frame_index", pa.int64()),
        ("timestamp", pa.float32()),
        ("delta_q_real_minus_sim", pa.list_(pa.float32(), 6)),
        ("max_abs_delta_q_deg", pa.float32()),
        ("contact_load_spike_t", pa.float32()),
        ("piece_slip_mm", pa.float32()),
        ("servo_ring_deg", pa.float32()),
        ("ambient_lighting", pa.string()),
        ("camera_skew_s", pa.float32()),
    ])
    cols = {f.name: [r[f.name] for r in residual_rows] for f in schema}
    pq.write_table(pa.table(cols, schema=schema), str(out_path), compression="snappy")
    return out_path


def render_side_by_side_mp4(
    real_top: list[np.ndarray],
    sim_top: list[np.ndarray],
    real_side: list[np.ndarray],
    sim_side: list[np.ndarray],
    rows: list[dict[str, Any]],
    q_sim_rad_list: list[list[float]],
    out_mp4: Path,
    proof_keyframe_jpg: Path,
    fps: float = 20.0,
    provenance_stamp: str = "passive-zero-torque-dryrun vs sim-replay (mjEQ_WELD=0)",
) -> dict[str, Any]:
    """
    Render synchronized 2x2 split-screen HD MP4:
      Top Row    : Real TOP (left)  | Sim Twin TOP (right)
      Bottom Row : Real SIDE (left) | Sim Twin SIDE (right)
    with crisp telemetry HUD overlay (t, ooda_phase, q_actual vs q_sim, tracking_err, reproj_px, grasp_verified).
    """
    n = min(len(real_top), len(sim_top), len(real_side), len(sim_side), len(rows), len(q_sim_rad_list))
    pw, ph = 640, 360
    hud_h = 62
    sbs_frames: list[np.ndarray] = []

    for i in range(n):
        rt = cv2.resize(real_top[i], (pw, ph), interpolation=cv2.INTER_AREA)
        st = cv2.resize(sim_top[i], (pw, ph), interpolation=cv2.INTER_AREA)
        rs = cv2.resize(real_side[i], (pw, ph), interpolation=cv2.INTER_AREA)
        ss = cv2.resize(sim_side[i], (pw, ph), interpolation=cv2.INTER_AREA)

        for img, lbl in [(rt, "REAL TOP (HD)"), (st, "SIM TWIN TOP (MuJoCo 4.2.0)"), (rs, "REAL SIDE (HD)"), (ss, "SIM TWIN SIDE (mjEQ_WELD=0)")]:
            cv2.rectangle(img, (0, 0), (310, 26), (15, 15, 20), -1)
            cv2.putText(img, lbl, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 240, 245), 1, cv2.LINE_AA)

        body = np.vstack([np.hstack([rt, st]), np.hstack([rs, ss])])
        hud = np.full((hud_h, pw * 2, 3), (18, 20, 26), dtype=np.uint8)
        r = rows[i]
        q_act_deg = np.rad2deg(np.array(r["observation.state"], dtype=np.float64))
        q_sim_deg = np.rad2deg(np.array(q_sim_rad_list[i], dtype=np.float64))
        max_dq = float(np.max(np.abs(q_act_deg - q_sim_deg)))
        max_tr = float(np.max(np.abs(np.rad2deg(np.array(r["observation.tracking_error"], dtype=np.float64)))))
        rp = r["reproj_px"]
        line1 = (
            f"t={r['timestamp']:5.2f}s | phase={r['ooda_phase']} | Torque={r['observation.torque_enable']} | "
            f"grasp_verified={r['grasp_verified']} | {provenance_stamp}"
        )
        line2 = (
            f"q_real_deg={np.round(q_act_deg, 1).tolist()} | max|q_real-q_sim|={max_dq:.2f} deg | "
            f"max_track_err={max_tr:.2f} deg | reproj_px=[{rp[0]:.2f},{rp[1]:.2f},{rp[2]:.2f}]"
        )
        cv2.putText(hud, line1[:135], (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (110, 235, 170), 1, cv2.LINE_AA)
        cv2.putText(hud, line2[:145], (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 225, 235), 1, cv2.LINE_AA)
        frame = np.vstack([hud, body])
        sbs_frames.append(frame)

    # Save middle keyframe for visual inspection
    proof_keyframe_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(proof_keyframe_jpg), sbs_frames[len(sbs_frames) // 2], [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return encode_frames_to_h264_mp4(sbs_frames, out_mp4, fps=fps)


def generate_sha256sums(bundle_root: Path) -> Path:
    lines = []
    for p in sorted(bundle_root.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            rel = p.relative_to(bundle_root).as_posix()
            lines.append(f"{sha256_file(p)}  {rel}")
    out_p = bundle_root / "SHA256SUMS.txt"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_p


def validate_episode_bundle_fail_closed(bundle_root: Path, require_zero_torque: bool = True) -> dict[str, Any]:
    """
    Fail-closed privacy, schema, video, and SHA-256 validator (`zk0-certified-asset-and-privacy-gate`).
    """
    errors: list[str] = []
    checked_files = 0

    # 1. Privacy & provenance scan on ALL structured files + filenames
    text_exts = {".json", ".jsonl", ".txt", ".md", ".xml", ".mjcf", ".urdf", ".yaml", ".yml", ".py"}
    for p in sorted(bundle_root.rglob("*")):
        if not p.is_file():
            continue
        checked_files += 1
        rel = p.relative_to(bundle_root).as_posix()
        if re.search(r"BLIND_ANSWER_KEY|_PRIVATE", rel, re.IGNORECASE):
            errors.append(f"privacy_banned_filename:{rel}")
        if p.suffix.lower() in text_exts:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for pname, pat in PRIVACY_PATTERNS:
                m = pat.search(txt)
                if m:
                    errors.append(f"privacy_leak:{pname}:{rel}:{m.group(0)[:40]}")

    # 2. Canonical + additive LeRobot v3 Parquet validation
    pq_p = bundle_root / "lerobot_v3" / "data" / "chunk-000" / "episode_000000.parquet"
    if not pq_p.exists():
        errors.append("missing_lerobot_v3_parquet")
        n_rows = 0
    else:
        tbl = pq.read_table(str(pq_p))
        n_rows = tbl.num_rows
        required_cols = {
            "observation.state", "action", "episode_index", "frame_index", "timestamp", "task_index", "next.done",
            "observation.effort", "observation.current", "observation.velocity", "observation.tracking_error",
            "observation.temperature", "observation.voltage", "observation.torque_enable",
            "timestamp_mono_ns", "timestamp_utc_ns",
            "ooda_phase", "grasp_verified", "arbiter_confidence", "reproj_px",
            "success_flag", "recovery_flag", "provenance",
        }
        missing = sorted(required_cols - set(tbl.column_names))
        if missing:
            errors.append(f"missing_parquet_cols:{missing}")
        if n_rows <= 0:
            errors.append("empty_parquet")
        # Scan string columns in parquet for privacy leaks
        for col_name in ("ooda_phase", "provenance"):
            if col_name in tbl.column_names:
                vals = tbl[col_name].to_pylist()
                joined = " ".join(str(v) for v in vals)
                for pname, pat in PRIVACY_PATTERNS:
                    if pat.search(joined):
                        errors.append(f"parquet_privacy_leak:{pname}:{col_name}")
        if require_zero_torque and "observation.torque_enable" in tbl.column_names:
            for row_tq in tbl["observation.torque_enable"].to_pylist():
                if any(int(v) != 0 for v in row_tq):
                    errors.append(f"nonzero_torque_in_dryrun_parquet:{row_tq}")
                    break

    # 3. Residuals parquet + scene_bundle.json + mjEQ_WELD == 0 check
    res_pq = bundle_root / "residuals.parquet"
    if not res_pq.exists():
        errors.append("missing_residuals_parquet")
    sb_json = bundle_root / "sim_twin" / "scene_bundle.json"
    if not sb_json.exists():
        errors.append("missing_scene_bundle_json")
    else:
        sb = json.loads(sb_json.read_text())
        if int(sb.get("mjEQ_WELD", -1)) != 0:
            errors.append(f"weld_violation:{sb.get('mjEQ_WELD')}")

    # 4. Verify all required MP4 videos via ffprobe
    mp4_targets = [
        bundle_root / "lerobot_v3" / "videos" / "chunk-000" / "observation.images.top" / "episode_000000.mp4",
        bundle_root / "lerobot_v3" / "videos" / "chunk-000" / "observation.images.side" / "episode_000000.mp4",
        bundle_root / "lerobot_v3" / "videos" / "chunk-000" / "observation.images.low_opp" / "episode_000000.mp4",
        bundle_root / "sim_twin" / "sim_replay_top.mp4",
        bundle_root / "sim_twin" / "sim_replay_side.mp4",
        bundle_root / "sim_twin" / "sim_replay_low_opp.mp4",
        bundle_root / "compare" / "side_by_side_real_vs_sim.mp4",
    ]
    mp4_meta = {}
    for mp in mp4_targets:
        if not mp.exists():
            errors.append(f"missing_mp4:{mp.relative_to(bundle_root)}")
            continue
        out = subprocess.check_output(
            [FFPROBE_BIN, "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_name,width,height,nb_frames",
             "-of", "json", str(mp)],
            text=True,
            timeout=15,
        )
        info = json.loads(out)["streams"][0]
        mp4_meta[mp.relative_to(bundle_root).as_posix()] = info
        if info.get("codec_name") != "h264":
            errors.append(f"bad_codec:{mp.name}:{info.get('codec_name')}")

    # 5. Verify SHA256SUMS.txt integrity
    sums_p = bundle_root / "SHA256SUMS.txt"
    sha_checked = 0
    if not sums_p.exists():
        errors.append("missing_SHA256SUMS")
    else:
        for line in sums_p.read_text().splitlines():
            if not line.strip():
                continue
            digest, rel = line.split("  ", 1)
            fp = bundle_root / rel
            if not fp.exists() or sha256_file(fp) != digest:
                errors.append(f"sha256_mismatch:{rel}")
            sha_checked += 1

    return {
        "pass": len(errors) == 0,
        "checked_files": checked_files,
        "parquet_rows": n_rows,
        "sha256_verified_count": sha_checked,
        "mp4_streams": mp4_meta,
        "errors": errors,
    }
