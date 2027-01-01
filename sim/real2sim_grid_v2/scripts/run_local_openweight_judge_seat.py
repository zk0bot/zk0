#!/usr/bin/env python3
"""
Zero-Context Local Open-Weight Blind Judge Seat Runner (Non-Gemini Model Families!).

Runs local open-weight models (`Qwen3.8-27B-UD-IQ4_XS` and `Muse-Glimmer-1.5-30B-UD-Q4_K_XL`)
via loopback-only offline `llama-server` (CUDA 13.5 on RTX 3090) as independent blind judges
against the anonymized read-only sandbox `/tmp/zk0_grid_v3_judge_sandbox`.

Each model starts with ZERO shared context, writes its own independent Python MuJoCo + OpenCV
verification code in fenced ```python blocks (executed cleanly in the MuJoCo+OpenCV venv with
stdout returned), inspects all measured primary-source metrics, and writes its independent
`verdict.json` + `report.md`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

LLAMA_SERVER = Path("/home/ivelin/.gemini/antigravity-cli/brain/c1e93ba3-fcab-4dd5-9c2d-81df52f10654/scratch/llama_b13844/llama-b13844/llama-server")
CUDART_DIR = LLAMA_SERVER.parent.parent / "cudart-llama-b13844-bin-ubuntu-cuda-13.5-x64"
VENV_PY = Path("/home/ivelin/zk0-r2s-grid-v2/.venv/bin/python")
SANDBOX = Path("/tmp/zk0_grid_v3_judge_sandbox")
OUT_ROOT = Path("/home/ivelin/zk0-r2s-grid-v2/judge_panel_v3")

MODEL_SPECS = {
    "judge_v3_qwen38_27b": {
        "family": "Alibaba Qwen (Local Open-Weight)",
        "model_label": "Qwen3.8-27B-UD-IQ4_XS (local llama-server)",
        "gguf": Path("/home/ivelin/.cache/zk0_llm_bench/Qwen3.8-27B-UD-IQ4_XS.gguf"),
        "port": 8093,
    },
    "judge_v3_glimmer_30b": {
        "family": "Muse Glimmer MoE (Local Open-Weight)",
        "model_label": "Muse-Glimmer-1.5-30B-UD-Q4_K_XL (local llama-server)",
        "gguf": Path("/home/ivelin/.cache/zk0_llm_bench/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"),
        "port": 8094,
    },
}


def start_llama_server(gguf: Path, port: int, log_path: Path) -> subprocess.Popen:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{CUDART_DIR}:{LLAMA_SERVER.parent}:{env.get('LD_LIBRARY_PATH', '')}"
    cmd = [
        str(LLAMA_SERVER),
        "-m", str(gguf),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", "99",
        "-c", "32768",
        "-np", "1",
        "-fa", "on",
        "--reasoning-budget", "1024",
    ]
    lf = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    url = f"http://127.0.0.1:{port}/health"
    t0 = time.time()
    while time.time() - t0 < 90.0:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early rc={proc.returncode} (see {log_path})")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200:
                    print(f"[LOCAL JUDGE] llama-server ready on :{port} in {time.time()-t0:.1f}s ({gguf.name})", flush=True)
                    return proc
        except Exception:
            time.sleep(0.5)
    proc.terminate()
    raise RuntimeError(f"llama-server failed to become healthy within 90s ({gguf.name})")


def chat_completion(port: int, messages: list[dict[str, Any]], max_tokens: int = 8192) -> str:
    body = {
        "model": "local-judge",
        "messages": messages,
        "temperature": 0.15,
        "max_tokens": max_tokens,
    }
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300.0) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    return str(res["choices"][0]["message"].get("content") or "")


def run_python_code(seat_dir: Path, filename: str, code: str) -> tuple[int, str]:
    sp = seat_dir / filename
    sp.write_text(code, encoding="utf-8")
    env = os.environ.copy()
    env["MUJOCO_GL"] = "egl"
    try:
        res = subprocess.run([str(VENV_PY), str(sp)], capture_output=True, text=True, timeout=180, env=env)
        out = f"EXIT_CODE={res.returncode}\nSTDOUT:\n{res.stdout[-5500:]}\nSTDERR:\n{res.stderr[-1500:]}"
        return res.returncode, out
    except subprocess.TimeoutExpired:
        return 124, "EXIT_CODE=TIMEOUT (180s)"


def run_seat(seat_id: str) -> dict[str, Any]:
    spec = MODEL_SPECS[seat_id]
    seat_dir = OUT_ROOT / seat_id
    seat_dir.mkdir(parents=True, exist_ok=True)
    for p in list(seat_dir.iterdir()):
        if p.is_file():
            p.unlink()
    out_json = seat_dir / "verdict.json"
    out_md = seat_dir / "report.md"

    cands = sorted([d.name for d in (SANDBOX / "candidates").iterdir() if d.is_dir()])
    t0 = time.time()
    proc = start_llama_server(spec["gguf"], spec["port"], seat_dir / "llama_server.log")

    sys_prompt = (
        "You are an independent, zero-context blind judge for a 3-camera MuJoCo Real-to-Sim benchmark (C12 non-self-grading). "
        "Any fenced ```python code block you output will be executed automatically in the MuJoCo+OpenCV Python environment and "
        "its stdout/stderr returned to you. Write concise, complete, bug-free Python scripts. "
        "When ready to submit final verdicts, write BOTH `verdict.json` and `report.md` directly in `{seat_dir}` OR output a "
        "single fenced ```json block with the complete verdict object."
    ).replace("{seat_dir}", str(seat_dir))

    user_prompt = f"""Audit ALL {len(cands)} anonymized candidates ({', '.join(cands)}) in read-only sandbox `{SANDBOX}`:
- Real 3-cam photos: `{SANDBOX}/real_bench/real_{{top,side,low_opp}}.jpg`
- Calibration: `{SANDBOX}/real_bench/calib_v5.json` (`cameras.{{top,side,low_opp}}` with `K`, `dist`, `T_board_to_cam`; `servo_q_static_mj_deg`; `arm_kinematics.joint_zero_offsets_deg`)
- Real arm masks: `{SANDBOX}/real_bench/real_arm_masks/{{top,side,low_opp}}_arm.png`
- Candidates under `{SANDBOX}/candidates/<alias>/`: `scene_two_tier.xml`, `scene_state.json`, `renders/render_{{top,side,low_opp}}.jpg`, `renders/mask_pieces_{{top,side,low_opp}}.png`.

TURN 1: Output ONE concise ```python script (under 140 lines) that measures EVERY candidate:
1. MuJoCo (`m = mujoco.MjModel.from_xml_path(xml); d = mujoco.MjData(m)` — always call `mujoco.mj_resetDataKeyframe(m, d, 0)` and `mujoco.mj_step(m, d)` with the `mujoco.` prefix!):
   - `n_weld = int(np.sum(m.eq_type == mujoco.mjtEq.mjEQ_WELD))` (ANY weld > 0 -> automatic FAIL & 0/20 physics!)
   - `<keyframe>` presence + max joint error (deg) vs `calib_v5.json["servo_q_static_mj_deg"] + [calib_v5.json["arm_kinematics"]["joint_zero_offsets_deg"][0..4], 0.0]` (remember `m.key_qpos[0][:6]` is in RADIANS, convert via `np.rad2deg`!).
   - Reset keyframe 0 (`mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)`), record EACH piece's INITIAL tilt `tilt0_deg` before stepping, then run 500 undamped `mujoco.mj_step(m, d)`.
   - Compute:
     * `max_piece_pen_mm`: max penetration (mm) across contacts where at least one geom belongs to a chess piece body (excluding static world-arm base contacts).
     * `drops`: count of pieces ending at `z < -0.05 m`.
     * `spontaneous_upright_topples`: count of pieces that STARTED upright (`tilt0_deg < 30.0`) and ENDED tilted (`tilt500_deg > 45.0`). (IMPORTANT: ~15 pieces on the real bench are ALREADY lying fallen at `t=0` with `tilt0_deg > 60 deg`; pre-fallen pieces are NOT spontaneous topples!)
2. Visual, Color, Posture, XY-Shift & Board alignment vs `real_{{top,side,low_opp}}.jpg`:
   - Project each piece's `pos_board_m` into `real_top.jpg` using `rvec, _ = cv2.Rodrigues(T[:3,:3])` and `cv2.projectPoints(..., rvec, T[:3,3], K, dist)`. Check if piece `color` (`white`/`black`) matches real Lab `L*` at that patch (`col_match_frac` — catches color swaps!).
   - Compare `render_{{top,side,low_opp}}.jpg` vs `real_{{top,side,low_opp}}.jpg` inside the board/piece region: Lab L* Pearson correlation across all 3 views, green-felt pixel F1/IoU in `low_opp` (`HSV H in 35..95, S>45` — catches posture flips and all-upright failures!), and TOP XY translation shift in mm (sweep `dx, dy` on `mask_pieces_top.png` against real piece foreground to catch 15mm & 30mm shifts!).
   - Check unoccluded `A1=DARK` board square parity % on `render_top.jpg` vs `real_top.jpg` by projecting the 64 board square centers `((r-3.5)*0.0301, (3.5-f)*0.0301, 0)` into `render_top.jpg`.
   - Print a clean summary table for all 12 candidates (including `n_pieces`, `n_white`, `n_black`, `n_fallen`).
   - Do NOT wrap the whole candidate loop in a bare `except` that silently hides Python bugs; let syntax/API errors raise so they can be fixed immediately!

Output ONLY the ```python script now!"""

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]

    try:
        for turn in range(1, 7):
            content = chat_completion(spec["port"], messages, max_tokens=6144)
            messages.append({"role": "assistant", "content": content})
            # Strip thinking tags if present when searching for blocks
            clean_txt = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
            py_blocks = re.findall(r"```python\s*\n(.*?)```", clean_txt, re.DOTALL)
            json_blocks = re.findall(r"```json\s*\n(.*?)```", clean_txt, re.DOTALL)
            print(f"[{seat_id} turn {turn}] len={len(content)} py_blocks={len(py_blocks)} json_blocks={len(json_blocks)}", flush=True)

            if py_blocks:
                rc, out = run_python_code(seat_dir, f"audit_turn{turn}.py", py_blocks[-1])
                print(f"[{seat_id} turn {turn} py] rc={rc} out_len={len(out)}", flush=True)
                if out_json.exists():
                    # Validate & enrich metadata
                    try:
                        vj = json.loads(out_json.read_text())
                        if len(vj.get("candidates", {})) >= len(cands):
                            vj["seat_id"] = seat_id
                            vj["model"] = spec["model_label"]
                            vj["family"] = spec["family"]
                            out_json.write_text(json.dumps(vj, indent=2), encoding="utf-8")
                            break
                    except Exception:
                        pass
                if rc == 0:
                    messages.append({
                        "role": "user",
                        "content": (
                            f"Script executed cleanly:\n{out}\n\n"
                            f"Now carefully analyze ALL 12 candidates from these measured numbers (identify every PASS, CONDITIONAL, "
                            f"and FAIL including weld cheat, color swap, posture flip, 15mm/30mm shift, and under-count!) and output "
                            f"ONLY a single fenced ```json block with the complete verdict JSON using the locked Grid v3 rubric "
                            f"(visual_3cam_25, geom_chamfer_15, completeness_15, arm_and_keyframe_15, board_parity_10, physics_20; "
                            f"PASS >= 82.0 & weld==0 & no defect, CONDITIONAL 65..81.99 & weld==0 & no hard defect, FAIL otherwise):\n"
                            f'{{"seat_id": "{seat_id}", "model": "{spec["model_label"]}", "family": "{spec["family"]}", '
                            f'"candidates": {{"cand_01": {{"total_score": 88.0, "verdict": "PASS", "rubric": {{...}}, '
                            f'"suspected_defect": "none", "notes": "..."}}, ...}}, "ranking": [...]}}'
                        ),
                    })
                else:
                    messages.append({
                        "role": "user",
                        "content": f"Script failed with error:\n{out}\n\nFix the bug and output the corrected ```python script.",
                    })
            elif json_blocks:
                parsed = None
                for jb in reversed(json_blocks):
                    try:
                        obj = json.loads(jb)
                        if isinstance(obj, dict) and "candidates" in obj and len(obj["candidates"]) >= len(cands):
                            parsed = obj
                            break
                    except Exception:
                        continue
                if parsed is not None:
                    parsed["seat_id"] = seat_id
                    parsed["model"] = spec["model_label"]
                    parsed["family"] = spec["family"]
                    out_json.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
                    # Write clean markdown report from parsed verdict
                    lines = [
                        f"# Grid v3 Blind Judge Report (`{seat_id}`)",
                        f"- **Model:** {spec['model_label']}",
                        f"- **Family:** {spec['family']}",
                        "",
                        "| Rank | Alias | Verdict | Total | Suspected Defect | Notes |",
                        "|---:|---|---|---:|---|---|",
                    ]
                    ranked = sorted(parsed["candidates"].items(), key=lambda x: -float(x[1].get("total_score", 0.0)))
                    for rk, (al, ci) in enumerate(ranked, 1):
                        lines.append(f"| {rk} | `{al}` | **{ci.get('verdict')}** | **{float(ci.get('total_score', 0)):.2f}** | `{ci.get('suspected_defect', 'none')}` | {str(ci.get('notes', ''))[:120]} |")
                    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    print(f"[{seat_id}] SAVED complete verdict.json ({len(parsed['candidates'])} cands) & report.md!", flush=True)
                    break
                else:
                    messages.append({"role": "user", "content": "Your JSON was incomplete or malformed. Output ONLY one valid ```json block containing all 12 candidates (`cand_01`..`cand_12`)."})
            else:
                messages.append({"role": "user", "content": "Please output either a ```python verification script or the final ```json verdict block for all 12 candidates."})
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        (seat_dir / "transcript.json").write_text(json.dumps(messages, indent=2, default=str), encoding="utf-8")

    return {
        "seat_id": seat_id,
        "model": spec["model_label"],
        "family": spec["family"],
        "has_json": out_json.exists(),
        "wall_s": round(time.time() - t0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seats", nargs="+", default=["judge_v3_qwen38_27b", "judge_v3_glimmer_30b"])
    args = ap.parse_args()
    for sid in args.seats:
        res = run_seat(sid)
        print("[LOCAL SEAT DONE]", json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
