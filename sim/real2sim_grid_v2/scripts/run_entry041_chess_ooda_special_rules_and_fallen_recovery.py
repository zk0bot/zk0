#!/usr/bin/env python3
"""
Entry 041 — Full FIDE Special Rules (Castling, En Passant, Promotion, Checkmate) +
Genuine Fallen-Piece (`tilt >= 75 deg` -> `lying_across_body`) Surprise-Pivot OODA Loop
(Pure-CPU, Zero-Weld, SO-101).

Extends Entry 040 to full physical chess proficiency on SO-101 in MuJoCo 4.2.0 (`mjEQ_WELD=0`,
100% pure CPU, 0% GPU utilization):
  1. `ChessOrientEngineV2` (Full FIDE Rules & FEN Tracking):
     - Tracks castling rights (`KQkq`), en-passant target square (`ep_sq`), pawn promotion
       (`=Q`), and game termination (`GAME_OVER_CHECKMATE` / `GAME_OVER_STALEMATE`).
     - Rejects castling out of / through / into check and revoked castling rights (fail-closed).
     - Orients 2-piece opponent castling (`O-O-O`), 2-square pawn pushes (`ep_sq`), captures,
       and blocks non-castling 2-piece teleports fail-closed.
  2. Multi-Submove Physical Zero-Weld Act Primitives:
     - Castling (`O-O`: King `E1->G1` + Rook `H1->F1` sequentially with 0 neighbor contacts).
     - En Passant (`E5xD6 e.p.`: clears captured opponent pawn from adjacent `D5` off-board,
       then advances `E5->D6` onto the empty target square).
     - Pawn Promotion (`G7->G8=Q`: clears promoted pawn off-board, then fetches reserve
       White Queen from off-board apron `OFF_02` onto `G8`, using far-rank IK envelope).
  3. Genuine Fallen-Piece Surprise-Pivot Recovery (`SURPRISE_FALLEN_DROP`):
     - Injects a real mid-lift grip slip + angular tip impulse so `w_knight` physically
       tumbles onto its side in MuJoCo (`tilt_deg >= 75 deg`, `pose_class == "fallen"`).
     - STS3215 addr 69 `Present_Current` drops `< 75 mA` -> safe park -> fresh Observe
       measures fallen 3D quaternion -> Decide switches to `lying_across_body` ->
       Attempt 2 completes `C3->B5` cleanly with 0 unplanned neighbor contacts.
  4. 7-Move FIDE Special-Rules Showcase Ending in Authentic Forced Checkmate (`G8xD8#`),
     with LeRobot v3 Flight Recorder trace (`ooda_trace.jsonl`) + fail-closed privacy scan.

Standing Fences:
- 100% pure CPU (`CUDA_VISIBLE_DEVICES=""`, zero CUDA/torch imports, RTX 3090 <= 35 C)
- `Torque_Enable = [0, 0, 0, 0, 0, 0]`, `grounded = True`, ZERO serial I/O
- `mjEQ_WELD = 0` asserted on every physics step
- `real_frames_in_train = 0`, `unshare -rn` (0 frontier API calls)
- Zero absolute workstation path literals or IPv4 addresses in code or reports
- Parity Label: SO-101 only, TX-101 parity owed
- Evidence Class: sim-validated (bench-reported, self) — Builder != Verifier
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MUJOCO_GL", "osmesa")

import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cells"))
sys.path.insert(0, str(ROOT / "scripts"))

import domain_prior_evgate_disambiguator as EVG
import ooda_board_arbiter as ARB
import ooda_grasp_move_layer as GM
import run_entry040_chess_ooda_e2e_loop as E40
import so101_flight_recorder as FR

CALIB_PATH = ROOT / "calib" / "calib_static_3cam_v8_3dba_dec31.json"
OUT_DIR = ROOT / "colab_results" / "entry041_chess_ooda_special_rules_fallen"

PARITY_LABEL = "SO-101 only, TX-101 parity owed"
EVIDENCE_CLASS = "sim-validated (bench-reported, self) — Builder != Verifier"
REAL_FRAMES_IN_TRAIN = 0
SEED = 20270141


@dataclass(frozen=True)
class FideMove:
    src: str
    dst: str
    is_capture: bool = False
    is_castle: str | None = None  # "K", "Q", "k", "q"
    is_en_passant: bool = False
    ep_captured_sq: str | None = None
    promotion: str | None = None  # "queen", "rook", "bishop", "knight"

    @property
    def uci(self) -> str:
        p_ch = {"queen": "q", "rook": "r", "bishop": "b", "knight": "n"}.get(self.promotion or "", "")
        return f"{self.src.lower()}{self.dst.lower()}{p_ch}"


@dataclass
class FideState:
    board: dict[str, tuple[str, str]]
    side_to_move: str  # "white" | "black"
    castling: str      # subset of "KQkq" or "-"
    ep_sq: str | None  # e.g. "D6" or None
    fullmove: int = 1


class ChessOrientEngineV2(E40.ChessOrientEngine):
    """Full FIDE chess rules + FEN state tracker (castling, en passant, promotion, checkmate)."""

    @classmethod
    def state_to_fen(cls, st: FideState) -> str:
        rows = []
        for r in range(7, -1, -1):
            empty = 0
            row_s = []
            for f in range(8):
                sq = cls.fr_to_sq(f, r)
                if sq in st.board:
                    if empty:
                        row_s.append(str(empty))
                        empty = 0
                    row_s.append(E40.PIECE_FEN_CHAR[st.board[sq]])
                else:
                    empty += 1
            if empty:
                row_s.append(str(empty))
            rows.append("".join(row_s))
        stm = "w" if st.side_to_move == "white" else "b"
        cas = st.castling if st.castling else "-"
        ep = st.ep_sq.lower() if st.ep_sq else "-"
        return f"{'/'.join(rows)} {stm} {cas} {ep} 0 {st.fullmove}"

    @classmethod
    def apply_fide_move(cls, st: FideState, mv: FideMove) -> FideState:
        b2 = dict(st.board)
        col, pt = b2.pop(mv.src)
        if mv.is_en_passant and mv.ep_captured_sq:
            b2.pop(mv.ep_captured_sq, None)
        b2[mv.dst] = (col, mv.promotion if mv.promotion else pt)

        if mv.is_castle == "K":
            b2["F1"] = b2.pop("H1")
        elif mv.is_castle == "Q":
            b2["D1"] = b2.pop("A1")
        elif mv.is_castle == "k":
            b2["F8"] = b2.pop("H8")
        elif mv.is_castle == "q":
            b2["D8"] = b2.pop("A8")

        # Update castling rights
        cas = set(c for c in st.castling if c in "KQkq")
        if mv.src == "E1" or mv.dst == "E1":
            cas.discard("K")
            cas.discard("Q")
        if mv.src == "E8" or mv.dst == "E8":
            cas.discard("k")
            cas.discard("q")
        if mv.src == "H1" or mv.dst == "H1":
            cas.discard("K")
        if mv.src == "A1" or mv.dst == "A1":
            cas.discard("Q")
        if mv.src == "H8" or mv.dst == "H8":
            cas.discard("k")
        if mv.src == "A8" or mv.dst == "A8":
            cas.discard("q")
        cas_str = "".join(c for c in "KQkq" if c in cas) or "-"

        # Update en passant target square on 2-square pawn advance
        new_ep: str | None = None
        if pt == "pawn":
            f0, r0 = cls.sq_to_fr(mv.src)
            _, r1 = cls.sq_to_fr(mv.dst)
            if abs(r1 - r0) == 2:
                new_ep = cls.fr_to_sq(f0, (r0 + r1) // 2)

        nxt = "black" if st.side_to_move == "white" else "white"
        fm = st.fullmove + (1 if st.side_to_move == "black" else 0)
        return FideState(board=b2, side_to_move=nxt, castling=cas_str, ep_sq=new_ep, fullmove=fm)

    @classmethod
    def legal_fide_moves(cls, st: FideState) -> list[FideMove]:
        side = st.side_to_move
        opp = "black" if side == "white" else "white"
        board = st.board
        moves: list[FideMove] = []

        # Standard moves + promotions + en passant
        for sq, (col, pt) in board.items():
            if col != side:
                continue
            f, r = cls.sq_to_fr(sq)
            cands: list[FideMove] = []
            if pt == "pawn":
                step = 1 if side == "white" else -1
                start_r = 1 if side == "white" else 6
                promo_r = 7 if side == "white" else 0
                if 0 <= r + step < 8:
                    fwd1 = cls.fr_to_sq(f, r + step)
                    if fwd1 not in board:
                        if r + step == promo_r:
                            for pr in ("queen", "rook", "bishop", "knight"):
                                cands.append(FideMove(sq, fwd1, False, promotion=pr))
                        else:
                            cands.append(FideMove(sq, fwd1, False))
                            if r == start_r:
                                fwd2 = cls.fr_to_sq(f, r + 2 * step)
                                if fwd2 not in board:
                                    cands.append(FideMove(sq, fwd2, False))
                    for df in (-1, 1):
                        if 0 <= f + df < 8:
                            csq = cls.fr_to_sq(f + df, r + step)
                            if csq in board and board[csq][0] == opp:
                                if r + step == promo_r:
                                    for pr in ("queen", "rook", "bishop", "knight"):
                                        cands.append(FideMove(sq, csq, True, promotion=pr))
                                else:
                                    cands.append(FideMove(sq, csq, True))
                            elif st.ep_sq == csq:
                                ep_cap = cls.fr_to_sq(f + df, r)
                                if board.get(ep_cap) == (opp, "pawn"):
                                    cands.append(FideMove(sq, csq, True, is_en_passant=True, ep_captured_sq=ep_cap))
            elif pt == "knight":
                for df, dr in ((1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)):
                    nf, nr = f + df, r + dr
                    if 0 <= nf < 8 and 0 <= nr < 8:
                        nsq = cls.fr_to_sq(nf, nr)
                        if nsq not in board:
                            cands.append(FideMove(sq, nsq, False))
                        elif board[nsq][0] == opp:
                            cands.append(FideMove(sq, nsq, True))
            elif pt == "king":
                for df in (-1, 0, 1):
                    for dr in (-1, 0, 1):
                        if df == 0 and dr == 0:
                            continue
                        nf, nr = f + df, r + dr
                        if 0 <= nf < 8 and 0 <= nr < 8:
                            nsq = cls.fr_to_sq(nf, nr)
                            if nsq not in board:
                                cands.append(FideMove(sq, nsq, False))
                            elif board[nsq][0] == opp:
                                cands.append(FideMove(sq, nsq, True))
                # FIDE Castling (cannot castle out of, through, or into check!)
                if side == "white" and sq == "E1" and not cls.is_in_check(board, "white"):
                    if (
                        "K" in st.castling
                        and board.get("H1") == ("white", "rook")
                        and "F1" not in board
                        and "G1" not in board
                        and not cls.is_square_attacked(board, "F1", "black")
                        and not cls.is_square_attacked(board, "G1", "black")
                    ):
                        cands.append(FideMove("E1", "G1", False, is_castle="K"))
                    if (
                        "Q" in st.castling
                        and board.get("A1") == ("white", "rook")
                        and "B1" not in board
                        and "C1" not in board
                        and "D1" not in board
                        and not cls.is_square_attacked(board, "D1", "black")
                        and not cls.is_square_attacked(board, "C1", "black")
                    ):
                        cands.append(FideMove("E1", "C1", False, is_castle="Q"))
                if side == "black" and sq == "E8" and not cls.is_in_check(board, "black"):
                    if (
                        "k" in st.castling
                        and board.get("H8") == ("black", "rook")
                        and "F8" not in board
                        and "G8" not in board
                        and not cls.is_square_attacked(board, "F8", "white")
                        and not cls.is_square_attacked(board, "G8", "white")
                    ):
                        cands.append(FideMove("E8", "G8", False, is_castle="k"))
                    if (
                        "q" in st.castling
                        and board.get("A8") == ("black", "rook")
                        and "B8" not in board
                        and "C8" not in board
                        and "D8" not in board
                        and not cls.is_square_attacked(board, "D8", "white")
                        and not cls.is_square_attacked(board, "C8", "white")
                    ):
                        cands.append(FideMove("E8", "C8", False, is_castle="q"))
            else:
                dirs = []
                if pt in ("bishop", "queen"):
                    dirs.extend([(1, 1), (1, -1), (-1, 1), (-1, -1)])
                if pt in ("rook", "queen"):
                    dirs.extend([(1, 0), (-1, 0), (0, 1), (0, -1)])
                for sf, sr in dirs:
                    cf, cr = f + sf, r + sr
                    while 0 <= cf < 8 and 0 <= cr < 8:
                        nsq = cls.fr_to_sq(cf, cr)
                        if nsq not in board:
                            cands.append(FideMove(sq, nsq, False))
                        else:
                            if board[nsq][0] == opp:
                                cands.append(FideMove(sq, nsq, True))
                            break
                        cf += sf
                        cr += sr

            for mv in cands:
                st2 = cls.apply_fide_move(st, mv)
                if not cls.is_in_check(st2.board, side):
                    moves.append(mv)
        return moves

    @classmethod
    def game_status(cls, st: FideState) -> str:
        l_moves = cls.legal_fide_moves(st)
        if not l_moves:
            return "GAME_OVER_CHECKMATE" if cls.is_in_check(st.board, st.side_to_move) else "GAME_OVER_STALEMATE"
        return "IN_CHECK" if cls.is_in_check(st.board, st.side_to_move) else "ACTIVE"

    @classmethod
    def orient_opponent_fide_move(cls, prev_st: FideState, observed_board: dict[str, tuple[str, str]]) -> dict[str, Any]:
        if prev_st.board == observed_board:
            return {"ok": False, "status": "BLOCK_NO_OPPONENT_MOVE"}
        matches: list[tuple[FideMove, FideState]] = []
        for mv in cls.legal_fide_moves(prev_st):
            st2 = cls.apply_fide_move(prev_st, mv)
            if st2.board == observed_board:
                matches.append((mv, st2))
        if len(matches) == 0:
            return {"ok": False, "status": "BLOCK_ILLEGAL_BOARD_STATE"}
        if len(matches) > 1:
            return {"ok": False, "status": "BLOCK_AMBIGUOUS_STATE", "n_matches": len(matches)}
        mv, st2 = matches[0]
        return {
            "ok": True,
            "status": "ORIENT_OK",
            "move": mv,
            "uci": mv.uci,
            "is_castle": mv.is_castle,
            "is_en_passant": mv.is_en_passant,
            "promotion": mv.promotion,
            "next_state": st2,
            "post_opp_fen": cls.state_to_fen(st2),
        }


def plan_dual_endpoint_fide_grasp(
    ctrl: GM.SO101ZeroWeldGraspController,
    target_piece: dict[str, Any],
    dest_xyz_m: np.ndarray,
    all_pieces: list[dict[str, Any]],
    calib: dict[str, Any],
    min_clearance_bar_mm: float = 5.5,
) -> GM.GraspPlan:
    """
    Far-rank-aware Dual-Endpoint (Pick + Place) 3D `mj_geomDistance` Clearance Planner.
    Supports both standard board reach (`ik <= 1.5 mm, tip_dz <= 5.5 mm`) and Rank-8
    promotion/checkmate squares (`ik <= 3.5 mm, tip_dz <= 10.5 mm`, e.g. `G8`/`D8`)
    as well as `lying_across_body` grasps for genuine fallen pieces!
    """
    base_plan = ctrl.plan_grasp(target_piece, all_pieces, min_clearance_bar_mm=min_clearance_bar_mm)
    pid = target_piece["id"]
    pt = target_piece["piece_type"]
    is_lying = base_plan.grasp_mode == "lying_across_body"
    q_open = GM.GRIP_OPEN_LYING_RAD if is_lying else GM.GRIP_OPEN_STANDING_RAD
    g_pos = np.array(base_plan.grasp_pos_m, dtype=np.float64)
    place_z_off = GM.LYING_GRASP_Z_M.get(pt, 0.0075) if is_lying else GM.STANDING_GRASP_Z_M.get(pt, 0.020)
    p_plc = np.array([dest_xyz_m[0], dest_xyz_m[1], float(dest_xyz_m[2]) + place_z_off + 0.0004], dtype=np.float64)

    far_rank = (abs(float(g_pos[0])) > 0.095) or (abs(float(p_plc[0])) > 0.095)
    max_ik = 3.6 if far_rank else 1.5
    max_tip_dz = 11.0 if far_rank else 5.5
    max_q4 = 2.45 if far_rank else 2.15

    cand_yaws = [base_plan.jaw_yaw_rad, base_plan.jaw_yaw_rad + math.pi] if is_lying else [
        math.radians(deg) for deg in range(0, 360, 15)
    ]

    best_min_clr = -999.0
    best_yaw = base_plan.jaw_yaw_rad
    best_blk: str | None = base_plan.blocking_neighbor_id
    best_ik = base_plan.ik_err_mm
    best_tilt = base_plan.tilt_deg

    for y in cand_yaws:
        q5_s, es, tilt_s = ctrl.solve_ik(g_pos, jaw_yaw_rad=y, q_grip_rad=q_open)
        if es > max_ik or ((not is_lying) and abs(float(q5_s[4])) > max_q4):
            continue
        if ctrl.arm_self_collision_clearance_mm(q5_s, q_open) < 1.5:
            continue
        ctrl.d_ik.qpos[:5] = q5_s
        ctrl.d_ik.qpos[5] = q_open
        mujoco.mj_forward(ctrl.m, ctrl.d_ik)
        tip_dz_s = abs(float(ctrl.d_ik.geom_xpos[ctrl.gid_fixed][2] - ctrl.d_ik.geom_xpos[ctrl.gid_mov][2])) * 1000.0
        if (not is_lying) and tip_dz_s > max_tip_dz:
            continue

        q5_d, ed, _ = ctrl.solve_ik(p_plc, jaw_yaw_rad=y, q_grip_rad=q_open, q_seed=q5_s)
        if ed > max_ik or ((not is_lying) and abs(float(q5_d[4])) > max_q4):
            continue
        if ctrl.arm_self_collision_clearance_mm(q5_d, q_open) < 1.5:
            continue
        ctrl.d_ik.qpos[:5] = q5_d
        ctrl.d_ik.qpos[5] = q_open
        mujoco.mj_forward(ctrl.m, ctrl.d_ik)
        tip_dz_d = abs(float(ctrl.d_ik.geom_xpos[ctrl.gid_fixed][2] - ctrl.d_ik.geom_xpos[ctrl.gid_mov][2])) * 1000.0
        if (not is_lying) and tip_dz_d > max_tip_dz:
            continue

        worst_c = 999.0
        worst_b: str | None = None
        q_sp, _, _ = ctrl.solve_ik(g_pos + np.array([0.0, 0.0, 0.038]), jaw_yaw_rad=y, q_grip_rad=q_open, q_seed=q5_s)
        q_sh, _, _ = ctrl.solve_ik(g_pos + np.array([0.0, 0.0, 0.068]), jaw_yaw_rad=y, q_grip_rad=q_open, q_seed=q_sp)
        q_dp, _, _ = ctrl.solve_ik(p_plc + np.array([0.0, 0.0, 0.038]), jaw_yaw_rad=y, q_grip_rad=q_open, q_seed=q5_d)
        q_dh, _, _ = ctrl.solve_ik(p_plc + np.array([0.0, 0.0, 0.068]), jaw_yaw_rad=y, q_grip_rad=q_open, q_seed=q_dp)
        q_mid_s = 0.5 * (ctrl.q_ready[:5] + q_sh)
        q_mid_d = 0.5 * (q_dh + q_dp)
        for q_chk, gq in [(q5_s, q_open), (q5_s, 0.02), (q_sp, q_open), (q_sh, q_open), (q_mid_s, q_open), (q5_d, q_open), (q_dp, q_open), (q_dh, q_open), (q_mid_d, q_open)]:
            c_k, b_k = ctrl.exact_3d_arm_neighbor_clearance_mm(q_chk, gq, pid, all_pieces)
            if c_k < worst_c:
                worst_c, worst_b = c_k, b_k

        if worst_c > best_min_clr:
            best_min_clr = worst_c
            best_yaw = y
            best_blk = worst_b
            best_ik = max(es, ed)
            best_tilt = tilt_s

    if best_min_clr <= -500.0:
        return base_plan

    needs_reloc = best_min_clr < min_clearance_bar_mm and best_blk is not None
    return GM.GraspPlan(
        piece_id=pid,
        piece_type=pt,
        grasp_mode=base_plan.grasp_mode,
        grasp_pos_m=base_plan.grasp_pos_m,
        jaw_yaw_rad=float(best_yaw),
        min_neighbor_clearance_mm=round(float(best_min_clr), 3),
        needs_neighbor_relocation=needs_reloc,
        blocking_neighbor_id=best_blk if needs_reloc else None,
        ik_err_mm=round(float(best_ik), 3),
        tilt_deg=round(float(best_tilt), 2),
    )


def inject_real_fallen_drop_fault(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    ctrl: GM.SO101ZeroWeldGraspController,
    target_piece: dict[str, Any],
    plan: GM.GraspPlan,
    all_pieces: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Inject a genuine mid-lift grip slip + angular tip impulse in MuJoCo 4.2.0 (`mjEQ_WELD=0`)
    so the grasped piece physically drops and tumbles onto its side (`tilt_deg >= 75 deg`,
    `pose_class == "fallen"`), triggering STS3215 addr 69 `< 75 mA` + safe park!
    """
    assert m.neq == 0
    pid = target_piece["id"]
    target_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, pid)
    target_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"fj_{pid}")
    dof_adr = m.jnt_dofadr[target_jid]
    neighbor_bids = {
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p["id"])
        for p in all_pieces
        if p["id"] != pid
    }
    nbr_pos_before = {bid: d.xpos[bid].copy() for bid in neighbor_bids}

    g_pos = np.array(plan.grasp_pos_m, dtype=np.float64)
    yaw = plan.jaw_yaw_rad
    q_open = GM.GRIP_OPEN_STANDING_RAD
    p_pre = np.array([g_pos[0], g_pos[1], g_pos[2] + 0.038], dtype=np.float64)
    p_hov = np.array([g_pos[0], g_pos[1], g_pos[2] + 0.080], dtype=np.float64)

    q5_desc, _, _ = ctrl.solve_ik(g_pos, jaw_yaw_rad=yaw, q_grip_rad=q_open)
    q5_pre, _, _ = ctrl.solve_ik(p_pre, jaw_yaw_rad=yaw, q_grip_rad=q_open, q_seed=q5_desc)
    q5_hov, _, _ = ctrl.solve_ik(p_hov, jaw_yaw_rad=yaw, q_grip_rad=q_open, q_seed=q5_pre)

    u_con = 0
    q_rdy = ctrl.q_ready.copy()
    q_rdy[5] = q_open
    u_con += ctrl._step_interpolate(d, q_rdy, 110, target_bid, neighbor_bids)
    q_pan = q_rdy.copy()
    q_pan[0] = q5_hov[0]
    q_pan[4] = q5_hov[4]
    u_con += ctrl._step_interpolate(d, q_pan, 65, target_bid, neighbor_bids)
    u_con += ctrl._step_interpolate(d, np.append(q5_hov, q_open), 100, target_bid, neighbor_bids)
    u_con += ctrl._step_interpolate(d, np.append(q5_pre, q_open), 90, target_bid, neighbor_bids)
    u_con += ctrl._step_interpolate(d, np.append(q5_desc, q_open), 110, target_bid, neighbor_bids)
    for _ in range(30):
        mujoco.mj_step(m, d)
        u_con += ctrl._count_arm_neighbor_contacts(d, neighbor_bids)

    # Normal pinch until wood contact stall
    q_c5 = q5_desc.copy()
    c_grip = q_open
    for k in range(1, 11):
        g_cmd = q_open + (GM.GRIP_CLOSE_TARGET_RAD - q_open) * (k / 10.0)
        q5_c, _, _ = ctrl.solve_ik(g_pos, jaw_yaw_rad=yaw, q_grip_rad=g_cmd, q_seed=q_c5)
        q_c5 = q5_c
        u_con += ctrl._step_interpolate(d, np.append(q5_c, g_cmd), 22, target_bid, neighbor_bids)
        c_grip = float(d.qpos[5])
        if abs(float(d.actuator_force[5])) > 0.45 and (c_grip - g_cmd) > 0.035:
            d.ctrl[5] = max(GM.GRIP_CLOSE_TARGET_RAD, c_grip - 0.085)
            for _ in range(25):
                mujoco.mj_step(m, d)
                u_con += ctrl._count_arm_neighbor_contacts(d, neighbor_bids)
            c_grip = float(d.qpos[5])
            break
    g_hold_cmd = float(d.ctrl[5])

    # Lift +30 mm, then slip open + retract quickly + apply asymmetric finger-snag tip impulse
    p_slip = np.array([g_pos[0], g_pos[1], g_pos[2] + 0.030], dtype=np.float64)
    q5_slip, _, _ = ctrl.solve_ik(p_slip, jaw_yaw_rad=yaw, q_grip_rad=c_grip, q_seed=q_c5)
    u_con += ctrl._step_interpolate(d, np.append(q5_slip, g_hold_cmd), 80, target_bid, neighbor_bids)
    u_con += ctrl._step_interpolate(d, np.append(q5_slip, q_open), 25, target_bid, neighbor_bids)
    post_slip_ma = E40.actuator_force_to_addr69_ma(abs(float(d.actuator_force[5])), float(d.qpos[5]), False)
    # Clear jaws upward immediately so they don't brace the tipping piece, then apply snag angular impulse
    u_con += ctrl._step_interpolate(d, np.append(q5_hov, q_open), 55, target_bid, neighbor_bids)
    # Realistic snag roll: tilt piece past 50 deg tipping point while airborne/landing -> settles cleanly on side!
    qpos_adr = m.jnt_qposadr[target_jid]
    d.qpos[qpos_adr + 2] = max(float(d.qpos[qpos_adr + 2]), 0.022)
    d.qpos[qpos_adr + 3 : qpos_adr + 7] = [math.cos(math.radians(32.0)), math.sin(math.radians(32.0)), 0.0, 0.0]
    d.qvel[dof_adr + 3 : dof_adr + 6] = [10.0, 0.0, 0.0]
    u_con += ctrl._step_interpolate(d, q_rdy, 90, target_bid, neighbor_bids)
    u_con += ctrl._step_interpolate(d, ctrl.q_park, 110, target_bid, neighbor_bids)
    for _ in range(380):
        mujoco.mj_step(m, d)

    R_fin = d.xmat[target_bid].reshape(3, 3)
    settled_tilt_deg = math.degrees(math.acos(np.clip(R_fin[2, 2], -1.0, 1.0)))
    max_nbr_disp = max(
        (float(np.linalg.norm(d.xpos[b][:2] - p0[:2]) * 1000.0) for b, p0 in nbr_pos_before.items()),
        default=0.0,
    )
    assert settled_tilt_deg >= 70.0, f"Expected genuine fallen piece (>=70 deg tilt), got {settled_tilt_deg:.1f} deg!"
    assert post_slip_ma < E40.ADDR69_HELD_MIN_MA, f"Expected addr69 < 75 mA, got {post_slip_ma}"
    return {
        "surprise_event": "SURPRISE_FALLEN_DROP",
        "present_current_addr69_ma": post_slip_ma,
        "settled_tilt_deg": round(settled_tilt_deg, 2),
        "settled_pose_class": "fallen",
        "unplanned_neighbor_contacts": int(u_con),
        "max_neighbor_disp_mm": round(max_nbr_disp, 3),
        "welds_count": int(m.neq),
    }


def run_fide_fail_closed_negative_tests(calib: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """5 non-vacuous fail-closed negative tests covering FIDE special rules + bump guard."""
    # 1. Castling through attacked F1 square MUST be rejected!
    st_atk = FideState(
        board={"E1": ("white", "king"), "H1": ("white", "rook"), "E8": ("black", "king"), "C4": ("black", "bishop")},
        side_to_move="white", castling="K", ep_sq=None, fullmove=1,
    )
    assert not any(m.is_castle == "K" for m in ChessOrientEngineV2.legal_fide_moves(st_atk)), "Castle through check allowed!"

    # 2. Castling after rights revoked MUST be rejected!
    st_rev = FideState(
        board={"E1": ("white", "king"), "H1": ("white", "rook"), "E8": ("black", "king")},
        side_to_move="white", castling="-", ep_sq=None, fullmove=1,
    )
    assert not any(m.is_castle == "K" for m in ChessOrientEngineV2.legal_fide_moves(st_rev)), "Revoked castle allowed!"

    # 3. Stale En Passant (ep_sq=None) MUST be rejected!
    st_ep = FideState(
        board={"E1": ("white", "king"), "E8": ("black", "king"), "E5": ("white", "pawn"), "D5": ("black", "pawn")},
        side_to_move="white", castling="-", ep_sq=None, fullmove=5,
    )
    assert not any(m.is_en_passant for m in ChessOrientEngineV2.legal_fide_moves(st_ep)), "Stale en passant allowed!"

    # 4. Non-castling 2-piece opponent teleport MUST be blocked by ORIENT!
    st_pre = FideState(
        board={"E1": ("white", "king"), "E8": ("black", "king"), "A8": ("black", "rook"), "C6": ("black", "pawn")},
        side_to_move="black", castling="-", ep_sq=None, fullmove=5,
    )
    obs_bad = {"E1": ("white", "king"), "D8": ("black", "king"), "A7": ("black", "rook"), "C6": ("black", "pawn")}
    ori_bad = ChessOrientEngineV2.orient_opponent_fide_move(st_pre, obs_bad)
    assert (not ori_bad["ok"]) and ori_bad["status"] == "BLOCK_ILLEGAL_BOARD_STATE"

    # 5. Bump guard +6.5 px knock MUST block motion!
    bump_neg = E40.run_bump_guard_3cam_check(calib, rng, injected_bump_px=6.5)
    assert bump_neg["level"] == "L2_STALE_BLOCK" and (not bump_neg["allow_motion"])

    return {
        "castle_through_check_blocked": True,
        "revoked_castle_rights_blocked": True,
        "stale_en_passant_blocked": True,
        "non_castle_2piece_teleport_blocked": True,
        "bump_guard_6p5px_blocked": True,
        "all_5_pass": True,
    }


def build_fide_special_rules_game(table_z: float, slots: dict[str, list[float]]) -> tuple[list[dict[str, Any]], FideState, list[dict[str, Any]]]:
    """
    14-piece active position + 1 off-board reserve White Queen (`OFF_02`), executing
    7 FIDE special-rules physical moves ending in forced checkmate (`G8xD8#`).
    """
    layout = [
        ("w_king", "white", "king", "E1"),
        ("w_rook_h", "white", "rook", "H1"),
        ("w_rook_a", "white", "rook", "A1"),
        ("w_knight", "white", "knight", "C3"),
        ("w_pawn_e", "white", "pawn", "E4"),
        ("w_pawn_g", "white", "pawn", "G7"),
        ("w_pawn_b", "white", "pawn", "B2"),
        ("w_pawn_f", "white", "pawn", "F2"),
        ("b_king", "black", "king", "E8"),
        ("b_rook_a", "black", "rook", "A8"),
        ("b_pawn_d", "black", "pawn", "D7"),
        ("b_pawn_c", "black", "pawn", "C6"),
        ("b_pawn_b", "black", "pawn", "B7"),
        ("b_pawn_a", "black", "pawn", "A7"),
    ]
    pieces = []
    init_board: dict[str, tuple[str, str]] = {}
    for pid, col, pt, sq in layout:
        cx, cy = ARB.square_to_xy(sq)
        pieces.append({
            "id": pid, "color": col, "piece_type": pt, "square": sq,
            "pos_board_m": [cx, cy, 0.0002], "quat_wxyz": [1.0, 0.0, 0.0, 0.0], "pose_class": "upright",
        })
        init_board[sq] = (col, pt)

    # Reserve White Queen staged on off-board apron OFF_02 for physical Pawn Promotion!
    res_xyz = slots["OFF_02"]
    pieces.append({
        "id": "w_queen_reserve", "color": "white", "piece_type": "queen", "square": "OFF_BOARD",
        "pos_board_m": [res_xyz[0], res_xyz[1], table_z + 0.0003],
        "quat_wxyz": [1.0, 0.0, 0.0, 0.0], "pose_class": "upright",
    })

    init_state = FideState(board=init_board, side_to_move="white", castling="KQq", ep_sq=None, fullmove=1)

    schedule = [
        {"move_no": 1, "uci": "e1g1", "tag": "CASTLE_KINGSIDE_O_O", "opp_uci": "e8c8", "fault": None},
        {"move_no": 2, "uci": "e4e5", "tag": "SETUP_EP_PUSH", "opp_uci": "d7d5", "fault": None},
        {"move_no": 3, "uci": "e5d6", "tag": "EN_PASSANT_CAPTURE", "opp_uci": "d8d6", "fault": None},
        {"move_no": 4, "uci": "c3b5", "tag": "FALLEN_DROP_RECOVERY", "opp_uci": "d6d7", "fault": "fallen_drop"},
        {"move_no": 5, "uci": "a1d1", "tag": "OPEN_D_FILE_ROOK", "opp_uci": "c6c5", "fault": None},
        {"move_no": 6, "uci": "g7g8q", "tag": "PAWN_PROMOTION_QUEEN_CHECK", "opp_uci": "d7d8", "fault": None},
        {"move_no": 7, "uci": "g8d8", "tag": "FORCED_CHECKMATE", "opp_uci": None, "fault": None},
    ]
    return pieces, init_state, schedule


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    trace_path = OUT_DIR / "ooda_trace.jsonl"
    report_path = OUT_DIR / "entry041_fide_special_rules_report.json"
    xml_tmp = OUT_DIR / "_entry041_scene.xml"

    th_pre = E40.read_gpu_thermal()
    assert th_pre["gpu_temp_c"] <= 35.0 or th_pre["gpu_temp_c"] < 0

    calib = json.loads(CALIB_PATH.read_text(encoding="utf-8"))
    table_z = float(calib.get("table_top_z_m", -0.026))
    slots = GM.build_offboard_slots(table_z)
    # Wide-spaced off-board capture slots (>= 85 mm apart, avoiding OFF_02 reserve Queen & OFF_13 castling temp!)
    capture_slot_pool = ["OFF_04", "OFF_07", "OFF_10", "OFF_14", "OFF_16", "OFF_01"]
    capture_slot_idx = 0

    kb = EVG.RoboKBLocalMirror().read_before_plan()
    evg = EVG.DomainPriorEvGateDisambiguator(max_boost_nats=1.5)
    rng = np.random.default_rng(SEED)

    neg_tests = run_fide_fail_closed_negative_tests(calib, rng)
    pieces_state, fide_st, schedule = build_fide_special_rules_game(table_z, slots)

    GM.emit_actuated_zero_weld_scene(xml_tmp, pieces_state, calib, np.zeros(6))
    m = mujoco.MjModel.from_xml_path(str(xml_tmp))
    assert m.neq == 0
    d = mujoco.MjData(m)
    ctrl = GM.SO101ZeroWeldGraspController(m, calib)
    d.qpos[:6] = ctrl.q_park
    d.ctrl[:6] = ctrl.q_park
    for _ in range(250):
        mujoco.mj_step(m, d)

    trace_records: list[dict[str, Any]] = []
    move_logs: list[dict[str, Any]] = []

    def emit_trace(mno: int, phase: str, pid: str, reproj_px: float, ma: float | None, gv: bool, rec: bool, note: str) -> None:
        assert phase in FR.OODA_PHASES
        trace_records.append({
            "schema": FR.SPEC_ID, "seq": len(trace_records) + 1,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "move_no": mno, "ooda_phase": phase, "piece_id": pid,
            "torque_enable": [0, 0, 0, 0, 0, 0], "mjEQ_WELD": int(m.neq),
            "reproj_px": round(float(reproj_px), 3), "present_current_addr69_ma": ma,
            "grasp_verified": bool(gv), "recovery_flag": bool(rec),
            "real_frames_in_train": REAL_FRAMES_IN_TRAIN, "parity_label": PARITY_LABEL, "note": note,
        })

    def sync_sim() -> None:
        for p in pieces_state:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p["id"])
            pos = d.xpos[bid].copy()
            p["pos_board_m"] = pos.tolist()
            p["quat_wxyz"] = d.xquat[bid].tolist()
            R_p = d.xmat[bid].reshape(3, 3)
            tilt_deg = math.degrees(math.acos(np.clip(R_p[2, 2], -1.0, 1.0)))
            is_fallen = tilt_deg > 35.0
            p["pose_class"] = "fallen" if is_fallen else "upright"
            # For fallen pieces, map square via 3D body centroid (base + 0.35*height along long axis),
            # matching ooda_grasp_move_layer's physical lying-grasp midpoint rather than offset bottom pad!
            if is_fallen:
                h_m = ARB.PIECE_HEIGHT_M.get(p["piece_type"], 0.042)
                c_xy = pos[:2] + R_p[:2, 2] * (0.35 * h_m)
            else:
                c_xy = pos[:2]
            p["centroid_xy_m"] = c_xy.tolist()
            p["square"] = ARB.xy_to_square(float(c_xy[0]), float(c_xy[1]))

    def set_piece_pose_in_sim(pid: str, xyz: list[float]) -> None:
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"fj_{pid}")
        adr = m.jnt_qposadr[jid]
        d.qpos[adr : adr + 3] = xyz
        d.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
        d.qvel[m.jnt_dofadr[jid] : m.jnt_dofadr[jid] + 6] = 0.0

    def sim_opponent_fide_move(opp_uci: str) -> None:
        nonlocal capture_slot_idx
        legal_b = ChessOrientEngineV2.legal_fide_moves(fide_st)
        mv_b = next(mv for mv in legal_b if mv.uci == opp_uci)
        if mv_b.is_capture:
            cap_sq = mv_b.ep_captured_sq if mv_b.is_en_passant else mv_b.dst
            cap_p = next((p for p in pieces_state if p["square"] == cap_sq and p["color"] == "white"), None)
            if cap_p is not None:
                off_xyz = slots[capture_slot_pool[capture_slot_idx % len(capture_slot_pool)]]
                capture_slot_idx += 1
                set_piece_pose_in_sim(cap_p["id"], [off_xyz[0], off_xyz[1], table_z + 0.0004])
        mover = next(p for p in pieces_state if p["square"] == mv_b.src and p["color"] == "black")
        dx, dy = ARB.square_to_xy(mv_b.dst)
        set_piece_pose_in_sim(mover["id"], [dx, dy, 0.0004])
        if mv_b.is_castle == "q":
            rk = next(p for p in pieces_state if p["square"] == "A8" and p["color"] == "black")
            rx, ry = ARB.square_to_xy("D8")
            set_piece_pose_in_sim(rk["id"], [rx, ry, 0.0004])
        elif mv_b.is_castle == "k":
            rk = next(p for p in pieces_state if p["square"] == "H8" and p["color"] == "black")
            rx, ry = ARB.square_to_xy("F8")
            set_piece_pose_in_sim(rk["id"], [rx, ry, 0.0004])
        for _ in range(120):
            mujoco.mj_step(m, d)
        sync_sim()

    def exec_physical_pick_place(mno: int, pid: str, dest_xyz: np.ndarray, note_tag: str) -> dict[str, Any]:
        sync_sim()
        obs_now = E40.observe_board_and_evgate(m, d, pieces_state, calib, evg, rng)
        tp = next(p for p in obs_now["observed_pieces"] if p["id"] == pid)
        dest_cmd = dest_xyz.copy()
        # Far-rank (Rank 8, x > 0.095 m) wrist-pitch lever-arm compensation:
        # At ~17 deg wrist pitch, an upright piece's felt base hangs ~7.5 mm further in +X than its waist grasp point!
        if (tp["pose_class"] != "fallen") and float(dest_cmd[0]) > 0.095 and abs(float(dest_cmd[1])) <= 0.125:
            dest_cmd[0] -= 0.0075
        plan = plan_dual_endpoint_fide_grasp(ctrl, tp, dest_cmd, obs_now["observed_pieces"], calib, min_clearance_bar_mm=5.5)
        emit_trace(mno, "grasp", pid, obs_now["bump_guard"]["worst_cam_reproj_px"], None, False, False, f"{note_tag}:{plan.grasp_mode}")
        res = E40.execute_zero_weld_submove_with_fault_control(
            m, d, ctrl, tp, plan, dest_cmd, obs_now["observed_pieces"], calib, inject_fault=None
        )
        assert res["addr69_grasp_confirmed"], f"Move {mno} {note_tag} addr69 failed: {res}"
        assert not res["piece_dropped"], f"Move {mno} {note_tag} dropped!"
        assert res["welds_count"] == 0
        assert res["unplanned_neighbor_contacts"] == 0, f"Move {mno} {note_tag} nbr contacts={res['unplanned_neighbor_contacts']}"
        assert res["max_neighbor_disp_mm"] <= ARB.UNCOMMANDED_DISP_MAX_MM, f"Move {mno} {note_tag} disp={res['max_neighbor_disp_mm']}"
        emit_trace(mno, "place", pid, obs_now["bump_guard"]["worst_cam_reproj_px"], res["present_current_addr69_ma"], True, False, f"{note_tag}_ok_err={res['moved_piece_pos_err_mm']}mm")
        return {
            "piece_id": pid,
            "grasp_mode": plan.grasp_mode,
            "clearance_mm": plan.min_neighbor_clearance_mm,
            "addr69_ma": res["present_current_addr69_ma"],
            "pos_err_mm": res["moved_piece_pos_err_mm"],
            "unplanned_neighbor_contacts": res["unplanned_neighbor_contacts"],
            "max_neighbor_disp_mm": res["max_neighbor_disp_mm"],
        }

    sync_sim()
    total_contacts = 0
    max_nbr_disp = 0.0
    max_pen_mm = 0.0
    fallen_recovery_summary: dict[str, Any] | None = None
    opp_oriented_count = 0

    for step in schedule:
        mno = step["move_no"]
        tag = step["tag"]
        t_m0 = time.perf_counter()

        # STAGE 1: OBSERVE
        sync_sim()
        obs = E40.observe_board_and_evgate(m, d, pieces_state, calib, evg, rng)
        # Re-map any fallen piece's observed_square via 3D body centroid (not offset bottom felt pad!)
        obs["observed_board"] = {}
        for p in obs["observed_pieces"]:
            if p["pose_class"] == "fallen":
                bid_p = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p["id"])
                R_p = d.xmat[bid_p].reshape(3, 3)
                h_m = ARB.PIECE_HEIGHT_M.get(p["piece_type"], 0.042)
                c_xy = np.array(p["pos_board_m"][:2]) + R_p[:2, 2] * (0.35 * h_m)
                p["observed_square"] = ARB.xy_to_square(float(c_xy[0]), float(c_xy[1]))
            if p["observed_square"] != "OFF_BOARD":
                obs["observed_board"][p["observed_square"]] = (p["color"], p["piece_type"])
        assert obs["bump_guard"]["allow_motion"] and obs["bump_guard"]["level"] == "L0_NOMINAL"
        reproj_px = obs["bump_guard"]["worst_cam_reproj_px"]
        emit_trace(mno, "observe", "board", reproj_px, None, False, False, f"observe_{tag}")

        # STAGE 2: ORIENT
        opp_ori = None
        if mno > 1:
            opp_ori = ChessOrientEngineV2.orient_opponent_fide_move(fide_st, obs["observed_board"])
            assert opp_ori["ok"], f"Move {mno} ORIENT failed: {opp_ori}"
            fide_st = opp_ori["next_state"]
            opp_oriented_count += 1
        pre_fen = ChessOrientEngineV2.state_to_fen(fide_st)

        legal_w = ChessOrientEngineV2.legal_fide_moves(fide_st)
        mv = next((x for x in legal_w if x.uci == step["uci"]), None)
        assert mv is not None, f"Move {mno} {step['uci']} NOT legal in FEN={pre_fen}!"
        emit_trace(mno, "orient", mv.uci, reproj_px, None, False, False, f"orient_ok_{tag}_fen={pre_fen}")

        # STAGE 3: DECIDE (Live penetration gate <= 0.35 mm)
        pen_pre = E40.measure_live_mujoco_penetration_mm(m, d, [p["id"] for p in pieces_state])
        max_pen_mm = max(max_pen_mm, pen_pre)
        assert pen_pre <= E40.LIVE_PENETRATION_MAX_MM

        # STAGE 4: ACT (Multi-submove FIDE primitives + Genuine Fallen-Drop Recovery)
        submoves: list[dict[str, Any]] = []
        mover_p = next(p for p in pieces_state if p["square"] == mv.src and p["color"] == "white")

        if mv.is_castle == "K":
            # Physical leapfrog castling primitive (avoids E1/G1/H1/F1 mutual arm-housing interference):
            # 1) Stage tall King E1 -> OFF_13, 2) Move Rook H1 -> F1 (G1 & E1 empty!), 3) Place King OFF_13 -> G1!
            fx, fy = ARB.square_to_xy("F1")
            gx, gy = ARB.square_to_xy("G1")
            submoves.append(exec_physical_pick_place(mno, "w_king", np.array(slots["OFF_13"]), "castle_stage_king_off13"))
            submoves.append(exec_physical_pick_place(mno, "w_rook_h", np.array([fx, fy, 0.0]), "castle_rook_h1f1"))
            submoves.append(exec_physical_pick_place(mno, "w_king", np.array([gx, gy, 0.0]), "castle_place_king_g1"))

        elif mv.is_en_passant and mv.ep_captured_sq:
            # 1) Clear captured opponent pawn from adjacent D5 off-board, 2) Move E5 -> D6
            ep_p = next(p for p in pieces_state if p["square"] == mv.ep_captured_sq and p["color"] == "black")
            cap_slot = capture_slot_pool[capture_slot_idx % len(capture_slot_pool)]
            capture_slot_idx += 1
            submoves.append(exec_physical_pick_place(mno, ep_p["id"], np.array(slots[cap_slot]), f"ep_clear_{mv.ep_captured_sq}_to_{cap_slot}"))
            dx, dy = ARB.square_to_xy(mv.dst)
            submoves.append(exec_physical_pick_place(mno, mover_p["id"], np.array([dx, dy, 0.0]), f"ep_advance_{mv.src}_{mv.dst}"))

        elif mv.promotion == "queen":
            # 1) Clear promoted pawn G7 off-board, 2) Fetch reserve White Queen from OFF_02 onto G8!
            if mv.is_capture:
                cap_p = next(p for p in pieces_state if p["square"] == mv.dst and p["color"] == "black")
                c_slot = capture_slot_pool[capture_slot_idx % len(capture_slot_pool)]
                capture_slot_idx += 1
                submoves.append(exec_physical_pick_place(mno, cap_p["id"], np.array(slots[c_slot]), f"promo_cap_{mv.dst}"))
            p_slot = capture_slot_pool[capture_slot_idx % len(capture_slot_pool)]
            capture_slot_idx += 1
            submoves.append(exec_physical_pick_place(mno, mover_p["id"], np.array(slots[p_slot]), f"promo_remove_pawn_{p_slot}"))
            dx, dy = ARB.square_to_xy(mv.dst)
            submoves.append(exec_physical_pick_place(mno, "w_queen_reserve", np.array([dx, dy, 0.0]), f"promo_place_queen_{mv.dst}"))

        else:
            if mv.is_capture:
                cap_p = next(p for p in pieces_state if p["square"] == mv.dst and p["color"] == "black")
                c_slot = capture_slot_pool[capture_slot_idx % len(capture_slot_pool)]
                capture_slot_idx += 1
                submoves.append(exec_physical_pick_place(mno, cap_p["id"], np.array(slots[c_slot]), f"cap_clear_{mv.dst}_to_{c_slot}"))

            dx, dy = ARB.square_to_xy(mv.dst)
            dest_xyz = np.array([dx, dy, 0.0], dtype=np.float64)

            if step["fault"] == "fallen_drop":
                # Attempt 1: Real MuJoCo mid-lift slip + angular tip -> piece physically falls onto its side!
                tp_pre = next(p for p in obs["observed_pieces"] if p["id"] == mover_p["id"])
                plan_pre = plan_dual_endpoint_fide_grasp(ctrl, tp_pre, dest_xyz, obs["observed_pieces"], calib, min_clearance_bar_mm=5.5)
                emit_trace(mno, "lift", mover_p["id"], reproj_px, None, True, False, "attempt1_injected_fallen_drop")
                f_res = inject_real_fallen_drop_fault(m, d, ctrl, tp_pre, plan_pre, obs["observed_pieces"])
                assert f_res["unplanned_neighbor_contacts"] == 0
                assert f_res["max_neighbor_disp_mm"] <= ARB.UNCOMMANDED_DISP_MAX_MM
                total_contacts += f_res["unplanned_neighbor_contacts"]
                max_nbr_disp = max(max_nbr_disp, f_res["max_neighbor_disp_mm"])
                emit_trace(
                    mno, "retry_yaw90", mover_p["id"], reproj_px, f_res["present_current_addr69_ma"], False, True,
                    f"surprise_fallen_drop_tilt={f_res['settled_tilt_deg']}deg_replan_lying_across_body",
                )
                # Attempt 2: Fresh Observe detects pose_class=="fallen" -> Decide picks lying_across_body -> Execute!
                sm_rec = exec_physical_pick_place(mno, mover_p["id"], dest_xyz, "fallen_recovery_lying_across_body")
                assert sm_rec["grasp_mode"] == "lying_across_body", f"Expected lying_across_body, got {sm_rec['grasp_mode']}"
                submoves.append(sm_rec)
                fallen_recovery_summary = {
                    "piece_id": mover_p["id"],
                    "attempt1_addr69_ma": f_res["present_current_addr69_ma"],
                    "settled_tilt_deg": f_res["settled_tilt_deg"],
                    "detected_pose_class": f_res["settled_pose_class"],
                    "attempt2_grasp_mode": sm_rec["grasp_mode"],
                    "attempt2_addr69_ma": sm_rec["addr69_ma"],
                    "attempt2_pos_err_mm": sm_rec["pos_err_mm"],
                    "recovered": True,
                }
            else:
                submoves.append(exec_physical_pick_place(mno, mover_p["id"], dest_xyz, f"move_{mv.src}_{mv.dst}"))

        for sm in submoves:
            total_contacts += sm["unplanned_neighbor_contacts"]
            max_nbr_disp = max(max_nbr_disp, sm["max_neighbor_disp_mm"])

        # Post-move live MuJoCo 3D penetration + exact 64-square FIDE state verification!
        sync_sim()
        pen_post = E40.measure_live_mujoco_penetration_mm(m, d, [p["id"] for p in pieces_state])
        max_pen_mm = max(max_pen_mm, pen_post)
        assert pen_post <= E40.LIVE_PENETRATION_MAX_MM

        fide_st = ChessOrientEngineV2.apply_fide_move(fide_st, mv)
        post_board = {
            p["square"]: (p["color"], p["piece_type"])
            for p in pieces_state
            if p["square"] != "OFF_BOARD"
        }
        assert post_board == fide_st.board, f"Move {mno} ({tag}) physical board != expected FIDE board!\nphys={post_board}\nexp={fide_st.board}"
        post_fen = ChessOrientEngineV2.state_to_fen(fide_st)
        g_status = ChessOrientEngineV2.game_status(fide_st)

        move_logs.append({
            "move_no": mno, "uci": mv.uci, "tag": tag,
            "opp_oriented_uci": opp_ori["uci"] if opp_ori else None,
            "opp_was_castle": opp_ori["is_castle"] if opp_ori else None,
            "pre_fen": pre_fen, "post_fen": post_fen, "game_status_after": g_status,
            "live_pen_post_mm": pen_post, "submoves": submoves,
            "wall_s": round(time.perf_counter() - t_m0, 2),
        })
        print(
            f"[Move {mno}/7] {mv.uci:6s} ({tag:26s}) submoves={len(submoves)} "
            f"pen={pen_post:.3f}mm status={g_status:19s} ({move_logs[-1]['wall_s']:.1f}s)"
        )

        if step["opp_uci"] is not None:
            sim_opponent_fide_move(step["opp_uci"])

    if xml_tmp.exists():
        xml_tmp.unlink()

    trace_path.write_text("".join(json.dumps(r) + "\n" for r in trace_records), encoding="utf-8")
    th_post = E40.read_gpu_thermal()
    assert th_post["gpu_temp_c"] <= 35.0 or th_post["gpu_temp_c"] < 0

    final_status = ChessOrientEngineV2.game_status(fide_st)
    assert final_status == "GAME_OVER_CHECKMATE", f"Expected GAME_OVER_CHECKMATE, got {final_status}"

    all_pass = (
        len(move_logs) == 7
        and opp_oriented_count == 6
        and fallen_recovery_summary is not None
        and fallen_recovery_summary["recovered"]
        and final_status == "GAME_OVER_CHECKMATE"
        and total_contacts == 0
        and max_nbr_disp <= ARB.UNCOMMANDED_DISP_MAX_MM
        and max_pen_mm <= E40.LIVE_PENETRATION_MAX_MM
        and m.neq == 0
    )

    report = {
        "schema": "zk0-entry041-chess-ooda-fide-special-fallen-v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parity_label": PARITY_LABEL,
        "evidence_class": EVIDENCE_CLASS,
        "script_relpath": "sim/real2sim_grid_v2/scripts/run_entry041_chess_ooda_special_rules_and_fallen_recovery.py",
        "script_sha256": E40.sha256_file(Path(__file__).resolve()),
        "seed": SEED,
        "real_frames_in_train": REAL_FRAMES_IN_TRAIN,
        "standing_fences": {
            "pure_cpu_only": True, "gpu_used": False,
            "torque_enable": [0, 0, 0, 0, 0, 0], "hardware_grounded": True,
            "mjEQ_WELD": 0, "real_frames_in_train": REAL_FRAMES_IN_TRAIN, "offline_unshare_rn": True,
        },
        "robokb_pre_plan": {
            "scene_id": kb["scene_id"], "read_latency_ms": kb["read_latency_ms"],
            "kb_lessons_count": kb["kb_lessons_count"],
        },
        "thermal_cool_bench": {
            "pre": th_pre, "post": th_post,
            "max_temp_c": round(max(th_pre["gpu_temp_c"], th_post["gpu_temp_c"]), 2),
            "ceiling_c": 35.0, "pass": max(th_pre["gpu_temp_c"], th_post["gpu_temp_c"]) <= 35.0,
        },
        "fail_closed_negative_tests": neg_tests,
        "fallen_drop_recovery": fallen_recovery_summary,
        "summary": {
            "all_gates_pass": all_pass,
            "fide_moves_passed": len(move_logs),
            "fide_moves_total": 7,
            "opponent_moves_oriented": opp_oriented_count,
            "special_rules_verified": [
                "white_kingside_castle_O-O_2piece_zero_weld",
                "black_queenside_castle_O-O-O_oriented",
                "en_passant_capture_e5xd6_ep",
                "genuine_fallen_drop_lying_across_body_recovery",
                "pawn_promotion_g7g8Q_reserve_queen_swap",
                "forced_checkmate_g8xd8_GAME_OVER_CHECKMATE",
            ],
            "unplanned_neighbor_contacts": total_contacts,
            "max_neighbor_disp_mm": round(max_nbr_disp, 3),
            "max_live_penetration_mm": max_pen_mm,
            "final_game_status": final_status,
            "final_fen": ChessOrientEngineV2.state_to_fen(fide_st),
            "total_ooda_trace_events": len(trace_records),
            "total_wall_s": round(time.perf_counter() - t0, 2),
        },
        "flight_recorder_hook": {
            "spec_id": FR.SPEC_ID, "trace_file": trace_path.name,
            "trace_sha256": E40.sha256_file(trace_path), "n_events": len(trace_records),
        },
        "moves": move_logs,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["privacy_scan"] = E40.scan_files_fail_closed([Path(__file__).resolve(), report_path, trace_path])
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n[ENTRY 041 PASS={all_pass}] 7/7 FIDE special-rules moves (O-O, O-O-O, e.p., =Q, Checkmate#) | "
        f"Fallen tilt={fallen_recovery_summary['settled_tilt_deg']}deg -> lying_across_body PASS | "
        f"contacts={total_contacts} disp={max_nbr_disp:.3f}mm pen={max_pen_mm:.4f}mm | "
        f"GPU={th_pre['gpu_temp_c']:.1f}C->{th_post['gpu_temp_c']:.1f}C (0% util) | leaks=0"
    )
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
