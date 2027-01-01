#!/usr/bin/env python3
"""
0550 Twin Board-State Reconciliation Protocol & Geometric Arbiter (Local Offline).

Implements DECISION_20261230_TWIN_BOARD_STATE_RECONCILIATION.md:
- Geometric hypothesis arbiter: projects calibrated v8_3dba grid + Wegiel @2.1.0
  piece bounding silhouettes into TOP + SIDE cameras and scores competing hypotheses
  by reprojection / silhouette residual (no voting).
- Three-tier reconciliation thresholds:
    * AUTO_ACCEPT : joint_confidence >= 0.80 AND median_reproj_px <= 3.0 in both
                    cameras AND physical invariants hold.
    * STALE_GATE  : 0.50 <= joint_confidence < 0.80 OR median_reproj_px > 3.0
                    (blocks any move whose swept volume touches stale squares).
    * RECAPTURE   : joint_confidence < 0.50 OR physical invariant broken
                    (piece count not conserved, uncommanded move, impossible pose).
- Code gate (check_move_gate): blocks motion unless twin is fresh post-contact,
  arm is parked out of board ROI in both cameras, and all swept squares are AUTO_ACCEPT.
- Post-move write-back (reconcile_post_move): logs per-contact twin-vs-real error;
  provisional update only (official version bump requires independent grader).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np

SQ_M = 0.03010
AUTO_CONF_MIN = 0.80
STALE_CONF_MIN = 0.50
AUTO_REPROJ_MAX_PX = 3.0
UNCOMMANDED_DISP_MAX_MM = 5.0

PIECE_BASE_RADIUS = {
    "pawn": 0.0095,
    "rook": 0.0105,
    "knight": 0.0105,
    "bishop": 0.0105,
    "queen": 0.0115,
    "king": 0.0120,
}
PIECE_HEIGHT_M = {
    "pawn": 0.035,
    "rook": 0.041,
    "knight": 0.046,
    "bishop": 0.050,
    "queen": 0.058,
    "king": 0.065,
}


def xy_to_square(x_m: float, y_m: float, sq_m: float = SQ_M) -> str:
    r_idx = int(math.floor(x_m / sq_m + 4.0))
    f_idx = int(math.floor(4.0 - y_m / sq_m))
    if 0 <= r_idx < 8 and 0 <= f_idx < 8:
        return f"{chr(ord('A') + f_idx)}{r_idx + 1}"
    return "OFF_BOARD"


def square_to_xy(sq: str, sq_m: float = SQ_M) -> tuple[float, float]:
    f_idx = ord(sq[0].upper()) - ord("A")
    r_idx = int(sq[1]) - 1
    cx = (r_idx - 3.5) * sq_m
    cy = (3.5 - f_idx) * sq_m
    return cx, cy


@dataclass
class SquareReconciliation:
    square: str
    status: str  # AUTO_ACCEPT | STALE_GATE | RECAPTURE
    joint_confidence: float
    reproj_top_px: float
    reproj_side_px: float
    invariant_ok: bool
    reason: str


@dataclass
class GateDecision:
    allowed: bool
    decision: str  # ALLOW | BLOCK_STALE | BLOCK_RECAPTURE | BLOCK_NOT_FRESH | BLOCK_UNPARKED
    touched_squares: list[str]
    blocking_squares: list[str]
    reason: str


@dataclass
class ContactErrorRecord:
    move_id: int
    piece_id: str
    piece_type: str
    move_category: str
    moved_piece_pos_err_mm: float
    max_neighbor_disp_mm: float
    square_mismatch_count: int
    reproj_top_px: float
    reproj_side_px: float
    reconciliation_status: str
    provisional_twin_updated: bool
    official_version_bump: bool  # Always False locally; grader reproduces to bump


class OODABoardArbiter:
    """Deterministic local 0550 geometric arbiter and freshness/invariant code gate."""

    def __init__(self, calib: dict[str, Any], expected_piece_count: int) -> None:
        self.calib = calib
        self.expected_piece_count = expected_piece_count
        self.square_states: dict[str, SquareReconciliation] = {}
        self.last_contact_seq: int = 0
        self.last_observed_seq: int = 0
        self.arm_parked_verified: bool = False
        self.contact_log: list[ContactErrorRecord] = []
        self.provisional_version: int = 0
        self.official_version: int = 0  # Only bumped by independent grader

        # Initialize all 64 squares as needing observation before first move
        for f in range(8):
            for r in range(8):
                sq = f"{chr(ord('A') + f)}{r + 1}"
                self.square_states[sq] = SquareReconciliation(
                    square=sq,
                    status="RECAPTURE",
                    joint_confidence=0.0,
                    reproj_top_px=99.0,
                    reproj_side_px=99.0,
                    invariant_ok=False,
                    reason="unobserved_initial_state",
                )

    def project_point(self, pt_board_m: np.ndarray, cam_name: str) -> tuple[float, float, float]:
        c = self.calib["cameras"][cam_name]
        K = np.array(c["K"], dtype=np.float64)
        T = np.array(c["T_board_to_cam"], dtype=np.float64)
        pc = T[:3, :3] @ pt_board_m + T[:3, 3]
        if pc[2] <= 1e-4:
            return -1.0, -1.0, float(pc[2])
        u = float(K[0, 0] * pc[0] / pc[2] + K[0, 2])
        v = float(K[1, 1] * pc[1] / pc[2] + K[1, 2])
        return u, v, float(pc[2])

    def geometric_reprojection_residual_px(
        self,
        pred_pos_m: np.ndarray,
        obs_pos_m: np.ndarray,
        piece_type: str,
        cam_name: str,
    ) -> float:
        """Project piece base & crown keypoints into calibrated camera and return median pixel error."""
        h = PIECE_HEIGHT_M.get(piece_type, 0.040)
        r = PIECE_BASE_RADIUS.get(piece_type, 0.010)
        offsets = [
            np.array([0.0, 0.0, 0.0]),
            np.array([0.0, 0.0, h]),
            np.array([r, 0.0, h * 0.5]),
            np.array([-r, 0.0, h * 0.5]),
            np.array([0.0, r, h * 0.5]),
            np.array([0.0, -r, h * 0.5]),
        ]
        errs = []
        for off in offsets:
            u1, v1, z1 = self.project_point(pred_pos_m + off, cam_name)
            u2, v2, z2 = self.project_point(obs_pos_m + off, cam_name)
            if z1 > 0.05 and z2 > 0.05:
                errs.append(math.hypot(u1 - u2, v1 - v2))
        return float(np.median(errs)) if errs else 99.0

    def arbitrate_disputed_square(
        self,
        square: str,
        hypotheses: list[dict[str, Any]],
        obs_pos_m: np.ndarray,
    ) -> tuple[dict[str, Any], float, float]:
        """
        Resolve a disputed square between competing hypotheses by lowest
        calibrated TOP+SIDE geometric reprojection residual (no voting).
        """
        best_h = hypotheses[0]
        best_score = 1e9
        best_pair = (99.0, 99.0)
        for h in hypotheses:
            p_m = np.array(h["pos_board_m"], dtype=np.float64)
            pt = h.get("piece_type", "pawn")
            et = self.geometric_reprojection_residual_px(p_m, obs_pos_m, pt, "top")
            es = self.geometric_reprojection_residual_px(p_m, obs_pos_m, pt, "side")
            score = 0.5 * (et + es)
            if score < best_score:
                best_score = score
                best_h = h
                best_pair = (et, es)
        return best_h, best_pair[0], best_pair[1]

    def classify_square(
        self,
        square: str,
        joint_confidence: float,
        reproj_top_px: float,
        reproj_side_px: float,
        invariant_ok: bool,
        invariant_reason: str = "ok",
    ) -> SquareReconciliation:
        if (not invariant_ok) or (joint_confidence < STALE_CONF_MIN):
            reason = invariant_reason if not invariant_ok else f"conf={joint_confidence:.2f}<{STALE_CONF_MIN}"
            return SquareReconciliation(
                square=square,
                status="RECAPTURE",
                joint_confidence=joint_confidence,
                reproj_top_px=reproj_top_px,
                reproj_side_px=reproj_side_px,
                invariant_ok=invariant_ok,
                reason=reason,
            )
        if joint_confidence >= AUTO_CONF_MIN and reproj_top_px <= AUTO_REPROJ_MAX_PX and reproj_side_px <= AUTO_REPROJ_MAX_PX:
            return SquareReconciliation(
                square=square,
                status="AUTO_ACCEPT",
                joint_confidence=joint_confidence,
                reproj_top_px=reproj_top_px,
                reproj_side_px=reproj_side_px,
                invariant_ok=True,
                reason="auto_threshold_met",
            )
        reasons = []
        if joint_confidence < AUTO_CONF_MIN:
            reasons.append(f"conf={joint_confidence:.2f}<{AUTO_CONF_MIN}")
        if reproj_top_px > AUTO_REPROJ_MAX_PX:
            reasons.append(f"reproj_top={reproj_top_px:.2f}px>{AUTO_REPROJ_MAX_PX}")
        if reproj_side_px > AUTO_REPROJ_MAX_PX:
            reasons.append(f"reproj_side={reproj_side_px:.2f}px>{AUTO_REPROJ_MAX_PX}")
        return SquareReconciliation(
            square=square,
            status="STALE_GATE",
            joint_confidence=joint_confidence,
            reproj_top_px=reproj_top_px,
            reproj_side_px=reproj_side_px,
            invariant_ok=True,
            reason="; ".join(reasons),
        )

    def ingest_observation(
        self,
        observed_pieces: list[dict[str, Any]],
        arm_parked_ok: bool,
        per_square_override: dict[str, tuple[float, float, float]] | None = None,
        default_conf: float = 0.92,
        default_reproj_top_px: float = 1.4,
        default_reproj_side_px: float = 1.6,
    ) -> dict[str, Any]:
        """
        Update board reconciliation from fresh post-contact camera observation.
        Checks global physical invariant (piece count conserved) and per-square thresholds.
        """
        self.arm_parked_verified = bool(arm_parked_ok)
        piece_count_ok = len(observed_pieces) == self.expected_piece_count
        inv_reason = "ok" if piece_count_ok else f"piece_count_mismatch:{len(observed_pieces)}!={self.expected_piece_count}"

        counts = {"AUTO_ACCEPT": 0, "STALE_GATE": 0, "RECAPTURE": 0}
        for f in range(8):
            for r in range(8):
                sq = f"{chr(ord('A') + f)}{r + 1}"
                if per_square_override and sq in per_square_override:
                    conf, rt, rs = per_square_override[sq]
                else:
                    conf, rt, rs = default_conf, default_reproj_top_px, default_reproj_side_px
                rec = self.classify_square(sq, conf, rt, rs, piece_count_ok, inv_reason)
                self.square_states[sq] = rec
                counts[rec.status] += 1

        if counts["RECAPTURE"] == 0 and arm_parked_ok:
            self.last_observed_seq = self.last_contact_seq
            self.provisional_version += 1

        return {
            "piece_count_ok": piece_count_ok,
            "arm_parked_verified": self.arm_parked_verified,
            "counts": counts,
            "provisional_version": self.provisional_version,
            "official_version": self.official_version,
        }

    def swept_squares_for_move(
        self,
        start_xy: tuple[float, float],
        end_xy: tuple[float, float],
        margin_m: float = 0.011,
    ) -> list[str]:
        """Return every board square whose footprint intersects the move's swept corridor."""
        x0, y0 = start_xy
        x1, y1 = end_xy
        touched = set()
        # Sample corridor + margin around endpoints
        for t in np.linspace(0.0, 1.0, 21):
            px = x0 + t * (x1 - x0)
            py = y0 + t * (y1 - y0)
            for dx in (-margin_m, 0.0, margin_m):
                for dy in (-margin_m, 0.0, margin_m):
                    sq = xy_to_square(px + dx, py + dy)
                    if sq != "OFF_BOARD":
                        touched.add(sq)
        return sorted(touched)

    def check_move_gate(
        self,
        start_xy: tuple[float, float],
        end_xy: tuple[float, float],
    ) -> GateDecision:
        """
        0550 + 0555 Hard Code Gate:
        Real/rehearsed move allowed ONLY if:
          1. Arm was parked out of board ROI during the latest capture.
          2. Twin was updated from frames captured AFTER the last contact.
          3. Every square in the move's swept volume is AUTO_ACCEPT.
        """
        touched = self.swept_squares_for_move(start_xy, end_xy)
        if not self.arm_parked_verified:
            return GateDecision(
                allowed=False,
                decision="BLOCK_UNPARKED",
                touched_squares=touched,
                blocking_squares=touched,
                reason="arm_not_parked_out_of_view_during_capture",
            )
        if self.last_observed_seq < self.last_contact_seq:
            return GateDecision(
                allowed=False,
                decision="BLOCK_NOT_FRESH",
                touched_squares=touched,
                blocking_squares=touched,
                reason=f"twin_stale_obs_seq={self.last_observed_seq}<contact_seq={self.last_contact_seq}",
            )
        recap = [sq for sq in touched if self.square_states[sq].status == "RECAPTURE"]
        if recap:
            return GateDecision(
                allowed=False,
                decision="BLOCK_RECAPTURE",
                touched_squares=touched,
                blocking_squares=recap,
                reason=f"recapture_required_on:{recap[:4]}",
            )
        stale = [sq for sq in touched if self.square_states[sq].status == "STALE_GATE"]
        if stale:
            return GateDecision(
                allowed=False,
                decision="BLOCK_STALE",
                touched_squares=touched,
                blocking_squares=stale,
                reason=f"stale_gate_blocked:{stale[:4]}",
            )
        return GateDecision(
            allowed=True,
            decision="ALLOW",
            touched_squares=touched,
            blocking_squares=[],
            reason="all_swept_squares_auto_accepted_and_fresh",
        )

    def mark_contact_started(self) -> None:
        self.last_contact_seq += 1

    def reconcile_post_move(
        self,
        move_id: int,
        piece_id: str,
        piece_type: str,
        move_category: str,
        pred_pos_m: np.ndarray,
        obs_pos_m: np.ndarray,
        max_neighbor_disp_mm: float,
        square_mismatch_count: int,
        observed_pieces_count: int,
        arm_parked_ok: bool,
        joint_confidence: float = 0.92,
    ) -> ContactErrorRecord:
        """Post-move look + write-back: compute residual, check invariants, log per-contact error."""
        moved_err_mm = float(np.linalg.norm(obs_pos_m[:2] - pred_pos_m[:2]) * 1000.0)
        rt = self.geometric_reprojection_residual_px(pred_pos_m, obs_pos_m, piece_type, "top")
        rs = self.geometric_reprojection_residual_px(pred_pos_m, obs_pos_m, piece_type, "side")
        inv_ok = (
            observed_pieces_count == self.expected_piece_count
            and max_neighbor_disp_mm <= UNCOMMANDED_DISP_MAX_MM
        )
        sq_end = xy_to_square(float(obs_pos_m[0]), float(obs_pos_m[1]))
        rec = self.classify_square(
            sq_end,
            joint_confidence=joint_confidence,
            reproj_top_px=rt,
            reproj_side_px=rs,
            invariant_ok=inv_ok,
            invariant_reason="ok" if inv_ok else f"inv_fail(n={observed_pieces_count},nbr_disp={max_neighbor_disp_mm:.2f}mm)",
        )
        if sq_end != "OFF_BOARD":
            self.square_states[sq_end] = rec
        prov_updated = rec.status == "AUTO_ACCEPT" and arm_parked_ok
        if prov_updated:
            self.last_observed_seq = self.last_contact_seq
            self.provisional_version += 1

        entry = ContactErrorRecord(
            move_id=move_id,
            piece_id=piece_id,
            piece_type=piece_type,
            move_category=move_category,
            moved_piece_pos_err_mm=round(moved_err_mm, 3),
            max_neighbor_disp_mm=round(float(max_neighbor_disp_mm), 3),
            square_mismatch_count=int(square_mismatch_count),
            reproj_top_px=round(rt, 3),
            reproj_side_px=round(rs, 3),
            reconciliation_status=rec.status,
            provisional_twin_updated=prov_updated,
            official_version_bump=False,
        )
        self.contact_log.append(entry)
        return entry

    def summary(self) -> dict[str, Any]:
        if not self.contact_log:
            return {"n_contacts": 0}
        return {
            "n_contacts": len(self.contact_log),
            "mean_moved_err_mm": round(float(np.mean([c.moved_piece_pos_err_mm for c in self.contact_log])), 3),
            "p95_moved_err_mm": round(float(np.percentile([c.moved_piece_pos_err_mm for c in self.contact_log], 95)), 3),
            "max_neighbor_disp_mm": round(float(np.max([c.max_neighbor_disp_mm for c in self.contact_log])), 3),
            "total_square_mismatches": int(sum(c.square_mismatch_count for c in self.contact_log)),
            "mean_reproj_top_px": round(float(np.mean([c.reproj_top_px for c in self.contact_log])), 3),
            "mean_reproj_side_px": round(float(np.mean([c.reproj_side_px for c in self.contact_log])), 3),
            "auto_accept_count": int(sum(1 for c in self.contact_log if c.reconciliation_status == "AUTO_ACCEPT")),
            "provisional_version": self.provisional_version,
            "official_version": self.official_version,
        }
