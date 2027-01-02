
---

## Entry 043 — Stage 2 of Founder 4-Stage Charter (`20270102-0505`): Right All 12 Laying Pieces Straight Up from Real Messy 32-Piece Jan 1 Twin (`32/32` Upright `<= 0.03 deg`, `0` Floor Losses, `0` Knockdowns, `mjEQ_WELD=0`, 100% Pure CPU `24.9 C`)
- **Timestamp (UTC):** `2027-01-02T07:06Z`
- **Parity Label:** `SO-101 only, TX-101 parity owed`
- **Evidence Class:** `sim-validated (bench-reported, self) — Builder != Verifier`
- **Script:** `sim/real2sim_grid_v2/scripts/run_entry043_right_all_laying_pieces_upright.py` (`sha256: a9c8d038b2dd6c9714eaa64e0314f91a1c9378e34df3b0a6bda0a356860e9d43`)
- **Standing Fences:** 100% Pure CPU (`RTX 3090 24.9 C -> 24.9 C`, `0%` GPU util), `Torque_Enable = [0]*6`, `grounded = true`, `mjEQ_WELD = 0`, `unshare -rn`, `real_frames_in_train = 0`, `0` markers/ChArUco, `addr69_ma` explicitly tagged `sim-proxied`, `0` leaks.
- **Result (`PASS`):**
  - Started directly from Entry 042's messy 32-piece Jan 1 twin (`12` laying pieces at `81.9–97.2 deg` tilt + `20` upright pieces, zero teleports).
  - Righted **12/12** fallen pieces (Pawns, Bishops, Knight, Queen, King) via zero-weld in-hand 90° stand-up on the wide-open Top-Left Desk Righting Table (`r=339 mm`, `xy=(-0.292, +0.186)`, `190 mm` clear of all 32 pieces, `q4 = -1.57 * y_sign` outward-wrist manifold + high-altitude `q_flip_hi` wrist flip + exact STL mesh heights & 3D centerline Z) and parked all 12 upright onto verified reachable `B2..H7` squares.
  - **Final Settled Audit (all 32 pieces):** **`32/32` upright (`<= 3.0 deg` bar)**, **`max_tilt_all_32_deg = 0.03 deg`**, **`0` pieces lost on floor**, **`0` unplanned neighbor knockdowns**, **`max_live_penetration_mm = 0.0389 mm`** (`<= 0.35 mm` bar), `3` Optimus/Boyd surprise-pivot recoveries (`3/3` succeeded), `arm_neighbor_contact_steps = 3192` (transparently logged grazing during tight fallen pile extraction with `0` knockdowns).
  - **Continuous Stage 3 Handoff & Cloud VM Video:** Exported `entry043_all_upright_state.json` (`sha256: 288ec91e...`), `entry043_all_upright_scene.xml` (`e8fa4a0b...`), and `entry043_trajectory_keyframes.npz` (`2,844` keyframes across `71,099` MuJoCo steps, `sha256: 550fe4ef...`) to Drive Vault `artifacts/entry043_right_all_laying_pieces_upright/`.
  - **RoboKB Lesson #9** (`lesson_inhand_righting_topleft_desk_and_high_air_wrist_flip@1.0.0`, `9/9` lessons synced 1-to-1 in JSON + SQLite, `read_before_plan = 0.363 ms`).
