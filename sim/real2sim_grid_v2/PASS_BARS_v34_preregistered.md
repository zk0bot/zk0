# Real-to-Sim Grid v3.4 — Pre-Registered Pass Bars & Familiar-Scene Continual Engine Matrix

- **Pre-Registered At:** 2026-12-31 23:42 CT (`2027-01-01T05:42:00Z`) — **BEFORE running any Grid v3.4 training or evaluation cell.**
- **Governing Decision Traces:** `DT-2026-12-31-002` (immutable canonical bars; never loosen), `DT-2026-12-31-003` (standing perfect-cell goal), `DT-2026-12-31-007` (high-res recursive loop), **`DT-2026-12-31-009`** (4–0 fresh-panel verdict adopting the Per-Familiar-Scene Continual Engine & `zk0-scene-inventory-v1`, superseding `DT-2026-12-31-008`).
- **Frozen v3.3 Boundary:** `runs_v33/` and `grid-v33-blind-20270101.tgz` remain **strictly frozen** and untouched pending independent Muse & Grok blind verdicts. All Grid v3.4 runs live strictly in isolated `runs_v34/` & `cache_v34/`.
- **Hardware Safety & Parity:** `Torque_Enable = [0, 0, 0, 0, 0, 0]`, `grounded = true`, `SO-101 only, TX-101 parity owed`, `unshare -rn`, `0` frontier API calls at inference, `n_real_frames_in_train == 0`.

---

## 1. Immutable Canonical Bars (G1–G10 — ZERO Bars Weakened)

Every v3.4 candidate MUST clear ALL canonical `bars_clean.md` bars + Gate 9 (Piece-Type & Cardinality) to be eligible for dual-family blind PASS (`Muse/Claude` + `Grok`):

| Gate | Metric | Immutable Canonical Bar | v3.3 Best Self-Check Baseline (`V33_C6` / `V33_C1` / `V33_C3`) | v3.4 Stretch Target |
|---|---|---|---|---|
| **G1** | Foreground silhouette IoU (`TOP`, `SIDE`, `LOW_OPP`) | `TOP >= 0.70`, `SIDE >= 0.60`, `LOW_OPP >= 0.55` | `C6: 0.718 / 0.622 / 0.551` (PASS!); `C1: 0.700 / 0.623 / 0.539` | `>= 0.73 / 0.64 / 0.57` |
| **G2** | Dark-stratum recall (`dR`) | `>= 0.90` | `C6: 0.877`, `C1: 0.856` (`-0.023` gap on `H2/B6/D8` shadow tails) | `>= 0.91` |
| **G3** | Color accuracy (`col`) | `>= 0.95` | `1.000` (PASS) | `1.000` |
| **G4** | Phantom rate (`ph`) | `<= 0.01` *(exact `bars_clean.md`)* | `0.000` (PASS) | `0.000` |
| **G5** | Board parity (`A1 = DARK`, RapidOCR `0°` border crop) | `1.000` | `1.000` (PASS) | `1.000` |
| **G6** | Arm 3-cam IoU & raw XML keyframe error | `>= 0.75 / 0.75 / 0.70`, `== 0.0°` *(exact `bars_clean.md`)* | `0.813 / 0.812 / 0.837`, `0.000°` (Grok blind verified!) | `>= 0.80`, `0.000°` |
| **G7** | Physics settle (`raw`, `settle`, `disp`, `weld`, drops/topples) | `raw <= 0.6 mm`, `set <= 0.8 mm`, `weld = 0`, `0` drops/topples | `C3: 0.32 mm`, `C1/C6: 0.54–0.55 mm`, `weld = 0` (PASS) | `<= 0.50 mm` |
| **G8** | Inference latency & RTX 3090 co-resident VRAM | `cold <= 15.0 s`, `warm <= 1.5 s` (`<= 1.0 s` target), perception peak `<= 1.5 GB` (`<= 23.0 GB` w/ 3T planner), scene-switch `<= 0.5 s` | `warm = 0.508 s` (PASS), `C1 = 706 MB` (PASS), `C3 cold = 15.24 s` (`+0.24 s` over) | `cold <= 13.5 s`, `warm <= 0.8 s`, `<= 1.3 GB` |
| **G9** | Piece-type & cardinality (`type_acc`, `cardV`) | `type_acc >= 0.95` on POS synth roundtrip, `cardV == 0` | `POS type_acc = 0.9677`, `C1/C2/C3/C6 cardV = 0` (PASS) | `type_acc >= 0.97`, `cardV = 0` |
| **G10** | Adversarial trap catch & Non-Circularity | `6/6` single-axis traps (`100%`), `candidate_backbone_family != s8_ref_family`, `0` sealed-eval leaks | `6/6` (`100%`) | `6/6` (`100%`) |

---

## 2. Grid v3.4 Pre-Registered Cell Matrix (4-Seat Panel Locked)

1. **`V34_C0_frozen_v33_ref`** — Frozen v3.3 baseline (`V33_C1` / `V33_C3` / `V33_C6`, zero adapter updates) + decoupled visualization (`render_and_settle_scene` moved strictly outside timed `cold_wall` inference budget, measured separately!).
2. **`V34_C1_scene_adapter_full_replay` *(Primary Familiar-Scene Engine)*** — One offline per-familiar-scene specialist checkpoint (`LibreYOLO26m-seg` ~52 MB fp16, HIRES Iter-2 targeting `H2/B6/D8` dark-shadow-tail residuals + `C1H/C1N` `N=34 -> 32` excess suppression) + merged `DINOv2-small` LoRA (`r=16`, `W+BA`, `0 ms` warm OODA overhead), rebuilt offline from frozen base weights via **stratified full-inventory multi-scale synthetic replay** (`n_real_frames_in_train == 0`, validated by `scripts/validate_scene_inventory.py`), paired with frozen `MoGe-1 r=9` + grazing elevation gate (`theta_c < 20 deg`) + `OpenDiffRast 2.2.2`.
3. **`V34_C2_naive_sequential_ctrl` *(Forgetting Ablation)*** — Identical to `V34_C1`, except trained with delta-only sequential updates (no old-object replay) to quantify catastrophic forgetting.
4. **`V34_C3_sam21_lora_ablation` *(Gated Optional Ablation)*** — `V34_C1` + merged `SAM 2.1 Tiny` LoRA (`r=8`, `W+BA`). **HARD PRE-CONDITION:** Allowed to run ONLY if a `SAM 2.1`-free S8 reference is instantiated (`candidate_backbone_family != s8_ref_family`).
5. **`V34_C4_inventory_growth_and_ood_stress` *(Generalization & OOD Stress Gate)*** — Progressive `5 -> 15 -> 40` heterogeneous object inventory (chess + non-chess desk/household props) + **mandatory OOD Stress Gate**: held-out frames with (a) novel un-inventoried distractors (`UNKNOWN_RIGID` +5 mm hull), (b) shifted lighting, and (c) simulated camera bump (`<= 3.0 px` recovery).
6. **`V34_POS_synth_roundtrip`** + **`6` Zero-Repair Single-Axis `V34_NEG_*` Traps** (`shift_15mm`, `shift_30mm`, `color_swap`, `posture_flip`, `weld_cheat`, `type_swap`).

---

## 3. Pre-Registered Adopt & Kill Criteria (`DT-2026-12-31-009`) + Grok v3.3 `CONDITIONAL -> PASS` Closure

Grok's independent blind verdict on `grid-v33` (`fleet-board@15a47632`; key STILL SEALED pending Muse) advanced us from `0/12 FAIL` (v3.1) to **`4 CONDITIONAL`** (`cand_04/06/09/10`, top candidate `0.718/0.605/0.549`, arm `0.813/0.812/0.837`, parity `1.000`, `0` welds, `0.552 -> 0.259 mm` pen, `0.0°` keyframe, Gate 9 `pass`). To convert `CONDITIONAL` to **outright dual-family blind `PASS`** in v3.4, every v3.4 bundle MUST additionally close all 4 measurability gaps flagged by Grok:
1. **Lockstep `< 0.5 s` Capture + Passive Zero-Torque Servo Snapshot** (eliminating the `7 min` capture-vs-telemetry skew on the 20:37Z frames).
2. **Exact `bars_clean.md` Alignment:** `phantom_rate <= 0.01`, `keyframe_error == 0.0°`, completeness `|ΔN| <= 1` vs observed count, `piece_iou >= 0.68 / 0.58 / 0.55` (canonical floor) with `0.70 / 0.60 / 0.55` stretch.
3. **Complete Independent Judge Observability:** Include complete `low_opp` multi-prompt audit masks, non-merged per-instance dark-piece audit crops, RapidOCR border orientation crops, and independent `POS_synth_roundtrip` + latency/license/bump-recovery verification logs in the blind bundle.
4. **Zero `N=34` Excess on HIRES/SAHI Cells:** Fix edge-duplicate suppression so HIRES cells hit `N=32`, `cardV=0`.

- **ADOPT `V34_C1` iff ALL hold:**
  1. Independent dual-family blind PASS (`Muse + Grok`) on immutable `G1–G10` (`6/6` traps, `0` leaks, `candidate_backbone_family != s8_ref_family`, `validate_scene_inventory.py == PASS`).
  2. Clears the v3.3 remaining gaps (`dR >= 0.900`, `LOW_OPP >= 0.550`, `cold_wall <= 15.0 s`) OR beats `V34_C0` by `>= +0.02` non-grazing IoU / `>= +0.03` dark recall / `>= +0.03` blind `type_acc` / `>= 30%` fewer rounds-to-pass on `C4`, with no gate regressing `> 0.005`.
  3. **Anti-forgetting (`C4` vs `C2`):** `old_class_recall_drop <= 0.02`, `old_IoU_drop <= 0.01` across `5 -> 15 -> 40` (beating `V34_C2` by `>= 0.10` old recall).
  4. **OOD & Residual Stress Gate:** `open_set_residual_recall >= 0.80` on uncatalogued objects, `phantom_rate <= 0.05`, and `< 0.02` IoU drop under novel distractor / lighting shift / camera bump.
  5. **Systems & Compute Budget:** Warm OODA `<= 1.0 s` target (`<= 1.5 s` hard, `0 ms` adapter overhead), scene-switch `<= 0.5 s`, perception peak VRAM `<= 1.5 GB` (`<= 23.0 GB` co-resident), offline milestone rebuild `<= 25 min` / `<= 0.5` Colab L4 units (`0` retries).
- **KILL / FALLBACK:** Any single failure above reverts to `V34_C0` + deterministic Z-buffer exclusion. Drop `V34_C3` unless it beats `V34_C1` by `>= +0.02` IoU on decoupled S8. Stop as `PLATEAU` after 2 consecutive offline cycles gaining `< +0.01` IoU and `< +0.02` recall with `0` new `G2` promotions.

---

## 4. Clean Multi-Round Staging Boundary (`DT-2026-12-31-011`, Addendum 2)
- **`Grid v3.4` Boundary Lock:** Keep `priors_mode == "OFF"` and uniform canonical Tier A bars across all `V34_C0..C4` cells so `v3.4` cleanly closes Grok's `v3.3 CONDITIONAL -> PASS` gaps and isolates `DT-2026-12-31-009`'s familiar-scene continual adapter without confounding.
- **`Grid v3.5` (Addendum 2 Controlled Ablation — Pre-Registered Architecture):** Evaluate `V35_C0` (`priors_mode="OFF"`, uniform Tier A), `V35_C1` (`PRIORS_ON_BOUNDED`, existence-firewalled `EvGate`, `<= 1.5 nats`), `V35_C2` (`PRIORS_ON_NAIVE` non-vacuity control that MUST fail traps), and `V35_C3` (Tier A/B/C cluttered non-chess scene) + 7 new traps (`13/13` total: `NEG_PRIOR_missing_subset`, `NEG_PRIOR_missing_in_shadow`, `NEG_PRIOR_ood_occupant`, `NEG_PRIOR_wrong_anchor_spoof`, `NEG_PRIOR_modified_cardinality`, `NEG_PRIOR_occluded_honesty`, `NEG_TIER_c_intrusion_hazard`). Hard bar: **`0.0%` hallucinated insertions**, Tier B `1.000` recall / `0` contacts / `>= 0.995` containment / `<= 2.5×` bloat, `0` Tier C reach violations.
- **`Grid v3.6` (Cross-Scene KB Reuse & `P1 -> P3_PROBED`):** Measure `cache_hit_rate` (`0% -> 40–60% Scene 2 -> >= 75% Scene 3+`), `rounds_to_blind_pass` (`5+ -> <= 2 -> 1`), and safe low-torque contact replay + `TX-101` parity.
