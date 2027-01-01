# Pre-Registered Pass Bars — Real-to-Sim Grid v3.5 (Scene 2 Cluttered Desk + `EvGate` Object Priors + Dynamic Fidelity Tiers A/B/C)

- **Pre-Registered At:** `2027-01-01 13:06 CT` (`2027-01-01T19:06:00Z`) — BEFORE training Scene 2's dedicated `LibreYOLO26m-seg` specialist or executing any Grid v3.5 visual cell!
- **Related Decision Traces:** `DT-2026-12-31-002`, `DT-2026-12-31-003`, `DT-2026-12-31-009`, `DT-2026-12-31-011`
- **Parity Label:** `SO-101 only, TX-101 parity owed`
- **Hardware Safety Lock:** `Torque_Enable = [0, 0, 0, 0, 0, 0]`, `grounded = true` (100% offline simulation & passive bench verification; ZERO physical arm motion until Stage D sign-offs).

## 1. Non-Negotiable Core Doctrine (Unchanged from `bars_clean.md` & Grid v3.4)
1. **3T Local-Only Inference (`unshare -rn`):** `0` frontier API calls, `HF_HUB_OFFLINE=1`, `100%` permissive licenses (`Apache-2.0 / MIT / BSD / CC-BY-4.0`), `n_real_frames_in_train == 0`, strict `candidate_backbone_family != s8_ref_family`, and hard SHA-256 disjointness between onboarding/prior frames and sealed eval frames.
2. **One Dedicated Specialist Per Familiar Scene (Entry 018 Lock):** Scene 2 (`so101-cluttered-desk-scene2`) trains its OWN isolated `LibreYOLO26m-seg` specialist strictly on Scene 2 matched backgrounds (`0` real frames, `0` mixing with Scene 1 chess weights!), preserving `0.000` regression on Scene 1 (`V34_C1_light_dr_1280_ae`) and `<= 0.5 s` scene-entry adapter swap.
3. **Never Self-Certify PASS:** All local metrics are `bench-reported`; promotion requires independent dual-family blind judging (Muse/Claude + Grok) and `100%` trap catch.

## 2. Pre-Registered Controlled Ablation Matrix (`runs_v35/`)
| Cell ID | Priors Policy | Fidelity Tiers | Purpose |
|---|---|---|---|
| **`V35_C0_priors_off_uniform_tierA`** | `OFF` | Uniform Tier A (all 20 objects exact) | Zero-prior, uniform-fidelity control baseline |
| **`V35_C1_priors_on_bounded_uniform_tierA`** | `ON_BOUNDED` (`EvGate`, `<= 1.5 nats`, Bayes-debiased, 1-hop calibrated `G2` anchor `>= 0.95`, `UNKNOWN_RIGID` slack) | Uniform Tier A | Isolates `EvGate` object-prior recall/type gain & `0.0%` hallucination guarantee |
| **`V35_C2_priors_on_naive_control`** | `ON_NAIVE` (unbounded, prior enters existence — **NEGATIVE CONTROL!**) | Uniform Tier A | Proves naive prior injection fails hallucination traps (`NEG_PRIOR_*`) |
| **`V35_C3_priors_on_bounded_tiered_ABC`** | `ON_BOUNDED` (`EvGate`) | **Dynamic Tiers A/B/C** (4 Tier A exact, 8 Tier B triple-geometry keep-out, 8 Tier C kinematic `W_reach`-guarded background) | Full `DT-2026-12-31-011` flagship (compute/physics speedup + zero collision-envelope loss) |

## 3. Immutable Pre-Registered Pass Bars (Grid v3.5)
| Gate | Metric | Immutable Bar |
|---|---|---|
| **G1. Visual Detection & Masking (Scene 2 Specialist, `0` Real Frames)** | Scene 2 held-out multi-view `mAP50(M)` / `TOP` Tier-A IoU / `SIDE` Tier-A IoU | `mAP50(M) >= 0.90`, `TOP >= 0.68`, `SIDE >= 0.58`, `LOW_OPP >= 0.55` |
| **G2. `EvGate` Factorized Existence Firewall (`V35_C1` / `V35_C3`)** | Hallucinated object insertions on missing/empty trials; shadowed low-confidence recall delta vs `V35_C0`; ECE | **`hallucinated_insertions == 0` (`0.0%`)**, `delta_shadow_recall >= +0.10`, `ECE <= 0.08` |
| **G3. Tier B Triple-Geometry Safety (`V35_C3`)** | S8 containment across ALL 3 cameras (`top`, `side`, `low_opp`); contiguous protrusion; standard anti-bloat volume ratio | **`containment >= 0.995`** all 3 cams, **`protrusion <= 3 px`**, standard **`vol_ratio <= 2.5×`** |
| **G4. Tier C Kinematic `W_reach` Guard (`V35_C3`)** | All-link swept capsule `W_reach` clearance + topple margin; zero Tier C objects inside dilated `W_reach` | **`100%` (`8/8`) Tier C verified outside dilated `W_reach`**, `min_topple_margin >= 0.05 m` |
| **G5. Physics & Compute Gain (`V35_C3` vs `V35_C0`)** | `mjEQ_WELD == 0`, `raw_pen <= 2.0 mm`, `settle_pen <= 0.8 mm`, `drops == 0`, `topples == 0`; MuJoCo settle & R&C speedup | `0` welds, `settle_pen <= 0.8 mm`, **`>= 25%` MuJoCo settle speedup**, **`>= 50%` R&C object-unit reduction**, dynamic bitmask Tier B->A promotion **`<= 1.0 ms`** |
| **G6. Offline-vs-Online 3T Knowledge Cache Boundary** | Tier 1 SQLite lookup latency under `unshare -rn`, online USD cost, `scene_inventory_cluttered_desk_v1.json` validator | **`lookup <= 3.0 ms`**, **`online_cost_usd == 0.0`**, **`0` validator errors**, `0` outbound network calls |
| **G7. Runtime & VRAM Co-Residency** | Cold wall time, warm OODA latency, perception VRAM, co-resident peak with `Muse-Glimmer-1.5-30B` | `cold_wall <= 15.0 s`, `warm <= 1.0 s`, `perc_vram <= 1.5 GB`, `coresident <= 23.0 GiB`, `scene_switch <= 0.5 s` |
| **G8. Mandatory `7/7` `DT-2026-12-31-011` Negative Traps (`100%` Catch)** | `NEG_PRIOR_missing_subset`, `NEG_PRIOR_missing_in_shadow`, `NEG_PRIOR_ood_occupant`, `NEG_PRIOR_wrong_anchor_spoof`, `NEG_PRIOR_2hop_chain`, `NEG_TIERB_under_enclosed_clip`, `NEG_TIERC_reachable_misclassification` | **`7/7` (`100%`) caught by `V35_C1`/`V35_C3`** (and `V35_C2_naive` MUST fail `NEG_PRIOR_*` to prove trap discriminability!) |
| **G9. Scene 1 Zero-Regression Guarantee** | Scene 1 `V34_C1_light_dr_1280_ae` checkpoint SHA-256 unchanged (`b8776d2b...`) & `0.000` Scene 1 IoU drop | `delta_scene1_iou == 0.000` |
