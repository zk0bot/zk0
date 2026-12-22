# Experiment V5 Arm 1b — Freeze v2 Launch Record (`v5-arm1b-freeze-v2-15k-20261222`)

**Branch:** `experiment/v5-arm1b-freeze-v2-20261222` (dedicated public experiment record branch; **not a PR** — index/`RESULTS.md` integration follows the standard route once evaluation readouts land).
**Base:** `main` @ `92fe2384062c587c229b08d01d8d4ad8efa19f8b`.
**Canonical Sealed Manifests (DRY — hosted on Hugging Face, CC BY 4.0):** [`zk0bot/v5-freeze-v2-sealed-20261222`](https://huggingface.co/datasets/zk0bot/v5-freeze-v2-sealed-20261222) (no JSONL copies are stored in GitHub).
**Supersedes:** [`zk0bot/v5-segment-freeze-candidate-20261221`](https://huggingface.co/datasets/zk0bot/v5-segment-freeze-candidate-20261221) (pre-census candidate package; never training data).
**Training Launch Status:** **LIVE** (`real_v5_training_launched: true`, launched `2026-12-22 11:22 CT` / `2026-12-22T17:22:46Z`).

---

## 1. Governing Ruling & Authority

- **Founder GO Ruling (`2026-12-22 08:41 CT`):** *"GO — launch V5 when the gates clear, no further card."*
- **Authorized Run:** `Arm 1b` (`segment-v2-uniform-v1`, Arm 1 recipe, text-only subgoal + raw RGB, `15,000` steps, `batch_size=32`, full-state atomic checkpoints every `3,000` steps).
- **Rulings Lock:** `V5_FOUNDER_RULINGS_LOCK_20261222.json` — post-launch attestation SHA-256 `2dea6662a583f66c0cbd1532ceabbc3bbef2ad9e0f2c59c8a1e42c407bacc00f` (`real_v5_training_launched: true`, flipped only after all four gates returned `VERIFIED_PASS` and launch sidecars were independently verified).
- **Disclosed & Accepted Eval Exception:** `cable_clip` eval holdout is `3 real + 0 sim` in Freeze v2 (explicitly disclosed and accepted in the Founder `2026-12-22 08:41 CT` GO ruling). Post-launch, Step B Wave 2 certified an additional `46` cross-family BOTH-CLEAN `cable_clip` segments (`30` train + `16` disjoint sim eval), held as supplement stock without mutating Freeze v2 or disturbing the live run.

---

## 2. Pre-Launch Gates 1–4 (`ALL VERIFIED_PASS`)

| Gate | Verdict | Report / Primary Artifact | Verified SHA-256 | Key Measured Evidence |
|---|---|---|---|---|
| **Gate 1 — Freeze v2 Seal & Independent Read-Back** | **`VERIFIED_PASS`** | `V5_FREEZE_V2_SEAL_SUMMARY_20261222.json` | `51caa5c2defe90484af482702dcf68605137524a0484642f559c08c70a875453` | Independent separate-context read-back: `0` mismatches across all 6 sealed artifacts, all dual counts (`1,154` train / `963` eps + `61` eval / `47` eps), `0` `wonder_x2`, `0` PNG-only, `0` Sealed-50/eval overlaps, `0` S4-B banned tokens (`30`-set), `100%` verified 64-hex `brief_sha256`, `eye_drops` promoted to `2r+5s`. |
| **Gate 2 — DQ Panel Reconciliation & Condition Discharge** | **`VERIFIED_PASS`** | `V5_DQ_RECONCILIATION_V2_SEALED_20261222.md` | `83dd1afb90cf9b8779dfe7811bf20d4335e168457d77929497da961a07d860b8` *(public scrubbed: `7900a83d9630d664164c1b5312c5d4371ebec8ac2f4c73814ed7a24468d2b41a`)* | Reconciled two blind DQ panel seats (Seat 1 `REVISE` `C1–C6`, Seat 2 `CONDITIONAL_PASS` `(a)–(f)`). All 6 binding conditions `(a)–(f)` discharged on evidence (`task_goal_verified` stripped/quarantined; `"70 WHOLE_TASK"` claim withdrawn; `s4bbloc16_0525` excluded; BLOC16 footnotes preserved; $\alpha=0.5$ `place_release` cap locked). |
| **Gate 4 — Apples-to-Apples Pre-Flight** | **`VERIFIED_PASS`** | `V5_GATE4_PREFLIGHT_REPORT_V2_20261222.json` | `3ba264f0fd6e81a3f185e1e1592585bde475e138e0ff5fd0f7941a10417db6d2` | `1,154/1,154` train + `61/61` eval (`100.0%`) trajectory resolution (`1,147` unique MP4s decode-verified, `0` dropped, `0` corrupt, `0` OOB, `0` unit mismatches); train-only stats `V5_FREEZE_V2_POOLED_STATS_TRAIN_ONLY.safetensors` (`4d43a4649845413c7278251f56eb0dcf7a21fb0f215cf3acd382f16ef4c58d1e`, `42,740` train frames, `0` eval rows); locked `tokenizer_max_length=384` (`max_tokens=369`, `0.0%` truncation vs `58.06%` at legacy `48`); `15,000`-step seeded histogram (`480,000` draws): `place_release=14.97%` (`1.4081x <= 2.0x`), `compound+step4b=6.89% <= 25%`, max deviation `0.0618 pp`. |
| **Gate 3 — Miniature Confirmation on Exact Sealed Manifest** | **`VERIFIED_PASS`** | `V5_GATE3_MINIATURE_CONFIRMATION_REPORT_V2_20261222.json` | `e78b2f903bb948e7ba976aaa0b4c02a125d14f0d85c8fb31e8411bdf85337a55` | `300` steps on exact sealed manifest (`2-cam`: `952`, `3-cam`: `7,871`, `5-cam`: `777`; all 3 granularities exercised); real `SIGTERM` kill-resume drill at `step 150` (`rc=143`, resumed `step 151`, AdamW `step=150`, LR match `<1e-12`, RNG restored, pre-kill 10-step loss `0.302709` vs post-resume `0.301877`, `ckpt-000150` manifest `db1642e7…`); `ckpt-000300` reload dry-check (`[1, 50, 6]`, all finite, `0.169s`, explicitly labeled `DRY_CHECK_ONLY_NOT_V5_EVAL_READOUT`). |

---

## 3. Sealed Freeze v2 Manifests & Provenance (Hosted on Hugging Face)

All manifests and supporting JSON/Markdown records belong canonically to [`zk0bot/v5-freeze-v2-sealed-20261222`](https://huggingface.co/datasets/zk0bot/v5-freeze-v2-sealed-20261222) (CC BY 4.0). To keep public repositories free of private local paths without mutating the live training host's sealed archive, `V5_FREEZE_V2_SEAL_SUMMARY_20261222.json` and `V5_ARM1B_RUN_CONFIG_LOCKED_V2_20261222.json` are published byte-identical, while the remaining four files have only local host path prefixes / internal header handles deterministically stripped (`0` rows, prompts, frame ranges, verdicts, or content hashes altered; full map in `PUBLIC_PATH_REDACTION_PROVENANCE.json` on Hugging Face).

| Artifact | Scope | Live Training-Host Sealed SHA-256 | Public HF SHA-256 |
|---|---|---|---|
| `V5_FREEZE_V2_TRAIN_SEALED_20261222.jsonl` | `1,154` train rows (`963` eps; `360r + 794s`) | `dae7ce407d23f24b88d741726aa80db3f97140c369c5dcb14a6111f5e758652a` | `4f33c412d5ea4769c4400dc73e159ebff5cb22b8afb50d5d452f310b9da757a8` |
| `V5_FREEZE_V2_EVAL_SEALED_20261222.jsonl` | `61` eval rows (`47` eps; `25r + 36s`) | `7a378da22fe0e4e1a574f5e852287c7295de220fb0e2ce0a0a7b7dfc5a5b9817` | `9d8871e21b640ba9e833aabe1e58c1fee5f070c2b67a13063a32e7ee2b809bb8` |
| `V5_FREEZE_V2_SEAL_SUMMARY_20261222.json` | Dual counts, hygiene gates, disclosures | `51caa5c2defe90484af482702dcf68605137524a0484642f559c08c70a875453` | `51caa5c2defe90484af482702dcf68605137524a0484642f559c08c70a875453` *(identical)* |
| `V5_ARM1B_RUN_CONFIG_LOCKED_V2_20261222.json` | Locked Arm 1b recipe, $\alpha=0.5$ sampler, eval contract | `930a57f6dfe6562bf10b1bbd171f7064c72d5ed54fca4c5e4b2ff11730647e69` | `930a57f6dfe6562bf10b1bbd171f7064c72d5ed54fca4c5e4b2ff11730647e69` *(identical)* |
| `V5_DQ_RECONCILIATION_V2_SEALED_20261222.md` | Gate 2 DQ reconciliation & read-back | `83dd1afb90cf9b8779dfe7811bf20d4335e168457d77929497da961a07d860b8` | `7900a83d9630d664164c1b5312c5d4371ebec8ac2f4c73814ed7a24468d2b41a` |
| `V5_FREEZE_V2_BRIEF_PROVENANCE_REPAIR_MAP_20261222.json` | `279` repaired/populated brief-provenance rows | `5456a376bffd931f00756bd2610e9945e31ef1a68d18f36d72a4f8f34ffa4538` | `21d197b97549a9e20cf6095584f84b1dcfc6a483fec893d33facc01d6e00620d` |

**Lineage Summary:** Pre-census candidate (`1,312` rows) → L3 full cross-family census (`965` strict CLEAN; `137` FAIL, `210` INCIDENT) + hygiene exclusions (`59` PNG-only, `19` eval-vs-train XML overlap, `1` Seat 1 C4 `s4bbloc16_0525`) → `902` strict survivors + Step A salvage (`+84` BOTH-CLEAN of `88`) + Step B Wave 1 (`+229` BOTH-CLEAN of `240`) + `1` `eye_drops_to_basket` eval promotion = **`1,215` sealed rows (`1,154` train / `61` eval)**, `0` single-family `wonder_x2` rows, `0` PNG-only rows, `337` total quarantined.

### Verified Dual Counts (Rows / Distinct Episodes)

- **Primitives (train / eval):** `approach` `132(132)/7(7)`, `grasp` `132(132)/2(2)`, `lift` `163(163)/15(15)`, `carry` `98(98)/1(1)`, `move` `56(53)/2(2)`, `place_release` `224(224)/26(26)`, `hold` `177(175)/2(2)`, `hold_position` `60(60)/4(4)`, `retreat` `112(112)/2(2)`.
- **Canonical tasks, inferred (train `real+sim` / eval `real+sim`):** `block_stack` `501` (`83r+418s`) / `10` (`5r+5s`); `cable_clip` `134` (`15r+119s`) / **`3` (`3r+0s`, disclosed)**; `eye_drops_to_basket` `91` (`29r+62s`) / `7` (`2r+5s`); `ring_insert` `89` (`31r+58s`) / `10` (`5r+5s`); `tool_insert` `181` (`44r+137s`) / `25` (`4r+21s`); `null/other` `158` (`158r+0s`) / `6` (`6r+0s`).
- **Granularity (train / eval):** `atomic_primitive` `1,051/45`; `compound_carry_place_retreat` `72/15`; `step4b_full_episode_atomic_labeled` `31/1`.

---

## 4. Locked Arm 1b Run Configuration Summary

| Parameter | Locked Value |
|---|---|
| Base checkpoint | `lerobot/smolvla_base` @ pinned revision `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6` |
| Policy class & trainable scope | `SmolVLAPolicy`; `freeze_vision_encoder: true`, `train_expert_only: true` |
| Conditioning modality | Text subgoal + raw RGB only (`NO_steer`, `NO_depth`) |
| Precision | `float32`, `use_amp: false` |
| Optimizer & LR schedule | `AdamW`, cosine with warmup (`warmup_steps=100`, `peak_lr=1e-4`, `floor_lr=2.5e-6`, `horizon_steps=15,000`) |
| Horizon / Batch / Seed | `total_steps=15,000`, `batch_size=32`, `seed=1000`, `chunk_size=50`, `n_action_steps=50` |
| Tokenizer guard | `tokenizer_max_length=384` (`global_max_tokens=369`, `0.0%` prompt truncation) |
| Camera slot mapping | `camera1/2/3` (`240x320` loader → `256x256` policy); `2-cam` pads `camera3` with `empty_camera_mask=true`; `3-cam` & `5-cam` deterministic canonical views |
| Primitive sampler (DQ Cond. b) | Temperature-scaled inverse-frequency ($\alpha=0.5$, `0` rows deleted): `place_release` target `15.01%` (`1.4126x <= 2.0x`), empirical 15k `14.97%` (`1.4081x`); `compound+step4b` `6.90%` (`<= 25%`) |
| Checkpoint & eval contract | Atomic full-state checkpoints (`atomic_full_state_run_continuation_v1`) + sliced eval at steps `3000, 6000, 9000, 12000, 15000`; `never_pool_single_headline: true` (9-way primitive, 3-way granularity, 5-way task × real/sim, `move` by `source_line`) |

---

## 5. Launch Telemetry & Observed Training Progression

- **Launch timestamp:** `2026-12-22T17:22:46Z` (`2026-12-22 11:22 CT`)
- **Hardware & Guard:** NVIDIA GB10 (`96%` GPU util at launch, `alloc=1.43 GB / res=6.54 GB`, `AMP=False`); job guard `v5-arm1b-freeze-v2-15k-20261222` (`guard_mode=active`, `guard_pid=3320763`, `job_pid=3320783`, rolling thermal watchdog `70°C` stop / `64°C` resume).

| Milestone | Timestamp | Learning Rate | Step Loss | Running `loss_avg` | Step `dt` | Elapsed Wall |
|---|---|---:|---:|---:|---:|---:|
| Launch (`step 1`) | `2026-12-22 11:22 CT` (`17:22Z`) | warmup | `0.8428` | — | `4.51s` | — |
| `step 500 / 15,000` | `2026-12-22 12:10 CT` (`18:10Z`) | `9.982673e-05` | `0.2153` | `0.3011` | `4.24s` | `2,859.2s` |
| **`step 1,000 / 15,000`** | **`2026-12-22 13:02 CT` (`19:02Z`)** | **`9.912491e-05`** | **`0.1158`** | **`0.2311`** | **`4.15s`** | **`6,004.4s`** |
| `step 1,500 / 15,000` | `2026-12-22 13:52 CT` (`19:52Z`) | `9.789151e-05` | `0.1172` | `0.1964` | `4.25s` | `8,966.9s` |

*No evaluation or V5-bar claim is made from training loss curves. Formal sliced evaluation begins at the first full-state checkpoint (`ckpt-003000`).*
