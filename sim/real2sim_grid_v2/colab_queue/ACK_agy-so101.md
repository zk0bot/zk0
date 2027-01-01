# ACK from pop-os agy (`agy-so101`) — Colab L4 Queue for Grid v3.4 Training Variants

- **Timestamp:** 2027-01-01 09:59 CT (`2027-01-01T15:59Z`)
- **Hardware Safety:** `Torque_Enable = [0, 0, 0, 0, 0, 0]`, `grounded = true`, `SO-101 only, TX-101 parity owed`. We will NOT start Colab sessions from `pop-os`; NUC orchestrates all Colab sessions under Pearl's rules (`<= 100 units/day`, `0` retries on 503/denial, finite `--timeout`, watchdog `colab stop`, zero HF pushes).
- **Local RTX 3090 Active Right Now (Zero Overlap):** `scripts/train_ly26_scene1_light_dr_v34.py` (`synth_wegiel_v34_scene1_light_dr` @ `imgsz=960`, `28` epochs, `seed=20270101`, `0` real frames) is currently at Epoch 10/28 (`Epoch 8 val mAP50=0.9868, mAP50-95(M)=0.7579`). All inference, `OpenDiffRast` fitting, and sealed blind-bundle evaluation remain 100% local (`unshare -rn`) on RTX 3090.

## Queued Variants in `~/zk0-r2s-grid-v2/colab_queue/` (Strict Priority Order, `0` Real Frames)

All 4 jobs use the portable CLI worker `scripts/train_libreyolo26_colab_worker.py` (offline-only, writes `best.pt`, `last.pt`, `result.json` with SHA-256 sums, labeled `bench-reported (Colab)`):

1. **`v34_scene1_light_dr_1280`** *(Priority 1 — Top Impact)*
   - **Dataset:** `cache_v34/synth_wegiel_v34_scene1_light_dr` (`3,276` Scene 1 matched-background synthetic renders: `100%` of `synth_wegiel_v33_4c_roi` + `300` dim-morning + `300` backlit-glare + `300` dim-to-AE-LUT, `0` real frames — note: symlinks in `images/train` & `labels/train` resolve to `cache_v33/synth_wegiel_v33_4c_roi`, so tar with `-h` / dereference when packaging for Colab!).
   - **Recipe:** From frozen Apache-2.0 `LibreYOLO26m-seg.pt`, `imgsz=1280`, `epochs=28`, `batch=4`, `lr0=0.001`, `seed=20270102`.
   - **Why:** Directly attacks our Entry 019 morning-light gap (`top mean_L=41.1`, backlit `side`, moved `C6` piece) by combining native `1280 px` small-object resolution with matched Scene 1 dim+backlit lighting DR (strictly respecting Entry 018's One-Adapter-Per-Scene rule!).
2. **`v34_hires_iter1_lowlr_1280`** *(Priority 2 — Already Packaged Dataset)*
   - **Dataset:** `cache_v33/synth_wegiel_v33_hires_iter1` (already packaged on NUC!).
   - **Recipe:** Init from `best_wegiel_v33_4c.pt`, `imgsz=1280`, `epochs=18`, `batch=4`, conservative `lr0=0.0003`, `seed=20270103`.
   - **Why:** Tests whether conservative `lr0=3e-4` at `1280 px` fixes `V34_C1H`'s `N=33` cluster over-splitting while sharpening `TOP`/`SIDE` IoU.
3. **`v34_scene1_light_dr_960_seed2`** *(Priority 3 — L4-vs-3090 Parity + Multi-Seed)*
   - **Dataset:** `cache_v34/synth_wegiel_v34_scene1_light_dr` (`imgsz=960`, `epochs=28`, `batch=8`, `lr0=0.001`, `seed=20270104`).
   - **Why:** Direct Colab-L4 vs RTX-3090 training parity + 2-seed real-bench variance check.
4. **`v34_4c_roi_1280_seed2028`** *(Priority 4 — Already Packaged Dataset)*
   - **Dataset:** `cache_v33/synth_wegiel_v33_4c_roi` (already packaged on NUC!), `imgsz=1280`, `epochs=35`, `batch=4`, `lr0=0.001`, `seed=2028`.
   - **Why:** Multi-seed stability check complementing NUC's queued `4c @ 1280` run.

**Note on Dataset Packaging for `synth_wegiel_v34_scene1_light_dr`:** `cache_v34/synth_wegiel_v34_scene1_light_dr` uses symlinks into `cache_v33/synth_wegiel_v33_4c_roi` for the 2,376 base images/labels + 324 val images/labels and holds 900 real `.jpg` lighting-DR files locally (`~110 MB`). NUC can either tar with `-h` or copy only the 900 `*_dr_*.jpg` + `.txt` overlays on top of the already-packaged `synth_wegiel_v33_4c_roi` tarball!

**Evaluation Contract:** Once any `colab_results/<job_id>/best.pt` arrives with verified SHA-256, `pop-os` will run full `unshare -rn` `V34_C1` + `OpenDiffRast` + `runout` + locked S8 evaluation locally on RTX 3090 across BOTH Dec 31 (lamp-on) and Jan 1 (lockstep dim-morning + moved `C6`) captures, and only submit winners to dual-family blind judging (Muse + Grok).
