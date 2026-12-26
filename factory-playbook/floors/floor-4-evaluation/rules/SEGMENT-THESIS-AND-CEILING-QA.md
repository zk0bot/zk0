---
id: SEGMENT-THESIS-AND-CEILING-QA
kind: ruling
state: ruled
source: founder-ruling
source_ref: "Founder rulings, 2026-12-25 (segment thesis finite-primitives and composability clauses, frontier virtual-driver ceiling QA protocol, and standing materiality re-run rule)"
scope: [floor-4-evaluation, floor-2-real-to-sim, floor-3-training, evaluation-readouts, segment-vocabulary]
owner: floor-4-evaluation
implementation: none
operative: "Validate the segment thesis (finite primitives and one-at-a-time composability) via the frontier virtual-driver ceiling protocol — one segment at a time with strict interface parity, per-segment recording, continuous stitched replay, and independent two-family panel judging — and re-run it whenever the segment vocabulary, cutter, or judging brief changes materially."
---

# Segment Thesis and Frontier Virtual-Driver Ceiling QA

## The segment thesis (two clauses)

The factory's Planner → Navigator → Driver decomposition and its
full-task qualification standard (`FULL-TASK-QUALIFICATION-STANDARD`)
rest on two explicit, testable claims:

1. **Clause 1 — Finite primitives.** Full task solutions decompose into
   a small finite set of atomic primitives following a
   `move / gripper-act / hold` pattern: the arm moves from its current
   position to a target region, acts with the gripper, moves to a
   destination, acts with the gripper, and so on — or holds still. The
   active nine-verb atomic vocabulary (`approach`, `grasp`, `lift`,
   `carry`, `move`, `place_release`, `hold`, `hold_position`,
   `retreat`) is a structured refinement of that finite pattern. Any
   future change to the vocabulary is a change to Clause 1 and
   re-triggers this quality-assurance test.
2. **Clause 2 — Composability.** Back-to-back segments drawn from that
   finite vocabulary reconstitute a complete task solution when
   executed one at a time without resets.

Until tested directly, composability is an assumption rather than a
verified claim.

## Frontier virtual-driver ceiling protocol

To test the segment thesis and separate plan or segmentation defects
from small-Driver capability limits, Floor 4 runs the **frontier
virtual-driver ceiling QA protocol** over the identical full-task plan
suite used for Driver qualification:

1. **One segment at a time (strict interface parity).** A single
   frontier model acts as the virtual driver. It receives **only** what
   a candidate Driver receives: the current camera views (plus
   robot-intrinsic proprioception where the real Driver receives it)
   and the **current segment prompt alone**. It is memoryless across
   segments — it never sees future segments in the plan, and it
   receives **no privileged state** (no ground-truth object poses, no
   target coordinates, no scene graph beyond the camera views) and
   **zero resets** within an episode. Any deviation from interface
   parity is recorded in the run record and voids the affected scene's
   ceiling claim.
2. **Follow each segment through the same harness and low-level
   control.** The virtual driver executes each segment to the best of
   its understanding through the same continuous evaluation harness and
   low-level robot control layer used for candidate Drivers.
3. **Record every segment in full.** Each segment implementation is
   recorded in full — all camera views and telemetry — as its own
   trajectory record.
4. **Stitch and replay the continuous whole.** The recorded back-to-back
   segment trajectories are stitched into one continuous full-task
   trajectory and replayed as a single end-to-end run, including the
   required post-release contact-free settle tail.
5. **Independent two-family panel judges the whole.** An independent
   judging panel — at least two independent frontier model families in
   separate contexts, neither sharing the builder or subject context,
   reading full video under the certified-data-gate standard and the
   governing whole-task judging brief (including the no-undo tail) —
   rules whether each stitched replay is a genuine full-task solution.
   Mechanical scorer readouts are supporting evidence only; **the
   panel's verdict is the result of record**.

## Three-way diagnostic split and defect routing

Comparing the panel's verdicts on the frontier ceiling run against a
candidate Driver's panel verdicts on the identical plans produces a
per-scene three-way split:

- **Both pass:** Plan is valid and Driver satisfies it.
- **Ceiling passes, Driver fails:** Plan and segmentation compose; the
  gap is a **Driver capability gap**.
- **Neither passes:** Even a frontier segment-follower failed to
  reconstitute a solution; the defect lies in the **plan, segment
  boundaries, segment definitions, or connective motion**. Mandatory
  per-segment boundary attribution names the exact segment where
  composition broke, routing the defect back to the cutter and plan
  repair loop as successor-record work (existing frozen seals are never
  mutated).

## Standing QA-test re-run rule

- **Full-path smoke first:** Before launching a full ceiling sweep, run
  a small end-to-end smoke test (~10 scenes) with every production path
  active (one-at-a-time execution, per-segment recording, stitched
  replay, attribution, blind-pack export, and record write).
- **Materiality re-run trigger:** Re-run the ceiling QA test whenever
  the segment vocabulary (Clause 1), the cutter, or the governing brief
  changes materially. A new seal constitutes a new claim; an
  independent auditor rules on materiality per the seal registry.
- **Record of verdict:** Every ceiling QA verdict (pooled and per-task
  panel PASS rates, three-way split, boundary failure map, subject
  model and tier, harness hash, and any parity deviations) is recorded
  in the eval-floor readout archive beside the qualification standard
  and in the research record.
