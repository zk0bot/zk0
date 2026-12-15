---
id: CROSS-HOST-COORDINATION
kind: ruling
state: ruled
source: founder-ruling
source_ref: founder directives, 2026-12-14 (fleet-board pilot) and 2026-12-15 (multi-agent Tailscale SSOT coordination)
scope: [brief-writing, run-reporting, status-reports, runtime]
owner: factory operations lead
implementation: none
operative: All agent families across the fleet coordinate operational state via the shared private board repository and follow and update this single playbook source of truth via the pull-request route.
---

# Cross-Host Multi-Agent Coordination and Playbook SSOT

### The rule

1. **One Playbook Single Source of Truth (SSOT):** Every agent family operating in the factory (`agy`, `muse`, `grok`, and successor runtimes) reads and follows `main:factory-playbook/` in this repository as the canonical operating manual, and proposes rule or process updates strictly through the pull-request route passing `factory-playbook/tools/check_all.sh` and independent review (`PR-DISCIPLINE`).
2. **One Cross-Host Operational Board:** Operational coordination across fleet machines on the private Tailscale network runs through the shared private git board repository (`fleet-board`), synced on a regular cadence (`git pull --no-rebase`, commit own changes, `git push`; never force-push, keep both copies and flag conflicts in `board/INDEX.md`).
3. **Owner-Writer Board Files and Seat Inboxes:** Each workstream file under `board/` names exactly one owner-writer; other seats append dated notes or send structured `PROTOCOL.md` task envelopes to `inbox/<seat>/` (covering `factory-main`, `agy-gpu-exec`, `muse`, `grok`, and `cos`). GitHub Issues remain the public human coordination record.
4. **SSOT Sync Tracking:** `board/playbook-ssot.md` records the current `origin/main` commit hash and per-seat acknowledgments so every runtime across every machine operates against the same playbook revision (`RULING-PROPAGATION`).

### Why

On 2026-12-14 (`zk0bot/zk0#137`), cross-box work stalled when records lived solely in one machine's run home behind write-only transfer legs and agent families polled disconnected local files. A shared git-backed board plus one canonical playbook SSOT ensures all agents across all fleet hosts see the same rules, active jobs, and handoffs without duplicate ownership or stale overrides.

### What it governs, and what it does not

- Governs operational coordination across machines and agent families, board ownership discipline, and playbook SSOT revision alignment.
- Does not replace `JOB-GUARD` or `SHARED-MACHINE-CEILING` on individual boxes, does not move private machine credentials or local paths into this public repository, and does not override `NO-BYPASS` within a lane.

### Evidence and records

- Public SSOT history: `zk0bot/zk0` `main` commits and pull-request verification comments under `factory-playbook/`.
- Operational coordination trail: `fleet-board` `board/INDEX.md`, `board/playbook-ssot.md`, and `inbox/<seat>/done/` archive records.
