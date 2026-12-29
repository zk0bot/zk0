# zk0 Canonical Organization Repo Map (GitHub + Hugging Face)

*Updated: 2026-12-29 · Scope: `SO-101 only, TX-101 parity owed` · External counted nodes as of Dec 29: `0`*

This document is the single cross-org map showing **what belongs where** across `zk0bot` GitHub repositories and Hugging Face hubs, and **how humans and AI agents find relevant code and assets**.

## Platform Split Rule

- **GitHub (`github.com/zk0bot`)** holds **source code, CLI tools, specs, agent skills, tests, web app, and hardware CAD/MJCF design source** (PR reviews, CI checks, DCO sign-offs, Issues).
- **Hugging Face (`huggingface.co/zk0bot`)** holds **large binary assets** (`.stl`, `.webp`, `.fp16.npy`, LeRobot datasets, renders, MuJoCo twin bundles, and the **2×/day live bench status card**).
- **Never** commit Python source code into active HF datasets (`zk0bot/3t-ooda-assets` enforces `0` `.py` files), and **never** commit bulky datasets, raw home photos, or generated renders into GitHub.

---

## 1. GitHub Repositories (`github.com/zk0bot`)

| Repository | What Lives Here | Status |
| :--- | :--- | :--- |
| **[`zk0bot/zk0`](https://github.com/zk0bot/zk0)** | Main platform repo: `src/` (Flower FL + node software), `sim/` (SO-101 MuJoCo staging), `ooda/` (3T OODA tooling & CLI shim), `plugins/zk0-operator/` (agent skills, incl. canonical `scripts/asset_registry.py` & `references/robot_embodiment_schema.json`), `docs/3t-ooda/` (specs & collab guide), `factory-playbook/`, `tests/`, `ci/`. | Active |
| **[`zk0bot/tx-101`](https://github.com/zk0bot/tx-101)** | TX-101 open robot-arm hardware: design record, MuJoCo physics verification, and live static viewer source. Deliberately decoupled from `zk0bot/zk0`. | Active |
| **[`zk0bot/zk0-web`](https://github.com/zk0bot/zk0-web)** | Public `zk0.bot` web application (Next.js App Router, Postgres, Resend). Web app only. | Active |
| **[`zk0bot/.github`](https://github.com/zk0bot/.github)** | GitHub organization profile README (`profile/README.md`). | Active |
| **[`zk0bot/zk0bot.github.io`](https://github.com/zk0bot/zk0bot.github.io)** | Static redirect stub. | Stub |
| **[`zk0bot/zk0-embryo-2024`](https://github.com/zk0bot/zk0-embryo-2024)** | Legacy community humanoid project. | Archived |

---

## 2. Hugging Face Hub (`huggingface.co/zk0bot`)

| Resource | Purpose & Contents | Status |
| :--- | :--- | :--- |
| **[`zk0bot` Org Hub & Card](https://huggingface.co/zk0bot)** (`hf:spaces/zk0bot/README`) | Landing overview linking all 4 curated org collections and `github.com/zk0bot/zk0`. | Active |
| **[`zk0 3T OODA Loop & Asset Index`](https://huggingface.co/collections/zk0bot/zk0-3t-ooda-loop-and-asset-index-6b343e24daaf55866fc4dfd4)** | Top-pinned collection (`position = 0`): `3t-ooda-assets`, `tx-101-media`, `sim-scene-solutions`, `twin-suite`. | Pinned #1 |
| **[`zk0bot/3t-ooda-assets`](https://huggingface.co/datasets/zk0bot/3t-ooda-assets)** | Active embodiment-neutral 3T OODA asset index (`10` SHA-256 `T1_ESTIMATE` bundles, `16`-view `fp16` public embeddings, `TX-101` sim parity report, `Arasan v27.0 MIT`, **2×/day live bench status card** on `README.md` & `docs/BENCH_STATUS.md`, `0` `.py` files). | Active (2×/day) |
| **[`zk0 Simulation Assets`](https://huggingface.co/collections/zk0bot/zk0-simulation-assets)** | Verified simulation models & objects: `so101-realistic`, `ycb-025-mug`, `triposg-mug`, `twin-suite`. | Active |
| **[`zk0bot/tx-101-media`](https://huggingface.co/datasets/zk0bot/tx-101-media)** | Companion TX-101 renders, x-ray videos, camera-FOV stills, and textures (`CC BY 4.0`). | Active |
| **[`zk0bot/sim-scene-solutions`](https://huggingface.co/datasets/zk0bot/sim-scene-solutions)** | Certified MuJoCo simulation scenes and reusable motion/grasp solutions. | Active |
| **[`zk0 Certified Real-World Episodes`](https://huggingface.co/collections/zk0bot/zk0-certified-real-world-episodes-6b172171ed8b98cd7d928b92)** | Community recordings and certification annotations. | Active |
| **[`zk0 Harness Records & Metadata`](https://huggingface.co/collections/zk0bot/zk0-harness-records-and-metadata-6b172172607c3c0b24abd1ec)** | Experiment harness records, evaluations, and knowledge base. | Active |
| **[`zk0bot/so101-popos-community-v3`](https://huggingface.co/datasets/zk0bot/so101-popos-community-v3)** | Historical SO-101 & LeRobot v3 episodes + cited SHA-256 receipts. **Do NOT rename or delete.** | **Frozen Archive** |

---

## 3. How Humans & AI Agents Find Relevant Assets

### Humans
- Start at [`zk0bot/zk0`](https://github.com/zk0bot/zk0) (code/docs), [`zk0.bot`](https://zk0.bot) (site & roadmap), or the top-pinned [`zk0 3T OODA Loop & Asset Index`](https://huggingface.co/collections/zk0bot/zk0-3t-ooda-loop-and-asset-index-6b343e24daaf55866fc4dfd4) collection on Hugging Face.
- Check live bench status, Retrieval v4 scores, and the Asset Provenance Ledger directly on the [`zk0bot/3t-ooda-assets`](https://huggingface.co/datasets/zk0bot/3t-ooda-assets) dataset card.

### AI Agents
1. Read [`AGENTS.md`](../AGENTS.md) and install or reference [`plugins/zk0-operator/`](../plugins/zk0-operator/).
2. Query machine-readable entrypoints:
   - Site sitemap: `https://zk0.bot/llms.txt`
   - HF collections API: `https://huggingface.co/api/collections?owner=zk0bot`
   - HF datasets API: `https://huggingface.co/api/datasets?author=zk0bot`
3. Inspect and verify `zk0-asset-index-v1` bundles locally (deterministic lookup order: **Local Cache → `hf:datasets/zk0bot/3t-ooda-assets` → Community permissive repos → `T0_UNTRUSTED` quarantine**):
   ```bash
   ZK0_ASSETS_DIR=/path/to/3t-ooda-assets/assets \
     python plugins/zk0-operator/skills/zk0-certified-asset-and-privacy-gate/scripts/asset_registry.py --info
   ZK0_ASSETS_DIR=/path/to/3t-ooda-assets/assets \
     python plugins/zk0-operator/skills/zk0-certified-asset-and-privacy-gate/scripts/asset_registry.py --verify
   ```
   *(Thin shim also available at `ooda/asset_registry.py`; 4-step guide at [`docs/3t-ooda/COMMUNITY_ASSET_COLLAB_GUIDE.md`](3t-ooda/COMMUNITY_ASSET_COLLAB_GUIDE.md).)*

### Privacy & Licensing Rules (Every Repo)
- Strict permissive allowlist: **`MIT`, `Apache-2.0`, `CC-BY-4.0`** (no `GPL-3.0`/`AGPL-3.0`/`NC`/`SA` — e.g., `Arasan v27.0 MIT` replaces `Stockfish GPL-3.0`).
- **Never** publish `local_only` real-camera crops, hybrid embeddings (`embeddings/dinov2_vits14_v1/`), personal paths, secrets, or `internal_review/` drafts.
- Always keep embodiment parity labels explicit (`SO-101 only, TX-101 parity owed` until physical verification lands on both arms).
