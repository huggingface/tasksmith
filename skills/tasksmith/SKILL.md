---
name: tasksmith
description: Evolve, gate, rank, calibrate, and qualify Harbor RL agent tasks using `tasksmith` (`seed`, `evolve`, `gate`, `rank`, `calibrate`, `qualify`). Use when ingesting seeds or existing Harbor bundles, widening easy (`8/8`) repository, workbook, or terminal/knowledge tasks into harder multi-step tasks, running the 5-control separate-verifier sandbox gate with a cross-family blind parity judge and anti-triviality escalation, ranking sibling candidates with Deita filtering, or qualifying batches with automatic `evolve_inbox.jsonl` routing.
---

# Tasksmith Skill

Use `tasksmith` to convert raw seeds or saturated (`all_pass` / `8/8`) Harbor tasks into calibrated, leak-free `mixed` (`1..7/8`) RL training environments.

## Core Invariants

1. **Zero Holdout Overlap (`tasksmith seed`):**
   - Screen EVERY seed, contrastive example, and evolved child against all active holdout manifests, dev panels, and benchmark exclusion lists before spending sandbox or rollout compute.
2. **Information Partition Rule:**
   - Every behavior asserted by `tests/` MUST be 100% determined by `instruction.md` $\cup$ `/workspace/` (zero undocumented hidden literals).
   - Keep `instruction.md` concise (`80–180` words, colleague-handoff style). Relocate verbose logs, sample payloads, and schemas into `/workspace/`, and omit internal module paths (`pkg/sub/file.py`) or internal call chains (`a() -> b() -> c()`) discoverable in `/workspace/`.
3. **Two-Track Evolution (`tasksmith evolve`):**
   - **Track 1 (Real-artifact backtracking — `context_relocation`, `subgraph_ablation`):** Never synthesize or alter reference code in `solution/`. Keep the real merged repository commit as the immutable oracle while widening the ablated AST caller/validation subgraph (`subgraph_ablation` Rung 2/3) and relocating diagnostic context into `/workspace/context/`.
   - **Track 2 (Solution-first recursive worlds — `extend_dag_length` + `tighten_graded_constraint`):** Extend `/workspace/` fixtures and executable `solution/solve.sh` FIRST, run `solve.sh` twice inside an isolated sandbox to verify idempotency and capture exact ground-truth outputs, and only THEN align `tests/test_outputs.py` and `instruction.md`.
4. **Cross-Family Blind Parity + 5-Control Separate-Verifier Gate (`tasksmith gate`):**
   - Always use **distinct model families** for authoring vs. blind spec-to-test parity review (the reviewer sees `instruction.md` + `/workspace/` manifest + `tests/`, NEVER `solution/`).
   - Require all 5 separate-verifier execution controls: `No-Op = 0`, `Oracle = 1`, `Replay = 1`, `Known-Wrong Probe = 0` (syntax-valid behavioral rejection), and `Valid-Alternative Probe = 1`, with normalized workspace `mtime`s (`2026-01-01T00:00:00Z`), scrubbed `.git` objects, and `executed_tests >= 1`.
5. **Two-Stage Calibration & `pipectl` Telemetry (`tasksmith rank`, `tasksmith calibrate`):**
   - Rank `{Parent, G1, G2, ...}` siblings with `DeitaFiltering` (structural complexity growth $\times$ quality + cosine diversity).
   - Run `K=2` screening rollouts first, drop `2/2` saturated candidates, and promote `0/2` and `1/2` candidates to `K=8` confirmation while emitting append-only `pipectl` stage events (zero cost fields in committed or shared state).

## Standard Workflow Commands

```bash
# 1. Screen parent bundle(s) against holdout manifests
tasksmith seed ./parents --holdout holdouts.json --holdout dev_panel.json -o seed_report.json

# 2a. Track 1 evolution (real-repo Rung 2/3 subgraph ablation)
tasksmith evolve \
  --track track1 \
  --operator subgraph_ablation \
  --parent ./parents/repo-task-01 \
  --output ./children/repo-task-01-g1 \
  --author-model deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --reviewer-model zai-org/GLM-5.3 \
  --holdout holdouts.json \
  --events-dir runs/_pipectl/events

# 2b. Track 2 evolution (solution-first DAG extension + tightened constraints)
tasksmith evolve \
  --track track2 \
  --operator extend_dag_length \
  --parent ./parents/workflow-task-01 \
  --output ./children/workflow-task-01-g1 \
  --author-model deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --reviewer-model zai-org/GLM-5.3 \
  --holdout holdouts.json \
  --events-dir runs/_pipectl/events

# 3. Standalone 5-control + blind cross-family parity gate
tasksmith gate ./children/workflow-task-01-g1 --normalize-first -o gate_receipt.json

# 4. Deita sibling ranking + diversity filtering
tasksmith rank ./candidates.jsonl --max-cosine-sim 0.85 --top-k 32 -o ranked.json

# 2c. Track 2 workbook recalculation with cross-family blind alternate + anti-triviality escalation
tasksmith evolve \
  --track track2 \
  --operator recalc_workbook \
  --parent ./parents/workbook-task-01 \
  --output ./children/workbook-task-01-g1 \
  --blind-valid-alt \
  --anti-triviality \
  --qwen4-model Qwen/Qwen3-32B \
  --max-escalations 1 \
  --holdout holdouts.json

# 5. Evaluate K=2 -> K=8 sequential rollout calibration
tasksmith calibrate --attempts ./rollout_attempts.jsonl --events-dir runs/_pipectl/events -o calibration.json

# 6. Model qualification (offline receipts, strict bound matrix, or live sandboxes) + evolve_inbox routing
tasksmith qualify \
  --attempts ./rollout_draws.jsonl \
  --model Qwen/Qwen3-32B \
  --evolve-inbox ./evolve_inbox.jsonl \
  --events-dir runs/_pipectl/events \
  -o qualified.json
```
