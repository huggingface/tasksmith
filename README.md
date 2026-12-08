# tasksmith

Standalone library, CLI, and operator packs for Harbor RL environment intake, two-track complexity evolution, cross-family blind parity gating, and sequential `K=2 -> K=8` rollout calibration.

## Overview

When training coding and terminal RL agents with group-relative objectives (such as GRPO / AsyncGRPO), tasks that the base policy solves `8/8` (`all_pass`) or `0/8` (`all_fail`) produce zero within-group advantage variance. `tasksmith` turns raw seeds and saturated `all_pass` Harbor tasks into verified, non-leaking `mixed` (`1 <= solved <= 7`) tasks without introducing undocumented verifier literals or brittle source-text checks.

### Architecture

1. **Seed Intake & Holdout Screener (`tasksmith seed`)**
   - Unified `SeedEnvelope` supporting `git_pr_or_chain`, `repo_snapshot`, `paper_or_spec`, `messy_world`, `qa_or_trace`, and `harbor_bundle`.
   - Multi-manifest `HoldoutScreener` checking exact and normalized IDs, SETA parent stems, repository slugs, PR URLs, excluded datasets, and 7-gram instruction Jaccard overlap.

2. **Two-Track Complexity Evolution (`tasksmith evolve` / `tasksmith generate`)**
   - **Information Partition Rule:** Every tested behavior must be 100% determined by `instruction.md` $\cup$ `/workspace/`, while `instruction.md` remains concise (`80–180` words, colleague-handoff style) and omits internal file paths or call chains discoverable in `/workspace/`.
   - **Track 1 — Real-Artifact Backtracking (`context_relocation`, `subgraph_ablation`):** Preserves the untouched human repository commit in `solution/` while relocating diagnostic fixtures into `/workspace/context/` and widening single-hunk PR edits along coupled AST caller/callee/validation subgraphs (CodeMidas Rung 2/3).
   - **Track 2 — Solution-First Recursive Worlds (`seta_increase_difficulty`, `extend_dag_length`, `tighten_graded_constraint`, `recalc_workbook`):** Extends `/workspace/` fixtures and executable `solution/solve.sh` *first*, runs `solve.sh` twice in an isolated container to verify idempotency and capture ground-truth outputs, and then aligns `tests/` and `instruction.md` to observed execution.

3. **5-Control Separate-Verifier Gate + Cross-Family Blind Parity Judge (`tasksmith gate`)**
   - **Blind Cross-Family Judge:** Enforces distinct model families between authoring and parity auditing; inspects `instruction.md` + `/workspace/` manifest + `tests/` *without* `solution/` to block undocumented literals and trivial shortcuts.
   - **5 Execution Controls:** Separate-verifier execution verifying `No-Op = 0`, `Oracle = 1`, `Replay = 1`, `Known-Wrong Probe = 0` (syntax-valid behavioral counterexample), and `Valid-Alternative Probe = 1`, alongside normalized `mtime`s, scrubbed `.git` metadata, and non-zero executed test counts.

4. **Deita Sibling Ranker + `K=2 -> K=8` Calibration + `pipectl` Telemetry (`tasksmith rank`, `tasksmith calibrate`)**
   - Joint structural-complexity $\times$ quality sibling scorer over `{Parent, G1, G2, ...}` with `DeitaFiltering` greedy cosine-diversity selection.
   - Two-stage `K=2 -> K=8` rollout calibration, pass-rate-gated group-relative length/tool reward (`adjusted_group_rewards`), and append-only `pipectl` v1 event logging.

5. **Model Qualification (`tasksmith qualify`)**
   - Counts solved draws per task and assigns a band (`all_fail`, `mixed`, `all_pass`) and a tier. A task needs `--min-valid` graded draws to get a band. Void draws never count as failures.
   - Reads draws from a JSONL file (`--attempts`), or rolls a model out on bundles in sandboxes (`--bundles`). `--strict-bound` also checks the execution identity, trace digest and role receipts of each draw.
   - Writes saturated tasks to `--evolve-inbox`, which feeds the next `tasksmith evolve` round.
   - `tasksmith evolve --anti-triviality` runs the same kind of screen on a new child before admission and hardens a child the screen model solves too often.

## Installation

```bash
pip install tasksmith
# From a checkout, with the optional HF sandbox backend:
uv sync --group dev --extra sandbox
```

## Requirements and Configuration

The package depends on `numpy` and `pydantic`. It needs two external services, and both are replaceable.

- **Model calls:** `evolve`, `gate` and live `qualify` call an OpenAI-compatible chat-completions endpoint. The default is the Hugging Face Inference Router (`https://router.huggingface.co/v1/chat/completions`). Point `--router-url` (or `--endpoint-url` for `qualify`) at any other compatible server, such as a local vLLM instance. The token is read from `HF_INFERENCE_TOKEN`, then `HF_TOKEN`.
- **Sandboxes:** `--backend hf-sandbox` (the default) runs the gate controls and live rollouts in Hugging Face Sandboxes through `huggingface_hub`, installed by the `sandbox` extra. The token is read from `HF_SANDBOX_TOKEN`, then `HF_TOKEN`. `--backend local` runs the same controls as local subprocesses, which suits development and tests.
- **Secrets:** tokens come from the environment or from the file given as `--env-file`. They are redacted from logs, exceptions and trajectory files.
- **Models:** the author defaults to `deepseek-ai/DeepSeek-V4.1-Flash-1017` and the blind reviewer to `zai-org/GLM-5.3`. Any pair works as long as the two come from different model families.

No other provider SDK is required, and the unit tests run offline.

## Quickstart

```bash
# Screen Harbor bundles or seed manifests against holdouts
tasksmith seed ./bundles --holdout holdouts.json

# Evolve a Track 1 repository bundle with Rung 2/3 subgraph ablation
tasksmith evolve \
  --track track1 \
  --operator subgraph_ablation \
  --ablation-count 2 \
  --parent ./bundles/example-repo-task \
  --output ./evolved/example-repo-task-g1

# Run the 5-control separate-verifier gate
tasksmith gate ./evolved/example-repo-task-g1 --normalize-first

# Rank sibling candidates and evaluate K=2 -> K=8 calibration
tasksmith rank ./candidates.jsonl --top-k 20
tasksmith calibrate --attempts ./attempts.jsonl

# Qualify tasks from recorded draws and route saturated ones to the next evolve round
tasksmith qualify --attempts ./draws.jsonl --k-full 8 --min-valid 6 \
  --evolve-inbox ./evolve_inbox.jsonl -o qualified.json
```

For behavioral calibration, the rollout producer should record `verified_grade`
as 0 or 1 after binding the verifier result to the task and learner submission.
Record token-capture eligibility in `trace_valid` and any capture failure in
`trace_error`. A graded attempt still counts when its trace is unusable for
training. Before closing the sandbox, call
`tasksmith.retain_submission(collected_file, store_dir)` on the learner file
or archive used by the verifier. Set the receipt's `solution` to the returned
location and SHA-256 digest. If the verifier recorded a digest, pass it as
`expected_sha256` to check the source while copying.

Use `tasksmith calibrate --attempts attempts.jsonl --solutions-output solutions.jsonl`
to index correct submissions across every observed slot, including draws outside
the replayed screen. An entry with `solution: null` identifies a known solve
whose receipt has no artifact reference.

### Keeping tool output within the model's context window

Large workbook or terminal reads can fill the context window before the agent writes its answer.
Calibration runners can call `fit_tool_observations` at the model request boundary. Supply an
async token counter that renders the full chat request with the serving model's tokenizer,
chat template and tool definitions. If a harness rewrites messages before sending them,
pass its prepared wire representation to the token counter. Pass the same generation limit
the model will use.

```python
from tasksmith.context_budget import fit_tool_observations
from tasksmith.vllm_context import render_vllm_prompt


# engine_client is an async HTTP client with its base URL set to the engine root.
async def count_served_prompt_tokens(candidate):
    rendered = await render_vllm_prompt(
        engine_client.post, candidate, context_window=context_window
    )
    return rendered.count


view = await fit_tool_observations(
    request,
    count_tokens=count_served_prompt_tokens,
    context_window=context_window,
    generation_tokens=generation_tokens,
)
```

When `view.fits` is true, forward and capture `view.request`. A request that already fits
passes through unchanged. If a request would overflow, the helper shortens tool text with a
visible reminder to reread a bounded range. It preserves the other messages, tool call IDs
and non-text blocks. Record `view.changed_message_indices` and the original and final prompt
token counts with the draw. A false `view.fits` means the remaining content and generation
allowance exceed the window and the runner must handle the context limit explicitly.

The vLLM adapter uses the chat-completions render endpoint. It includes the serving
parser and chat-template defaults in the count, including for requests with tool calls.
Start the vLLM generation server with `--enable-scale-out` to enable that endpoint on
the [tested vLLM revision](https://github.com/vllm-project/vllm/blob/b976fff86af82c559b19aa676f52ea193eb0c188/vllm/entrypoints/scale_out/factories.py#L81-L103).

## Agent Skill

See [`skills/tasksmith/SKILL.md`](skills/tasksmith/SKILL.md) for procedural agent instructions.

## Development

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```bash
uv sync --group dev        # install the package + dev tools
uv run pytest -q           # tests
uv run ruff check .        # lint
uv run ruff format .       # format
uv build                   # build sdist + wheel into dist/
```

## Releasing

Releases publish to PyPI from GitHub Actions (`.github/workflows/release.yml`):

1. Bump `version` in `pyproject.toml`, run `uv lock`, and merge to `main`.
2. Tag and publish a GitHub Release whose tag is `v<version>`:

   ```bash
   git tag v0.1.0 && git push origin v0.1.0
   gh release create v0.1.0 --generate-notes
   ```

The workflow tests the tag, checks it matches the package version, builds, publishes to PyPI and attaches the files to the Release.

## License

[Apache-2.0](LICENSE)
