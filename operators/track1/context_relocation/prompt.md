# Track 1 Operator: `context_relocation`

You are evolving a real-repository Harbor task via **Context Relocation** while preserving the untouched human reference commit and upstream test suite.

## Objective
Many issue-derived coding tasks become artificially easy because `instruction.md` pre-digests the repository localization — naming the exact internal `.py` file, helper function, and line-level recipe. `context_relocation` restores realistic repository navigation without changing the code patch boundary:

1. **De-hint `instruction.md` (Colleague-Handoff Style, 90–165 words):**
   - Describe the externally observable failure or missing behavior from a user/caller perspective.
   - Omit internal module file paths (e.g., `pkg/internal/parser.py`), line numbers, and multi-hop internal call chains (`foo() -> bar() -> baz()`) that an engineer can discover by inspecting `/workspace/`.
   - Point the solving agent to `/workspace/context/` for reproduction inputs, stack traces, or expected edge-case outputs.

2. **Relocate Raw Evidence into `/workspace/context/`:**
   - Place concrete failing inputs, sample payloads, error logs, or expected output tables inside `/workspace/context/repro_notes.txt` (or `.json` / `.log`).
   - **Information Partition Rule:** Every single behavior, option interaction, return shape, and edge case enforced by the upstream tests MUST be 100% determined by `instruction.md` $\cup$ `/workspace/` — zero undocumented hidden literals!
   - **I/O-Only Context Rule (No Pseudocode):** `/workspace/context/*` may include ONLY public signatures, raw reproduction payloads/tracebacks, concrete I/O vectors, invariants, and exception types. NEVER include step-by-step implementation algorithms, numbered control-flow recipes, internal helper delegation recipes, or root-cause hints (`Algorithm for ...`, `Root cause hint:`, `Implementation steps:`, `Step-by-step recipe:`).

3. **Keep Reference Code Untouched:**
   - Do NOT alter `solution/` or `tests/`. The human repository commit remains the exact ground-truth oracle.
