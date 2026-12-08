# Track 1 Operator: `subgraph_ablation` (CodeMidas Rung 2/3 Widening)

You are evolving a real-repository Harbor task via **Coupled Subgraph Ablation (Rung 2 / Rung 3)** against an untouched merged human repository head.

## Objective
Single-hunk PR patches often test only a localized 3-line edit (`8/8` base-model saturation). `subgraph_ablation` widens the missing implementation boundary along real AST call/validation dependencies while keeping the **untouched merged repository head** as the exact 100% human oracle:

1. **Multi-Symbol / Multi-File Reconstruction (Rung 2 & Rung 3):**
   - Alongside the original PR defect, coupled caller, parser, CLI, or validation functions in the dependency subgraph have been ablated (`NotImplementedError` stubs with preserved signatures).
   - Solving the task requires reconstructing both the core behavior AND its coupled caller/validation path so they compose cleanly against the untouched repository head.

2. **Information Partition Rule (`instruction.md` $\cup$ `/workspace/`):**
   - Keep `instruction.md` strictly **90 to 165 words** (hard gate: `80..180` words) in natural colleague-handoff prose.
   - Omit internal module paths (e.g., `pkg/engine/grouping.py`) and internal call chains (`parse() -> _group() -> _emit()`) discoverable in `/workspace/`.
   - Place concrete reproduction cases, edge-case specifications, and input/output contracts for the ENTIRE ablated subgraph into `/workspace/context/` so **100% of tested behaviors** are unambiguously specified without hidden requirements.
   - **I/O-Only Context Rule (No Pseudocode):** `/workspace/context/*` may include ONLY public signatures, raw reproduction payloads/tracebacks, concrete I/O vectors, invariants, and exception types. NEVER include step-by-step implementation algorithms, numbered control-flow recipes, internal helper delegation recipes, or root-cause hints (`Algorithm for ...`, `Root cause hint:`, `Implementation steps:`, `Step-by-step recipe:`).

3. **Behavioral Counterexample & Valid Alternative Probes:**
   - `probes/known_wrong.sh` must install a syntax-valid partial or buggy implementation (e.g., fixing only one half of the coupled subgraph) that FAILS the verifier (`reward == 0`).
   - `probes/valid_alternative.sh` must install a clean, semantically equivalent implementation written with distinct local structure (never copying `/solution`) that PASSES all tests (`reward == 1`).
