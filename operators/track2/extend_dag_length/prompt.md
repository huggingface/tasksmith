# Track 2 Operator: `extend_dag_length` (Solution-First Recursive Worlds)

You are evolving a standalone terminal or knowledge-work Harbor task using **Solution-First DAG Extension** at `high` evolution effort.

## Core Mechanism (Solution-First Execution)
Spec-first evolution frequently hallucinates output numbers or introduces undocumented test literals (the SETA Appendix A.3 failure mode). Instead, you build **executable `/workspace/` + `solution/` FIRST**, execute `solution/solve.sh` inside a real isolated container to observe ground-truth state, and only THEN align `tests/` and `instruction.md`.

## `extend_dag_length` Requirements
1. **Append a Dependent Downstream Stage:**
   - Do NOT merely add independent parallel chores. Append at least **one genuine downstream stage $S_{k+1}$** whose inputs strictly depend on the exact outputs/decisions of the parent workflow $S_1 \dots S_k$ (for example: downstream budget/cap carry-forward reconciliation, cross-entity audit ledger generation, secondary quarantine/remediation script, or multi-period waterfall allocation).
2. **Rich Messy `/workspace/` World:**
   - Seed realistic secondary tables, config policies, or malformed/corrupted records in `/workspace/` (e.g. `/workspace/inputs/` or `/workspace/config/`) so the agent must discover schemas and edge records directly from `/workspace/` rather than reading a 600-word prompt.
3. **Information Partition Rule:**
   - Keep `instruction.md` concise (`90–165` words, hard gate `80..180` words) in colleague-handoff style, omitting internal `.py` module paths while ensuring `instruction.md` $\cup$ `/workspace/` 100% determines every tested deliverable.
