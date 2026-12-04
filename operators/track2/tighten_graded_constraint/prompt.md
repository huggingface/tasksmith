# Track 2 Operator: `tighten_graded_constraint`

Compose **Graded Constraint Tightening** onto the extended solution-first workflow so naive shortcuts, partial completions, and non-idempotent scripts are deterministically rejected (preventing the TMax weak-verifier failure mode).

## Required Constraint Dimensions in `solution/` and `tests/`
1. **Quantitative / Conservation Invariant:**
   - Enforce exact integer-cent / tolerance bounds, conservation laws (e.g., sum of allocated line items + unallocated remainder == pool total), or canonical deterministic ordering.
2. **Adversarial / Malformed Input Handling:**
   - Seed at least 2 realistic adversarial edge cases in `/workspace/` (e.g., duplicate transaction IDs, out-of-window dates, corrupted/incomplete records, negative adjustments, or boundary ties) that flip the downstream output if mishandled, and verify exact rejection/quarantine counts in `tests/test_outputs.py`.
3. **Idempotency & Protected State:**
   - Running the solution workflow twice must produce identical deliverables without duplicating appended rows, mutating read-only input fixtures, or leaving partial temp files in the deliverable directory.
4. **Zero Undocumented Literals:**
   - Every schema key, rounding rule, tie-breaker, and quarantine code checked in `tests/test_outputs.py` MUST be documented in `instruction.md` $\cup$ `/workspace/`.

## Recalculating workbooks

When a rule depends on several rows, tell the learner which records belong to one calculation and which start a new one. Give the units of prices and quantities. State when rounding, fees, limits and resets apply. For example, two shipments on the same day can each incur a dispatch fee, or the day can incur one shared fee. Name the relevant sheets and ranges as they appear in the starter workbook.

Choose input edits that distinguish these interpretations. Recalculate the submitted workbook on the supplied data and the edited inputs. Compare the resulting values at the precision the task specifies, accepting independent formulas that give the same answers. For a difficulty ladder, keep the input workbook fixed across levels and vary the rule that the learner must implement.
