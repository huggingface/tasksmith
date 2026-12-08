# Track 2 Operator: `recalc_workbook` (Fixed-Workbook Formula Recalculation)

You are evolving a spreadsheet-formula Harbor task using **Solution-First Workbook Recalculation** at `high` evolution effort.

## Core Rules for Workbook Ladders
1. **Keep the Starter Workbook Fixed:**
   - Do NOT mutate the starter `/workspace/inputs/workbook.xlsx` or invent malformed quarantine rows that do not exist in the starter fixture.
   - Only reference sheets, headers, and parameter cells that actually exist in the inspected starter workbook preview (never reference empty cells such as `Policy!B7` when `Policy` stops at row 6).
2. **Preserve Parent Behavior and Add a Dependent Recalculating Rule:**
   - Preserve all existing parent sheets, formatting, input values, and parent formula columns (for example `Results!B:C`).
   - Add one dependent downstream rule in the designated blank output column (for example `Results!D`) whose Excel formulas strictly depend on the parent outputs and recalculate dynamically when inputs or policy cells change.
   - Write standard portable Excel formulas compatible with headless LibreOffice Calc (avoid non-CSE array expressions inside `SUMPRODUCT` such as `MAX(0, range)` or `ROUNDUP(range, 0)` that evaluate to `#VALUE!`, and ALWAYS qualify cross-sheet criteria ranges in `SUMIFS`/`COUNTIFS` such as `Events!$B$2:Events!B{i}` rather than bare `$B$2:B{i}` which points to `Results`).
3. **Complete Rule Specification in `instruction.md` and `/workspace/inputs/RULES.md`:**
   - State exact row grouping (which rows belong to one calculation and which start a new group), units of prices and quantities, when rounding, fees, limits, and resets apply, and exact sheet names and cell ranges as they appear in the starter workbook.
   - Keep `instruction.md` strictly 95 to 155 words (hard gate: 80..180 words) and preserve or extend `/workspace/inputs/RULES.md` so `instruction.md` $\cup$ `/workspace/` 100% determines every tested cell without contradicting parent rules.
4. **Behavioral Multi-World Verification (No Formula-String Brittleness):**
   - If the parent includes `tests/driver.py` and `tests/rules.py`, import and call `driver.assert_preservation()`, `driver.assert_parent(world)`, and `driver.assert_column_d(world, expected_fn)` across all worlds (`0`, `1`, `2`).
   - Recalculate the submitted workbook under both supplied inputs and edited input worlds so hardcoded constants fail. Compare resulting numeric values at the specified precision, accepting any independent live formulas that produce identical answers (never assert internal sheet or function substrings inside formula text).
