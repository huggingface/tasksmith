"""Tests for Track 2 AuthoringContext continuity, binary inspectors, hardened gates, and Qwen4 qualification."""

from __future__ import annotations

import json
import sqlite3
import sys
import threading
import zipfile
from pathlib import Path
from typing import Any

import pytest

import tasksmith.qualify as qualify_module
from tasksmith.cli import main as cli_main
from tasksmith.gate import (
    LocalSubprocessBackend,
    check_behavioral_pytest_ast,
    generate_blind_valid_alternative,
    run_blind_parity_judge,
    run_five_control_gate,
    run_static_hygiene_checks,
    scrub_git_and_normalize_mtimes,
)
from tasksmith.inspectors import inspect_artifact, inspect_docx, inspect_sqlite, inspect_xlsx
from tasksmith.models import AntiTrivialityReceipt, BorrowedReceipt, RolloutAttempt
from tasksmith.operator_loader import load_operator_pack
from tasksmith.partition import audit_information_partition, count_words
from tasksmith.qualify import (
    load_qwen4_attempts_jsonl,
    qualify_tasks_qwen4,
    run_qwen4_anti_triviality_screen,
    run_qwen4_blind_rollout,
    write_evolve_inbox,
)
from tasksmith.seed import (
    HoldoutScreener,
    assert_zero_split_overlap,
    compute_bundle_sha256,
    validate_borrowed_receipt,
)
from tasksmith.track1 import discover_polyglot_coupled_files
from tasksmith.track2 import evolve_track2_bundle


def _write_minimal_xlsx(path: Path) -> None:
    """Create a valid OOXML `.xlsx` with Events, Policy (stopping at row 6), and Results sheets."""
    path.parent.mkdir(parents=True, exist_ok=True)
    shared_strings = [
        "EventID",
        "Carrier",
        "Hours",
        "Parameter",
        "Value",
        "FreeHours",
        "RatePerHour",
        "CapPerWeek",
        "SurchargeRate",
        "NightFactor",
        "Billable",
        "Charge",
        "CapSurcharge",
        "E01",
        "Alpha",
    ]
    ss_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        + "".join(f"<si><t>{s}</t></si>" for s in shared_strings)
        + "</sst>"
    )
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        "<sheets>"
        '<sheet name="Events" sheetId="1" r:id="rId1"/>'
        '<sheet name="Policy" sheetId="2" r:id="rId2"/>'
        '<sheet name="Results" sheetId="3" r:id="rId3"/>'
        "</sheets></workbook>"
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>'
        '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet3.xml"/>'
        "</Relationships>"
    )
    sheet_events = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
        '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c><c r="C1" t="s"><v>2</v></c></row>'
        '<row r="2"><c r="A2" t="s"><v>13</v></c><c r="B2" t="s"><v>14</v></c><c r="C2"><v>5</v></c></row>'
        "</sheetData></worksheet>"
    )
    sheet_policy = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
        '<row r="1"><c r="A1" t="s"><v>3</v></c><c r="B1" t="s"><v>4</v></c></row>'
        '<row r="2"><c r="A2" t="s"><v>5</v></c><c r="B2"><v>2</v></c></row>'
        '<row r="3"><c r="A3" t="s"><v>6</v></c><c r="B3"><v>50</v></c></row>'
        '<row r="4"><c r="A4" t="s"><v>7</v></c><c r="B4"><v>300</v></c></row>'
        '<row r="5"><c r="A5" t="s"><v>8</v></c><c r="B5"><v>0.1</v></c></row>'
        '<row r="6"><c r="A6" t="s"><v>9</v></c><c r="B6"><v>1.5</v></c></row>'
        "</sheetData></worksheet>"
    )
    sheet_results = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
        '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>10</v></c><c r="C1" t="s"><v>11</v></c><c r="D1" t="s"><v>12</v></c></row>'
        '<row r="2"><c r="A2" t="s"><v>13</v></c><c r="B2"><f>MAX(0,Events!C2-Policy!$B$2)</f><v>3</v></c><c r="C2"><f>B2*Policy!$B$3</f></c></row>'
        "</sheetData></worksheet>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        zf.writestr("xl/sharedStrings.xml", ss_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_events)
        zf.writestr("xl/worksheets/sheet2.xml", sheet_policy)
        zf.writestr("xl/worksheets/sheet3.xml", sheet_results)


class ScriptedLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self, *, model: str, messages: list[dict[str, str]], **kwargs: Any
    ) -> dict[str, Any]:
        self.calls.append(
            {"model": model, "stage": kwargs.get("stage_label", ""), "messages": messages}
        )
        if not self._responses:
            raise AssertionError("ScriptedLLM exhausted")
        return {
            "model": model,
            "content": self._responses.pop(0),
            "finish_reason": "stop",
            "usage": {},
            "elapsed_sec": 0.01,
        }

    def complete_file_blocks(
        self, *, model: str, messages: list[dict[str, str]], **kwargs: Any
    ) -> dict[str, str]:
        from tasksmith.llm import parse_file_blocks

        resp = self.complete(model=model, messages=messages, **kwargs)
        return parse_file_blocks(resp["content"])


def test_structured_binary_inspectors_for_xlsx_sqlite_and_docx(tmp_path: Path) -> None:
    xlsx = tmp_path / "workbook.xlsx"
    _write_minimal_xlsx(xlsx)
    preview = inspect_xlsx(xlsx)
    assert "Sheet `Policy`: populated_rows=6, max_populated_row=6" in preview
    assert "B2='2'" in preview
    assert "B2='=MAX(0,Events!C2-Policy!$B$2) [cached=3]'" in preview
    assert "C2='=B2*Policy!$B$3 [cached=NONE]'" in preview
    assert inspect_artifact(xlsx) == preview

    db = tmp_path / "ledger.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE events (id TEXT PRIMARY KEY, cents INTEGER)")
    conn.execute("INSERT INTO events VALUES ('E1', 250)")
    conn.commit()
    conn.close()
    db_prev = inspect_sqlite(db)
    assert "Table `events` (rows=1)" in db_prev
    assert "('E1', 250)" in db_prev

    docx = tmp_path / "memo.docx"
    with zipfile.ZipFile(docx, "w") as zf:
        zf.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>Policy threshold is 300 USD.</w:t></w:r></w:p></w:body></w:document>",
        )
    assert "Policy threshold is 300 USD." in inspect_docx(docx)


def test_partition_exempts_verifier_tool_flags_and_catches_bare_spoilers_and_jargon(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "workspace"
    (ws / "inputs").mkdir(parents=True)
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "hidden_engine.py").write_text("x = 1\n", encoding="utf-8")
    _write_minimal_xlsx(ws / "inputs" / "workbook.xlsx")

    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_outputs.py").write_text(
        "import shutil, subprocess\n"
        "def test_recalc():\n"
        "    lo = shutil.which('libreoffice')\n"
        "    subprocess.run([lo, '--headless', '--convert-to', 'xlsx', '--outdir', '/tmp', '/workspace/outputs/workbook.xlsx'], check=True)\n"
        "    subprocess.run(['libreoffice', '--norestore', '--nolockcheck', '/workspace/outputs/workbook.xlsx'], check=True)\n",
        encoding="utf-8",
    )

    clean_inst = (
        "Complete the formula workbook at `/workspace/outputs/workbook.xlsx` starting from "
        "`/workspace/inputs/workbook.xlsx` while keeping every input sheet, header label, and policy "
        "parameter completely unchanged.\n\n"
        "Compute billable hours in `Results!B2` and base detention charges in `Results!C2` from the "
        "`Events` table and the active rates in `Policy!B2:B6`, then add the carrier-week cap surcharge "
        "in `Results!D2`. Ensure every computed cell in `Results!B2:D2` uses portable live spreadsheet "
        "formulas that recalculate cleanly when input quantities or policy values change, and verify "
        "that all original sheet names, cell types, and formatting remain intact offline."
    )
    rep = audit_information_partition(clean_inst, ws, tests)
    assert rep.passed, rep.issues

    # Learner CLI flag (`python3 -m pkg --undocumented-flag`) MUST still be caught!
    (tests / "test_outputs.py").write_text(
        "import subprocess\n"
        "def test_cli():\n"
        "    subprocess.run(['python3', '-m', 'pkg', '--undocumented-flag'], check=True)\n",
        encoding="utf-8",
    )
    rep_cli = audit_information_partition(clean_inst, ws, tests)
    assert not rep_cli.passed
    assert "--undocumented-flag" in rep_cli.undocumented_test_literals

    # Bare internal filename spoiler (`hidden_engine.py`) and scaffolding jargon (`No-Op`) caught!
    bad_inst = clean_inst + " Inspect hidden_engine.py so the No-Op path passes."
    rep_bad = audit_information_partition(bad_inst, ws, tmp_path / "no_tests")
    assert not rep_bad.passed
    assert "hidden_engine.py" in rep_bad.leaked_internal_paths
    assert any("No-Op" in m for m in rep_bad.hint_markers)


def test_behavioral_ast_and_blind_evidence_and_dockerfile_shadowing(tmp_path: Path) -> None:
    issues = check_behavioral_pytest_ast(
        "from pathlib import Path\n"
        "def test_bad():\n"
        "    formula = '=SUM(Events!C2:C10)'\n"
        "    assert 'Events' in formula\n"
        "    src = Path('/workspace/pkg/core.py').read_text()\n"
        "    assert 'x' in src\n"
    )
    assert len(issues) == 2
    assert not check_behavioral_pytest_ast(
        "def test_ok():\n    formula = '=SUM(Events!C2:C10)'\n    assert formula.startswith('=')\n"
    )

    # Full `inputs/RULES.md` (>3500 chars) + `.xlsx` preview reach blind reviewer
    bundle = tmp_path / "wb-bundle"
    (bundle / "environment" / "inputs").mkdir(parents=True)
    (bundle / "tests").mkdir()
    (bundle / "solution").mkdir()
    _write_minimal_xlsx(bundle / "environment" / "inputs" / "workbook.xlsx")
    (bundle / "environment" / "inputs" / "RULES.md").write_text(
        "Rule details line.\n" * 250 + "FINAL_SENTINEL_BOUNDARY_RULE = 999\n",
        encoding="utf-8",
    )
    (bundle / "instruction.md").write_text("Complete the workbook per RULES.md.", encoding="utf-8")
    (bundle / "tests" / "test_outputs.py").write_text(
        "def test_x(): assert True\n", encoding="utf-8"
    )

    rev = ScriptedLLM(
        [
            '{"verdict": "PASS", "fn_issues": [], "fp_issues": [], "brittle_assertions": [], "summary": "ok"}'
        ]
    )
    verdict = run_blind_parity_judge(bundle, llm_client=rev)  # type: ignore[arg-type]
    assert verdict.passed
    prompt = rev.calls[0]["messages"][1]["content"]
    assert "FINAL_SENTINEL_BOUNDARY_RULE = 999" in prompt
    assert "Sheet `Policy`: populated_rows=6, max_populated_row=6" in prompt

    # Static check catches prebuilt docker_image + loose files + retained Dockerfile shadowing
    (bundle / "task.toml").write_text(
        '[environment]\ndocker_image = "python:3.12-slim@sha256:' + ("a" * 64) + '"\n',
        encoding="utf-8",
    )
    (bundle / "environment" / "Dockerfile").write_text(
        "FROM python:3.12-slim@sha256:" + ("a" * 64) + "\n", encoding="utf-8"
    )
    (bundle / "solution" / "solve.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (bundle / "tests" / "test.sh").write_text(
        "#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n", encoding="utf-8"
    )
    scrub_git_and_normalize_mtimes(bundle)
    static_issues, _, _, _ = run_static_hygiene_checks(bundle, min_instruction_words=1)
    assert any("retains environment/Dockerfile" in i for i in static_issues)


def test_track2_authoring_context_continuity_blind_alt_and_qwen4_escalation(tmp_path: Path) -> None:
    """End-to-end regression for the 0/9 prompt-replication failure + Qwen4 anti-triviality escalation."""
    parent = tmp_path / "prp-freight-detention-r1"
    (parent / "environment" / "inputs").mkdir(parents=True)
    (parent / "solution").mkdir()
    (parent / "tests").mkdir()
    _write_minimal_xlsx(parent / "environment" / "inputs" / "workbook.xlsx")
    (parent / "environment" / "inputs" / "RULES.md").write_text(
        "PARENT_RULE_CANARY: FreeHours is Policy!B2 (2h), RatePerHour is Policy!B3 (50 USD/h). Policy stops at row 6.\n",
        encoding="utf-8",
    )
    (parent / "README.md").write_text(
        "PARENT_README_HANDOFF: Import driver.assert_parent_helper from /tests/driver.py.\n",
        encoding="utf-8",
    )
    (parent / "task.toml").write_text(
        'schema_version = "1.3"\n[task]\nname = "tasksmith/prp-freight-detention-r1"\n'
        '[metadata]\ncategory = "spreadsheet-formulas"\nsplit_group_id = "grp-freight-01"\n'
        '[environment]\ndocker_image = "python:3.12-slim@sha256:' + ("d" * 64) + '"\n'
        '[[artifacts]]\nsource = "/workspace/outputs"\n',
        encoding="utf-8",
    )
    (parent / "instruction.md").write_text("Parent workbook instruction.\n", encoding="utf-8")
    (parent / "solution" / "solve.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    (parent / "tests" / "driver.py").write_text(
        "import json, pathlib\n"
        "def assert_parent_helper(expected_total: int) -> None:\n"
        "    d = json.loads(pathlib.Path('/workspace/outputs/summary.json').read_text())\n"
        "    assert d['total'] == expected_total\n",
        encoding="utf-8",
    )
    (parent / "tests" / "test.sh").write_text(
        "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n", encoding="utf-8"
    )
    (parent / "tests" / "test_outputs.py").write_text(
        "def test_p(): assert True\n", encoding="utf-8"
    )

    # Stage 1 writes a broken solve.sh (triggers Stage 2 fix!) plus a workspace spec doc.
    step1_broken = (
        "<<<FILE: workspace/inputs/RULES.md>>>\n"
        "STAGE1_EMITTED_DOC: Column D adds surcharge=15 USD on top of 150 USD base charge (total=165).\n"
        "<<<END_FILE>>>\n"
        "<<<FILE: solution/solve.sh>>>\n"
        "#!/bin/bash\nset -euo pipefail\nexit 1\n"
        "<<<END_FILE>>>"
    )
    step2_fixed = (
        "<<<FILE: solution/solve.sh>>>\n"
        "#!/bin/bash\nset -euo pipefail\nmkdir -p /workspace/outputs\n"
        "cp /workspace/inputs/workbook.xlsx /workspace/outputs/workbook.xlsx\n"
        'echo \'{"base": 150, "surcharge": 15, "total": 165}\' > /workspace/outputs/summary.json\n'
        "<<<END_FILE>>>"
    )
    good_inst = (
        "Complete the freight detention workbook at `/workspace/outputs/workbook.xlsx` and write the "
        "reconciled settlement summary `/workspace/outputs/summary.json` starting from the fixed input "
        "tables in `/workspace/inputs/workbook.xlsx`.\n\n"
        "Follow every row-grouping, free-hour threshold, hourly detention rate, and downstream surcharge "
        "rule specified in `/workspace/inputs/RULES.md` using only the existing parameters populated in "
        "`Policy!B2:B6`. Preserve all starter workbook sheets, column headers, and input values without "
        "any mutation, compute `base`, `surcharge`, and `total` deterministically offline using portable "
        "recalculating formulas, and ensure repeated executions produce identical outputs with zero "
        "leftover temporary files in the workspace."
    )
    step3_aligned = (
        f"<<<FILE: instruction.md>>>\n{good_inst}\n<<<END_FILE>>>\n"
        "<<<FILE: tests/test_outputs.py>>>\n"
        "import json, pathlib\n"
        "import driver\n\n"
        "def test_parent_and_downstream():\n"
        "    driver.assert_parent_helper(165)\n"
        "    d = json.loads(pathlib.Path('/workspace/outputs/summary.json').read_text())\n"
        "    assert d == {'base': 150, 'surcharge': 15, 'total': 165}\n"
        "    assert pathlib.Path('/workspace/outputs/workbook.xlsx').is_file()\n"
        "<<<END_FILE>>>\n"
        "<<<FILE: probes/known_wrong.sh>>>\n"
        "#!/bin/bash\nset -euo pipefail\nmkdir -p /workspace/outputs\n"
        "cp /workspace/inputs/workbook.xlsx /workspace/outputs/workbook.xlsx\n"
        'echo \'{"base": 150, "surcharge": 0, "total": 150}\' > /workspace/outputs/summary.json\n'
        "<<<END_FILE>>>"
    )
    blind_alt_pass = (
        "<<<FILE: probes/valid_alternative.sh>>>\n"
        "#!/bin/bash\nset -euo pipefail\nmkdir -p /workspace/outputs\n"
        "cp /workspace/inputs/workbook.xlsx /workspace/outputs/workbook.xlsx\n"
        "python3 -c \"import json, pathlib; pathlib.Path('/workspace/outputs/summary.json').write_text(json.dumps({'base': 150, 'surcharge': 15, 'total': 165}))\"\n"
        "<<<END_FILE>>>"
    )
    parity_pass = '{"verdict": "PASS", "fn_issues": [], "fp_issues": [], "brittle_assertions": [], "summary": "Aligned."}'

    # After Pass 0 passes the 5-control gate, Qwen4 solves it (1/1) -> triggers Hardening Escalation!
    hardened_blocks = (
        "<<<FILE: workspace/inputs/RULES.md>>>\n"
        "STAGE1_EMITTED_DOC: Column D adds surcharge=15 USD plus cap_fee=5 USD (total=170).\n"
        "<<<END_FILE>>>\n"
        "<<<FILE: solution/solve.sh>>>\n"
        "#!/bin/bash\nset -euo pipefail\nmkdir -p /workspace/outputs\n"
        "cp /workspace/inputs/workbook.xlsx /workspace/outputs/workbook.xlsx\n"
        'echo \'{"base": 150, "surcharge": 15, "cap_fee": 5, "total": 170}\' > /workspace/outputs/summary.json\n'
        "<<<END_FILE>>>\n"
        "<<<FILE: tests/test_outputs.py>>>\n"
        "import json, pathlib\n"
        "import driver\n\n"
        "def test_parent_and_hardened_downstream():\n"
        "    driver.assert_parent_helper(170)\n"
        "    d = json.loads(pathlib.Path('/workspace/outputs/summary.json').read_text())\n"
        "    assert d == {'base': 150, 'surcharge': 15, 'cap_fee': 5, 'total': 170}\n"
        "<<<END_FILE>>>\n"
        "<<<FILE: probes/known_wrong.sh>>>\n"
        "#!/bin/bash\nset -euo pipefail\nmkdir -p /workspace/outputs\n"
        "cp /workspace/inputs/workbook.xlsx /workspace/outputs/workbook.xlsx\n"
        'echo \'{"base": 150, "surcharge": 15, "cap_fee": 0, "total": 165}\' > /workspace/outputs/summary.json\n'
        "<<<END_FILE>>>"
    )
    blind_alt_hardened = (
        "<<<FILE: probes/valid_alternative.sh>>>\n"
        "#!/bin/bash\nset -euo pipefail\nmkdir -p /workspace/outputs\n"
        "cp /workspace/inputs/workbook.xlsx /workspace/outputs/workbook.xlsx\n"
        "python3 -c \"import json, pathlib; pathlib.Path('/workspace/outputs/summary.json').write_text(json.dumps({'base': 150, 'surcharge': 15, 'cap_fee': 5, 'total': 170}))\"\n"
        "<<<END_FILE>>>"
    )

    llm = ScriptedLLM(
        [
            step1_broken,
            step2_fixed,
            step3_aligned,
            blind_alt_pass,
            parity_pass,
            hardened_blocks,
            blind_alt_hardened,
            parity_pass,
        ]
    )
    qwen4_outcomes = iter(
        [1, 0]
    )  # Pass 0 solved trivially -> escalate -> Pass 1 unsolved (hard_verified!)

    def fake_qwen4_screen(bdir: Path, slot: int) -> RolloutAttempt:
        grade = next(qwen4_outcomes)
        return RolloutAttempt(
            task_id=bdir.name,
            slot=slot,
            stage="anti_triviality",
            model="Qwen/Qwen3-32B",
            verified_grade=grade,
            executed_tests=1,
            turns=4 if grade == 1 else 15,
        )

    child = tmp_path / "prp-freight-detention-r1-evolved"
    receipt, meta = evolve_track2_bundle(
        parent,
        child,
        operator_name="tighten_graded_constraint",
        llm_client=llm,  # type: ignore[arg-type]
        sandbox_backend=LocalSubprocessBackend(python_executable=sys.executable),
        blind_valid_alternative=True,
        anti_triviality_fn=fake_qwen4_screen,
        max_escalations=1,
    )

    assert receipt.all_controls_passed, receipt.failure_reason
    assert receipt.anti_triviality is not None
    assert receipt.anti_triviality.hard_verified is True
    assert receipt.anti_triviality.escalated is True
    assert meta["hardening_rounds_used"] == 1
    assert meta["network_mode"] == "no-network"
    assert 'network_mode = "no-network"' in (child / "task.toml").read_text(encoding="utf-8")
    assert 'split_group_id = "grp-freight-01"' in (child / "task.toml").read_text(encoding="utf-8")

    # Verify Stage 2 fix received parent RULES.md, starter xlsx schema, Stage 1 doc, AND Stage 1 solve.sh!
    s2_call = next(c for c in llm.calls if c["stage"] == "track2_step2_solution_fix_1")
    s2_user = s2_call["messages"][1]["content"]
    assert "PARENT_RULE_CANARY" in s2_user
    assert "STAGE1_EMITTED_DOC" in s2_user
    assert "Sheet `Policy`: populated_rows=6, max_populated_row=6" in s2_user
    assert "exit 1" in s2_user

    # Verify Stage 3 received parent RULES.md, README.md, inherited driver.py, Stage 1 docs, and xlsx preview!
    s3_call = next(c for c in llm.calls if c["stage"] == "track2_step3_align_tests_and_spec")
    s3_user = s3_call["messages"][1]["content"]
    assert "PARENT_RULE_CANARY" in s3_user
    assert "PARENT_README_HANDOFF" in s3_user
    assert "assert_parent_helper" in s3_user
    assert "STAGE1_EMITTED_DOC" in s3_user
    assert "Sheet `Policy`" in s3_user
    assert "recalc_workbook" in s3_call["messages"][0]["content"]

    # Verify blind valid_alternative ran on reviewer family (glm) and NEVER saw `/solution/` or `tests/`!
    alt_call = next(c for c in llm.calls if c["stage"] == "blind_valid_alt_r0")
    assert alt_call["model"] == "zai-org/GLM-5.3"
    assert "assert_parent_helper" not in alt_call["messages"][1]["content"]
    assert "solution/solve.sh" not in alt_call["messages"][1]["content"]


def test_qwen4_qualification_offline_dual_and_live_and_cli(tmp_path: Path) -> None:
    # 1. Test loading mixed cluster draw schema + native RolloutAttempt schema
    q4_draws = tmp_path / "qwen4_draws.jsonl"
    ref_draws = tmp_path / "ref_draws.jsonl"

    rows_q4 = [
        # t_mixed: 1/4 at screen -> expands to K=8 -> 3/8 mixed
        *[
            {
                "task_id": "t_mixed",
                "draw": i,
                "reward": 1 if i in (0, 4, 6) else 0,
                "ok": True,
                "turns": 12,
            }
            for i in range(8)
        ],
        # t_easy: 4/4 saturated -> routed to evolve_inbox!
        *[
            {"task_id": "t_easy", "draw": i, "score": 1, "status": "completed", "turns": 5}
            for i in range(4)
        ],
        # t_hard: 0/4 on Qwen4, but reference solves 3/4 -> frontier_ref_only!
        *[
            {"task_id": "t_hard", "draw": i, "score": 0, "status": "completed", "turns": 20}
            for i in range(4)
        ],
        # t_broken: 0/4 on Qwen4 AND 0/4 on reference -> quarantine_unsolved!
        *[{"task_id": "t_broken", "draw": i, "score": 0, "status": "completed"} for i in range(4)],
        # t_void: 3 draws crashed (executed_tests=0, score=None, or non-timeout infra error) -> incomplete_void (NEVER 0!)
        {"task_id": "t_void", "draw": 0, "score": 0, "executed_tests": 0, "ok": True},
        {"task_id": "t_void", "draw": 1, "score": None, "status": "void"},
        {"task_id": "t_void", "draw": 2, "reward": 0, "ok": False, "error": "GLIBC_2.27 not found"},
        {"task_id": "t_void", "draw": 3, "score": 1, "status": "completed"},
        # t_timeout_graded: agent timed out after 900s but verifier still graded 0/1 cleanly -> valid graded mixed!
        {
            "task_id": "t_timeout_graded",
            "draw": 0,
            "reward": 0.0,
            "ok": False,
            "error": "Agent execution timed out after 900.0 seconds",
        },
        {"task_id": "t_timeout_graded", "draw": 1, "reward": 1.0, "ok": True, "error": None},
        {"task_id": "t_timeout_graded", "draw": 2, "reward": 0.0, "ok": True, "error": None},
        {
            "task_id": "t_timeout_graded",
            "draw": 3,
            "reward": 1.0,
            "ok": False,
            "error": "Agent execution timed out after 900.0 seconds",
        },
    ]
    q4_draws.write_text("\n".join(json.dumps(r) for r in rows_q4) + "\n", encoding="utf-8")

    rows_ref = [
        *[
            {"task_id": "t_mixed", "draw": i, "score": 1 if i < 2 else 0, "status": "completed"}
            for i in range(4)
        ],
        *[{"task_id": "t_easy", "draw": i, "score": 1, "status": "completed"} for i in range(4)],
        *[
            {"task_id": "t_hard", "draw": i, "score": 1 if i < 3 else 0, "status": "completed"}
            for i in range(4)
        ],
        *[{"task_id": "t_broken", "draw": i, "score": 0, "status": "completed"} for i in range(4)],
        *[{"task_id": "t_void", "draw": i, "score": 1, "status": "completed"} for i in range(4)],
    ]
    ref_draws.write_text("\n".join(json.dumps(r) for r in rows_ref) + "\n", encoding="utf-8")

    # Standalone Qwen4 CLI qualification
    out_q4 = tmp_path / "q4_only.json"
    inbox = tmp_path / "evolve_inbox.jsonl"
    rc = cli_main(
        [
            "qualify",
            "--attempts",
            str(q4_draws),
            "--evolve-inbox",
            str(inbox),
            "--output",
            str(out_q4),
        ]
    )
    assert rc == 0
    s_q4 = json.loads(out_q4.read_text(encoding="utf-8"))
    by_id = {r["task_id"]: r for r in s_q4["records"]}
    assert by_id["t_mixed"]["qualification_tier"] == "qwen4_mixed"
    assert by_id["t_mixed"]["expanded_to_k_full"] is True
    assert by_id["t_mixed"]["qwen4"]["valid"] == 8 and by_id["t_mixed"]["qwen4"]["solved"] == 3
    assert by_id["t_easy"]["qualification_tier"] == "saturated_easy"
    assert by_id["t_easy"]["route_to_evolve_inbox"] is True
    assert by_id["t_void"]["qualification_tier"] == "incomplete_void"
    assert by_id["t_void"]["qwen4"]["void"] == 3 and by_id["t_void"]["qwen4"]["valid"] == 1
    assert by_id["t_timeout_graded"]["qualification_tier"] == "qwen4_mixed"
    assert (
        by_id["t_timeout_graded"]["qwen4"]["valid"] == 4
        and by_id["t_timeout_graded"]["qwen4"]["solved"] == 2
    )
    inbox_rows = [
        json.loads(ln) for ln in inbox.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert [r["task_id"] for r in inbox_rows] == ["t_easy"]

    # Dual-model Qwen4 x GLM-5.3 CLI qualification
    out_dual = tmp_path / "q4_dual.json"
    rc2 = cli_main(
        [
            "qualify",
            "--attempts",
            str(q4_draws),
            "--reference-attempts",
            str(ref_draws),
            "--output",
            str(out_dual),
        ]
    )
    assert rc2 == 0
    s_dual = json.loads(out_dual.read_text(encoding="utf-8"))
    dual_by_id = {r["task_id"]: r for r in s_dual["records"]}
    assert dual_by_id["t_mixed"]["qualification_tier"] == "prime_both_mixed"
    assert dual_by_id["t_hard"]["qualification_tier"] == "frontier_ref_only"
    assert dual_by_id["t_hard"]["rl_informative"] is True
    assert dual_by_id["t_broken"]["qualification_tier"] == "quarantine_unsolved"
    assert dual_by_id["t_broken"]["route_to_fn_triage"] is True
    assert dual_by_id["t_easy"]["qualification_tier"] == "saturated_easy"

    # Direct API sanity check for `write_evolve_inbox` & `load_qwen4_attempts_jsonl`
    loaded = load_qwen4_attempts_jsonl(q4_draws)
    summary, _ = qualify_tasks_qwen4(
        ["t_easy"],
        lambda tid, slot, stg: loaded[tid][slot],
        k_screen=4,
        k_full=8,
    )
    assert write_evolve_inbox(tmp_path / "inbox2.jsonl", summary) == 1


def test_live_qwen4_blind_rollout_tool_loop_and_void_handling(tmp_path: Path) -> None:
    bundle = tmp_path / "live-q4-task"
    (bundle / "environment").mkdir(parents=True)
    (bundle / "tests").mkdir()
    (bundle / "instruction.md").write_text("Write 42 to `/workspace/answer.txt`.", encoding="utf-8")
    (bundle / "task.toml").write_text('[environment]\nworkdir = "/workspace"\n', encoding="utf-8")
    (bundle / "tests" / "test_outputs.py").write_text(
        "import pathlib\ndef test_ans():\n    assert pathlib.Path('/workspace/answer.txt').read_text().strip() == '42'\n",
        encoding="utf-8",
    )
    (bundle / "tests" / "test.sh").write_text(
        "#!/bin/bash\nmkdir -p /logs/verifier\n"
        "if python3 -m pytest /tests/test_outputs.py -q --junitxml=/logs/verifier/junit.xml; then "
        "echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi\n",
        encoding="utf-8",
    )

    class MockToolLLM:
        def __init__(self, fail: bool = False) -> None:
            self.step = 0
            self.fail = fail

        def complete_turn(self, **kwargs: Any) -> dict[str, Any]:
            if self.fail:
                raise RuntimeError("503 service unavailable")
            self.step += 1
            if self.step == 1:
                msg = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps(
                                    {"path": "/workspace/answer.txt", "content": "42\n"}
                                ),
                            },
                        }
                    ],
                }
                return {
                    "message": msg,
                    "content": "",
                    "tool_calls": msg["tool_calls"],
                    "finish_reason": "tool_calls",
                    "usage": {"completion_tokens": 30},
                }
            return {
                "message": {"role": "assistant", "content": "Done."},
                "content": "Done.",
                "tool_calls": [],
                "finish_reason": "stop",
                "usage": {"completion_tokens": 10},
            }

    backend = LocalSubprocessBackend(python_executable=sys.executable)
    ok_att = run_qwen4_blind_rollout(
        bundle,
        slot=0,
        llm_client=MockToolLLM(fail=False),  # type: ignore[arg-type]
        sandbox_backend=backend,
    )
    assert ok_att.valid is True and ok_att.solved is True and ok_att.verified_grade == 1
    assert ok_att.tool_calls == 1 and ok_att.turns == 2 and ok_att.generated_tokens == 40

    void_att = run_qwen4_blind_rollout(
        bundle,
        slot=1,
        llm_client=MockToolLLM(fail=True),  # type: ignore[arg-type]
        sandbox_backend=backend,
    )
    assert void_att.status == "void" and void_att.valid is False and void_att.reward is None


def test_two_phase_holdout_borrowed_receipt_split_overlap_and_polyglot_track1(
    tmp_path: Path,
) -> None:
    # 1. Two-phase holdout screening catches hidden `go.mod` repo & OSS-Fuzz alias
    manifest = tmp_path / "cwe_holdouts.json"
    manifest.write_text(
        json.dumps(
            {
                "all_excluded_repo_slugs": ["valyala/fasthttp", "alanxz/rabbitmq-c"],
            }
        ),
        encoding="utf-8",
    )
    screener = HoldoutScreener.from_manifests([manifest])
    assert screener.screen_fields(subject_id="arvo-1", source_repo="librabbitmq").passed is False

    sneaky_bundle = tmp_path / "unknown-go-task"
    (sneaky_bundle / "environment").mkdir(parents=True)
    (sneaky_bundle / "environment" / "go.mod").write_text(
        "module github.com/valyala/fasthttp\n\ngo 1.22\n", encoding="utf-8"
    )
    (sneaky_bundle / "task.toml").write_text(
        '[task]\nname = "unknown/task-1"\n[environment]\ndocker_image = "golang:1.22@sha256:'
        + ("e" * 64)
        + '"\n',
        encoding="utf-8",
    )
    (sneaky_bundle / "instruction.md").write_text("Fix header parsing.", encoding="utf-8")
    res = screener.screen_bundle(sneaky_bundle)
    assert not res.passed
    assert any("valyala/fasthttp" in v for v in res.violations)

    # 2. BorrowedReceipt invalidates when holdout manifest or bundle changes
    rec = BorrowedReceipt(
        task_id=sneaky_bundle.name,
        bundle_sha256=compute_bundle_sha256(sneaky_bundle),
        docker_image="golang:1.22@sha256:" + ("e" * 64),
        holdout_manifest_sha256=screener.manifest_sha256,
        controls_passed=["noop", "oracle", "replay"],
    )
    assert validate_borrowed_receipt(
        sneaky_bundle, rec, holdout_manifest_sha256=screener.manifest_sha256
    )
    assert not validate_borrowed_receipt(sneaky_bundle, rec, holdout_manifest_sha256="0" * 64)

    # 3. Cross-split group overlap assertion
    assert_zero_split_overlap({"train": ["g1", "g2"], "validation": ["g3"], "dev_100": ["g4"]})
    with pytest.raises(ValueError, match="Cross-split group overlap"):
        assert_zero_split_overlap({"train": ["g1", "g2"], "dev_100": ["g2"]})

    # 4. Polyglot Track 1 coupled file discovery on Go source
    def_ws, head_ws = tmp_path / "def_go", tmp_path / "head_go"
    for d in (def_ws, head_ws):
        (d / "pkg").mkdir(parents=True)
    (def_ws / "pkg" / "auth.go").write_text(
        "package pkg\nfunc VerifyToken(t string) bool { return true }\n"
    )
    (head_ws / "pkg" / "auth.go").write_text(
        "package pkg\nfunc VerifyToken(t string) bool { return len(t) > 8 }\n"
    )
    handler_go = "package pkg\nfunc HandleReq(t string) bool { return VerifyToken(t) }\n"
    (def_ws / "pkg" / "handler.go").write_text(handler_go)
    (head_ws / "pkg" / "handler.go").write_text(handler_go)
    poly = discover_polyglot_coupled_files(def_ws, head_ws, source_subdirs=["pkg"])
    assert poly["changed_files"] == ["pkg/auth.go"]
    assert "VerifyToken" in poly["anchor_identifiers"]
    assert poly["coupled_files"] == ["pkg/handler.go"]

    # 5. Verify new `recalc_workbook` operator pack loads and passes bounds
    pack = load_operator_pack("track2", "recalc_workbook", screener=screener)
    assert "Keep the Starter Workbook Fixed" in pack.prompt_text
    assert len(pack.examples) == 1
    assert 60 <= count_words(pack.examples[0].sample_instruction) <= 180


def test_gate_parity_cache_execution_before_parity_and_noop_baseline(tmp_path: Path) -> None:
    bundle = tmp_path / "gate-features-task"
    (bundle / "environment" / "inputs").mkdir(parents=True)
    (bundle / "solution").mkdir()
    (bundle / "tests").mkdir()
    (bundle / "probes").mkdir()
    (bundle / "task.toml").write_text(
        '[environment]\ndocker_image = "python:3.12-slim@sha256:' + ("f" * 64) + '"\n',
        encoding="utf-8",
    )
    (bundle / "environment" / "inputs" / "data.json").write_text('{"x": 10}\n', encoding="utf-8")
    (bundle / "instruction.md").write_text(
        "Read the integer value `x` from `/workspace/inputs/data.json`, compute `y = x * 2`, and write "
        'a canonical JSON object `{"y": 20}` to `/workspace/outputs/result.json` offline without modifying '
        "`/workspace/inputs/data.json`.\n\n"
        "Ensure repeated runs are strictly deterministic and idempotent across invocations, preserve the "
        "exact original input payload and formatting, and write valid UTF-8 JSON containing the single "
        "integer field `y` matching twice the input value. Keep all execution strictly self-contained "
        "inside `/workspace` with no external network requests or stray temporary files left behind under "
        "`/workspace/inputs/` or `/workspace/outputs/`.",
        encoding="utf-8",
    )
    (bundle / "solution" / "solve.sh").write_text(
        "#!/bin/bash\nset -euo pipefail\nmkdir -p /workspace/outputs\n"
        "echo '{\"y\": 20}' > /workspace/outputs/result.json\n",
        encoding="utf-8",
    )
    (bundle / "probes" / "known_wrong.sh").write_text(
        "#!/bin/bash\nset -euo pipefail\nmkdir -p /workspace/outputs\n"
        "echo '{\"y\": 10}' > /workspace/outputs/result.json\n",
        encoding="utf-8",
    )
    (bundle / "probes" / "valid_alternative.sh").write_text(
        "#!/bin/bash\nset -euo pipefail\nmkdir -p /workspace/outputs\n"
        "python3 -c \"import json, pathlib; d=json.loads(pathlib.Path('/workspace/inputs/data.json').read_text()); "
        "pathlib.Path('/workspace/outputs/result.json').write_text(json.dumps({'y': d['x']*2}))\"\n",
        encoding="utf-8",
    )
    (bundle / "tests" / "test_outputs.py").write_text(
        "import json, pathlib\n"
        "def test_input_present():\n"
        "    assert json.loads(pathlib.Path('/workspace/inputs/data.json').read_text()) == {'x': 10}\n"
        "def test_result():\n"
        "    assert json.loads(pathlib.Path('/workspace/outputs/result.json').read_text()) == {'y': 20}\n",
        encoding="utf-8",
    )
    (bundle / "tests" / "test.sh").write_text(
        "#!/bin/bash\nmkdir -p /logs/verifier\n"
        "if python3 -m pytest /tests/test_outputs.py -q --junitxml=/logs/verifier/junit.xml; then "
        "echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi\n",
        encoding="utf-8",
    )
    scrub_git_and_normalize_mtimes(bundle)

    backend = LocalSubprocessBackend(python_executable=sys.executable)
    rev = ScriptedLLM(
        [
            '{"verdict": "PASS", "fn_issues": [], "fp_issues": [], "brittle_assertions": [], "summary": "ok"}'
        ]
    )
    r1 = run_five_control_gate(
        bundle,
        sandbox_backend=backend,
        llm_client=rev,  # type: ignore[arg-type]
        execution_before_parity=True,
        require_noop_passing_baseline=True,
    )
    assert r1.all_controls_passed, r1.failure_reason
    assert len(rev.calls) == 1

    # Second call with cached parity & matching spec_test_sha256 makes ZERO LLM calls!
    r2 = run_five_control_gate(
        bundle,
        sandbox_backend=backend,
        llm_client=rev,  # type: ignore[arg-type]
        cached_parity_verdict=r1.parity_verdict,
        cached_spec_test_sha256=r1.spec_test_sha256,
    )
    assert r2.all_controls_passed
    assert len(rev.calls) == 1

    # Probe-only repair in `generate_blind_valid_alternative` recovers from an initial wrong script
    alt_llm = ScriptedLLM(
        [
            "<<<FILE: probes/valid_alternative.sh>>>\n#!/bin/bash\nmkdir -p /workspace/outputs\necho '{\"y\": 999}' > /workspace/outputs/result.json\n<<<END_FILE>>>",
            "<<<FILE: probes/valid_alternative.sh>>>\n#!/bin/bash\nmkdir -p /workspace/outputs\necho '{\"y\": 20}' > /workspace/outputs/result.json\n<<<END_FILE>>>",
        ]
    )
    _, alt_rec = generate_blind_valid_alternative(
        bundle,
        llm_client=alt_llm,  # type: ignore[arg-type]
        sandbox_backend=backend,
        max_probe_repairs=1,
    )
    assert alt_rec is not None and alt_rec.passed
    assert len(alt_llm.calls) == 2


def test_track2_qwen4_anti_triviality_rejects_persistent_easy_task_and_replace_verifier(
    tmp_path: Path,
) -> None:
    parent = tmp_path / "easy-parent"
    (parent / "environment" / "inputs").mkdir(parents=True)
    (parent / "solution").mkdir()
    (parent / "tests").mkdir()
    (parent / "environment" / "inputs" / "in.json").write_text('{"n": 5}\n', encoding="utf-8")
    (parent / "task.toml").write_text(
        '[environment]\ndocker_image = "python:3.12-slim@sha256:' + ("c" * 64) + '"\n',
        encoding="utf-8",
    )
    (parent / "instruction.md").write_text("Compute output.", encoding="utf-8")
    (parent / "solution" / "solve.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    (parent / "tests" / "driver.py").write_text("# stale helper\n", encoding="utf-8")
    (parent / "tests" / "test.sh").write_text(
        "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n", encoding="utf-8"
    )
    (parent / "tests" / "test_outputs.py").write_text(
        "def test_p(): assert True\n", encoding="utf-8"
    )

    inst = (
        "Read the input integer `n` from `/workspace/inputs/in.json`, compute the incremented output "
        'value `m = n + 1`, and write a deterministic canonical JSON payload `{"m": 6}` to '
        "`/workspace/outputs/out.json` offline without modifying any existing files under "
        "`/workspace/inputs/`.\n\n"
        "Ensure repeated invocations remain completely idempotent across back-to-back runs, produce "
        "exact UTF-8 JSON formatting with the single integer key `m` matching the computed total, "
        "verify that `/workspace/inputs/in.json` retains its original contents unchanged, and leave "
        "the workspace directory clean with zero network calls or stray temporary files remaining."
    )
    step1 = (
        "<<<FILE: solution/solve.sh>>>\n#!/bin/bash\nset -euo pipefail\nmkdir -p /workspace/outputs\n"
        "echo '{\"m\": 6}' > /workspace/outputs/out.json\n<<<END_FILE>>>"
    )
    step3 = (
        f"<<<FILE: instruction.md>>>\n{inst}\n<<<END_FILE>>>\n"
        "<<<FILE: tests/test_outputs.py>>>\nimport json, pathlib\n"
        "def test_m():\n    assert json.loads(pathlib.Path('/workspace/outputs/out.json').read_text()) == {'m': 6}\n"
        "<<<END_FILE>>>\n"
        "<<<FILE: probes/known_wrong.sh>>>\n#!/bin/bash\nmkdir -p /workspace/outputs\n"
        "echo '{\"m\": 0}' > /workspace/outputs/out.json\n<<<END_FILE>>>\n"
        "<<<FILE: probes/valid_alternative.sh>>>\n#!/bin/bash\nmkdir -p /workspace/outputs\n"
        "echo '{\"m\": 6}' > /workspace/outputs/out.json\n<<<END_FILE>>>"
    )
    parity = '{"verdict": "PASS", "fn_issues": [], "fp_issues": [], "brittle_assertions": [], "summary": "ok"}'

    llm = ScriptedLLM([step1, step3, parity])
    child = tmp_path / "easy-child"
    receipt, meta = evolve_track2_bundle(
        parent,
        child,
        operator_name="tighten_graded_constraint",
        verifier_mode="replace",
        llm_client=llm,  # type: ignore[arg-type]
        sandbox_backend=LocalSubprocessBackend(python_executable=sys.executable),
        anti_triviality_fn=lambda bdir, slot: RolloutAttempt(
            task_id=bdir.name,
            slot=slot,
            stage="anti_triviality",
            model="Qwen/Qwen3-32B",
            verified_grade=1,
            executed_tests=1,
            turns=2,
        ),
        max_escalations=0,
    )
    # `verifier_mode="replace"` cleaned the orphaned `tests/driver.py`
    assert not (child / "tests" / "driver.py").exists()
    assert meta["inherited_verifier_helpers"] == []
    # Qwen4 solved it with 0 escalations left -> rejected as trivially solved!
    assert not receipt.all_controls_passed
    assert receipt.failure_stage == "qwen4_anti_triviality_failed"
    assert receipt.anti_triviality is not None and receipt.anti_triviality.hard_verified is False


def _screen_attempt(slot: int, *, grade: int | None, void: bool = False) -> RolloutAttempt:
    if void:
        return RolloutAttempt(task_id="t", slot=slot, stage="anti_triviality", status="void")
    return RolloutAttempt(
        task_id="t",
        slot=slot,
        stage="anti_triviality",
        status="completed",
        verified_grade=grade,
        executed_tests=3,
        turns=10 + slot,
    )


def test_anti_triviality_screen_draws_same_slots_in_parallel_as_in_sequence(tmp_path: Path) -> None:
    def run(max_parallel: int) -> tuple[AntiTrivialityReceipt, list[int]]:
        seen: list[int] = []
        lock = threading.Lock()

        def rollout(_bundle: Path, slot: int) -> RolloutAttempt:
            with lock:
                seen.append(slot)
            # Slot 0 is an infrastructure failure, so one replacement draw is needed.
            return _screen_attempt(slot, grade=1, void=slot == 0)

        receipt = run_qwen4_anti_triviality_screen(
            tmp_path, rollout_fn=rollout, k_screen=3, max_void_retries=1, max_parallel=max_parallel
        )
        return receipt, sorted(seen)

    sequential, seq_slots = run(1)
    parallel, par_slots = run(3)
    assert seq_slots == par_slots == [0, 1, 2, 3]
    assert (sequential.valid, sequential.solved, sequential.void) == (3, 3, 1)
    assert parallel.model_dump() == sequential.model_dump()
    assert parallel.hard_verified is False


def test_anti_triviality_screen_runs_draws_at_the_same_time(tmp_path: Path) -> None:
    barrier = threading.Barrier(3, timeout=10.0)

    def rollout(_bundle: Path, slot: int) -> RolloutAttempt:
        # Every draw waits here until all three are in flight. Sequential draws would time out.
        barrier.wait()
        return _screen_attempt(slot, grade=0 if slot == 1 else 1)

    receipt = run_qwen4_anti_triviality_screen(
        tmp_path, rollout_fn=rollout, k_screen=3, max_parallel=3
    )
    assert (receipt.valid, receipt.solved) == (3, 2)
    # One failed draw out of three is enough to call the bundle hard.
    assert receipt.hard_verified is True


def test_anti_triviality_screen_passes_temperature_to_the_rollout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[dict[str, Any]] = []

    def fake_rollout(bundle_dir: Path, **kwargs: Any) -> RolloutAttempt:
        captured.append(kwargs)
        return _screen_attempt(kwargs["slot"], grade=1)

    monkeypatch.setattr(qualify_module, "run_qwen4_blind_rollout", fake_rollout)
    receipt = run_qwen4_anti_triviality_screen(
        tmp_path,
        llm_client=object(),  # type: ignore[arg-type]
        sandbox_backend=object(),  # type: ignore[arg-type]
        k_screen=2,
        max_turns=35,
        temperature=1.0,
        max_parallel=2,
    )
    assert receipt.solved == 2 and receipt.hard_verified is False
    assert [c["temperature"] for c in captured] == [1.0, 1.0]
    assert {c["max_turns"] for c in captured} == {35}

    captured.clear()
    run_qwen4_anti_triviality_screen(
        tmp_path,
        llm_client=object(),  # type: ignore[arg-type]
        sandbox_backend=object(),  # type: ignore[arg-type]
    )
    # The default stays a single greedy draw.
    assert [c["temperature"] for c in captured] == [0.0]


def test_track2_hardening_round_that_breaks_the_gate_restores_the_passing_bundle(
    tmp_path: Path,
) -> None:
    parent = tmp_path / "easy-parent"
    (parent / "environment" / "inputs").mkdir(parents=True)
    (parent / "solution").mkdir()
    (parent / "tests").mkdir()
    (parent / "environment" / "inputs" / "in.json").write_text('{"n": 5}\n', encoding="utf-8")
    (parent / "task.toml").write_text(
        '[environment]\ndocker_image = "python:3.12-slim@sha256:' + ("c" * 64) + '"\n',
        encoding="utf-8",
    )
    (parent / "instruction.md").write_text("Compute output.", encoding="utf-8")
    (parent / "solution" / "solve.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    (parent / "tests" / "test.sh").write_text(
        "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n", encoding="utf-8"
    )
    (parent / "tests" / "test_outputs.py").write_text(
        "def test_p(): assert True\n", encoding="utf-8"
    )

    inst = (
        "Read the input integer `n` from `/workspace/inputs/in.json`, compute the incremented output "
        'value `m = n + 1`, and write a deterministic canonical JSON payload `{"m": 6}` to '
        "`/workspace/outputs/out.json` offline without modifying any existing files under "
        "`/workspace/inputs/`.\n\n"
        "Ensure repeated invocations remain completely idempotent across back-to-back runs, produce "
        "exact UTF-8 JSON formatting with the single integer key `m` matching the computed total, "
        "verify that `/workspace/inputs/in.json` retains its original contents unchanged, and leave "
        "the workspace directory clean with zero network calls or stray temporary files remaining."
    )
    step1 = (
        "<<<FILE: solution/solve.sh>>>\n#!/bin/bash\nset -euo pipefail\nmkdir -p /workspace/outputs\n"
        "echo '{\"m\": 6}' > /workspace/outputs/out.json\n<<<END_FILE>>>"
    )
    passing_tests = (
        "import json, pathlib\n"
        "def test_m():\n    assert json.loads(pathlib.Path('/workspace/outputs/out.json').read_text()) == {'m': 6}\n"
    )
    step3 = (
        f"<<<FILE: instruction.md>>>\n{inst}\n<<<END_FILE>>>\n"
        f"<<<FILE: tests/test_outputs.py>>>\n{passing_tests}<<<END_FILE>>>\n"
        "<<<FILE: probes/known_wrong.sh>>>\n#!/bin/bash\nmkdir -p /workspace/outputs\n"
        "echo '{\"m\": 0}' > /workspace/outputs/out.json\n<<<END_FILE>>>\n"
        "<<<FILE: probes/valid_alternative.sh>>>\n#!/bin/bash\nmkdir -p /workspace/outputs\n"
        "echo '{\"m\": 6}' > /workspace/outputs/out.json\n<<<END_FILE>>>"
    )
    parity = '{"verdict": "PASS", "fn_issues": [], "fp_issues": [], "brittle_assertions": [], "summary": "ok"}'
    # The hardening rewrite changes the test but not the solution, so the oracle control fails.
    broken_hardening = (
        "<<<FILE: tests/test_outputs.py>>>\nimport json, pathlib\n"
        "def test_m():\n    assert json.loads(pathlib.Path('/workspace/outputs/out.json').read_text()) == {'m': 7}\n"
        "<<<END_FILE>>>"
    )

    llm = ScriptedLLM([step1, step3, parity, broken_hardening, parity])
    child = tmp_path / "easy-child"
    receipt, meta = evolve_track2_bundle(
        parent,
        child,
        operator_name="tighten_graded_constraint",
        verifier_mode="replace",
        llm_client=llm,  # type: ignore[arg-type]
        sandbox_backend=LocalSubprocessBackend(python_executable=sys.executable),
        anti_triviality_fn=lambda bdir, slot: RolloutAttempt(
            task_id=bdir.name,
            slot=slot,
            stage="anti_triviality",
            model="Qwen/Qwen3-32B",
            verified_grade=1,
            executed_tests=1,
            turns=2,
        ),
        max_repairs=0,
        max_escalations=1,
        gate_passing_versions_dir=tmp_path / "versions",
    )
    assert meta["hardening_rounds_used"] == 1
    assert meta["restored_gate_passing_bundle"] is True
    # The version that passed the gate before the hardening round is saved on its own.
    (version,) = meta["gate_passing_versions"]
    saved = tmp_path / "versions" / "easy-child__h0"
    assert version["path"] == str(saved) and version["hardening_rounds"] == 0
    assert (version["screen_solved"], version["screen_valid"]) == (1, 1)
    assert (saved / "tests" / "test_outputs.py").read_text(encoding="utf-8") == passing_tests
    assert version["bundle_sha256"] == compute_bundle_sha256(saved)
    # The child on disk is the version that passed the gate, not the broken rewrite.
    assert (child / "tests" / "test_outputs.py").read_text(encoding="utf-8") == passing_tests
    assert receipt.bundle_sha256 == compute_bundle_sha256(child)
    assert all(control.passed for control in receipt.controls.values())
    # It is reported as still solved by the screen, so a caller can score it anyway.
    assert not receipt.all_controls_passed
    assert receipt.failure_stage == "qwen4_anti_triviality_failed"
    assert "Restored the last gate-passing bundle" in (receipt.failure_reason or "")
    assert receipt.anti_triviality is not None and receipt.anti_triviality.solved == 1


def test_track2_writes_a_crashed_blind_probe_again_before_asking_the_author(tmp_path: Path) -> None:
    parent = tmp_path / "easy-parent"
    (parent / "environment" / "inputs").mkdir(parents=True)
    (parent / "solution").mkdir()
    (parent / "tests").mkdir()
    (parent / "environment" / "inputs" / "in.json").write_text('{"n": 5}\n', encoding="utf-8")
    (parent / "task.toml").write_text(
        '[environment]\ndocker_image = "python:3.12-slim@sha256:' + ("c" * 64) + '"\n',
        encoding="utf-8",
    )
    (parent / "instruction.md").write_text("Compute output.", encoding="utf-8")
    (parent / "solution" / "solve.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    (parent / "tests" / "test.sh").write_text(
        "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n", encoding="utf-8"
    )
    (parent / "tests" / "test_outputs.py").write_text(
        "def test_p(): assert True\n", encoding="utf-8"
    )

    inst = (
        "Read the input integer `n` from `/workspace/inputs/in.json`, compute the incremented output "
        'value `m = n + 1`, and write a deterministic canonical JSON payload `{"m": 6}` to '
        "`/workspace/outputs/out.json` offline without modifying any existing files under "
        "`/workspace/inputs/`.\n\n"
        "Ensure repeated invocations remain completely idempotent across back-to-back runs, produce "
        "exact UTF-8 JSON formatting with the single integer key `m` matching the computed total, "
        "verify that `/workspace/inputs/in.json` retains its original contents unchanged, and leave "
        "the workspace directory clean with zero network calls or stray temporary files remaining."
    )
    step1 = (
        "<<<FILE: solution/solve.sh>>>\n#!/bin/bash\nset -euo pipefail\nmkdir -p /workspace/outputs\n"
        "echo '{\"m\": 6}' > /workspace/outputs/out.json\n<<<END_FILE>>>"
    )
    known_wrong = (
        "<<<FILE: probes/known_wrong.sh>>>\n#!/bin/bash\nmkdir -p /workspace/outputs\n"
        "echo '{\"m\": 0}' > /workspace/outputs/out.json\n<<<END_FILE>>>"
    )
    step3 = (
        f"<<<FILE: instruction.md>>>\n{inst}\n<<<END_FILE>>>\n"
        "<<<FILE: tests/test_outputs.py>>>\nimport json, pathlib\n"
        "def test_m():\n    assert json.loads(pathlib.Path('/workspace/outputs/out.json').read_text()) == {'m': 6}\n"
        "<<<END_FILE>>>\n" + known_wrong
    )
    parity = '{"verdict": "PASS", "fn_issues": [], "fp_issues": [], "brittle_assertions": [], "summary": "ok"}'
    crashing_probe = "<<<FILE: probes/valid_alternative.sh>>>\n#!/bin/bash\nexit 3\n<<<END_FILE>>>"
    working_probe = (
        "<<<FILE: probes/valid_alternative.sh>>>\n#!/bin/bash\nmkdir -p /workspace/outputs\n"
        "echo '{\"m\": 6}' > /workspace/outputs/out.json\n<<<END_FILE>>>"
    )

    llm = ScriptedLLM(
        [
            step1,
            step3,
            crashing_probe,  # first probe and its one repair both crash
            crashing_probe,
            parity,
            crashing_probe,  # round 0: the probe is written again, and crashes again
            crashing_probe,
            known_wrong,  # the author repair changes nothing that matters
            working_probe,  # round 1: the crashed probe is written once more, and works
        ]
    )
    child = tmp_path / "easy-child"
    receipt, meta = evolve_track2_bundle(
        parent,
        child,
        operator_name="tighten_graded_constraint",
        verifier_mode="replace",
        llm_client=llm,  # type: ignore[arg-type]
        sandbox_backend=LocalSubprocessBackend(python_executable=sys.executable),
        blind_valid_alternative=True,
        max_repairs=2,
    )

    assert receipt.all_controls_passed, receipt.failure_reason
    stages = [c["stage"] for c in llm.calls]
    # One author repair only. Without the extra regeneration the author would be asked again
    # in round 1 and the working probe would never be written.
    assert sum(1 for s in stages if s.startswith("track2_repair")) == 1
    assert stages.count("blind_valid_alt_r0") == 3
    assert stages[-1] == "blind_valid_alt_r0"
    assert meta["repair_rounds_used"] == 3
