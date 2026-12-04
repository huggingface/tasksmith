"""Unit tests for the Information Partition Rule, cross-family model guard, and secret redaction."""

from __future__ import annotations

from pathlib import Path

import pytest

from tasksmith.llm import (
    TrajectoryLogger,
    ensure_distinct_model_families,
    extract_json_object,
    parse_file_blocks,
    redact_secrets,
)
from tasksmith.partition import audit_information_partition


def test_information_partition_passes_clean_colleague_handoff(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    (ws / "pkg").mkdir(parents=True)
    (ws / "context").mkdir()
    (ws / "pkg" / "engine.py").write_text("def compute():\n    pass\n", encoding="utf-8")
    (ws / "context" / "spec.json").write_text(
        '{"output_file": "/workspace/outputs/summary.json", "cli_flag": "--strict-rounding"}\n',
        encoding="utf-8",
    )

    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_outputs.py").write_text(
        "import pathlib, subprocess\n"
        "def test_cli():\n"
        "    subprocess.run(['python3', '-m', 'pkg', '--strict-rounding'], check=True)\n"
        "    assert pathlib.Path('/workspace/outputs/summary.json').is_file()\n",
        encoding="utf-8",
    )

    # 98-word colleague-handoff instruction omitting `pkg/engine.py` while referencing `/workspace/context/spec.json`
    instruction = (
        "Our batch settlement runner in `pkg` is dropping fractional remainder cents when `--strict-rounding` "
        "is enabled across multi-currency ledger batches. Right now, running `python3 -m pkg` on a batch whose "
        "line items sum to an odd half-cent produces totals that drift from the control balance.\n\n"
        "Check `/workspace/context/spec.json` for the exact input batch layout, rounding tie-break rules, and "
        "required output path `/workspace/outputs/summary.json`. Update the `pkg` implementation in `/workspace` "
        "so CLI runs validate malformed currency rows cleanly, conserve batch totals to the cent, and write "
        "deterministic JSON summaries offline without modifying any input fixtures."
    )

    report = audit_information_partition(instruction, ws, tests)
    assert report.passed, report.issues
    assert 80 <= report.word_count <= 180


def test_information_partition_catches_leaks_and_undocumented_literals(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "secret_internal.py").write_text("x = 1\n", encoding="utf-8")

    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_outputs.py").write_text(
        "import pathlib\n"
        "def test_hidden():\n"
        "    assert pathlib.Path('/workspace/outputs/undocumented_magic.json').is_file()\n",
        encoding="utf-8",
    )

    bad_inst = (
        "# BUG: fix this!\n"
        "Edit `pkg/secret_internal.py` along `parse() -> normalize() -> emit()` quickly."
    )
    report = audit_information_partition(bad_inst, ws, tests)
    assert not report.passed
    assert report.word_count < 80
    assert "pkg/secret_internal.py" in report.leaked_internal_paths
    assert len(report.leaked_call_chains) == 1
    assert len(report.hint_markers) >= 1
    assert "/workspace/outputs/undocumented_magic.json" in report.undocumented_test_literals


def test_cross_family_guard_and_secret_redaction(tmp_path: Path) -> None:
    fam_a, fam_r = ensure_distinct_model_families(
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "zai-org/GLM-5.3",
    )
    assert fam_a == "deepseek"
    assert fam_r == "glm"

    with pytest.raises(ValueError, match="distinct model families"):
        ensure_distinct_model_families(
            "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "deepseek-ai/DeepSeek-R1",
        )

    fake_tok = "hf_" + "A1b2C3d4E5f6G7h8I9j0K1l2"
    redacted = redact_secrets(f"Authorization: Bearer {fake_tok} and token={fake_tok}")
    assert fake_tok not in redacted
    assert "[REDACTED]" in redacted

    traj_file = tmp_path / "traj.jsonl"
    tl = TrajectoryLogger(traj_file)
    tl.log("test_stage", {"header": f"Bearer {fake_tok}"})
    assert fake_tok not in traj_file.read_text(encoding="utf-8")

    files = parse_file_blocks("<<<FILE: context/notes.txt>>>\nhello\n<<<END_FILE>>>")
    assert files == {"context/notes.txt": "hello\n"}

    with pytest.raises(ValueError, match="Unsafe relative path"):
        parse_file_blocks("<<<FILE: ../escape.txt>>>\noops\n<<<END_FILE>>>")

    obj = extract_json_object(
        'Here is the audit:\n```json\n{"verdict": "PASS", "fn_issues": []}\n```'
    )
    assert obj["verdict"] == "PASS"
