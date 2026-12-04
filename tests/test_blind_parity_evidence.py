import json
from pathlib import Path

import pytest

from tasksmith import gate


class Reviewer:
    def __init__(self):
        self.prompts = []

    def complete(self, *, messages, **kwargs):
        self.prompts.append(messages[1]["content"])
        return {
            "content": json.dumps(
                {"verdict": "PASS", "fn_issues": [], "fp_issues": [], "brittle_assertions": []}
            )
        }


def bundle(tmp_path: Path, selectors: list[str]) -> Path:
    tests = tmp_path / "tests"
    (tests / "source" / "tests").mkdir(parents=True)
    (tests / "contract.json").write_text(json.dumps({"test_paths": selectors}))
    (tmp_path / "instruction.md").write_text("Produce the specified output.")
    return tests / "source"


def test_reviewer_sees_all_selected_tests_fixtures_and_local_dependencies(tmp_path):
    selectors = [f"tests/test_{n}.py::Case::test_late[value]" for n in range(5)]
    source = bundle(tmp_path, selectors)
    for n in range(5):
        (source / f"tests/test_{n}.py").write_text(
            "# long header\n" * 800 + "class Case:\n    def test_late(self, fixture):\n"
            f"        assert fixture == 'selected assertion {n}'\n"
        )
    (source / "tests/conftest.py").write_text(
        "from .helpers import expected\nimport pytest\n@pytest.fixture\ndef fixture(): return expected()\n"
    )
    (source / "conftest.py").write_text('pytest_plugins = ["tests.local_plugin"]\n')
    (source / "tests/local_plugin.py").write_text("PLUGIN_MARKER = True\n")
    (source / "tests/helpers.py").write_text(
        "from .constants import VALUE\ndef expected(): return VALUE\n"
    )
    (source / "tests/constants.py").write_text("VALUE = 'fixture dependency'\n")
    (source / "app.py").write_text("SECRET_ORACLE_IMPLEMENTATION = True\n")
    with (source / "tests/conftest.py").open("a") as out:
        out.write("import app\n")
    reviewer = Reviewer()
    assert gate.run_blind_parity_judge(tmp_path, llm_client=reviewer).passed
    prompt = reviewer.prompts[0]
    assert all(f"selected assertion {n}" in prompt for n in range(5))
    assert (
        "def fixture()" in prompt
        and "def expected()" in prompt
        and "VALUE = 'fixture dependency'" in prompt
    )
    assert "PLUGIN_MARKER = True" in prompt
    assert "SECRET_ORACLE_IMPLEMENTATION" not in prompt


@pytest.mark.parametrize("kind", ["missing", "over_budget", "escape"])
def test_missing_incomplete_or_external_material_cannot_pass(tmp_path, kind, monkeypatch):
    source = bundle(tmp_path, ["tests/test_target.py::test_target"])
    target = source / "tests/test_target.py"
    if kind == "over_budget":
        monkeypatch.setattr(gate, "_MAX_VERIFIER_EVIDENCE_CHARS", 1024, raising=False)
        target.write_text("def test_target():\n    assert value == " + repr("x" * 2000) + "\n")
    if kind == "escape":
        private = tmp_path / "solution"
        private.mkdir()
        (private / "oracle.py").write_text("PRIVATE_ORACLE = True\n")
        target.symlink_to(private / "oracle.py")
    reviewer = Reviewer()
    result = gate.run_blind_parity_judge(tmp_path, llm_client=reviewer)
    assert result.verdict == "ERROR" and not reviewer.prompts
    assert "test_target.py" in result.summary


def test_unresolved_selected_node_is_reported(tmp_path):
    source = bundle(tmp_path, ["tests/test_target.py::Case::test_missing"])
    (source / "tests/test_target.py").write_text("class Case:\n    def test_existing(self): pass\n")
    reviewer = Reviewer()
    verdict = gate.run_blind_parity_judge(tmp_path, llm_client=reviewer)
    assert verdict.verdict == "ERROR" and not reviewer.prompts
    assert "Case::test_missing" in verdict.summary


def test_judge_gets_complete_relocated_specification(tmp_path):
    source = bundle(tmp_path, ["tests/test_calc.py"])
    (source / "tests/test_calc.py").write_text("def test_calc(): assert True\n")
    context = tmp_path / "environment/context"
    context.mkdir(parents=True)
    (context / "repro_notes.txt").write_text("sample input row\n" * 1100 + "Final rounding rule.")
    reviewer = Reviewer()
    assert gate.run_blind_parity_judge(tmp_path, llm_client=reviewer).passed
    assert "Final rounding rule." in reviewer.prompts[0]


def test_judge_reports_an_oversized_context_before_review(tmp_path, monkeypatch):
    source = bundle(tmp_path, ["tests/test_calc.py"])
    (source / "tests/test_calc.py").write_text("def test_calc(): assert True\n")
    context = tmp_path / "environment/context"
    context.mkdir(parents=True)
    (context / "rules.md").write_text("condition\n" * 400)
    monkeypatch.setattr(gate, "_MAX_WORKSPACE_CONTEXT_CHARS", 1024, raising=False)
    reviewer = Reviewer()
    verdict = gate.run_blind_parity_judge(tmp_path, llm_client=reviewer)
    assert verdict.verdict == "ERROR" and not reviewer.prompts
    assert "context/rules.md" in verdict.summary


def test_workspace_context_cannot_disclose_external_files(tmp_path):
    source = bundle(tmp_path, ["tests/test_calc.py"])
    (source / "tests/test_calc.py").write_text("def test_calc(): assert True\n")
    context = tmp_path / "environment/context"
    context.mkdir(parents=True)
    oracle = tmp_path / "solution.txt"
    oracle.write_text("hidden reference")
    (context / "rules.txt").symlink_to(oracle)
    reviewer = Reviewer()
    verdict = gate.run_blind_parity_judge(tmp_path, llm_client=reviewer)
    assert verdict.verdict == "ERROR" and not reviewer.prompts
    assert "context/rules.txt" in verdict.summary
