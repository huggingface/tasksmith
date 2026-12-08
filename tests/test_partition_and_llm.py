"""Unit tests for the Information Partition Rule, cross-family model guard, and secret redaction."""

from __future__ import annotations

import io
import json
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from tasksmith.llm import (
    FILE_BLOCK_RETRY_TOKEN_CEILING,
    RouterLLMClient,
    TrajectoryLogger,
    TruncatedCompletionError,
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


class _ScriptedClient(RouterLLMClient):
    """`RouterLLMClient` whose `complete` replays scripted results and records every call."""

    def __init__(self, results: list[dict[str, Any] | Exception]) -> None:
        super().__init__(token="unit-test-token")
        self._results = list(results)
        self.calls: list[dict[str, Any]] = []

    def complete(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        result = self._results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


_USER_TURN = [{"role": "user", "content": "Repair the bundle."}]
_CUT_OFF = {
    "content": (
        "<<<FILE: tests/test_outputs.py>>>\nassert new_rule()\n<<<END_FILE>>>\n"
        "<<<FILE: solution/solve.sh>>>\n#!/bin/bash\npython3 half_a_"
    ),
    "finish_reason": "length",
}
_COMPLETE = {
    "content": (
        "<<<FILE: tests/test_outputs.py>>>\nassert new_rule()\n<<<END_FILE>>>\n"
        "<<<FILE: solution/solve.sh>>>\n#!/bin/bash\npython3 solve.py\n<<<END_FILE>>>"
    ),
    "finish_reason": "stop",
}


def test_file_blocks_retry_a_cut_off_response_with_a_larger_budget() -> None:
    client = _ScriptedClient([_CUT_OFF, _COMPLETE])

    files = client.complete_file_blocks(
        model="author", messages=_USER_TURN, max_tokens=16384, stage_label="repair"
    )

    # The cut-off response closed its test block but lost the solution that matches it.
    assert files == {
        "tests/test_outputs.py": "assert new_rule()\n",
        "solution/solve.sh": "#!/bin/bash\npython3 solve.py\n",
    }
    assert [c["max_tokens"] for c in client.calls] == [16384, 32768]
    assert [c["stage_label"] for c in client.calls] == ["repair", "repair_len_retry"]
    assert "OUTPUT LIMIT" in client.calls[1]["messages"][-1]["content"]


def test_file_blocks_never_apply_a_response_cut_off_twice() -> None:
    client = _ScriptedClient([_CUT_OFF, _CUT_OFF])

    # The error names the largest budget tried, which is the doubled retry.
    with pytest.raises(TruncatedCompletionError, match="32768-token output limit"):
        client.complete_file_blocks(model="author", messages=_USER_TURN, max_tokens=16384)

    assert issubclass(TruncatedCompletionError, ValueError)
    assert len(client.calls) == 2


def test_file_blocks_report_the_cut_off_when_the_larger_retry_is_rejected() -> None:
    client = _ScriptedClient([_CUT_OFF, RuntimeError("LLM Router HTTP 400 for author")])

    with pytest.raises(TruncatedCompletionError):
        client.complete_file_blocks(model="author", messages=_USER_TURN, max_tokens=16384)


def test_file_blocks_cap_the_retry_budget_and_keep_the_format_retry() -> None:
    capped = _ScriptedClient([_CUT_OFF, _COMPLETE])
    capped.complete_file_blocks(model="author", messages=_USER_TURN, max_tokens=40000)
    assert [c["max_tokens"] for c in capped.calls] == [40000, FILE_BLOCK_RETRY_TOKEN_CEILING]

    prose = {"content": "I will now explain the fix.", "finish_reason": "stop"}
    formatted = _ScriptedClient([prose, _COMPLETE])
    files = formatted.complete_file_blocks(
        model="author", messages=_USER_TURN, max_tokens=16384, stage_label="repair"
    )
    assert sorted(files) == ["solution/solve.sh", "tests/test_outputs.py"]
    assert [c["max_tokens"] for c in formatted.calls] == [16384, 16384]
    assert formatted.calls[1]["stage_label"] == "repair_fmt_retry"
    assert "FORMAT ERROR" in formatted.calls[1]["messages"][-1]["content"]


def test_file_blocks_turn_reasoning_off_when_it_used_the_whole_budget() -> None:
    client = _ScriptedClient([TruncatedCompletionError("no content"), _COMPLETE])

    files = client.complete_file_blocks(
        model="author",
        messages=_USER_TURN,
        max_tokens=32768,
        extra_body={"reasoning_effort": "low", "seed": 7},
        stage_label="repair",
    )

    assert sorted(files) == ["solution/solve.sh", "tests/test_outputs.py"]
    # A larger budget alone would be spent on reasoning again, so reasoning goes. The budget
    # still grows, because the content can be longer than the first budget.
    assert [c["max_tokens"] for c in client.calls] == [32768, FILE_BLOCK_RETRY_TOKEN_CEILING]
    assert client.calls[0]["extra_body"] == {"reasoning_effort": "low", "seed": 7}
    assert client.calls[1]["extra_body"] == {"reasoning_effort": "none", "seed": 7}
    assert client.calls[1]["stage_label"] == "repair_len_retry"
    assert "Answer directly now" in client.calls[1]["messages"][-1]["content"]


def test_file_blocks_turn_reasoning_off_when_it_crowded_out_the_content() -> None:
    # The response has content, but reasoning took most of the budget before the cut-off.
    crowded = {
        **_CUT_OFF,
        "usage": {
            "completion_tokens": 32768,
            "completion_tokens_details": {"reasoning_tokens": 30885},
        },
    }
    client = _ScriptedClient([crowded, _COMPLETE])

    client.complete_file_blocks(
        model="author",
        messages=_USER_TURN,
        max_tokens=32768,
        extra_body={"reasoning_effort": "low"},
    )

    assert [c["max_tokens"] for c in client.calls] == [32768, FILE_BLOCK_RETRY_TOKEN_CEILING]
    assert client.calls[1]["extra_body"] == {"reasoning_effort": "none"}

    # Little reasoning means the content itself was too long, so reasoning stays as it was.
    long_content = {
        **_CUT_OFF,
        "usage": {
            "completion_tokens": 32768,
            "completion_tokens_details": {"reasoning_tokens": 900},
        },
    }
    client = _ScriptedClient([long_content, _COMPLETE])
    client.complete_file_blocks(
        model="author",
        messages=_USER_TURN,
        max_tokens=32768,
        extra_body={"reasoning_effort": "low"},
    )
    assert [c["max_tokens"] for c in client.calls] == [32768, FILE_BLOCK_RETRY_TOKEN_CEILING]
    assert client.calls[1]["extra_body"] == {"reasoning_effort": "low"}


def test_file_blocks_leave_a_cut_off_to_the_caller_when_told_not_to_retry() -> None:
    client = _ScriptedClient([_CUT_OFF, _COMPLETE])

    with pytest.raises(TruncatedCompletionError, match="16384-token output limit"):
        client.complete_file_blocks(
            model="reviewer",
            messages=_USER_TURN,
            max_tokens=16384,
            extra_body={"reasoning_effort": "low"},
            retry_truncated=False,
        )

    # One call only. The caller hands the request to another model.
    assert len(client.calls) == 1


def test_file_blocks_raise_the_budget_when_reasoning_was_already_off() -> None:
    for extra in (None, {"reasoning_effort": "none"}):
        client = _ScriptedClient([TruncatedCompletionError("no content"), _COMPLETE])
        client.complete_file_blocks(
            model="author", messages=_USER_TURN, max_tokens=32768, extra_body=extra
        )
        assert [c["max_tokens"] for c in client.calls] == [32768, FILE_BLOCK_RETRY_TOKEN_CEILING]
        assert client.calls[1]["extra_body"] == extra


def test_complete_reports_an_exhausted_budget_once_without_repeating_the_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    usage = {"prompt_tokens": 900, "completion_tokens": 32768}
    body = {"choices": [{"message": {"content": ""}, "finish_reason": "length"}], "usage": usage}
    requests: list[Any] = []

    def _fake_urlopen(req: Any, timeout: float | None = None) -> io.BytesIO:
        requests.append(req)
        return io.BytesIO(json.dumps(body).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    client = RouterLLMClient(token="unit-test-token", max_retries=3)
    traj_file = tmp_path / "traj.jsonl"

    with pytest.raises(TruncatedCompletionError, match="32768-token output budget") as caught:
        client.complete(
            model="author",
            messages=_USER_TURN,
            max_tokens=32768,
            trajectory=TrajectoryLogger(traj_file),
            stage_label="repair",
        )

    # Repeating the same request at the same budget would end the same way.
    assert len(requests) == 1
    assert caught.value.usage == usage
    logged = json.loads(traj_file.read_text(encoding="utf-8").splitlines()[-1])
    assert logged["stage"] == "repair"
    assert '"finish_reason": "length"' in json.dumps(logged)


def test_blind_alternative_hands_a_cut_off_to_the_fallback_model(tmp_path: Path) -> None:
    from tasksmith.gate import generate_blind_valid_alternative

    bundle = tmp_path / "bundle"
    (bundle / "environment").mkdir(parents=True)
    (bundle / "environment" / "notes.md").write_text("Write `out.txt`.\n", encoding="utf-8")
    (bundle / "instruction.md").write_text("Write `/workspace/out.txt`.\n", encoding="utf-8")
    probe = {
        "content": "<<<FILE: probes/valid_alternative.sh>>>\n#!/bin/bash\necho ok > /workspace/out.txt\n<<<END_FILE>>>",
        "finish_reason": "stop",
    }
    cut_off = {
        "content": "<<<FILE: probes/valid_alternative.sh>>>\n#!/bin/ba",
        "finish_reason": "length",
    }

    # The first model is cut off once and is not asked again. The fallback model answers.
    client = _ScriptedClient([cut_off, probe])
    path, _ = generate_blind_valid_alternative(
        bundle,
        llm_client=client,
        author_model="deepseek-ai/author",
        alt_model="zai-org/reviewer",
        fallback_alt_model="moonshotai/fallback",
    )
    assert path.read_text(encoding="utf-8").endswith("echo ok > /workspace/out.txt\n")
    assert [c["model"] for c in client.calls] == ["zai-org/reviewer", "moonshotai/fallback"]
    assert [c["stage_label"] for c in client.calls] == ["blind_valid_alt_r0", "blind_valid_alt_r0"]

    # The last model in line still gets its one retry.
    client = _ScriptedClient([cut_off, cut_off, probe])
    generate_blind_valid_alternative(
        bundle,
        llm_client=client,
        author_model="deepseek-ai/author",
        alt_model="zai-org/reviewer",
        fallback_alt_model="moonshotai/fallback",
    )
    assert [c["model"] for c in client.calls] == [
        "zai-org/reviewer",
        "moonshotai/fallback",
        "moonshotai/fallback",
    ]
    assert client.calls[2]["stage_label"] == "blind_valid_alt_r0_len_retry"
