"""End-to-end synthetic tests for Track 1, Track 2 (solution-first), and the 5-control gate."""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from tasksmith.gate import (
    VENDORED_PYTEST_REL,
    LocalSubprocessBackend,
    run_five_control_gate,
    scrub_git_and_normalize_mtimes,
    vendor_pytest_shim,
)
from tasksmith.operator_loader import load_operator_pack
from tasksmith.track1 import discover_coupled_subgraph, evolve_track1_bundle
from tasksmith.track2 import (
    _apply_track2_files,
    _offline_pytest_fallback_snippet,
    _prepare_track2_child_base,
    _snapshot_child_for_repair,
    _standardized_offline_pytest_sh,
    evolve_track2_bundle,
)


class MockRouterLLMClient:
    """Deterministic mock LLM client returning structured authoring and blind-reviewer responses."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self, *, model: str, messages: list[dict[str, str]], **kwargs: Any
    ) -> dict[str, Any]:
        self.calls.append({"model": model, "messages": messages})
        if not self._responses:
            raise AssertionError("MockRouterLLMClient ran out of scripted responses")
        content = self._responses.pop(0)
        if kwargs.get("trajectory") is not None:
            kwargs["trajectory"].log(
                kwargs.get("stage_label", "mock"), {"model": model, "response": content}
            )
        return {
            "model": model,
            "content": content,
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


def _build_synthetic_track1_parent(root: Path) -> Path:
    parent = root / "parent-calc-repo"
    def_src = parent / "environment" / "source" / "calclib"
    head_src = parent / "tests" / "source" / "calclib"
    head_tests = parent / "tests" / "source" / "tests"
    sol_ref = parent / "solution" / "reference" / "calclib"
    for d in (def_src, head_src, head_tests, sol_ref, parent / "tests"):
        d.mkdir(parents=True, exist_ok=True)

    # Untouched human merged repo head (`calclib/rates.py` + `calclib/ledger.py`)
    rates_head = (
        '"""Rate conversion helpers."""\n\n'
        "def bps_to_cents(amount_cents: int, rate_bps: int) -> int:\n"
        '    """Convert basis points on integer cents with half-away-from-zero rounding."""\n'
        "    if amount_cents == 0 or rate_bps == 0:\n"
        "        return 0\n"
        "    sign = -1 if (amount_cents * rate_bps) < 0 else 1\n"
        "    num = abs(amount_cents * rate_bps)\n"
        "    q, r = divmod(num, 10000)\n"
        "    if r >= 5000:\n"
        "        q += 1\n"
        "    return sign * q\n"
    )
    ledger_head = (
        '"""Batch settlement summary."""\n\n'
        "from calclib.rates import bps_to_cents\n\n"
        "def summarize_fees(entries: list[tuple[int, int]], cap_cents: int | None = None) -> dict[str, int]:\n"
        '    """Aggregate net fees across `(amount_cents, rate_bps)` pairs with optional cap."""\n'
        "    gross = 0\n"
        "    count = 0\n"
        "    for amt, bps in entries:\n"
        "        fee = bps_to_cents(amt, bps)\n"
        "        gross += fee\n"
        "        count += 1\n"
        "    applied = min(gross, cap_cents) if (cap_cents is not None and gross > cap_cents) else gross\n"
        '    return {"count": count, "gross_fee_cents": gross, "applied_fee_cents": applied}\n'
    )
    init_py = "from calclib.ledger import summarize_fees\nfrom calclib.rates import bps_to_cents\n"

    # Defective parent workspace: only `bps_to_cents` had a truncation bug (`int(amount_cents * rate_bps / 10000)`)
    rates_defective = (
        '"""Rate conversion helpers."""\n\n'
        "def bps_to_cents(amount_cents: int, rate_bps: int) -> int:\n"
        '    """Convert basis points on integer cents with half-away-from-zero rounding."""\n'
        "    return (amount_cents * rate_bps) // 10000\n"
    )

    (head_src / "__init__.py").write_text(init_py, encoding="utf-8")
    (head_src / "rates.py").write_text(rates_head, encoding="utf-8")
    (head_src / "ledger.py").write_text(ledger_head, encoding="utf-8")

    (def_src / "__init__.py").write_text(init_py, encoding="utf-8")
    (def_src / "rates.py").write_text(rates_defective, encoding="utf-8")
    (def_src / "ledger.py").write_text(ledger_head, encoding="utf-8")
    # Plant a fake `.git` folder to verify scrubbing!
    (parent / "environment" / "source" / ".git").mkdir()
    (parent / "environment" / "source" / ".git" / "HEAD").write_text(
        "ref: refs/heads/main\n", encoding="utf-8"
    )

    (sol_ref / "rates.py").write_text(rates_head, encoding="utf-8")
    (parent / "solution" / "solve.sh").write_text(
        "#!/bin/sh\nset -eu\ncp /solution/reference/calclib/rates.py /workspace/calclib/rates.py\n",
        encoding="utf-8",
    )
    (parent / "environment" / "Dockerfile").write_text(
        "FROM python:3.12-slim@sha256:"
        + ("b" * 64)
        + "\nWORKDIR /workspace\nCOPY source /workspace\n",
        encoding="utf-8",
    )
    (parent / "task.toml").write_text(
        'schema_version = "1.3"\n[task]\nname = "repo2rlenv/parent-calc-repo"\n'
        '[environment]\ndocker_image = "python:3.12-slim@sha256:'
        + ("b" * 64)
        + '"\nworkdir = "/workspace"\n'
        '[[artifacts]]\nsource = "/workspace/calclib"\n',
        encoding="utf-8",
    )
    (parent / "instruction.md").write_text(
        "In `calclib/rates.py`, fix `bps_to_cents` to round halves away from zero.\n",
        encoding="utf-8",
    )
    (parent / "tests" / "test_outputs.py").write_text(
        "import sys\nsys.path.insert(0, '/workspace')\nfrom calclib import bps_to_cents, summarize_fees\n\n"
        "def test_half_away_from_zero():\n"
        "    assert bps_to_cents(100, 50) == 1\n"
        "    assert bps_to_cents(-100, 50) == -1\n\n"
        "def test_summarize_fees_with_cap():\n"
        "    res = summarize_fees([(100, 50), (1000, 250)], cap_cents=20)\n"
        "    assert res == {'count': 2, 'gross_fee_cents': 26, 'applied_fee_cents': 20}\n",
        encoding="utf-8",
    )
    (parent / "tests" / "test.sh").write_text(
        "#!/bin/bash\nset -uo pipefail\nmkdir -p /logs/verifier\n"
        "python3 -m pytest /tests/test_outputs.py -q --junitxml=/logs/verifier/junit.xml\n"
        "if [ $? -eq 0 ]; then echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi\n",
        encoding="utf-8",
    )
    return parent


def test_track1_subgraph_ablation_preserves_untouched_human_code_and_passes_5_controls(
    tmp_path: Path,
) -> None:
    parent = _build_synthetic_track1_parent(tmp_path)
    def_ws = parent / "environment" / "source"
    head_ws = parent / "tests" / "source"

    anchors, extras, _ = discover_coupled_subgraph(def_ws, head_ws, source_subdirs=["calclib"])
    assert [a.qualname for a in anchors] == ["bps_to_cents"]
    assert [e.qualname for e in extras] == ["summarize_fees"]

    author_blocks = (
        "<<<FILE: instruction.md>>>\n"
        "Our fee-calculation package `calclib` in `/workspace` has an unfinished batch-summary implementation "
        "and a rounding discrepancy on half-cent basis-point conversions, especially for negative refund entries. "
        "Public callers invoke `calclib.bps_to_cents(amount_cents, rate_bps)` and "
        "`calclib.summarize_fees(entries, cap_cents=None)` to compute integer-cent fee totals.\n\n"
        "Inspect `/workspace/context/repro_cases.json` for the exact half-away-from-zero signed rounding rules, "
        "return dictionary keys (`count`, `gross_fee_cents`, `applied_fee_cents`), and cap semantics when "
        "`cap_cents` bounds positive gross fees. Complete the missing logic in `calclib` so all positive, "
        "negative, zero, and capped fee summaries match the contract offline.\n"
        "<<<END_FILE>>>\n\n"
        "<<<FILE: context/repro_cases.json>>>\n"
        '{"rounding": "half_away_from_zero", "example": {"entries": [[100, 50], [1000, 250]], "cap_cents": 20, '
        '"expected": {"count": 2, "gross_fee_cents": 26, "applied_fee_cents": 20}}}\n'
        "<<<END_FILE>>>\n\n"
        "<<<FILE: probes/known_wrong.sh>>>\n"
        "#!/bin/bash\nset -euo pipefail\n"
        "cp /solution/reference/calclib/rates.py /workspace/calclib/rates.py\n"
        "<<<END_FILE>>>\n\n"
        "<<<FILE: probes/valid_alternative.sh>>>\n"
        "#!/bin/bash\nset -euo pipefail\n"
        "cat <<'PY' > /workspace/calclib/rates.py\n"
        "def bps_to_cents(amount_cents: int, rate_bps: int) -> int:\n"
        "    prod = amount_cents * rate_bps\n"
        "    if prod >= 0:\n"
        "        return (prod + 5000) // 10000\n"
        "    return -((-prod + 5000) // 10000)\n"
        "PY\n"
        "cat <<'PY' > /workspace/calclib/ledger.py\n"
        "from calclib.rates import bps_to_cents\n"
        "def summarize_fees(entries: list[tuple[int, int]], cap_cents: int | None = None) -> dict[str, int]:\n"
        "    fees = [bps_to_cents(a, b) for a, b in entries]\n"
        "    total = sum(fees)\n"
        "    capped = total if cap_cents is None else min(total, cap_cents)\n"
        "    return {'count': len(fees), 'gross_fee_cents': total, 'applied_fee_cents': capped}\n"
        "PY\n"
        "<<<END_FILE>>>"
    )
    parity_pass = '{"verdict": "PASS", "fn_issues": [], "fp_issues": [], "brittle_assertions": [], "summary": "Clean parity."}'

    mock_llm = MockRouterLLMClient([author_blocks, parity_pass])
    backend = LocalSubprocessBackend(python_executable=sys.executable)
    child_dir = tmp_path / "child-calc-repo-g1"

    receipt, meta = evolve_track1_bundle(
        parent,
        child_dir,
        operator_name="subgraph_ablation",
        llm_client=mock_llm,  # type: ignore[arg-type]
        sandbox_backend=backend,
        ablation_count=1,
        author_model="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        reviewer_model="zai-org/GLM-5.3",
    )

    assert receipt.all_controls_passed, receipt.failure_reason
    assert meta["ablated_extra_symbols"] == ["calclib/ledger.py:summarize_fees"]
    assert meta["requested_ablation_count"] == 1
    (necessity,) = meta["necessity_controls"]
    assert necessity["symbol"] == meta["ablated_extra_symbols"][0]
    assert necessity["partial_oracle"]["failed_tests"] > 0
    assert necessity["noop"]["executed_tests"] > 0
    # Verify untouched human reference code byte-for-byte identity!
    assert (child_dir / "solution" / "reference" / "calclib" / "rates.py").read_bytes() == (
        head_ws / "calclib" / "rates.py"
    ).read_bytes()
    assert (child_dir / "solution" / "reference" / "calclib" / "ledger.py").read_bytes() == (
        head_ws / "calclib" / "ledger.py"
    ).read_bytes()
    # Verify `.git` was scrubbed and starter `ledger.py` was ablated!
    assert not list(child_dir.rglob(".git"))
    assert "NotImplementedError" in (child_dir / "environment" / "calclib" / "ledger.py").read_text(
        encoding="utf-8"
    )
    # Verify blind reviewer NEVER saw `/solution/`!
    reviewer_prompt = mock_llm.calls[1]["messages"][1]["content"]
    assert "solution/reference" not in reviewer_prompt


def test_ablation_requires_requested_number_of_coupled_symbols(tmp_path: Path) -> None:
    parent = _build_synthetic_track1_parent(tmp_path)
    # A same-module function of convenient size has no call edge to the anchor.
    unrelated = "\n\ndef unrelated(x):\n" + "    x += 1\n" * 8 + "    return x\n"
    for src in ("tests/source", "environment/source", "solution/reference"):
        path = parent / src / "calclib/rates.py"
        with path.open("a") as out:
            out.write(unrelated)
    with pytest.raises(ValueError, match="Verified 1 additional symbols, need 2"):
        evolve_track1_bundle(
            parent,
            tmp_path / "over-target",
            operator_name="subgraph_ablation",
            ablation_count=2,
            llm_client=MockRouterLLMClient([]),  # type: ignore[arg-type]
            sandbox_backend=LocalSubprocessBackend(python_executable=sys.executable),
        )


def test_flat_prebuilt_starter_keeps_harbor_upload_enabled(tmp_path: Path) -> None:
    from tasksmith.track1 import _prepare_harbor_separate_verifier_base

    parent = _build_synthetic_track1_parent(tmp_path)
    env = parent / "environment"
    (env / "source/calclib").rename(env / "calclib")
    (env / "source/.git/HEAD").unlink()
    (env / "source/.git").rmdir()
    (env / "source").rmdir()
    child = tmp_path / "child"
    workspace = _prepare_harbor_separate_verifier_base(parent, child, child.name)
    assert (workspace / "calclib/rates.py").read_bytes() == (env / "calclib/rates.py").read_bytes()
    assert not (workspace / "Dockerfile").exists()
    assert (env / "Dockerfile").is_file()


def test_track2_solution_first_executes_sandbox_before_test_alignment(tmp_path: Path) -> None:
    parent = tmp_path / "parent-t2-workflow"
    (parent / "environment" / "inputs").mkdir(parents=True)
    (parent / "solution").mkdir()
    (parent / "tests").mkdir()
    (parent / "task.toml").write_text(
        'schema_version = "1.3"\n[task]\nname = "demo/parent-t2-workflow"\n'
        '[environment]\ndocker_image = "python:3.12-slim@sha256:'
        + ("c" * 64)
        + '"\nworkdir = "/workspace"\n'
        '[[artifacts]]\nsource = "/workspace/outputs"\n',
        encoding="utf-8",
    )
    (parent / "environment" / "inputs" / "orders.json").write_text(
        '[{"id": "O1", "cents": 500}]\n', encoding="utf-8"
    )
    (parent / "instruction.md").write_text(
        "Sum orders into `/workspace/outputs/total.json`.\n", encoding="utf-8"
    )
    (parent / "solution" / "solve.sh").write_text(
        "#!/bin/bash\nmkdir -p /workspace/outputs\necho '{\"total\": 500}' > /workspace/outputs/total.json\n",
        encoding="utf-8",
    )
    (parent / "tests" / "test.sh").write_text(
        "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n", encoding="utf-8"
    )

    step1_blocks = (
        "<<<FILE: workspace/inputs/orders.json>>>\n"
        '[{"id": "O1", "cents": 1200, "valid": true}, {"id": "O1", "cents": 1200, "valid": true}, '
        '{"id": "O2", "cents": -300, "valid": false}, {"id": "O3", "cents": 800, "valid": true}]\n'
        "<<<END_FILE>>>\n"
        "<<<FILE: workspace/inputs/policy.json>>>\n"
        '{"reserve_bps": 1000, "output_path": "/workspace/outputs/reconciled.json"}\n'
        "<<<END_FILE>>>\n"
        "<<<FILE: solution/solve.sh>>>\n"
        "#!/bin/bash\nset -euo pipefail\nmkdir -p /workspace/outputs\n"
        "python3 - <<'PY'\n"
        "import json, pathlib\n"
        "orders = json.loads(pathlib.Path('/workspace/inputs/orders.json').read_text())\n"
        "pol = json.loads(pathlib.Path('/workspace/inputs/policy.json').read_text())\n"
        "seen, net, quarantined = set(), 0, 0\n"
        "for row in orders:\n"
        "    if not row.get('valid') or row['cents'] < 0 or row['id'] in seen:\n"
        "        quarantined += 1; continue\n"
        "    seen.add(row['id']); net += row['cents']\n"
        "reserve = (net * pol['reserve_bps']) // 10000\n"
        "out = {'net_cents': net, 'reserve_cents': reserve, 'payout_cents': net - reserve, 'quarantined_count': quarantined}\n"
        "pathlib.Path('/workspace/outputs/reconciled.json').write_text(json.dumps(out, sort_keys=True) + '\\n')\n"
        "PY\n"
        "<<<END_FILE>>>"
    )
    step3_blocks = (
        "<<<FILE: instruction.md>>>\n"
        "Reconcile the raw incoming order batch in `/workspace/inputs/orders.json` and compute the downstream reserve holdback "
        "defined in `/workspace/inputs/policy.json`, writing the final canonical JSON report to `/workspace/outputs/reconciled.json`.\n\n"
        "First, deduplicate repeated order IDs in stream order (keeping only the first valid occurrence) and quarantine any duplicate, "
        "explicitly invalid (`valid: false`), or negative-amount records into `quarantined_count`. Next, from `net_cents` of accepted "
        "orders, compute integer `reserve_cents = (net_cents * reserve_bps) // 10000` and `payout_cents = net_cents - reserve_cents` so "
        "that reserve plus payout strictly equals net accepted cents. Ensure your script is completely deterministic, idempotent across "
        "repeated executions, and leaves all input files under `/workspace/inputs/` untouched.\n"
        "<<<END_FILE>>>\n"
        "<<<FILE: tests/test_outputs.py>>>\n"
        "import json, pathlib\n\n"
        "def test_reconciled_values():\n"
        "    p = pathlib.Path('/workspace/outputs/reconciled.json')\n"
        "    assert p.is_file()\n"
        "    d = json.loads(p.read_text())\n"
        "    assert d == {'net_cents': 2000, 'payout_cents': 1800, 'quarantined_count': 2, 'reserve_cents': 200}\n\n"
        "def test_conservation_and_inputs_untouched():\n"
        "    d = json.loads(pathlib.Path('/workspace/outputs/reconciled.json').read_text())\n"
        "    assert d['reserve_cents'] + d['payout_cents'] == d['net_cents']\n"
        "    orders = json.loads(pathlib.Path('/workspace/inputs/orders.json').read_text())\n"
        "    assert len(orders) == 4\n"
        "<<<END_FILE>>>\n"
        "<<<FILE: probes/known_wrong.sh>>>\n"
        "#!/bin/bash\nset -euo pipefail\nmkdir -p /workspace/outputs\n"
        'echo \'{"net_cents": 3200, "reserve_cents": 0, "payout_cents": 3200, "quarantined_count": 0}\' > /workspace/outputs/reconciled.json\n'
        "<<<END_FILE>>>\n"
        "<<<FILE: probes/valid_alternative.sh>>>\n"
        "#!/bin/bash\nset -euo pipefail\nmkdir -p /workspace/outputs\n"
        "python3 -c \"import json, pathlib; rows=json.loads(pathlib.Path('/workspace/inputs/orders.json').read_text()); "
        "pol=json.loads(pathlib.Path('/workspace/inputs/policy.json').read_text()); "
        "acc={}; q=0\nfor r in rows:\n if r.get('valid') and r['cents']>=0 and r['id'] not in acc: acc[r['id']]=r['cents']\n else: q+=1\n"
        "n=sum(acc.values()); rev=(n*pol['reserve_bps'])//10000; "
        "pathlib.Path('/workspace/outputs/reconciled.json').write_text(json.dumps({'net_cents':n,'reserve_cents':rev,'payout_cents':n-rev,'quarantined_count':q}))\"\n"
        "<<<END_FILE>>>"
    )
    parity_pass = '{"verdict": "PASS", "fn_issues": [], "fp_issues": [], "brittle_assertions": [], "summary": "Verified."}'

    mock_llm = MockRouterLLMClient([step1_blocks, step3_blocks, parity_pass])
    backend = LocalSubprocessBackend(python_executable=sys.executable)
    child = tmp_path / "child-t2-workflow-g1"

    receipt, meta = evolve_track2_bundle(
        parent,
        child,
        operator_name="extend_dag_length",
        llm_client=mock_llm,  # type: ignore[arg-type]
        sandbox_backend=backend,
    )
    assert receipt.all_controls_passed, receipt.failure_reason
    assert meta["solution_first_observed"] is True
    assert meta["solution_idempotent"] is True
    # The child ships its own pytest fallback, and repair prompts never show it to the author.
    assert (child / VENDORED_PYTEST_REL).is_file()
    assert "_vendor" not in _snapshot_child_for_repair(child)
    # Confirm Step 3 prompt actually received the observed `2000` / `1800` ground-truth numbers from Step 2!
    constraints = load_operator_pack("track2", "tighten_graded_constraint").prompt_text.strip()
    for call in mock_llm.calls[:2]:
        assert constraints in call["messages"][0]["content"]
    step3_user_msg = mock_llm.calls[1]["messages"][1]["content"]
    assert "2000" in step3_user_msg and "1800" in step3_user_msg

    # Even an otherwise correct alternative must work without the oracle files.
    alt_probe = child / "probes" / "valid_alternative.sh"
    independent = alt_probe.read_text()
    alt_probe.write_text("test -r /solution/solve.sh || exit 1\n" + independent)
    borrowed = backend.run_separate_verifier_trial(
        child,
        control_name="valid_alt_probe",
        agent_script_path=alt_probe,
        expected_reward=1,
    )
    assert not borrowed.passed
    alt_probe.write_text(independent)

    # Verify gate catches a weak verifier where Known-Wrong Probe passes!
    (child / "probes" / "known_wrong.sh").write_text(
        (child / "probes" / "valid_alternative.sh").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    scrub_git_and_normalize_mtimes(child)
    bad_gate = run_five_control_gate(child, sandbox_backend=backend, llm_client=None)
    assert not bad_gate.all_controls_passed
    assert bad_gate.failure_stage == "ctrl_known_wrong_probe"


def test_vendored_pytest_fallback_grades_a_bundle_on_an_image_without_pytest(
    tmp_path: Path,
) -> None:
    bundle = tmp_path / "bundle"
    assert vendor_pytest_shim(bundle) == bundle / VENDORED_PYTEST_REL
    tests_dir = bundle / "tests"
    workspace = bundle / "workspace"
    workspace.mkdir()
    junit = tmp_path / "junit.xml"
    snippet = _offline_pytest_fallback_snippet(
        tests_dir=tests_dir.as_posix(),
        workspace_dir=workspace.as_posix(),
        junit_path=junit.as_posix(),
    )

    def _run(*flags: str, source: str = snippet) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-I", *flags, "-c", source], capture_output=True, text=True
        )

    # `-S` hides site-packages, which is what an image without pytest looks like.
    (tests_dir / "test_outputs.py").write_text(
        "import pytest\n\n\n@pytest.mark.parametrize('n', [1, 2])\ndef test_ok(n):\n    assert n > 0\n",
        encoding="utf-8",
    )
    passing = _run("-S")
    assert passing.returncode == 0, passing.stdout + passing.stderr
    assert junit.is_file()

    (tests_dir / "test_outputs.py").write_text(
        "def test_bad():\n    assert 1 == 2\n", encoding="utf-8"
    )
    assert _run("-S").returncode == 1

    # With site-packages visible, an installed pytest wins over the vendored copy.
    probe = snippet.split("raise SystemExit")[0] + "print(pytest.__file__)"
    assert "_vendor" not in _run(source=probe).stdout
    assert "_vendor" in _run("-S", source=probe).stdout

    # The shipped `tests/test.sh` runs the same fallback against the in-container paths.
    assert _offline_pytest_fallback_snippet() in _standardized_offline_pytest_sh()


def test_vendored_pytest_fallback_supports_tmp_path_and_module_fixtures(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    vendor_pytest_shim(bundle)
    tests_dir = bundle / "tests"
    marker = tmp_path / "teardown-ran"
    junit = tmp_path / "junit.xml"
    snippet = _offline_pytest_fallback_snippet(
        tests_dir=tests_dir.as_posix(),
        workspace_dir=tmp_path.as_posix(),
        junit_path=junit.as_posix(),
    )

    def _run_suite(body: str) -> subprocess.CompletedProcess[str]:
        (tests_dir / "test_outputs.py").write_text(body, encoding="utf-8")
        # `-S` hides site-packages, so the vendored fallback is the only pytest available.
        return subprocess.run(
            [sys.executable, "-I", "-S", "-c", snippet], capture_output=True, text=True
        )

    suite = f"""import pytest
from pathlib import Path


@pytest.fixture
def base():
    return 40


@pytest.fixture(scope="module")
def answer(base, tmp_path):
    (tmp_path / "scratch.txt").write_text("x")
    yield base + 2
    Path({marker.as_posix()!r}).write_text("done")


def test_tmp_path_is_a_fresh_directory(tmp_path):
    assert tmp_path.is_dir() and not list(tmp_path.iterdir())


@pytest.mark.parametrize("delta", [0, 1])
def test_fixtures_chain_and_mix_with_parametrize(answer, delta):
    assert answer + delta in (42, 43)
"""
    passing = _run_suite(suite)
    assert passing.returncode == 0, passing.stdout + passing.stderr
    assert "3 passed, 0 failed" in passing.stdout
    assert marker.read_text(encoding="utf-8") == "done"

    unsupported = _run_suite("def test_needs_capsys(capsys):\n    assert capsys\n")
    assert unsupported.returncode == 1
    assert "'capsys' is not supported by the stdlib pytest fallback" in unsupported.stdout


def test_apply_track2_files_keeps_oracle_copies_out_of_the_starter_workspace(
    tmp_path: Path,
) -> None:
    child = tmp_path / "child"
    ws = child / "environment"
    (ws / "tools").mkdir(parents=True)
    # An earlier response left a copy of the oracle in the starter workspace.
    (ws / "tools" / "solve.sh").write_text("#!/bin/bash\n", encoding="utf-8")

    _apply_track2_files(
        child,
        ws,
        {
            "workspace/solve.sh": "#!/bin/bash\necho leaked\n",
            "workspace/tests/test_outputs.py": "def test_leak(): pass\n",
            "workspace/run.sh": "#!/bin/bash\necho ok\n",
            "solution/solve.sh": "#!/bin/bash\necho oracle\n",
            "tests/test_outputs.py": "def test_ok(): pass\n",
        },
    )

    assert sorted(p.relative_to(ws).as_posix() for p in ws.rglob("*") if p.is_file()) == ["run.sh"]
    # The real oracle and verifier are untouched.
    assert (child / "solution" / "solve.sh").is_file()
    assert (child / "tests" / "test_outputs.py").is_file()


def test_sandbox_start_is_retried_when_the_sandbox_is_slow_to_become_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tasksmith.gate import SANDBOX_START_TIMEOUT_SEC, HFSandboxBackend

    calls: list[dict[str, Any]] = []

    def fake_create(**kwargs: Any) -> str:
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError("Sandbox job 6b17 did not become ready within 120s.")
        return "sandbox"

    # The sandbox client is an optional dependency, so the test supplies its own module.
    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.Sandbox = type("Sandbox", (), {"create": staticmethod(fake_create)})  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setattr("tasksmith.gate.time.sleep", lambda _s: None)
    backend = HFSandboxBackend(sandbox_token="unit-test-token", namespace="org")

    image = "img@sha256:" + "a" * 64
    assert backend._create_sandbox_with_retry(image, "none", "label") == "sandbox"
    assert len(calls) == 2
    assert calls[0]["start_timeout"] == SANDBOX_START_TIMEOUT_SEC


def test_track2_child_declares_loopback_only_for_an_allowlist_task(tmp_path: Path) -> None:
    import tomllib

    parent = tmp_path / "parent"
    (parent / "environment").mkdir(parents=True)
    (parent / "tests").mkdir()
    (parent / "task.toml").write_text(
        '[environment]\ndocker_image = "python:3.12-slim@sha256:' + ("c" * 64) + '"\n',
        encoding="utf-8",
    )

    _prepare_track2_child_base(
        parent, tmp_path / "svc-child", "svc-child", network_mode="allowlist"
    )
    cfg = tomllib.loads((tmp_path / "svc-child" / "task.toml").read_text(encoding="utf-8"))
    sections = (cfg["environment"], cfg["agent"], cfg["verifier"], cfg["verifier"]["environment"])
    assert all(sec["network_mode"] == "allowlist" for sec in sections)
    # A harness that reads the policy from task.toml must still let the task reach its own service.
    assert all(sec["allowed_hosts"] == ["127.0.0.1"] for sec in sections)
    assert cfg["verifier"]["environment_mode"] == "separate"

    _prepare_track2_child_base(
        parent, tmp_path / "cli-child", "cli-child", network_mode="no-network"
    )
    cfg = tomllib.loads((tmp_path / "cli-child" / "task.toml").read_text(encoding="utf-8"))
    sections = (cfg["environment"], cfg["agent"], cfg["verifier"], cfg["verifier"]["environment"])
    assert all(sec["network_mode"] == "no-network" for sec in sections)
    assert not any("allowed_hosts" in sec for sec in sections)
