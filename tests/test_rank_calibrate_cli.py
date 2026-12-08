"""Unit tests for Deita sibling ranker, K=2->K=8 sequential calibration, group rewards, pipectl, and CLI."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import pytest

from tasksmith.calibrate import (
    adjusted_group_rewards,
    evaluate_k2_screen_efficiency,
    run_two_stage_calibration,
)
from tasksmith.cli import main as cli_main
from tasksmith.models import RolloutAttempt, SiblingCandidate, StructuralFeatures
from tasksmith.pipectl_events import PipectlEventWriter
from tasksmith.rank import (
    DeitaFiltering,
    _cli_tools_in,
    _count_pytest_assertions,
    extract_structural_features,
)
from tasksmith.submissions import retain_submission


def test_deita_sibling_ranker_and_cosine_diversity_filter() -> None:
    parent_f = StructuralFeatures(
        oracle_diff_lines=6,
        files_touched=1,
        unique_cli_tools=1,
        verifier_assertions=3,
        workspace_file_count=4,
    )
    rich_f = StructuralFeatures(
        oracle_diff_lines=48,
        files_touched=3,
        unique_cli_tools=3,
        verifier_assertions=9,
        workspace_file_count=7,
    )

    c_easy = SiblingCandidate(
        candidate_id="c-easy-saturated",
        parent_id="p1",
        operator="context_relocation",
        instruction="Reconcile SQLite event ledger batches with duplicate tombstones and write audit manifest.",
        features=parent_f,
        parent_features=parent_f,
        k2_pass_rate=1.0,
        parent_pass_rate=1.0,
    )
    c_mixed = SiblingCandidate(
        candidate_id="c-hard-mixed",
        parent_id="p1",
        operator="subgraph_ablation",
        instruction="Implement multi-file cron range parser and leap-year schedule iterator over timezone gaps.",
        features=rich_f,
        parent_features=parent_f,
        k2_pass_rate=0.5,
        parent_pass_rate=1.0,
    )
    c_near_dup = SiblingCandidate(
        candidate_id="c-hard-mixed-dup",
        parent_id="p1",
        operator="subgraph_ablation",
        instruction="Implement multi-file cron range parser and leap-year schedule iterator over timezone gaps!",
        features=rich_f,
        parent_features=parent_f,
        k2_pass_rate=0.5,
        parent_pass_rate=1.0,
    )

    ranker = DeitaFiltering(max_cosine_similarity=0.85, top_k=2)
    ranked = ranker.rank_and_filter([c_easy, c_mixed, c_near_dup])
    assert ranked[0].candidate_id == "c-hard-mixed"
    assert ranked[0].selected_after_diversity is True
    # Near-identical duplicate should be rejected by cosine diversity filter!
    dup_entry = next(r for r in ranked if r.candidate_id == "c-hard-mixed-dup")
    assert dup_entry.selected_after_diversity is False
    assert dup_entry.max_cosine_similarity_to_selected >= 0.85


def test_two_stage_k2_to_k8_calibration_and_cli(tmp_path: Path) -> None:
    # Construct 4 synthetic tasks x 8 attempts:
    # t_easy: 8/8 -> dropped at K=2 (uses only 2 draws instead of 8!)
    # t_mixed_a: [1, 0, 1, 0, 1, 0, 0, 1] -> 1/2 at K=2 -> promoted -> 4/8 mixed
    # t_mixed_b: [0, 0, 1, 0, 0, 1, 0, 0] -> 0/2 at K=2 -> promoted -> 2/8 mixed
    # t_fail: 0/8 -> 0/2 at K=2 -> promoted -> 0/8 all_fail
    patterns = {
        "t_easy": [1, 1, 1, 1, 1, 1, 1, 1],
        "t_mixed_a": [1, 0, 1, 0, 1, 0, 0, 1],
        "t_mixed_b": [0, 0, 1, 0, 0, 1, 0, 0],
        "t_fail": [0, 0, 0, 0, 0, 0, 0, 0],
    }
    attempts_file = tmp_path / "attempts.jsonl"
    full_map: dict[str, list[RolloutAttempt]] = {}
    lines: list[str] = []
    for tid, solves in patterns.items():
        full_map[tid] = []
        for slot, s in enumerate(solves):
            att = RolloutAttempt(
                task_id=tid,
                slot=slot,
                reward=float(s),
                solved=bool(s),
                valid=True,
                turns=12 + slot,
                tool_calls=8 + slot,
                generated_tokens=2048,
            )
            full_map[tid].append(att)
            lines.append(att.model_dump_json())
    attempts_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    events_dir = tmp_path / "events"
    writer = PipectlEventWriter(events_dir, campaign="unit-test-campaign")

    summary, executed = run_two_stage_calibration(
        sorted(patterns.keys()),
        lambda tid, slot, stg: full_map[tid][slot].model_copy(update={"stage": stg}),
        parent_by_task={k: "p0" for k in patterns},
        parent_pass_rates={"p0": 1.0},
        event_writer=writer,
    )

    assert len(executed["t_easy"]) == 2
    assert len(executed["t_mixed_a"]) == 8
    assert summary.dropped_at_k2 == 1
    assert summary.promoted_to_k8 == 3
    assert summary.rollouts_executed == 2 + 8 * 3  # 26 vs 32 naive
    assert summary.mixed_count == 2
    assert summary.all_pass_count == 0
    assert summary.all_fail_count == 1
    # The screen chose not to run t_easy further. That is a drop, not an invalid rollout.
    assert summary.insufficient_count == 0
    assert (summary.dropped_k2_all_pass, summary.dropped_over_budget) == (1, 0)
    assert summary.directional_hardening_rate == 1.0  # Three complete comparisons.
    easy = next(r for r in summary.records if r.task_id == "t_easy")
    assert easy.k2_pass_rate == 1.0 and easy.delta_pass_rate is None
    assert (easy.outcome, easy.k2_drop_reason) == ("insufficient", "all_pass")
    assert all(r.k2_drop_reason is None for r in summary.records if r.promoted_to_k8)

    eff = evaluate_k2_screen_efficiency(full_map)
    assert eff["mixed_recall"] == 1.0
    assert eff["rollout_savings_fraction"] == pytest.approx(6 / 32, abs=1e-4)

    # Verify pipectl events contain zero cost fields and valid schema keys
    ev_lines = [
        json.loads(ln)
        for ln in writer.event_file.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(ev_lines) >= 4
    for ev in ev_lines:
        assert ev["v"] == 1
        assert "cost" not in ev and "usd" not in json.dumps(ev).lower()

    # Exercise CLI `calibrate` and `seed`
    cal_out = tmp_path / "cal_out.json"
    rc = cli_main(["calibrate", "--attempts", str(attempts_file), "--output", str(cal_out)])
    assert rc == 0
    assert json.loads(cal_out.read_text(encoding="utf-8"))["summary"]["mixed_count"] == 2


def test_pass_rate_gated_group_rewards() -> None:
    # Hard group (2/8 = 0.25 <= 0.5): ZERO deduction even on long passing rollouts!
    hard_out = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    hard_tok = [1000, 30000, 500, 500, 500, 500, 500, 500]
    assert adjusted_group_rewards(hard_out, hard_tok, min_pass_rate=0.5) == hard_out

    # Easy group (6/8 = 0.75 > 0.5): passing rollout well above median receives bounded deduction <= 0.2
    easy_out = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]
    easy_tok = [1000, 1000, 1000, 1000, 1000, 4000, 800, 800]
    adj = adjusted_group_rewards(easy_out, easy_tok, min_pass_rate=0.5, max_deduction=0.2)
    assert adj[0] == pytest.approx(1.0)
    assert adj[5] == pytest.approx(0.8)  # 4000 / 1000 - 1 = 3.0 -> clipped to 1.0 -> 1.0 - 0.2
    assert adj[6] == 0.0


def test_sparse_receipts_keep_their_slots_and_errors_out_of_denominators(tmp_path: Path) -> None:
    patterns = {
        "sparse": {1: 1.0, 2: 1.0, 3: 0.0},
        "audit_drop": {0: 1.0, 1: 1.0, 2: 0.0, 3: 1.0},
        "error": {0: 0.0, 1: 1.0, 2: 0.0, 3: 1.0},
        "null": {0: 1.0, 1: None, 2: 0.0, 3: 1.0},
    }
    rows = [
        RolloutAttempt(
            task_id=tid,
            slot=slot,
            reward=reward,
            solved=reward == 1,
            error="capture failed" if (tid, slot) == ("error", 2) else None,
        )
        for tid, slots in patterns.items()
        for slot, reward in reversed(slots.items())
    ]
    inp, out = tmp_path / "attempts.jsonl", tmp_path / "report.json"
    inp.write_text("\n".join(row.model_dump_json() for row in rows))
    cli_main(["calibrate", "--attempts", str(inp), "--k-full", "4", "--output", str(out)])
    report = json.loads(out.read_text())
    records = {r["task_id"]: r for r in report["summary"]["records"]}
    assert report["k2_screen_efficiency"]["policy_requested_rollouts"] == 14
    assert report["summary"]["rollouts_executed"] == 13
    assert records["sparse"]["k2_valid"] == 1 and records["sparse"]["promoted_to_k8"]
    assert records["sparse"]["k2_pass_rate"] is None
    assert all(r["pass_rate"] is None for r in records.values())
    assert records["error"]["total_valid"] == records["null"]["total_valid"] == 3
    assert {r["outcome"] for r in records.values()} == {"insufficient"}
    audit = report["k2_screen_efficiency"]
    assert (audit["complete_tasks"], audit["incomplete_tasks"]) == (1, 3)
    assert (audit["true_mixed"], audit["retained_mixed"], audit["mixed_recall"]) == (1, 0, 0.0)
    assert (audit["observed_rollouts"], audit["valid_rollouts"]) == (15, 13)
    inp.write_text(inp.read_text() + "\n" + rows[0].model_dump_json())
    with pytest.raises(ValueError, match="Duplicate rollout slot"):
        cli_main(["calibrate", "--attempts", str(inp), "--k-full", "4"])


def test_online_receipt_identity_and_incomplete_parent_comparison() -> None:
    def wrong_slot(tid: str, slot: int, stage: str) -> RolloutAttempt:
        return RolloutAttempt(task_id=tid, slot=0, reward=0, solved=False)

    with pytest.raises(ValueError, match=r"expected .*slot 1"):
        run_two_stage_calibration(["child"], wrong_slot)
    summary, _ = run_two_stage_calibration(
        ["child"],
        lambda tid, slot, stage: RolloutAttempt(task_id=tid, slot=slot, reward=0),
        parent_by_task={"child": "parent"},
        parent_pass_rates={"parent": 1.0},
        parent_valid_counts={"parent": 2},
    )
    assert summary.all_fail_count == 1
    assert summary.directional_hardening_rate is None and summary.records[0].delta_pass_rate is None
    assert evaluate_k2_screen_efficiency({"missing": []})["mixed_recall"] is None

    # A parent with a pass rate and no valid count is rejected before any rollout runs.
    calls: list[str] = []

    def counting(tid: str, slot: int, stage: str) -> RolloutAttempt:
        calls.append(tid)
        return RolloutAttempt(task_id=tid, slot=slot, reward=0)

    with pytest.raises(ValueError, match=r"no entry for 1 parent\(s\) with a pass rate: parent"):
        run_two_stage_calibration(
            ["child"],
            counting,
            parent_by_task={"child": "parent"},
            parent_pass_rates={"parent": 1.0},
            parent_valid_counts={"another-parent": 8},
        )
    assert calls == []
    # A parent without a pass rate needs no count: there is no baseline to qualify.
    summary, _ = run_two_stage_calibration(
        ["child"],
        counting,
        parent_by_task={"child": "unscored-parent"},
        parent_valid_counts={},
    )
    assert summary.records[0].parent_pass_rate is None


def test_screen_drops_and_invalid_rollouts_are_counted_apart() -> None:
    # easy: 2/2 at the screen, dropped as all-pass.
    # kept: promoted, 8 valid attempts, 4 solved.
    # broken: promoted, one full-stage attempt errors, so 7 valid attempts.
    # late: eligible, but the promotion budget of 2 is used up.
    solves = {
        "easy": [1, 1],
        "kept": [1, 0, 1, 0, 1, 0, 0, 1],
        "broken": [0, 1, 0, 0, 0, 0, 0, 0],
        "late": [0, 1],
    }

    def rollout(tid: str, slot: int, stage: str) -> RolloutAttempt:
        solved = bool(solves[tid][slot])
        error = "sandbox lost" if (tid, slot) == ("broken", 5) else None
        return RolloutAttempt(
            task_id=tid, slot=slot, reward=float(solved), solved=solved, error=error
        )

    summary, executed = run_two_stage_calibration(
        ["easy", "kept", "broken", "late"], rollout, promote_budget=2
    )
    records = {r.task_id: r for r in summary.records}

    assert {tid: len(atts) for tid, atts in executed.items()} == {
        "easy": 2,
        "kept": 8,
        "broken": 8,
        "late": 2,
    }
    assert records["easy"].k2_drop_reason == "all_pass"
    assert records["late"].k2_drop_reason == "promote_budget"
    assert records["kept"].outcome == "mixed" and records["kept"].k2_drop_reason is None
    assert records["broken"].outcome == "insufficient" and records["broken"].total_valid == 7
    assert (summary.dropped_at_k2, summary.dropped_k2_all_pass, summary.dropped_over_budget) == (
        2,
        1,
        1,
    )
    # Only the promoted task with a lost attempt is insufficient.
    assert summary.insufficient_count == 1
    assert (
        summary.mixed_count
        + summary.all_pass_count
        + summary.all_fail_count
        + summary.insufficient_count
        + summary.dropped_at_k2
    ) == summary.total_candidates


def test_ranker_counts_each_cli_tool_and_each_assertion_once(tmp_path: Path) -> None:
    script = (
        "#!/bin/bash\n"
        "g++ -O2 main.cpp -o main && /usr/bin/python3.12 run.py | ./sort.py\n"
        "CC=gcc-13 make; out=$(jq -r .name meta.json)\n"
        "tar -xzf data.tar.gz\n"
    )
    assert _cli_tools_in(script) == {"g++", "python3", "gcc", "make", "jq", "tar"}
    # A file called sort.py is not the sort tool, and g++ alone is one tool.
    assert _cli_tools_in("./sort.py input.diff") == set()
    assert _cli_tools_in("g++ main.cpp") == {"g++"}

    tests = (
        "import numpy as np\n"
        "import pytest\n"
        "def test_values(case):\n"
        "    assert case.total == pytest.approx(1.0)\n"
        "    with pytest.raises(ValueError):\n"
        "        case.load('bad')\n"
        "    case.assertEqual(case.rows, 3)\n"
        "    np.testing.assert_allclose(case.grid, 0.5)\n"
    )
    # One assert statement, one raises block and two assert helpers: `approx` adds nothing.
    assert _count_pytest_assertions(tests) == 4

    bundle = tmp_path / "bundle"
    (bundle / "solution").mkdir(parents=True)
    (bundle / "tests").mkdir()
    (bundle / "environment").mkdir()
    (bundle / "solution" / "solve.sh").write_text("g++ main.cpp\n", encoding="utf-8")
    (bundle / "tests" / "test_outputs.py").write_text(tests, encoding="utf-8")
    features = extract_structural_features(bundle)
    assert (features.unique_cli_tools, features.verifier_assertions) == (1, 4)


def test_behavioral_grades_and_solution_index_survive_capture_rejection(tmp_path: Path) -> None:
    solution = {"ref": "private/output.tar.gz", "sha256": "a" * 64}
    # The archived easy task was dropped at the screen. Its later solved slot still belongs in the index.
    rows = [
        {
            "task_id": "easy",
            "slot": slot,
            "verified_grade": 1,
            "trace_error": "tokens unavailable",
            "solution": solution if slot == 2 else None,
        }
        for slot in range(3)
    ] + [
        {"task_id": "mixed", "slot": 0, "verified_grade": 0, "trace_error": "tokens unavailable"},
        {
            "task_id": "mixed",
            "slot": 1,
            "verified_grade": 1,
            "trace_valid": False,
            "solution": solution,
        },
        {"task_id": "mixed", "slot": 2, "verified_grade": 1, "trace_valid": True, "turns": 9},
        {
            "task_id": "ungraded",
            "slot": 0,
            "valid": False,
            "solved": True,
            "error": "verifier missing",
        },
    ]
    attempts, report, index = (
        tmp_path / name for name in ("in.jsonl", "out.json", "solutions.jsonl")
    )
    attempts.write_text("".join(json.dumps(row) + "\n" for row in rows))
    cli_main(
        [
            "calibrate",
            "--attempts",
            str(attempts),
            "--k-full",
            "3",
            "--output",
            str(report),
            "--solutions-output",
            str(index),
        ]
    )
    data = json.loads(report.read_text())
    records = {row["task_id"]: row for row in data["summary"]["records"]}
    mixed = records["mixed"]
    assert (mixed["total_valid"], mixed["total_solved"], mixed["outcome"]) == (3, 2, "mixed")
    assert (mixed["graded_with_valid_trace"], mixed["graded_with_rejected_trace"]) == (1, 2)
    assert (mixed["mean_turns"], mixed["mean_tokens"]) == (9, None)
    assert records["easy"]["promoted_to_k8"] is False
    kept = {(r["task_id"], r["slot"]): r for r in map(json.loads, index.read_text().splitlines())}
    assert set(kept) == {("easy", 0), ("easy", 1), ("easy", 2), ("mixed", 1), ("mixed", 2)}
    assert kept["easy", 2]["solution"] == kept["mixed", 1]["solution"] == solution
    assert kept["easy", 0]["solution"] is None and kept["easy", 0]["trace_valid"] is False
    assert data["k2_screen_efficiency"]["valid_rollouts"] == 6


@pytest.mark.parametrize(
    "fields",
    [
        {"verified_grade": True},
        {"verified_grade": 2},
        {"verified_grade": 1, "error": "verifier failed"},
        {"verified_grade": 1, "reward": 0},
        {"verified_grade": 0, "solved": True},
        {"verified_grade": 1, "trace_valid": True, "trace_error": "tokens unavailable"},
    ],
)
def test_malformed_grade_receipts(fields: dict) -> None:
    with pytest.raises(ValueError):
        RolloutAttempt(task_id="sample", slot=0, **fields)


def test_retain_submission_survives_trial_cleanup_and_replay(tmp_path: Path) -> None:
    source, store = tmp_path / "answer.tar.gz", tmp_path / "solutions"
    payload = b"collected learner output"
    source.write_bytes(payload)
    expected = sha256(payload).hexdigest()
    artifact = retain_submission(source, store, expected_sha256=expected)
    assert retain_submission(source, store) == artifact
    with pytest.raises(ValueError, match="verified digest"):
        retain_submission(source, store, expected_sha256="0" * 64)
    retained = Path(artifact.ref)
    assert list(store.iterdir()) == [retained]
    source.unlink()
    assert retained.read_bytes() == payload and artifact.sha256 == expected

    source.write_bytes(payload)
    retained.write_bytes(b"damaged stored file")
    with pytest.raises(ValueError, match="digest verification"):
        retain_submission(source, store, expected_sha256=expected)
    retained.unlink()
    retained.symlink_to(source)
    with pytest.raises(ValueError, match="regular file"):
        retain_submission(source, store, expected_sha256=expected)
