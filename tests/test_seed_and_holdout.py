"""Unit tests for `SeedEnvelope` schemas, Harbor ingestion, operator packs, and `HoldoutScreener`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from tasksmith.operator_loader import load_operator_pack
from tasksmith.partition import count_words
from tasksmith.seed import HoldoutScreener, seed_from_harbor_bundle, seed_from_record


@pytest.mark.parametrize(
    "record",
    [
        {
            "seed_id": "seed-pr-1",
            "kind": "git_pr_or_chain",
            "payload": {
                "repo_url": "https://github.com/example/lib",
                "pr_urls": ["https://github.com/example/lib/pull/42"],
                "base_commit": "1111111",
                "head_commit": "2222222",
            },
        },
        {
            "seed_id": "seed-snap-1",
            "kind": "repo_snapshot",
            "payload": {
                "repo_url": "https://github.com/example/snap",
                "commit_sha": "abcdef123456",
                "source_paths": ["src/snap"],
                "test_paths": ["tests"],
                "anchor_symbols": ["snap.core:compile_plan"],
            },
        },
        {
            "seed_id": "seed-spec-1",
            "kind": "paper_or_spec",
            "payload": {
                "spec_title": "RFC-9999 Deterministic Frame Checksum",
                "equations_or_rules": ["crc = (acc ^ byte) & 0xff"],
            },
        },
        {
            "seed_id": "seed-world-1",
            "kind": "messy_world",
            "payload": {
                "workflow_template": "rebate-waterfall",
                "world_apps": ["invoices", "rebate_tiers", "journals"],
                "world_records_count": 48,
            },
        },
        {
            "seed_id": "seed-qa-1",
            "kind": "qa_or_trace",
            "payload": {
                "question": "Compute net margin basis points for Q4.",
                "gold_answer": {"net_margin_bps": 1425},
                "trajectory_steps": 6,
                "tools_used": ["bash", "python3"],
            },
        },
    ],
)
def test_all_seed_envelope_kinds_validate(record: dict) -> None:
    env = seed_from_record(record)
    assert env.seed_id == record["seed_id"]
    assert len(env.content_sha256) == 64


def test_seed_envelope_rejects_mismatched_payload() -> None:
    with pytest.raises(ValidationError):
        seed_from_record(
            {
                "seed_id": "bad-seed",
                "kind": "git_pr_or_chain",
                "payload": {"question": "wrong schema"},
            }
        )


def test_harbor_bundle_ingest_and_holdout_screener(tmp_path: Path) -> None:
    bundle = tmp_path / "demo-task-01"
    (bundle / "environment").mkdir(parents=True)
    (bundle / "solution").mkdir()
    (bundle / "tests").mkdir()
    (bundle / "task.toml").write_text(
        'schema_version = "1.3"\n[task]\nname = "demo/demo-task-01"\n'
        '[environment]\ndocker_image = "python:3.12-slim@sha256:' + ("a" * 64) + '"\n',
        encoding="utf-8",
    )
    (bundle / "instruction.md").write_text(
        "Compute the reconciled ledger balance from `/workspace/ledger.csv` and write `/workspace/out.json`.\n",
        encoding="utf-8",
    )
    (bundle / "solution" / "solve.sh").write_text(
        "#!/bin/sh\necho '{}' > /workspace/out.json\n", encoding="utf-8"
    )
    (bundle / "tests" / "test.sh").write_text(
        "#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n", encoding="utf-8"
    )

    env = seed_from_harbor_bundle(bundle, historical_solved=8, historical_attempts=8)
    assert env.kind == "harbor_bundle"
    assert env.payload["historical_pass_rate"] == 1.0

    # Create synthetic holdout manifests covering all supported formats
    m_tb = tmp_path / "holdouts.json"
    m_tb.write_text(
        json.dumps(
            {
                "strict_holdout_datasets": ["org/eval-only-bench"],
                "tb4_1_tasks": [
                    {"name": "terminal-bench/secret-eval-slug", "short_name": "secret-eval-slug"}
                ],
                "tb2_1_task_names": ["legacy-holdout-task"],
            }
        ),
        encoding="utf-8",
    )
    m_dp = tmp_path / "dev_panel.json"
    m_dp.write_text(
        json.dumps(
            {
                "disjointness_guards": {
                    "excluded_seta_parent_stems": ["ask_ubuntu__999"],
                    "excluded_termgrade_task_ids": ["task_99999_abcdef"],
                },
                "tasks": [
                    {
                        "task_id": "panel-task-1",
                        "family_key": "fam::blocked",
                        "instruction": (
                            "Build a deterministic Byzantine quorum state machine over seven local Unix domain "
                            "sockets with Ed25519 view-change certificates and write recovery frames."
                        ),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    m_swe = tmp_path / "swe.json"
    m_swe.write_text(
        json.dumps(
            {
                "holdout_repos": ["blocked-org/blocked-repo"],
                "holdout_prs": ["https://github.com/other-org/repo/pull/777"],
                "holdout_task_ids": ["swe-holdout-01"],
            }
        ),
        encoding="utf-8",
    )

    screener = HoldoutScreener.from_manifests([m_tb, m_dp, m_swe])
    clean_res = screener.screen_bundle(bundle)
    assert clean_res.passed

    # Check SETA stem overlap (`ask_ubuntu__999__d2` matches stem `ask_ubuntu__999`)
    seta_res = screener.screen_fields(subject_id="ask_ubuntu__999__d2")
    assert not seta_res.passed
    assert any("seta_stem" in v for v in seta_res.violations)

    # Check PR & repo overlap
    pr_res = screener.screen_fields(
        subject_id="clean-id",
        source_pr_url="https://github.com/other-org/repo/pull/777",
    )
    assert not pr_res.passed

    # Check 7-gram shingle Jaccard near-duplicate detection
    dup_res = screener.screen_fields(
        subject_id="sneaky-copy",
        instruction=(
            "Build a deterministic Byzantine quorum state machine over seven local Unix domain "
            "sockets with Ed25519 view-change certificates and write recovery frames to disk."
        ),
    )
    assert not dup_res.passed
    assert dup_res.max_shingle_jaccard >= 0.35

    # Verify all bundled operator packs & contrastive examples load cleanly and pass holdout + word bounds
    for track, op_name in [
        ("track1", "context_relocation"),
        ("track1", "subgraph_ablation"),
        ("track2", "seta_increase_difficulty"),
        ("track2", "extend_dag_length"),
        ("track2", "tighten_graded_constraint"),
    ]:
        pack = load_operator_pack(track, op_name, screener=screener)  # type: ignore[arg-type]
        assert pack.prompt_text
        assert len(pack.examples) >= 1
        for ex in pack.examples:
            wc = count_words(ex.sample_instruction)
            assert 60 <= wc <= 180
