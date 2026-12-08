"""Offline CI unit tests for Wave 2 ports, runtime guard, routing, strict bound qualification, and audit fixes."""

from __future__ import annotations

import hashlib
import io
import json
import pickle
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tasksmith.cli import build_parser
from tasksmith.cli import main as cli_main
from tasksmith.gate import (
    HFSandboxBackend,
    LocalSubprocessBackend,
    _blind_workspace_evidence,
    generate_blind_valid_alternative,
    run_static_hygiene_checks,
    scrub_git_and_normalize_mtimes,
    stage_declared_artifacts,
)
from tasksmith.harbor_routing import (
    RoleGuardedSession,
    VerifiedVerifyResult,
    build_indexed_prompt_rows,
    build_shuffled_row_map,
    index_server_rows_by_task_name,
    pure_binary_verified_reward,
    resolve_indexed_prompt_to_server_row,
    select_round_robin_engine_index,
    verify_binary_reward_and_same_trial_roles,
)
from tasksmith.partition import audit_information_partition
from tasksmith.qualify import (
    _execute_remote_read_file,
    _execute_remote_write_file,
    build_execution_identity,
    capture_trace_evidence,
    load_qwen4_attempts_jsonl,
    qualify_strict_mixed_cohort,
    run_qwen4_blind_rollout,
    validate_bound_matrix,
)
from tasksmith.runtime_guard import (
    canonical_tree_inventory,
    diff_inventories,
    match_role_receipts,
    verifier_session_id,
)
from tasksmith.track1 import _prepare_harbor_separate_verifier_base, evolve_track1_bundle
from tasksmith.track2 import evolve_track2_bundle


def _good_instruction(extra: str = "") -> str:
    return (
        "Complete the deterministic offline processing workflow under `/workspace` using the "
        "starter input fixtures and specification documents located in `/workspace/inputs/` and "
        "`/workspace/context/` without modifying any read-only starter files or directories.\n\n"
        "Preserve all required schema keys, numeric precision, rounding rules, and error semantics "
        "across repeated invocations, ensure every deliverable written to `/workspace/outputs/` is "
        "strictly idempotent and completely self-contained offline with zero external network "
        "requests, and leave zero stray temporary files or build artifacts behind in the workspace "
        f"directory when execution finishes cleanly. {extra}"
    ).strip()


# ---------------------------------------------------------------------------
# 1. Partition: I/O-Only Context Rule + contract.json test_paths literal audit
# ---------------------------------------------------------------------------


def test_partition_rejects_pseudocode_recipes_in_context_and_audits_contract_tests(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "workspace"
    (ws / "context").mkdir(parents=True)
    (ws / "context" / "notes.md").write_text(
        "## Algorithm for reconstruct_graph\n1. Walk nodes.\nRoot cause hint: missing guard.\n",
        encoding="utf-8",
    )
    rep = audit_information_partition(_good_instruction(), ws, None)
    assert not rep.passed
    assert any("I/O-only context rule" in i for i in rep.issues)
    assert any("Algorithm for" in h for h in rep.hint_markers)

    # Clean I/O-only context passes, while tests/contract.json selected test_paths are audited
    (ws / "context" / "notes.md").write_text(
        "Public signature: parse_batch(items) -> dict\nExample input: [1, 2]\nExpected output: {'n': 2}\n",
        encoding="utf-8",
    )
    tests_dir = tmp_path / "tests"
    (tests_dir / "source" / "tests").mkdir(parents=True)
    (tests_dir / "contract.json").write_text(
        json.dumps({"test_paths": ["tests/test_cli.py::test_flag"]}), encoding="utf-8"
    )
    (tests_dir / "source" / "tests" / "test_cli.py").write_text(
        "import subprocess\ndef test_flag():\n    subprocess.run(['python3', '-m', 'pkg', '--secret-mode'], check=True)\n",
        encoding="utf-8",
    )
    rep_con = audit_information_partition(_good_instruction(), ws, tests_dir)
    assert not rep_con.passed
    assert "--secret-mode" in rep_con.undocumented_test_literals


# ---------------------------------------------------------------------------
# 2. Blind valid_alternative isolation, static checks, and stub windows
# ---------------------------------------------------------------------------


def test_static_check_rejects_private_refs_in_valid_alt_and_blind_windows(tmp_path: Path) -> None:
    bundle = tmp_path / "b1"
    (bundle / "environment" / "pkg").mkdir(parents=True)
    (bundle / "solution").mkdir()
    (bundle / "tests").mkdir()
    (bundle / "probes").mkdir()
    (bundle / "task.toml").write_text(
        '[environment]\ndocker_image = "python:3.12-slim@sha256:' + ("a" * 64) + '"\n',
        encoding="utf-8",
    )
    (bundle / "instruction.md").write_text(
        _good_instruction("Implement `compute_ledger_delta` cleanly."), encoding="utf-8"
    )
    (bundle / "solution" / "solve.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (bundle / "tests" / "test.sh").write_text(
        "#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n", encoding="utf-8"
    )
    (bundle / "probes" / "valid_alternative.sh").write_text(
        "#!/bin/bash\n# comment about /solution is ignored\ncp /solution/reference/a.py /workspace/a.py\n",
        encoding="utf-8",
    )
    # Create a >16 KB Python source file containing an ablation stub far into the file
    large_py = (
        "# filler line\n" * 1500
        + "def compute_ledger_delta(x: int) -> int:\n"
        + '    raise NotImplementedError("Subgraph reconstruction required: compute_ledger_delta")\n'
        + "# trailing\n" * 40
    )
    (bundle / "environment" / "pkg" / "big_module.py").write_text(large_py, encoding="utf-8")
    scrub_git_and_normalize_mtimes(bundle)

    issues, _, _, _ = run_static_hygiene_checks(bundle)
    assert any(
        "probes/valid_alternative.sh references forbidden /solution or /tests" in i for i in issues
    )

    # Stub window extraction exposes the stub even though big_module.py > 16 KB
    _, snippets = _blind_workspace_evidence(
        bundle / "environment", instruction=(bundle / "instruction.md").read_text(encoding="utf-8")
    )
    joined = "\n".join(snippets)
    assert "Subgraph reconstruction required: compute_ledger_delta" in joined
    assert "stub/identifier windows" in joined

    # generate_blind_valid_alternative rejects model output missing probes/valid_alternative.sh
    class BadAltLLM:
        def complete_file_blocks(self, **kwargs: Any) -> dict[str, str]:
            return {"other/file.sh": "#!/bin/sh\nexit 0\n"}

    with pytest.raises(ValueError, match=r"omitted `probes/valid_alternative\.sh`"):
        generate_blind_valid_alternative(bundle, llm_client=BadAltLLM())  # type: ignore[arg-type]


def test_blind_valid_alt_strips_author_probe_writes_and_verifier_workdir(tmp_path: Path) -> None:
    parent = tmp_path / "p_blind"
    (parent / "environment" / "inputs").mkdir(parents=True)
    (parent / "solution").mkdir()
    (parent / "tests").mkdir()
    (parent / "environment" / "inputs" / "in.json").write_text('{"x": 2}\n', encoding="utf-8")
    (parent / "task.toml").write_text(
        '[environment]\ndocker_image = "python:3.12-slim@sha256:' + ("b" * 64) + '"\n'
        "[verifier.environment]\ncpus = 2\n",
        encoding="utf-8",
    )
    (parent / "instruction.md").write_text("Parent task.", encoding="utf-8")
    (parent / "solution" / "solve.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    (parent / "tests" / "test.sh").write_text(
        "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n", encoding="utf-8"
    )
    (parent / "tests" / "test_outputs.py").write_text(
        "def test_p(): assert True\n", encoding="utf-8"
    )

    # Track 1 verifier.environment workdir propagation check (existing section + missing section)
    t1_child = tmp_path / "t1_child"
    _prepare_harbor_separate_verifier_base(parent, t1_child, t1_child.name)
    t1_toml = (t1_child / "task.toml").read_text(encoding="utf-8")
    assert '[verifier.environment]\nworkdir = "/workspace"\n' in t1_toml

    parent_no_ver_env = tmp_path / "p_no_ver_env"
    (parent_no_ver_env / "environment").mkdir(parents=True)
    (parent_no_ver_env / "task.toml").write_text(
        '[task]\nname = "repo/p_no_ver_env"\n[environment]\ndocker_image = "python:3.12-slim@sha256:'
        + ("b" * 64)
        + '"\n',
        encoding="utf-8",
    )
    t1_child_added = tmp_path / "t1_child_added"
    _prepare_harbor_separate_verifier_base(parent_no_ver_env, t1_child_added, t1_child_added.name)
    assert '[verifier.environment]\nworkdir = "/workspace"\n' in (
        t1_child_added / "task.toml"
    ).read_text(encoding="utf-8")

    # Track 2: author tries to emit probes/valid_alternative.sh with poisoned content, must be stripped!
    class AuthorAndBlindLLM:
        def __init__(self) -> None:
            self.resps = [
                # Step 1
                "<<<FILE: solution/solve.sh>>>\n#!/bin/bash\nmkdir -p /workspace/outputs\necho '{\"y\": 4}' > /workspace/outputs/out.json\n<<<END_FILE>>>",
                # Step 3: intentionally emits wrong valid_alternative.sh + initially broken known_wrong (same as oracle) to trigger repair
                f"<<<FILE: instruction.md>>>\n{_good_instruction('Read /workspace/inputs/in.json and write /workspace/outputs/out.json with y=4.')}\n<<<END_FILE>>>\n"
                "<<<FILE: tests/test_outputs.py>>>\nimport json, pathlib\ndef test_y():\n    assert json.loads(pathlib.Path('/workspace/outputs/out.json').read_text()) == {'y': 4}\n<<<END_FILE>>>\n"
                "<<<FILE: probes/known_wrong.sh>>>\n#!/bin/bash\nmkdir -p /workspace/outputs\necho '{\"y\": 4}' > /workspace/outputs/out.json\n<<<END_FILE>>>\n"
                "<<<FILE: probes/valid_alternative.sh>>>\n#!/bin/bash\n# AUTHOR_POISON\nexit 99\n<<<END_FILE>>>",
                # Blind valid_alternative (cross-family)
                "<<<FILE: probes/valid_alternative.sh>>>\n#!/bin/bash\nmkdir -p /workspace/outputs\necho '{\"y\": 4}' > /workspace/outputs/out.json\n<<<END_FILE>>>",
                # Parity pass
                '{"verdict": "PASS", "fn_issues": [], "fp_issues": [], "brittle_assertions": [], "summary": "ok"}',
                # Repair r1 fixes known_wrong AND tries again to overwrite valid_alternative.sh (must be stripped!)
                "<<<FILE: probes/known_wrong.sh>>>\n#!/bin/bash\nmkdir -p /workspace/outputs\necho '{\"y\": 0}' > /workspace/outputs/out.json\n<<<END_FILE>>>\n"
                "<<<FILE: probes/valid_alternative.sh>>>\n#!/bin/bash\n# AUTHOR_POISON_REPAIR\nexit 99\n<<<END_FILE>>>",
            ]

        def complete(self, **kwargs: Any) -> dict[str, Any]:
            return {
                "content": self.resps.pop(0),
                "finish_reason": "stop",
                "usage": {},
                "elapsed_sec": 0.01,
            }

        def complete_file_blocks(self, **kwargs: Any) -> dict[str, str]:
            from tasksmith.llm import parse_file_blocks

            return parse_file_blocks(self.complete(**kwargs)["content"])

    child = tmp_path / "t2_blind_child"
    receipt, _ = evolve_track2_bundle(
        parent,
        child,
        operator_name="tighten_graded_constraint",
        llm_client=AuthorAndBlindLLM(),  # type: ignore[arg-type]
        sandbox_backend=LocalSubprocessBackend(python_executable=sys.executable),
        blind_valid_alternative=True,
    )
    assert receipt.all_controls_passed, receipt.failure_reason
    assert '[verifier.environment]\nworkdir = "/workspace"\n' in (child / "task.toml").read_text(
        encoding="utf-8"
    )
    alt_txt = (child / "probes" / "valid_alternative.sh").read_text(encoding="utf-8")
    assert "AUTHOR_POISON" not in alt_txt
    assert receipt.workspace_tree_sha256 and len(receipt.workspace_tree_sha256) == 64
    assert receipt.tests_tree_sha256 and len(receipt.tests_tree_sha256) == 64


# ---------------------------------------------------------------------------
# 3. Runtime Guard: canonical inventory, diff, session truncation, 3-role join
# ---------------------------------------------------------------------------


def test_runtime_guard_inventory_diff_session_id_and_role_receipts(tmp_path: Path) -> None:
    d1 = tmp_path / "tree1"
    (d1 / "sub").mkdir(parents=True)
    (d1 / "sub" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (d1 / "sub" / "a.py").chmod(0o644)
    (d1 / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")

    sha1, inv1 = canonical_tree_inventory(d1, exclude_names=frozenset({"Dockerfile"}))
    assert "Dockerfile" not in inv1
    mode = inv1["sub/a.py"]["mode"]
    if sys.platform == "win32":
        # Windows has no POSIX permission bits, so `lstat` reports a synthesized mode.
        assert len(mode) == 4 and set(mode) <= set("01234567")
    else:
        assert mode == "0644"
    assert len(sha1) == 64

    inv2 = dict(inv1)
    inv2["sub/extra.py"] = {"kind": "file", "mode": "0644", "sha256": "0" * 64}
    inv2["sub/a.py"] = {"kind": "file", "mode": "0755", "sha256": inv1["sub/a.py"]["sha256"]}
    del inv2["sub"]
    missing, unexpected, changed = diff_inventories(inv1, inv2)
    assert missing == ["sub"]
    assert unexpected == ["sub/extra.py"]
    assert changed == ["sub/a.py"]

    # Session ID <=63 stays verbatim; >63 truncates to <=63 with deterministic SHA-1 suffix
    assert verifier_session_id("short_trial") == "short_trial__verifier__trial"
    long_name = "a" * 70
    sid = verifier_session_id(long_name)
    assert len(sid) <= 63
    assert sid == verifier_session_id(long_name)

    ws_sha = "1" * 64
    t_sha = "2" * 64
    trial = "trial_alpha_01"
    v_sid = verifier_session_id(trial)
    good_receipts = [
        {
            "task_id": "t1",
            "role": "agent_start",
            "session_id": f"{trial}__env",
            "sandbox_id": "sbx_agent_1",
            "expected_workspace_sha256": ws_sha,
            "final_workspace_sha256": ws_sha,
            "leaks_after_check": [],
        },
        {
            "task_id": "t1",
            "role": "verifier_init",
            "session_id": v_sid,
            "sandbox_id": "sbx_ver_1",
            "expected_workspace_sha256": ws_sha,
            "final_workspace_sha256": ws_sha,
            "leaks_after_check": [],
        },
        {
            "task_id": "t1",
            "role": "verifier_tests_staged",
            "session_id": v_sid,
            "sandbox_id": "sbx_ver_1",
            "expected_tests_sha256": t_sha,
            "final_tests_sha256": t_sha,
            "leaks_after_check": [],
        },
    ]
    matched = match_role_receipts(
        good_receipts, task_id="t1", trial_name=trial, workspace_sha256=ws_sha, tests_sha256=t_sha
    )
    assert [r["role"] for r in matched] == ["agent_start", "verifier_init", "verifier_tests_staged"]

    # Shared sandbox must fail!
    bad_shared = [dict(r) for r in good_receipts]
    bad_shared[1]["sandbox_id"] = "sbx_agent_1"
    bad_shared[2]["sandbox_id"] = "sbx_agent_1"
    with pytest.raises(ValueError, match="shared a sandbox"):
        match_role_receipts(
            bad_shared, task_id="t1", trial_name=trial, workspace_sha256=ws_sha, tests_sha256=t_sha
        )

    # Non-empty leaks on verifier_tests_staged must fail!
    bad_leaks = [dict(r) for r in good_receipts]
    bad_leaks[2]["leaks_after_check"] = ["/solution"]
    with pytest.raises(ValueError, match="leak check"):
        match_role_receipts(
            bad_leaks, task_id="t1", trial_name=trial, workspace_sha256=ws_sha, tests_sha256=t_sha
        )


# ---------------------------------------------------------------------------
# 4. Strict Bound Matrix & qualify_strict_mixed_cohort
# ---------------------------------------------------------------------------


def _make_bound_slot_record(
    *,
    tid: str,
    slot: int,
    reward: int,
    identity: dict[str, Any],
    ws_sha: str,
    t_sha: str,
    trial_prefix: str = "tr",
) -> dict[str, Any]:
    trace = capture_trace_evidence([[10, 20, 30], [40, 50]])
    trial_name = f"{trial_prefix}_{tid}_s{slot}"
    v_sid = verifier_session_id(trial_name)
    return {
        "task_name": tid,
        "result_task_name": tid,
        "slot": slot,
        "reward": reward,
        "result_ok": True,
        "error": None,
        "model_calls": trace.model_calls,
        "generated_tokens": trace.generated_tokens,
        "trace_evidence": trace.model_dump(),
        "identity": identity,
        "trial_name": trial_name,
        "role_receipts": [
            {
                "task_id": tid,
                "role": "agent_start",
                "session_id": f"{trial_name}__env",
                "sandbox_id": f"sbx_a_{tid}_{slot}",
                "expected_workspace_sha256": ws_sha,
                "final_workspace_sha256": ws_sha,
                "leaks_after_check": [],
            },
            {
                "task_id": tid,
                "role": "verifier_init",
                "session_id": v_sid,
                "sandbox_id": f"sbx_v_{tid}_{slot}",
                "expected_workspace_sha256": ws_sha,
                "final_workspace_sha256": ws_sha,
                "leaks_after_check": [],
            },
            {
                "task_id": tid,
                "role": "verifier_tests_staged",
                "session_id": v_sid,
                "sandbox_id": f"sbx_v_{tid}_{slot}",
                "expected_tests_sha256": t_sha,
                "final_tests_sha256": t_sha,
                "leaks_after_check": [],
            },
        ],
    }


def test_bound_matrix_validation_and_strict_mixed_cohort(tmp_path: Path) -> None:
    cohort_dir = tmp_path / "cohort"
    run_dir = tmp_path / "run"
    cohort_dir.mkdir()
    run_dir.mkdir()

    ws_sha, t_sha = "3" * 64, "4" * 64
    rungs = [
        {
            "task_id": "task_mixed",
            "parent_id": "p1",
            "depth": 1,
            "expected_workspace_tree_sha256": ws_sha,
            "tests_tree_sha256": t_sha,
            "oracle_tree_sha256": "5" * 64,
            "instruction_sha256": "6" * 64,
            "task_toml_sha256": "7" * 64,
            "archive_sha256": "8" * 64,
            "docker_image": "python:3.12-slim@sha256:" + ("9" * 64),
        },
        {
            "task_id": "task_easy",
            "parent_id": "p2",
            "depth": 1,
            "expected_workspace_tree_sha256": ws_sha,
            "tests_tree_sha256": t_sha,
            "oracle_tree_sha256": "5" * 64,
            "instruction_sha256": "6" * 64,
            "task_toml_sha256": "7" * 64,
            "archive_sha256": "8" * 64,
            "docker_image": "python:3.12-slim@sha256:" + ("9" * 64),
        },
    ]
    manifest = {"admitted_task_ids": ["task_mixed", "task_easy"], "rungs": rungs}
    mf_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    (cohort_dir / "manifest.json").write_bytes(mf_bytes)
    (run_dir / "execution_manifest.json").write_bytes(mf_bytes)
    bundle_tar = run_dir / "wave_bundle.tar.gz"
    with tarfile.open(bundle_tar, "w:gz") as tf:
        info = tarfile.TarInfo("manifest.json")
        info.size = len(mf_bytes)
        tf.addfile(info, io.BytesIO(mf_bytes))

    protocol = {"harness": "pi", "harbor_version": "0.25.0", "k_full": 4}
    identity = build_execution_identity(
        run_prefix="run_v1",
        model_id="Qwen/Qwen3-32B",
        model_revision="a" * 40,
        openenv_revision="b" * 40,
        manifest_sha256=hashlib.sha256(mf_bytes).hexdigest(),
        bundle_sha256=hashlib.sha256(bundle_tar.read_bytes()).hexdigest(),
        protocol_spec=protocol,
    ).model_dump()
    (run_dir / "execution_identity.json").write_text(
        json.dumps({"identity": identity, "protocol_spec": protocol}), encoding="utf-8"
    )
    (cohort_dir / "gate_results.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "task_id": r["task_id"],
                    "admitted": True,
                    "expected_workspace_tree_sha256": ws_sha,
                    "gate_receipt": {"all_controls_passed": True},
                }
            )
            for r in rungs
        )
        + "\n",
        encoding="utf-8",
    )

    matrix = [
        *[
            _make_bound_slot_record(
                tid="task_mixed",
                slot=s,
                reward=(1 if s in (0, 2) else 0),
                identity=identity,
                ws_sha=ws_sha,
                t_sha=t_sha,
            )
            for s in range(4)
        ],
        *[
            _make_bound_slot_record(
                tid="task_easy", slot=s, reward=1, identity=identity, ws_sha=ws_sha, t_sha=t_sha
            )
            for s in range(4)
        ],
    ]
    (run_dir / "validated_matrix.json").write_text(json.dumps(matrix), encoding="utf-8")

    # Positive test: qualifies strictly mixed task_mixed, excludes 4/4 task_easy
    selected, sel_rungs = qualify_strict_mixed_cohort(
        [(cohort_dir, run_dir)],
        expected_model_id="Qwen/Qwen3-32B",
        expected_harness="pi",
        min_tasks=1,
        max_tasks=4,
        k_full=4,
    )
    assert [s["task_id"] for s in selected] == ["task_mixed"]
    assert set(sel_rungs) == {"task_mixed"}

    # CLI end-to-end `--strict-bound` on JSON array `validated_matrix.json` + custom manifest filename!
    custom_mf = run_dir / "custom_manifest.json"
    custom_mf.write_bytes(mf_bytes)
    cli_out = tmp_path / "strict_cli_out.json"
    rc = cli_main(
        [
            "qualify",
            "--attempts",
            str(run_dir / "validated_matrix.json"),
            "--strict-bound",
            "--execution-identity",
            str(run_dir / "execution_identity.json"),
            "--execution-manifest",
            str(custom_mf),
            "--gate-results",
            str(cohort_dir / "gate_results.jsonl"),
            "--k-screen",
            "4",
            "--k-full",
            "4",
            "--min-valid",
            "4",
            "-o",
            str(cli_out),
        ]
    )
    assert rc == 0
    cli_summary = json.loads(cli_out.read_text(encoding="utf-8"))
    cli_by_id = {r["task_id"]: r for r in cli_summary["records"]}
    assert cli_by_id["task_mixed"]["qualification_tier"] == "qwen4_mixed"
    assert cli_by_id["task_easy"]["qualification_tier"] == "saturated_easy"

    # `--strict-bound` fails closed when required identity/manifest flags are omitted
    with pytest.raises(SystemExit, match="requires --attempts, --execution-identity"):
        cli_main(
            ["qualify", "--attempts", str(run_dir / "validated_matrix.json"), "--strict-bound"]
        )

    # Negative tests on validate_bound_matrix
    rungs_map = {r["task_id"]: r for r in rungs}
    with pytest.raises(ValueError, match="empty cohort"):
        validate_bound_matrix([], rungs_by_id={}, identity=identity, k_full=4)
    with pytest.raises(ValueError, match="Missing calibration slots"):
        validate_bound_matrix(matrix[:-1], rungs_by_id=rungs_map, identity=identity, k_full=4)
    float_slot = [dict(r) for r in matrix]
    float_slot[0]["slot"] = 0.0
    with pytest.raises(ValueError, match="Unexpected or duplicate calibration slot"):
        validate_bound_matrix(float_slot, rungs_by_id=rungs_map, identity=identity, k_full=4)
    bad_rev = {**identity, "model_revision": "not-a-40-hex-sha"}
    with pytest.raises(ValueError, match="40-hex"):
        validate_bound_matrix(matrix, rungs_by_id=rungs_map, identity=bad_rev, k_full=4)
    bad_rew = [dict(r) for r in matrix]
    bad_rew[0]["reward"] = 0.5
    with pytest.raises(ValueError, match="non-binary"):
        validate_bound_matrix(bad_rew, rungs_by_id=rungs_map, identity=identity, k_full=4)
    bad_cnt = [dict(r) for r in matrix]
    bad_cnt[0]["generated_tokens"] = 999
    with pytest.raises(ValueError, match="trace evidence"):
        validate_bound_matrix(bad_cnt, rungs_by_id=rungs_map, identity=identity, k_full=4)
    reused_trial = [dict(r) for r in matrix]
    reused_trial[1]["trial_name"] = reused_trial[0]["trial_name"]
    reused_trial[1]["role_receipts"] = [dict(x) for x in reused_trial[0]["role_receipts"]]
    with pytest.raises(ValueError, match="reused"):
        validate_bound_matrix(reused_trial, rungs_by_id=rungs_map, identity=identity, k_full=4)


# ---------------------------------------------------------------------------
# 5. Explicit task_index routing & spawn-picklable RoleGuardedSession
# ---------------------------------------------------------------------------


def test_explicit_task_index_routing_and_pickle_safety(tmp_path: Path) -> None:
    # 3 families x 3 identical sibling prompts = 9 distinct indices
    server_rows = []
    qualified = []
    idx = 0
    for fam in ("famA", "famB", "famC"):
        shared_prompt = f"Solve {fam} sibling prompt identically."
        for depth in range(3):
            tid = f"{fam}_d{depth}"
            server_rows.append(
                {
                    "task_index": idx,
                    "task_name": tid,
                    "prompt": [{"role": "user", "content": shared_prompt}],
                }
            )
            qualified.append(
                {"task_id": tid, "calib_solved": 4, "calib_valid": 8, "calib_pass_rate": 0.5}
            )
            idx += 1

    assert len(index_server_rows_by_task_name(server_rows)) == 9
    indexed = build_indexed_prompt_rows(
        server_rows, qualified, min_tasks=9, max_tasks=9, require_mixed_k8=True
    )
    assert len({r["task_index"] for r in indexed}) == 9
    for row in indexed:
        resolved = resolve_indexed_prompt_to_server_row(row["prompt"], server_rows)
        assert resolved["task_name"] == row["task_name"]
        assert resolved["task_index"] == row["task_index"]

    # Round-robin engine selection balances evenly
    engines = [select_round_robin_engine_index(ti, slot, 4) for ti in range(4) for slot in range(4)]
    assert all(engines.count(e) == 4 for e in range(4))

    shuffled_map = build_shuffled_row_map(indexed, seed=42)
    assert len(shuffled_map) == 9

    # Picklability across spawn workers
    assert (
        pickle.loads(pickle.dumps(pure_binary_verified_reward))(
            SimpleNamespace(env_reward=1.0, completion=[])
        )
        == 1.0
    )
    assert (
        pure_binary_verified_reward(
            SimpleNamespace(env_reward=1.0, completion=[{"content": "[safeagents] blocked call"}])
        )
        == 0.0
    )

    ws_sha, t_sha = "a" * 64, "b" * 64
    sess = RoleGuardedSession(
        inner=None,
        task_id="famA_d0",
        rung={"expected_workspace_tree_sha256": ws_sha, "tests_tree_sha256": t_sha},
        role_receipts_dir=str(tmp_path),
        audit_jsonl_path=str(tmp_path / "audit.jsonl"),
    )
    unpickled = pickle.loads(pickle.dumps(sess))
    assert unpickled._task_id == "famA_d0"

    # verify_binary_reward_and_same_trial_roles rejects non-binary reward
    rew, roles, reason = verify_binary_reward_and_same_trial_roles(
        task_id="famA_d0",
        result_obj=SimpleNamespace(ok=True, error=None, task_name="famA_d0", trial_name="tr1"),
        raw_env_reward=0.5,
        rung={"expected_workspace_tree_sha256": ws_sha, "tests_tree_sha256": t_sha},
        role_receipts=[],
    )
    assert rew is None and roles is None and reason and "non_binary_reward" in reason
    assert VerifiedVerifyResult(env_reward=1.0).env_reward == 1.0


# ---------------------------------------------------------------------------
# 6. Part A Audit Regressions (remote tools, upload backoff, -1 sentinel, dup slots, artifacts, context_budget)
# ---------------------------------------------------------------------------


def test_part_a_audit_regressions(tmp_path: Path) -> None:
    # A.1: Remote read_file / write_file via stdin JSON (normal paths, single quotes, and ../ traversal blocked!)
    ws = tmp_path / "ws_remote"
    (ws / "inputs").mkdir(parents=True)
    (ws / "inputs" / "RULES.md").write_text("rule line 1", encoding="utf-8")
    (ws / "inputs" / "it's.txt").write_text("quoted file", encoding="utf-8")
    (tmp_path / "outside.txt").write_text("SECRET", encoding="utf-8")

    class LocalSimSandbox:
        def run(self, cmd: Any, *, stdin: str = "", **kwargs: Any) -> Any:
            # Map /workspace -> ws in the python snippet for local subprocess verification
            patched = [c.replace("/workspace", ws.as_posix()) for c in cmd]
            proc = subprocess.run(patched, input=stdin, capture_output=True, text=True, check=False)
            return SimpleNamespace(
                exit_code=proc.returncode, stdout=proc.stdout, stderr=proc.stderr
            )

    sbx = LocalSimSandbox()
    assert _execute_remote_read_file(sbx, "inputs/RULES.md", 1000) == "rule line 1"
    assert _execute_remote_read_file(sbx, "inputs/it's.txt", 1000) == "quoted file"
    assert "Tool path escapes" in _execute_remote_read_file(sbx, "../outside.txt", 1000)
    assert "Wrote" in _execute_remote_write_file(sbx, "outputs/sub's.txt", "hello")
    assert (ws / "outputs" / "sub's.txt").read_text(encoding="utf-8") == "hello"
    assert "Tool path escapes" in _execute_remote_write_file(sbx, "../pwn.txt", "bad")
    assert not (tmp_path / "pwn.txt").exists()

    # B.2: HFSandboxBackend._upload_b64_tar uses binary sbx.files.write with 503 backoff
    calls: list[str] = []

    class FlakyFilesSandbox:
        class _Files:
            def __init__(self) -> None:
                self.n = 0

            def write(self, path: str, data: bytes) -> None:
                self.n += 1
                calls.append(f"write:{path}:{len(data)}")
                if self.n == 1:
                    raise RuntimeError("HTTP 503 Service Unavailable")

        def __init__(self) -> None:
            self.files = self._Files()

        def run(self, cmd: str, **kwargs: Any) -> Any:
            calls.append("run")
            return SimpleNamespace(exit_code=0, stdout="", stderr="")

    HFSandboxBackend._upload_b64_tar(FlakyFilesSandbox(), b"fake-tgz", "/workspace")
    assert len([c for c in calls if c.startswith("write:")]) == 2 and "run" in calls

    # A.4 & A.5: score=-1 crash sentinel & fractional score -> void; duplicate (task_id, slot) -> ValueError;
    # replacement draw slots >= k_full preserved cleanly in CLI!
    draws_p = tmp_path / "draws.jsonl"
    draws_p.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {"task_id": "t_crash", "draw": 0, "score": -1, "status": "completed"},
                {"task_id": "t_crash", "draw": 1, "score": 0.5, "status": "completed"},
                {
                    "task_id": "t_crash",
                    "draw": 2,
                    "score": 0,
                    "ok": False,
                    "error": "verifier timeout",
                },
                {"task_id": "t_crash", "draw": 3, "score": 1, "status": "completed"},
                # t_replace: slot 0 is void, slots 1..4 are valid (including replacement slot 4 == k_screen=4!)
                {"task_id": "t_replace", "draw": 0, "score": None, "status": "void"},
                {"task_id": "t_replace", "draw": 1, "score": 1, "status": "completed"},
                {"task_id": "t_replace", "draw": 2, "score": 0, "status": "completed"},
                {"task_id": "t_replace", "draw": 3, "score": 1, "status": "completed"},
                {"task_id": "t_replace", "draw": 4, "score": 0, "status": "completed"},
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_q = tmp_path / "q_out.json"
    assert (
        cli_main(
            [
                "qualify",
                "--attempts",
                str(draws_p),
                "--k-screen",
                "4",
                "--k-full",
                "4",
                "--min-valid",
                "4",
                "-o",
                str(out_q),
            ]
        )
        == 0
    )
    recs = {r["task_id"]: r for r in json.loads(out_q.read_text(encoding="utf-8"))["records"]}
    assert recs["t_crash"]["qwen4"]["void"] == 3 and recs["t_crash"]["qwen4"]["valid"] == 1
    assert recs["t_replace"]["qwen4"]["valid"] == 4 and recs["t_replace"]["qwen4"]["solved"] == 2
    assert recs["t_replace"]["qualification_tier"] == "qwen4_mixed"

    # Duplicate (task_id, slot) must raise ValueError!
    dup_p = tmp_path / "dup.jsonl"
    dup_p.write_text(
        json.dumps({"task_id": "t1", "draw": 0, "score": 1})
        + "\n"
        + json.dumps({"task_id": "t1", "draw": 0, "score": 0})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate rollout slot"):
        load_qwen4_attempts_jsonl(dup_p)

    # A.7: Local verifier [[artifacts]] isolation (only declared /workspace/outputs transferred, untouched inputs preserved)
    bdir = tmp_path / "art_bundle"
    (bdir / "environment" / "inputs").mkdir(parents=True)
    (bdir / "environment" / "inputs" / "data.txt").write_text("clean\n", encoding="utf-8")
    (bdir / "task.toml").write_text(
        '[[artifacts]]\nsource = "/workspace/outputs"\n', encoding="utf-8"
    )
    agent_ws = tmp_path / "agent_ws"
    (agent_ws / "inputs").mkdir(parents=True)
    (agent_ws / "outputs").mkdir(parents=True)
    (agent_ws / "inputs" / "data.txt").write_text("TAMPERED\n", encoding="utf-8")
    (agent_ws / "outputs" / "res.txt").write_text("42\n", encoding="utf-8")
    ver_ws = tmp_path / "ver_ws"
    stage_declared_artifacts(bdir / "environment", agent_ws, ver_ws, bdir)
    assert (ver_ws / "outputs" / "res.txt").read_text(encoding="utf-8") == "42\n"
    assert (ver_ws / "inputs" / "data.txt").read_text(encoding="utf-8") == "clean\n"

    # Missing artifact source (e.g. No-Op didn't create /workspace/outputs) leaves existing starter dir untouched
    (bdir / "environment" / "outputs").mkdir()
    (bdir / "environment" / "outputs" / "starter.txt").write_text("keep\n", encoding="utf-8")
    empty_agent = tmp_path / "empty_agent_ws"
    empty_agent.mkdir()
    ver_ws_noop = tmp_path / "ver_ws_noop"
    stage_declared_artifacts(bdir / "environment", empty_agent, ver_ws_noop, bdir)
    assert (ver_ws_noop / "outputs" / "starter.txt").read_text(encoding="utf-8") == "keep\n"

    # A.8: CLI defaults & --qwen4-k-screen
    parser = build_parser()
    parsed = parser.parse_args(
        [
            "evolve",
            "--track",
            "track2",
            "--operator",
            "recalc_workbook",
            "--parent",
            "p",
            "-o",
            "c",
            "--qwen4-k-screen",
            "2",
        ]
    )
    assert parsed.qwen4_k_screen == 2
    assert parsed.qwen4_max_turns == 25


def test_track1_known_wrong_probe_is_self_contained_and_blind_rollout_reconciliation(
    tmp_path: Path,
) -> None:
    # Verify run_qwen4_blind_rollout reconciles context_budget + solutions_store (retain_submission)
    bundle = tmp_path / "reconcile_task"
    (bundle / "environment").mkdir(parents=True)
    (bundle / "tests").mkdir()
    (bundle / "task.toml").write_text('[environment]\nworkdir = "/workspace"\n', encoding="utf-8")
    (bundle / "instruction.md").write_text("Write 7 to /workspace/out.txt.", encoding="utf-8")
    (bundle / "tests" / "test_outputs.py").write_text(
        "import pathlib\ndef test_ok():\n    assert pathlib.Path('/workspace/out.txt').read_text().strip() == '7'\n",
        encoding="utf-8",
    )
    (bundle / "tests" / "test.sh").write_text(
        "#!/bin/bash\nmkdir -p /logs/verifier\n"
        "if python3 -m pytest /tests/test_outputs.py -q --junitxml=/logs/verifier/junit.xml; then "
        "echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi\n",
        encoding="utf-8",
    )

    class OneShotToolLLM:
        def __init__(self) -> None:
            self.n = 0

        def complete_turn(self, **kwargs: Any) -> dict[str, Any]:
            self.n += 1
            if self.n == 1:
                msg = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps({"path": "out.txt", "content": "7\n"}),
                            },
                        }
                    ],
                }
                return {
                    "message": msg,
                    "content": "",
                    "tool_calls": msg["tool_calls"],
                    "finish_reason": "tool_calls",
                    "usage": {"completion_tokens": 12},
                }
            return {
                "message": {"role": "assistant", "content": "done"},
                "content": "done",
                "tool_calls": [],
                "finish_reason": "stop",
                "usage": {"completion_tokens": 4},
            }

    store = tmp_path / "solutions_store"
    backend = LocalSubprocessBackend(python_executable=sys.executable)
    att = run_qwen4_blind_rollout(
        bundle,
        slot=0,
        llm_client=OneShotToolLLM(),  # type: ignore[arg-type]
        sandbox_backend=backend,
        solutions_store=store,
    )
    assert att.solved is True and att.solution is not None
    assert Path(att.solution.ref).is_file()

    # Tight context_window triggers context_budget_exceeded -> void
    att_ctx = run_qwen4_blind_rollout(
        bundle,
        slot=1,
        llm_client=OneShotToolLLM(),  # type: ignore[arg-type]
        sandbox_backend=backend,
        context_window=10,
        max_tokens=5,
        token_counter=lambda msgs: 999,
    )
    assert att_ctx.status == "void" and att_ctx.error == "context_budget_exceeded"

    # Track 1 oracle-free known_wrong.sh check (zero `/solution/reference` copy!)
    tests_dir_str = str(Path(__file__).resolve().parent)
    if tests_dir_str not in sys.path:
        sys.path.insert(0, tests_dir_str)
    from test_track1_track2_and_gate import (  # type: ignore[import-not-found]
        MockRouterLLMClient,
        _build_synthetic_track1_parent,
    )

    t1_parent = _build_synthetic_track1_parent(tmp_path)
    t1_child = tmp_path / "t1_self_contained_kw"
    author_blocks = (
        "<<<FILE: instruction.md>>>\n"
        + _good_instruction(
            "Fix `calclib.bps_to_cents` and `calclib.summarize_fees` per `/workspace/context/io.json`."
        )
        + "\n<<<END_FILE>>>\n"
        "<<<FILE: context/io.json>>>\n"
        '{"cases": [[[100, 50], 1], [[-100, 50], -1]]}\n'
        "<<<END_FILE>>>\n"
        "<<<FILE: probes/known_wrong.sh>>>\n#!/bin/bash\nexit 0\n<<<END_FILE>>>\n"
        "<<<FILE: probes/valid_alternative.sh>>>\n#!/bin/bash\nset -euo pipefail\n"
        "cat <<'PY' > /workspace/calclib/rates.py\n"
        "def bps_to_cents(amount_cents: int, rate_bps: int) -> int:\n"
        "    p = amount_cents * rate_bps\n"
        "    return (p + 5000) // 10000 if p >= 0 else -((-p + 5000) // 10000)\nPY\n"
        "cat <<'PY' > /workspace/calclib/ledger.py\n"
        "from calclib.rates import bps_to_cents\n"
        "def summarize_fees(entries, cap_cents=None):\n"
        "    g = sum(bps_to_cents(a, b) for a, b in entries)\n"
        "    return {'count': len(entries), 'gross_fee_cents': g, 'applied_fee_cents': g if cap_cents is None else min(g, cap_cents)}\nPY\n"
        "<<<END_FILE>>>"
    )
    parity_pass = '{"verdict": "PASS", "fn_issues": [], "fp_issues": [], "brittle_assertions": [], "summary": "ok"}'
    rec, _ = evolve_track1_bundle(
        t1_parent,
        t1_child,
        operator_name="subgraph_ablation",
        ablation_count=1,
        llm_client=MockRouterLLMClient([author_blocks, parity_pass]),  # type: ignore[arg-type]
        sandbox_backend=backend,
    )
    assert rec.all_controls_passed, rec.failure_reason
    kw_txt = (t1_child / "probes" / "known_wrong.sh").read_text(encoding="utf-8")
    assert "/solution/reference" not in kw_txt

    # Track 1 anti-triviality escalation restores gated child cleanly when next ablation_count exceeds coupled symbols
    from tasksmith.models import RolloutAttempt

    t1_child_esc = tmp_path / "t1_esc_restore"
    rec_esc, meta_esc = evolve_track1_bundle(
        t1_parent,
        t1_child_esc,
        operator_name="subgraph_ablation",
        ablation_count=1,
        llm_client=MockRouterLLMClient([author_blocks, parity_pass]),  # type: ignore[arg-type]
        sandbox_backend=backend,
        anti_triviality_fn=lambda bdir, slot: RolloutAttempt(
            task_id=bdir.name,
            slot=slot,
            stage="anti_triviality",
            model="Qwen/Qwen3-32B",
            verified_grade=1,
            executed_tests=2,
            turns=3,
        ),
        max_escalations=1,
    )
    assert not rec_esc.all_controls_passed
    assert rec_esc.failure_stage == "qwen4_anti_triviality_failed"
    assert meta_esc["hardening_rounds_used"] == 1
    assert (t1_child_esc / "instruction.md").is_file()
