"""Model qualification, blind anti-triviality screening, strict bound verification, and evolve-inbox routing (`tasksmith qualify`).

Supports:
  - Offline / cluster receipt qualification over rollout JSONL (`RolloutAttempt` or generic draw receipts),
    with optional dual-model comparison against a stronger reference model (e.g. `zai-org/GLM-5.3`).
  - Strict cryptographic bound qualification (`validate_bound_slot`, `validate_bound_matrix`,
    `qualify_strict_mixed_cohort`) enforcing immutable execution identities, trace digests,
    3-role container receipts, and zero trial/sandbox reuse across draws.
  - Live blind sandbox agent rollouts (vLLM or HF Inference Router) using isolated workspaces,
    separate verifiers, `fit_tool_observations` context budgeting, `retain_submission` archival,
    and strict `void` vs `0` accounting.
  - Fast blind `K=1..2` anti-triviality screens embedded inside `tasksmith evolve` to trigger
    hardening escalation whenever a newly gated task is still solved trivially.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import time
import tomllib
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from tasksmith.calibrate import index_rollout_slots
from tasksmith.context_budget import fit_tool_observations
from tasksmith.gate import (
    _HARNESS_DOTDIRS,
    _STDLIB_PYTEST_SHIM,
    VENDORED_PYTEST_REL,
    HFSandboxBackend,
    LocalSubprocessBackend,
    SandboxBackend,
    _pack_tar_gz,
    _parse_executed_and_failed_tests,
    local_shell_environment,
    resolve_bundle_workspace_dir,
    resolve_pinned_image,
    stage_declared_artifacts,
)
from tasksmith.llm import (
    DEFAULT_QUALIFY_MODEL,
    DEFAULT_QWEN4_MAX_TOKENS,
    DEFAULT_REVIEWER_MODEL,
    RouterLLMClient,
    TrajectoryLogger,
)
from tasksmith.models import (
    AntiTrivialityReceipt,
    ExecutionIdentity,
    InteractionProfile,
    ModelQualificationStats,
    QualificationBand,
    QualificationRecord,
    QualificationSummary,
    QualificationTier,
    RolloutAttempt,
    SiblingCandidate,
    SolutionArtifact,
    TraceEvidence,
)
from tasksmith.pipectl_events import PipectlEventWriter
from tasksmith.rank import DeitaFiltering
from tasksmith.runtime_guard import match_role_receipts
from tasksmith.submissions import retain_submission

DEFAULT_REFERENCE_MODEL = DEFAULT_REVIEWER_MODEL
_AGENT_TIMEOUT_EXCEPTION_TYPES = frozenset({"AgentTimeoutError", "AgentExecutionTimeoutError"})

_REMOTE_READ_FILE_PY = (
    "import json, pathlib, sys\n"
    "req = json.loads(sys.stdin.read())\n"
    "root = pathlib.Path('/workspace').resolve()\n"
    "raw = str(req.get('path') or '').strip()\n"
    "rel = raw.removeprefix('/workspace/') if raw.startswith('/workspace/') else ('.' if raw == '/workspace' else raw)\n"
    "p = (root / rel).resolve()\n"
    "if not p.is_relative_to(root):\n"
    "    sys.stderr.write(f'Tool path escapes /workspace: {raw!r}\\n')\n"
    "    raise SystemExit(2)\n"
    "mc = max(1, int(req.get('max_chars') or 12000))\n"
    "sys.stdout.write(p.read_text(encoding='utf-8', errors='replace')[:mc])\n"
)

_REMOTE_WRITE_FILE_PY = (
    "import json, pathlib, sys\n"
    "req = json.loads(sys.stdin.read())\n"
    "root = pathlib.Path('/workspace').resolve()\n"
    "raw = str(req.get('path') or '').strip()\n"
    "rel = raw.removeprefix('/workspace/') if raw.startswith('/workspace/') else ('.' if raw == '/workspace' else raw)\n"
    "p = (root / rel).resolve()\n"
    "if not p.is_relative_to(root) or p == root:\n"
    "    sys.stderr.write(f'Tool path escapes /workspace: {raw!r}\\n')\n"
    "    raise SystemExit(2)\n"
    "p.parent.mkdir(parents=True, exist_ok=True)\n"
    "p.write_text(str(req.get('content') or ''), encoding='utf-8')\n"
    "sys.stdout.write(f'Wrote /workspace/{p.relative_to(root).as_posix()}')\n"
)

AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell command inside `/workspace` (offline container).",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 file relative to `/workspace` or an absolute path under `/workspace`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "max_chars": {"type": "integer", "default": 12000},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write UTF-8 text to a file under `/workspace`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
]

BLIND_QWEN4_SYSTEM_PROMPT = (
    "You are an autonomous engineer solving an offline workspace task inside `/workspace`.\n"
    "Rules:\n"
    "1. Inspect `/workspace` first using `bash` or `read_file` to understand all starter files, schemas, and rules.\n"
    "2. Produce all required deliverables inside `/workspace` cleanly and deterministically offline.\n"
    "3. Do not attempt network requests. Verify your work with scratch checks under `/tmp/` and clean up `/tmp/` scratch files before finishing.\n"
    "4. Once finished, stop calling tools and give a concise summary of what you built."
)


def compute_qualification_band(
    solved: int, valid: int, *, min_valid: int = 3
) -> QualificationBand | None:
    """Assign `all_fail`, `mixed`, or `all_pass` when `valid >= min_valid`, else `None`."""
    if valid < min_valid:
        return None
    if solved < 0 or solved > valid:
        raise ValueError(f"Invalid solved={solved} for valid={valid}")
    if solved == 0:
        return "all_fail"
    if solved == valid:
        return "all_pass"
    return "mixed"


def _is_void_attempt(attempt: RolloutAttempt) -> bool:
    if attempt.status == "void" or not attempt.valid or attempt.error:
        return True
    if attempt.executed_tests == 0 and attempt.verified_grade is None:
        return True
    if attempt.reward is None or not math.isfinite(attempt.reward):
        return True
    return attempt.reward not in (0.0, 1.0)


def summarize_model_draws(
    model: str,
    attempts: Sequence[RolloutAttempt],
    *,
    k_target: int = 8,
    min_valid: int = 3,
) -> ModelQualificationStats:
    """Aggregate rollout draws for one model while strictly separating `void` from `0`."""
    valid = 0
    solved = 0
    void = 0
    turns_vals: list[float] = []
    tools_vals: list[float] = []
    tok_vals: list[float] = []
    truncated = 0

    for att in attempts:
        if _is_void_attempt(att):
            void += 1
            continue
        valid += 1
        if att.solved or (att.reward is not None and att.reward == 1.0):
            solved += 1
        if att.turns is not None:
            turns_vals.append(float(att.turns))
        if att.tool_calls is not None:
            tools_vals.append(float(att.tool_calls))
        if att.generated_tokens is not None:
            tok_vals.append(float(att.generated_tokens))
        if att.finish_reason == "length":
            truncated += 1

    band = compute_qualification_band(solved, valid, min_valid=min_valid)
    return ModelQualificationStats(
        model=model,
        k_target=k_target,
        scheduled=len(attempts),
        valid=valid,
        solved=solved,
        void=void,
        pass_rate=round(solved / valid, 4) if valid > 0 else None,
        band=band,
        mean_turns=round(sum(turns_vals) / len(turns_vals), 2) if turns_vals else None,
        mean_tool_calls=round(sum(tools_vals) / len(tools_vals), 2) if tools_vals else None,
        mean_tokens=round(sum(tok_vals) / len(tok_vals), 2) if tok_vals else None,
        truncation_rate=round(truncated / valid, 4) if valid > 0 else None,
    )


def assign_qwen4_qualification_tier(
    qwen4_band: QualificationBand | None,
    reference_band: QualificationBand | None = None,
) -> dict[str, Any]:
    """Map primary-model band (and optional stronger reference-model band) to routing tier and flags."""
    if reference_band is None:
        if qwen4_band is None:
            return {
                "qualification_tier": "incomplete_void",
                "training_admissible": False,
                "rl_informative": False,
                "route_to_evolve_inbox": False,
                "route_to_fn_triage": False,
            }
        if qwen4_band == "mixed":
            tier: QualificationTier = "qwen4_mixed"
            return {
                "qualification_tier": tier,
                "training_admissible": True,
                "rl_informative": True,
                "route_to_evolve_inbox": False,
                "route_to_fn_triage": False,
            }
        if qwen4_band == "all_pass":
            return {
                "qualification_tier": "saturated_easy",
                "training_admissible": False,
                "rl_informative": False,
                "route_to_evolve_inbox": True,
                "route_to_fn_triage": False,
            }
        return {
            "qualification_tier": "quarantine_unsolved",
            "training_admissible": False,
            "rl_informative": False,
            "route_to_evolve_inbox": False,
            "route_to_fn_triage": True,
        }

    # Dual-model routing (Primary x Reference frontier model)
    if qwen4_band is None or reference_band not in ("all_fail", "mixed", "all_pass"):
        return {
            "qualification_tier": "incomplete_void",
            "training_admissible": False,
            "rl_informative": False,
            "route_to_evolve_inbox": False,
            "route_to_fn_triage": False,
        }

    if qwen4_band == "mixed" and reference_band == "mixed":
        tier = "prime_both_mixed"
    elif qwen4_band == "mixed" and reference_band == "all_pass":
        tier = "qwen4_mixed_ref_solved"
    elif qwen4_band == "all_pass" and reference_band == "mixed":
        tier = "ref_mixed_qwen4_pass"
    elif qwen4_band == "all_fail" and reference_band in ("mixed", "all_pass"):
        tier = "frontier_ref_only"
    elif qwen4_band == "all_pass" and reference_band == "all_pass":
        tier = "saturated_easy"
    elif qwen4_band == "all_fail" and reference_band == "all_fail":
        tier = "quarantine_unsolved"
    else:
        tier = "qwen4_only_solved"

    return {
        "qualification_tier": tier,
        "training_admissible": tier != "quarantine_unsolved",
        "rl_informative": tier not in ("quarantine_unsolved", "saturated_easy"),
        "route_to_evolve_inbox": tier == "saturated_easy",
        "route_to_fn_triage": tier == "quarantine_unsolved",
    }


def _resolve_local_ws_path(ws_root: Path, raw_path: str) -> Path:
    cleaned = raw_path.strip()
    if cleaned.startswith("/workspace/"):
        cleaned = cleaned.removeprefix("/workspace/")
    elif cleaned == "/workspace":
        cleaned = "."
    p = (ws_root / cleaned).resolve()
    if not p.is_relative_to(ws_root.resolve()):
        raise ValueError(f"Tool path escapes /workspace: {raw_path!r}")
    return p


def _grade_local_workspace(
    bundle_dir: Path,
    agent_ws: Path,
    backend: LocalSubprocessBackend,
) -> tuple[int | None, int, int, str]:
    """Stage starter workspace + ONLY declared `[[artifacts]]` into a fresh verifier dir and run `tests/test.sh`."""
    ws_src = resolve_bundle_workspace_dir(bundle_dir)
    with tempfile.TemporaryDirectory(prefix="ts-q4-ver-") as ver_root_s:
        ver_root = Path(ver_root_s)
        ver_ws = ver_root / "workspace"
        ver_tests = ver_root / "tests"
        ver_logs = ver_root / "logs" / "verifier"
        ver_logs.mkdir(parents=True)
        stage_declared_artifacts(ws_src, agent_ws, ver_ws, bundle_dir)
        shutil.copytree(bundle_dir / "tests", ver_tests)
        for tf in ver_tests.rglob("*"):
            if tf.is_file() and tf.suffix in {".py", ".sh", ".json"}:
                txt = tf.read_text(encoding="utf-8", errors="ignore")
                patched = (
                    txt.replace("/workspace", ver_ws.as_posix())
                    .replace("/tests", ver_tests.as_posix())
                    .replace("/logs/verifier", ver_logs.as_posix())
                )
                tf.write_text(patched, encoding="utf-8", newline="\n")

        bash, env = local_shell_environment(ver_root, backend.python_executable)
        env_ver = {
            **env,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": os.pathsep.join((str(ver_ws), str(ver_tests))),
            "WORKSPACE": str(ver_ws),
        }
        proc = subprocess.run(
            [bash, (ver_tests / "test.sh").as_posix()],
            cwd=str(ver_ws),
            env=env_ver,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        rew_file = ver_logs / "reward.txt"
        raw_rew = rew_file.read_text(encoding="utf-8").strip() if rew_file.is_file() else ""
        actual = int(raw_rew) if raw_rew in {"0", "1"} else None
        junit_txt = (
            (ver_logs / "junit.xml").read_text(encoding="utf-8")
            if (ver_logs / "junit.xml").is_file()
            else ""
        )
        det_txt = (
            (ver_logs / "details.json").read_text(encoding="utf-8")
            if (ver_logs / "details.json").is_file()
            else ""
        )
        res_txt = (
            (ver_logs / "result.json").read_text(encoding="utf-8")
            if (ver_logs / "result.json").is_file()
            else ""
        )
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        exec_n, fail_n, _ = _parse_executed_and_failed_tests(junit_txt, det_txt, res_txt, combined)
        return actual, exec_n, fail_n, combined[-1200:]


def _execute_remote_read_file(sbx: Any, raw_path: str, max_chars: int) -> str:
    payload = json.dumps({"path": raw_path, "max_chars": max_chars})
    res = sbx.run(
        ["python3", "-c", _REMOTE_READ_FILE_PY],
        stdin=payload,
        cwd="/workspace",
        check=False,
        timeout=20.0,
    )
    if res.exit_code != 0:
        return f"read_file error (rc={res.exit_code}): {(res.stderr or res.stdout or '')[:500]}"
    return (res.stdout or "")[:max_chars]


def _execute_remote_write_file(sbx: Any, raw_path: str, content: str) -> str:
    payload = json.dumps({"path": raw_path, "content": content})
    res = sbx.run(
        ["python3", "-c", _REMOTE_WRITE_FILE_PY],
        stdin=payload,
        cwd="/workspace",
        check=False,
        timeout=20.0,
    )
    if res.exit_code != 0:
        return f"write_file error (rc={res.exit_code}): {(res.stderr or res.stdout or '')[:500]}"
    return (res.stdout or "").strip() or "Wrote file"


def _archive_solution_tar(
    solutions_store: Path, task_id: str, slot: int, raw_tar: bytes
) -> SolutionArtifact:
    with tempfile.TemporaryDirectory(prefix="ts-sol-arch-") as tmp_s:
        staged = Path(tmp_s) / f"{task_id}_slot{slot}.tar.gz"
        staged.write_bytes(raw_tar)
        return retain_submission(staged, solutions_store)


def run_qwen4_blind_rollout(
    bundle_dir: Path,
    *,
    slot: int,
    llm_client: RouterLLMClient,
    sandbox_backend: SandboxBackend,
    model: str = DEFAULT_QUALIFY_MODEL,
    stage: str = "qualify",
    max_turns: int = 25,
    max_tokens: int = DEFAULT_QWEN4_MAX_TOKENS,
    temperature: float = 0.7,
    context_window: int | None = None,
    token_counter: Callable[[list[dict[str, Any]]], int] | None = None,
    solutions_store: Path | None = None,
    trajectory: TrajectoryLogger | None = None,
) -> RolloutAttempt:
    """Run one blind agentic rollout in an isolated workspace and grade in a separate verifier.

    Transport, provider, sandbox, context-budget, or zero-executed-test failures ALWAYS return
    `status="void"` (`valid=False`, `reward=None`), never `0`.
    """
    t0 = time.perf_counter()
    bundle_dir = bundle_dir.resolve()
    task_id = bundle_dir.name
    instruction = (bundle_dir / "instruction.md").read_text(encoding="utf-8")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": BLIND_QWEN4_SYSTEM_PROMPT},
        {"role": "user", "content": instruction},
    ]

    turns = 0
    tool_calls_total = 0
    gen_tokens = 0
    last_finish: str | None = None

    def _fit_messages_for_turn(cur_msgs: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
        if context_window is None or token_counter is None:
            return cur_msgs
        if max_tokens >= context_window:
            return None

        async def _count_async(req: dict[str, Any]) -> int:
            res = token_counter(req)  # type: ignore[arg-type]
            if inspect.isawaitable(res):
                return int(await res)
            return int(res)

        budgeted = asyncio.run(
            fit_tool_observations(
                {"model": model, "messages": cur_msgs, "tools": AGENT_TOOLS},
                count_tokens=_count_async,
                context_window=context_window,
                generation_tokens=max_tokens,
            )
        )
        if not budgeted.fits:
            return None
        return list(budgeted.request["messages"])

    if isinstance(sandbox_backend, HFSandboxBackend):
        image = resolve_pinned_image(bundle_dir)
        if not image:
            return RolloutAttempt(
                task_id=task_id,
                slot=slot,
                stage=stage,  # type: ignore[arg-type]
                model=model,
                status="void",
                valid=False,
                error=f"No pinned image for {task_id}",
                elapsed_sec=round(time.perf_counter() - t0, 3),
            )
        toml_data = tomllib.loads((bundle_dir / "task.toml").read_text(encoding="utf-8"))
        raw_net = str(
            (toml_data.get("environment") or {}).get("network_mode") or "no-network"
        ).lower()
        net_policy: Any = "none" if raw_net in {"no-network", "none"} else {"allow": ["127.0.0.1"]}
        artifacts_cfg = toml_data.get("artifacts") or [{"source": "/workspace"}]
        artifact_sources = [
            str(a.get("source") or "/workspace") for a in artifacts_cfg if isinstance(a, dict)
        ]

        collected_tars: list[tuple[str, str, bytes]] = []
        with sandbox_backend.semaphore:
            sbx_a = None
            try:
                sbx_a = sandbox_backend._create_sandbox_with_retry(
                    image, net_policy, f"{task_id[:20]}-q-s{slot}"
                )
                _, git_ok = sandbox_backend._stage_workspace(sbx_a, bundle_dir, toml_data)
                if not git_ok:
                    raise RuntimeError("Failed to stage clean workspace for rollout")

                for _turn in range(max_turns):
                    fitted = _fit_messages_for_turn(messages)
                    if fitted is None:
                        return RolloutAttempt(
                            task_id=task_id,
                            slot=slot,
                            stage=stage,  # type: ignore[arg-type]
                            model=model,
                            status="void",
                            valid=False,
                            turns=turns,
                            tool_calls=tool_calls_total,
                            generated_tokens=gen_tokens,
                            finish_reason=last_finish,
                            error="context_budget_exceeded",
                            elapsed_sec=round(time.perf_counter() - t0, 3),
                        )
                    turns += 1
                    resp = llm_client.complete_turn(
                        model=model,
                        messages=fitted,
                        tools=AGENT_TOOLS,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        trajectory=trajectory,
                        stage_label=f"qualify_{stage}_turn",
                    )
                    last_finish = resp.get("finish_reason")
                    usage = resp.get("usage") or {}
                    gen_tokens += int(usage.get("completion_tokens") or 0)
                    msg_out = resp["message"]
                    messages.append(msg_out)
                    tcalls = resp.get("tool_calls") or []
                    if not tcalls:
                        break
                    for tc in tcalls:
                        tool_calls_total += 1
                        fn = tc.get("function") or {}
                        tname = str(fn.get("name") or "")
                        raw_args = fn.get("arguments") or "{}"
                        try:
                            args_d = (
                                json.loads(raw_args)
                                if isinstance(raw_args, str)
                                else dict(raw_args)
                            )
                        except Exception:
                            args_d = {}
                        if tname == "bash":
                            cmd = str(args_d.get("command") or "")
                            res = sbx_a.run(
                                cmd, shell=True, cwd="/workspace", check=False, timeout=90.0
                            )
                            obs = f"exit_code={res.exit_code}\n{(res.stdout or '')[:6000]}\n{(res.stderr or '')[:2000]}"
                        elif tname == "read_file":
                            obs = _execute_remote_read_file(
                                sbx_a,
                                str(args_d.get("path") or ""),
                                int(args_d.get("max_chars") or 12000),
                            )
                        elif tname == "write_file":
                            obs = _execute_remote_write_file(
                                sbx_a,
                                str(args_d.get("path") or ""),
                                str(args_d.get("content") or ""),
                            )
                        else:
                            obs = f"Unsupported tool: {tname}"
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.get("id", f"call_{tool_calls_total}"),
                                "content": obs[:8000],
                            }
                        )

                dot_excl = " ".join(f"--exclude={shlex.quote(d)}" for d in _HARNESS_DOTDIRS)
                for src_path in artifact_sources:
                    q_src = shlex.quote(src_path)
                    pack_cmd = (
                        f"if [ -d {q_src} ]; then "
                        f"echo DIR; tar -C {q_src} --exclude='__pycache__' --exclude='*.pyc' --exclude='.pytest_cache' --exclude='.git' {dot_excl} -czf - . | base64 | tr -d '\\n'; "
                        f"elif [ -f {q_src} ]; then "
                        f"echo FILE; tar -C $(dirname {q_src}) -czf - $(basename {q_src}) | base64 | tr -d '\\n'; "
                        f"fi"
                    )
                    pack_res = sbx_a.run(pack_cmd, shell=True, check=False, timeout=60.0)
                    if pack_res.exit_code == 0 and (pack_res.stdout or "").strip():
                        out_lines = pack_res.stdout.strip().splitlines()
                        if len(out_lines) >= 2 and out_lines[0] in ("DIR", "FILE"):
                            collected_tars.append(
                                (src_path, out_lines[0], base64.b64decode("".join(out_lines[1:])))
                            )
            except Exception as exc:
                return RolloutAttempt(
                    task_id=task_id,
                    slot=slot,
                    stage=stage,  # type: ignore[arg-type]
                    model=model,
                    status="void",
                    valid=False,
                    turns=turns,
                    tool_calls=tool_calls_total,
                    generated_tokens=gen_tokens,
                    finish_reason=last_finish,
                    error=f"Agent sandbox/provider error: {type(exc).__name__}: {exc}",
                    elapsed_sec=round(time.perf_counter() - t0, 3),
                )
            finally:
                sandbox_backend._delete_sandbox_safely(sbx_a)

        # Separate Verifier Sandbox
        with sandbox_backend.semaphore:
            sbx_v = None
            try:
                sbx_v = sandbox_backend._create_sandbox_with_retry(
                    image, net_policy, f"{task_id[:20]}-q-v{slot}"
                )
                sandbox_backend._stage_workspace(sbx_v, bundle_dir, toml_data)
                for src_path, src_kind, raw_bytes in collected_tars:
                    q_src = shlex.quote(src_path)
                    if src_kind == "FILE":
                        parent_dir_remote = str(Path(src_path).parent)
                        sbx_v.run(
                            f"rm -rf {q_src} && mkdir -p {shlex.quote(parent_dir_remote)}",
                            shell=True,
                            check=False,
                            timeout=20.0,
                        )
                        sandbox_backend._upload_b64_tar(sbx_v, raw_bytes, parent_dir_remote)
                    else:
                        sbx_v.run(
                            f"rm -rf {q_src} && mkdir -p {q_src}",
                            shell=True,
                            check=False,
                            timeout=20.0,
                        )
                        sandbox_backend._upload_b64_tar(sbx_v, raw_bytes, src_path)

                has_pytest = sbx_v.run(
                    "python3 -I -c 'import pytest'", shell=True, check=False, timeout=15.0
                )
                if has_pytest.exit_code != 0 and not (bundle_dir / VENDORED_PYTEST_REL).is_file():
                    sp = sbx_v.run(
                        'python3 -I -c \'import os, sys; ps=[p for p in sys.path if p.endswith(("site-packages","dist-packages")) and os.path.isdir(p)]; print(ps[0] if ps else "/workspace")\'',
                        shell=True,
                        check=False,
                        timeout=15.0,
                    )
                    target_sp = (sp.stdout or "/workspace").strip().splitlines()[-1]
                    sandbox_backend._write_remote_file(
                        sbx_v, f"{target_sp}/pytest.py", _STDLIB_PYTEST_SHIM, mode="644"
                    )

                sandbox_backend._upload_b64_tar(sbx_v, _pack_tar_gz(bundle_dir / "tests"), "/tests")
                sbx_v.run(
                    "chmod +x /tests/test.sh && mkdir -p /logs/verifier",
                    shell=True,
                    check=False,
                    timeout=15.0,
                )
                ver_exec = sbx_v.run(
                    "bash /tests/test.sh", shell=True, cwd="/workspace", check=False, timeout=180.0
                )
                rew_res = sbx_v.run(
                    "cat /logs/verifier/reward.txt", shell=True, check=False, timeout=15.0
                )
                raw_rew = (rew_res.stdout or "").strip() if rew_res.exit_code == 0 else ""
                actual = int(raw_rew) if raw_rew in {"0", "1"} else None
                art_out = sbx_v.run(
                    "python3 -c 'import json, pathlib; d={}; "
                    '[d.__setitem__(n, pathlib.Path("/logs/verifier/"+n).read_text(errors="ignore")[:32000]) '
                    'for n in ("junit.xml","results.xml","details.json","result.json") '
                    'if pathlib.Path("/logs/verifier/"+n).is_file()]; print(json.dumps(d))\'',
                    shell=True,
                    check=False,
                    timeout=20.0,
                )
                art_map = (
                    json.loads(art_out.stdout.strip().splitlines()[-1])
                    if art_out.exit_code == 0 and (art_out.stdout or "").strip()
                    else {}
                )
                exec_n, _, _ = _parse_executed_and_failed_tests(
                    art_map.get("junit.xml") or art_map.get("results.xml", ""),
                    art_map.get("details.json", ""),
                    art_map.get("result.json", ""),
                    (ver_exec.stdout or "") + "\n" + (ver_exec.stderr or ""),
                )
            except Exception as exc:
                return RolloutAttempt(
                    task_id=task_id,
                    slot=slot,
                    stage=stage,  # type: ignore[arg-type]
                    model=model,
                    status="void",
                    valid=False,
                    turns=turns,
                    tool_calls=tool_calls_total,
                    generated_tokens=gen_tokens,
                    finish_reason=last_finish,
                    error=f"Verifier sandbox error: {type(exc).__name__}: {exc}",
                    elapsed_sec=round(time.perf_counter() - t0, 3),
                )
            finally:
                sandbox_backend._delete_sandbox_safely(sbx_v)

        if actual is None or exec_n == 0:
            return RolloutAttempt(
                task_id=task_id,
                slot=slot,
                stage=stage,  # type: ignore[arg-type]
                model=model,
                status="void",
                valid=False,
                executed_tests=exec_n,
                turns=turns,
                tool_calls=tool_calls_total,
                generated_tokens=gen_tokens,
                finish_reason=last_finish,
                error=f"Verifier infra failure (actual_reward={actual}, executed_tests={exec_n})",
                elapsed_sec=round(time.perf_counter() - t0, 3),
            )
        sol_artifact: SolutionArtifact | None = None
        if actual == 1 and solutions_store is not None and collected_tars:
            sol_artifact = _archive_solution_tar(
                solutions_store, task_id, slot, collected_tars[0][2]
            )
        return RolloutAttempt(
            task_id=task_id,
            slot=slot,
            stage=stage,  # type: ignore[arg-type]
            model=model,
            status="completed",
            verified_grade=actual,
            executed_tests=exec_n,
            solution=sol_artifact,
            turns=turns,
            tool_calls=tool_calls_total,
            generated_tokens=gen_tokens,
            finish_reason=last_finish,
            elapsed_sec=round(time.perf_counter() - t0, 3),
        )

    # LocalSubprocessBackend execution path (for fast local testing and synthetic qualification)
    local_backend = (
        sandbox_backend
        if isinstance(sandbox_backend, LocalSubprocessBackend)
        else LocalSubprocessBackend()
    )
    ws_src = resolve_bundle_workspace_dir(bundle_dir)
    with tempfile.TemporaryDirectory(prefix=f"ts-q-agent-s{slot}-") as agent_root_s:
        agent_root = Path(agent_root_s)
        agent_ws = agent_root / "workspace"
        agent_ws.mkdir(parents=True)
        if ws_src.is_dir():
            for item in ws_src.iterdir():
                if item.name == "Dockerfile":
                    continue
                dest = agent_ws / item.name
                if item.is_dir():
                    shutil.copytree(item, dest)
                else:
                    shutil.copy2(item, dest)

        bash, env = local_shell_environment(agent_root, local_backend.python_executable)
        env_agent = {
            **env,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(agent_ws),
            "WORKSPACE": str(agent_ws),
        }

        try:
            for _turn in range(max_turns):
                fitted = _fit_messages_for_turn(messages)
                if fitted is None:
                    return RolloutAttempt(
                        task_id=task_id,
                        slot=slot,
                        stage=stage,  # type: ignore[arg-type]
                        model=model,
                        status="void",
                        valid=False,
                        turns=turns,
                        tool_calls=tool_calls_total,
                        generated_tokens=gen_tokens,
                        finish_reason=last_finish,
                        error="context_budget_exceeded",
                        elapsed_sec=round(time.perf_counter() - t0, 3),
                    )
                turns += 1
                resp = llm_client.complete_turn(
                    model=model,
                    messages=fitted,
                    tools=AGENT_TOOLS,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    trajectory=trajectory,
                    stage_label=f"qualify_{stage}_turn",
                )
                last_finish = resp.get("finish_reason")
                usage = resp.get("usage") or {}
                gen_tokens += int(usage.get("completion_tokens") or 0)
                msg_out = resp["message"]
                messages.append(msg_out)
                tcalls = resp.get("tool_calls") or []
                if not tcalls:
                    break
                for tc in tcalls:
                    tool_calls_total += 1
                    fn = tc.get("function") or {}
                    tname = str(fn.get("name") or "")
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        args_d = (
                            json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                        )
                    except Exception:
                        args_d = {}
                    if tname == "bash":
                        cmd = str(args_d.get("command") or "").replace(
                            "/workspace", agent_ws.as_posix()
                        )
                        proc = subprocess.run(
                            [bash, "-c", cmd],
                            cwd=str(agent_ws),
                            env=env_agent,
                            capture_output=True,
                            text=True,
                            timeout=60,
                            check=False,
                        )
                        obs = f"exit_code={proc.returncode}\n{(proc.stdout or '')[:6000]}\n{(proc.stderr or '')[:2000]}"
                    elif tname == "read_file":
                        try:
                            target = _resolve_local_ws_path(agent_ws, str(args_d.get("path") or ""))
                            mc = int(args_d.get("max_chars") or 12000)
                            obs = target.read_text(encoding="utf-8", errors="replace")[:mc]
                        except Exception as exc:
                            obs = f"read_file error: {exc}"
                    elif tname == "write_file":
                        try:
                            target = _resolve_local_ws_path(agent_ws, str(args_d.get("path") or ""))
                            target.parent.mkdir(parents=True, exist_ok=True)
                            target.write_text(str(args_d.get("content") or ""), encoding="utf-8")
                            obs = f"Wrote {target.relative_to(agent_ws).as_posix()}"
                        except Exception as exc:
                            obs = f"write_file error: {exc}"
                    else:
                        obs = f"Unsupported tool: {tname}"
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id", f"call_{tool_calls_total}"),
                            "content": obs[:8000],
                        }
                    )
        except Exception as exc:
            return RolloutAttempt(
                task_id=task_id,
                slot=slot,
                stage=stage,  # type: ignore[arg-type]
                model=model,
                status="void",
                valid=False,
                turns=turns,
                tool_calls=tool_calls_total,
                generated_tokens=gen_tokens,
                finish_reason=last_finish,
                error=f"Rollout error: {type(exc).__name__}: {exc}",
                elapsed_sec=round(time.perf_counter() - t0, 3),
            )

        actual, exec_n, _, diag = _grade_local_workspace(bundle_dir, agent_ws, local_backend)
        if actual is None or exec_n == 0:
            return RolloutAttempt(
                task_id=task_id,
                slot=slot,
                stage=stage,  # type: ignore[arg-type]
                model=model,
                status="void",
                valid=False,
                executed_tests=exec_n,
                turns=turns,
                tool_calls=tool_calls_total,
                generated_tokens=gen_tokens,
                finish_reason=last_finish,
                error=f"Verifier infra failure (actual={actual}, executed_tests={exec_n}): {diag[:300]}",
                elapsed_sec=round(time.perf_counter() - t0, 3),
            )
        sol_artifact = None
        if actual == 1 and solutions_store is not None:
            sol_artifact = _archive_solution_tar(
                solutions_store, task_id, slot, _pack_tar_gz(agent_ws)
            )
        return RolloutAttempt(
            task_id=task_id,
            slot=slot,
            stage=stage,  # type: ignore[arg-type]
            model=model,
            status="completed",
            verified_grade=actual,
            executed_tests=exec_n,
            solution=sol_artifact,
            turns=turns,
            tool_calls=tool_calls_total,
            generated_tokens=gen_tokens,
            finish_reason=last_finish,
            elapsed_sec=round(time.perf_counter() - t0, 3),
        )


def run_qwen4_anti_triviality_screen(
    bundle_dir: Path,
    *,
    rollout_fn: Callable[[Path, int], RolloutAttempt] | None = None,
    llm_client: RouterLLMClient | None = None,
    sandbox_backend: SandboxBackend | None = None,
    model: str = DEFAULT_QUALIFY_MODEL,
    k_screen: int = 1,
    max_void_retries: int = 1,
    max_turns: int = 25,
    max_tokens: int = DEFAULT_QWEN4_MAX_TOKENS,
    temperature: float = 0.0,
    max_parallel: int = 1,
    trajectory: TrajectoryLogger | None = None,
) -> AntiTrivialityReceipt:
    """Screen a gated bundle blind to detect trivial saturation.

    The defaults give a fast greedy screen (`K=1`, `temperature=0.0`). A screen only predicts the
    full qualification when it uses the same model, turn budget and temperature. To match a
    sampled K-draw qualifier, raise `k_screen`, set `temperature` to the qualifier's value, and
    run the draws together with `max_parallel`. With `k_screen > 1` the bundle counts as hard
    when at least one valid draw fails.
    """
    if rollout_fn is None:
        if llm_client is None or sandbox_backend is None:
            raise ValueError(
                "Provide either `rollout_fn` or both `llm_client` and `sandbox_backend`"
            )

        def _default_rollout(bdir: Path, slot_idx: int) -> RolloutAttempt:
            return run_qwen4_blind_rollout(
                bdir,
                slot=slot_idx,
                llm_client=llm_client,
                sandbox_backend=sandbox_backend,
                model=model,
                stage="anti_triviality",
                max_turns=max_turns,
                max_tokens=max_tokens,
                temperature=temperature,
                trajectory=trajectory,
            )

        rollout_fn = _default_rollout

    attempts: list[RolloutAttempt] = []
    valid = 0
    solved = 0
    void = 0
    next_slot = 0
    max_draws = k_screen + max_void_retries

    def _run_wave(slots: list[int]) -> list[RolloutAttempt]:
        if max_parallel <= 1 or len(slots) == 1:
            return [rollout_fn(bundle_dir, slot_idx) for slot_idx in slots]
        with ThreadPoolExecutor(max_workers=min(max_parallel, len(slots))) as pool:
            return list(pool.map(lambda slot_idx: rollout_fn(bundle_dir, slot_idx), slots))

    # Each wave draws the valid attempts still missing, so the number of draws is the same
    # whether they run one at a time or together.
    while valid < k_screen and next_slot < max_draws:
        wave = list(range(next_slot, min(next_slot + k_screen - valid, max_draws)))
        next_slot = wave[-1] + 1
        for att in _run_wave(wave):
            attempts.append(att)
            if _is_void_attempt(att):
                void += 1
            else:
                valid += 1
                if att.solved or (att.reward is not None and att.reward == 1.0):
                    solved += 1

    turn_vals = [
        float(a.turns) for a in attempts if not _is_void_attempt(a) and a.turns is not None
    ]
    mean_turns = round(sum(turn_vals) / len(turn_vals), 2) if turn_vals else None
    if valid == 0:
        return AntiTrivialityReceipt(
            model=model,
            status="void",
            k_screen=k_screen,
            valid=0,
            solved=0,
            void=void,
            turns_used=None,
            hard_verified=False,
            summary="All anti-triviality draws returned void.",
        )

    hard_verified = solved < valid if k_screen > 1 else (solved == 0)
    summary = f"Anti-triviality screen ({model}): {solved}/{valid} solved (void={void}, mean_turns={mean_turns})."
    return AntiTrivialityReceipt(
        model=model,
        status="completed",
        k_screen=k_screen,
        valid=valid,
        solved=solved,
        void=void,
        turns_used=mean_turns,
        hard_verified=hard_verified,
        summary=summary,
    )


def _parse_binary_score(score: Any) -> int | None:
    """Return `0` or `1` only for exact binary numeric scores (rejecting booleans, `-1`, or floats)."""
    if score is None or isinstance(score, bool):
        return None
    try:
        val = float(score)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val not in (0.0, 1.0):
        return None
    return int(val)


def load_qwen4_attempts_jsonl(
    path: Path,
    *,
    default_model: str = DEFAULT_QUALIFY_MODEL,
    strict_bound: bool = False,
) -> dict[str, list[RolloutAttempt]]:
    """Load `RolloutAttempt` or generic cluster draw JSONL rows grouped by `task_id`.

    Enforces:
      - Duplicate `(task_id, slot)` rows raise `ValueError`.
      - Non-binary scores (including pytest crash sentinel `-1`) map to `status="void"`.
      - `executed_tests == 0` always maps to `status="void"`.
      - Explicit agent timeouts with a verified binary score preserve the grade with `trace_valid=False`
        (unless `strict_bound=True` and `executed_tests` is missing/zero).
    """
    by_task: dict[str, list[RolloutAttempt]] = {}
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return by_task
    raw_items: list[dict[str, Any]] = (
        json.loads(raw_text)
        if raw_text.startswith("[")
        else [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    )
    for raw in raw_items:
        if "slot" in raw and ("valid" in raw or "verified_grade" in raw or "status" in raw):
            if "model" not in raw or not raw["model"]:
                raw = {**raw, "model": default_model}
            # Coerce non-binary numeric reward (e.g. `-1` crash sentinel) on raw dict into `void`
            if (
                raw.get("verified_grade") is None
                and "reward" in raw
                and raw["reward"] is not None
                and _parse_binary_score(raw["reward"]) is None
            ):
                raw = {
                    **raw,
                    "status": "void",
                    "valid": False,
                    "solved": False,
                    "reward": None,
                    "error": raw.get("error") or f"non_binary_reward:{raw['reward']!r}",
                }
            att = RolloutAttempt.model_validate(raw)
        else:
            task_id = str(raw.get("task_id") or raw.get("task_name") or raw.get("task") or "")
            slot = int(raw.get("draw", raw.get("slot", 0)))
            ok_flag = raw.get("ok") if "ok" in raw else raw.get("result_ok")
            raw_status = str(raw.get("status") or raw.get("kind") or "")
            score = raw.get("score", raw.get("reward"))
            err = raw.get("error")
            exc_type = str(raw.get("exception_type") or "")
            exec_tests = raw.get("executed_tests")
            err_str = str(err or "")
            has_bound_roles = (
                isinstance(raw.get("role_receipts"), list)
                and len(raw["role_receipts"]) == 3
                and isinstance(raw.get("trace_evidence"), dict)
            )

            binary_grade = _parse_binary_score(score)
            is_explicit_agent_timeout = (
                exc_type in _AGENT_TIMEOUT_EXCEPTION_TYPES
                or "agent execution timed out" in err_str.lower()
            )
            exec_ok = (
                (has_bound_roles or (exec_tests is not None and exec_tests >= 1))
                if strict_bound
                else (exec_tests != 0)
            )
            is_agent_timeout_with_grade = (
                binary_grade is not None
                and raw_status != "void"
                and exec_ok
                and is_explicit_agent_timeout
            )
            is_void = (
                raw_status == "void"
                or binary_grade is None
                or (exec_tests == 0)
                or (strict_bound and not exec_ok)
                or (not is_agent_timeout_with_grade and (ok_flag is False or bool(err)))
            )
            if is_void:
                att = RolloutAttempt(
                    task_id=task_id,
                    slot=slot,
                    stage="qualify",
                    model=str(raw.get("model") or default_model),
                    status="void",
                    valid=False,
                    executed_tests=exec_tests,
                    turns=raw.get("turns", raw.get("model_calls")),
                    tool_calls=raw.get("tool_calls"),
                    generated_tokens=raw.get("generated_tokens", raw.get("output_tokens")),
                    finish_reason=raw.get("finish_reason"),
                    error=str(err or raw_status or f"invalid_or_void_score:{score!r}"),
                    elapsed_sec=float(raw.get("elapsed_sec") or 0.0),
                )
            else:
                assert binary_grade is not None
                att = RolloutAttempt(
                    task_id=task_id,
                    slot=slot,
                    stage="qualify",
                    model=str(
                        raw.get("model")
                        or (raw.get("identity") or {}).get("model_id")
                        or default_model
                    ),
                    status="completed",
                    verified_grade=binary_grade,
                    executed_tests=exec_tests,
                    trial_name=raw.get("trial_name"),
                    result_task_name=raw.get("result_task_name"),
                    trace_valid=False if is_agent_timeout_with_grade else None,
                    trace_error=err_str if is_agent_timeout_with_grade else None,
                    turns=raw.get("turns", raw.get("model_calls")),
                    tool_calls=raw.get("tool_calls"),
                    generated_tokens=raw.get("generated_tokens", raw.get("output_tokens")),
                    finish_reason=raw.get("finish_reason"),
                    elapsed_sec=float(raw.get("elapsed_sec") or 0.0),
                )
        by_task.setdefault(att.task_id, []).append(att)

    # Reject duplicate (task_id, slot) entries using calibrate.index_rollout_slots
    for tid, attempts in by_task.items():
        index_rollout_slots(tid, attempts)
    return by_task


def qualify_tasks_qwen4(
    task_ids: Sequence[str],
    qwen4_rollout_fn: Callable[[str, int, str], RolloutAttempt | None],
    *,
    qwen4_model: str = DEFAULT_QUALIFY_MODEL,
    reference_rollout_fn: Callable[[str, int, str], RolloutAttempt | None] | None = None,
    reference_model: str | None = None,
    k_screen: int = 4,
    k_full: int = 8,
    min_valid: int = 3,
    max_void_retries: int = 2,
    expand_borderline: bool = True,
    k_reference: int = 4,
    metadata_by_task: dict[str, dict[str, Any]] | None = None,
    event_writer: PipectlEventWriter | None = None,
    stage_prefix: str = "qualify",
) -> tuple[QualificationSummary, dict[str, list[RolloutAttempt]]]:
    """Run primary-model sequential qualification with strict `void` handling and `evolve_inbox` routing."""
    if k_screen < 1 or k_full < k_screen:
        raise ValueError(
            f"Require 1 <= k_screen <= k_full, got k_screen={k_screen}, k_full={k_full}"
        )
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("Duplicate qualification task IDs")

    meta_map = metadata_by_task or {}
    qwen4_attempts: dict[str, list[RolloutAttempt]] = {tid: [] for tid in task_ids}
    records: list[QualificationRecord] = []

    if event_writer is not None:
        event_writer.stage_started("rollouts", f"{stage_prefix}/screen", total=len(task_ids))

    for idx, tid in enumerate(task_ids, 1):
        atts: list[RolloutAttempt] = []
        next_slot = 0
        valid_so_far = 0
        while valid_so_far < k_screen and next_slot < k_screen + max_void_retries:
            att = qwen4_rollout_fn(tid, next_slot, "qualify")
            next_slot += 1
            if att is None:
                continue
            atts.append(att)
            if not _is_void_attempt(att):
                valid_so_far += 1

        stats_s1 = summarize_model_draws(qwen4_model, atts, k_target=k_screen, min_valid=min_valid)

        expanded = False
        if expand_borderline and k_full > k_screen and stats_s1.valid >= min(min_valid, k_screen):
            should_expand = (0 < stats_s1.solved < stats_s1.valid) or (
                k_screen <= 2 and stats_s1.solved < stats_s1.valid
            )
            if should_expand:
                expanded = True
                target_valid = k_full
                max_total_slots = k_full + max_void_retries
                while valid_so_far < target_valid and next_slot < max_total_slots:
                    att = qwen4_rollout_fn(tid, next_slot, "k8")
                    next_slot += 1
                    if att is None:
                        continue
                    atts.append(att)
                    if not _is_void_attempt(att):
                        valid_so_far += 1

        qwen4_attempts[tid] = atts
        q4_stats = summarize_model_draws(
            qwen4_model,
            atts,
            k_target=k_full if expanded else k_screen,
            min_valid=min_valid,
        )

        ref_stats: ModelQualificationStats | None = None
        if reference_rollout_fn is not None:
            ref_atts: list[RolloutAttempt] = []
            ref_slot = 0
            ref_valid = 0
            while ref_valid < k_reference and ref_slot < k_reference + max_void_retries:
                ratt = reference_rollout_fn(tid, ref_slot, "qualify")
                ref_slot += 1
                if ratt is None:
                    continue
                ref_atts.append(ratt)
                if not _is_void_attempt(ratt):
                    ref_valid += 1
            ref_stats = summarize_model_draws(
                reference_model or DEFAULT_REFERENCE_MODEL,
                ref_atts,
                k_target=k_reference,
                min_valid=min_valid,
            )

        routing = assign_qwen4_qualification_tier(
            q4_stats.band,
            ref_stats.band if ref_stats is not None else None,
        )
        tmeta = meta_map.get(tid) or {}
        profile_val = tmeta.get("interaction_profile")
        profile: InteractionProfile | None = (
            profile_val if isinstance(profile_val, str) and profile_val else None  # type: ignore[assignment]
        )
        records.append(
            QualificationRecord(
                task_id=tid,
                parent_id=tmeta.get("parent_id"),
                split_group_id=str(tmeta.get("split_group_id") or ""),
                bundle_sha256=tmeta.get("bundle_sha256"),
                pool=str(tmeta.get("pool") or ""),
                interaction_profile=profile,
                qwen4=q4_stats,
                reference=ref_stats,
                qualification_tier=routing["qualification_tier"],
                training_admissible=routing["training_admissible"],
                rl_informative=routing["rl_informative"],
                route_to_evolve_inbox=routing["route_to_evolve_inbox"],
                route_to_fn_triage=routing["route_to_fn_triage"],
                expanded_to_k_full=expanded,
            )
        )
        if event_writer is not None:
            event_writer.stage_progress(
                "rollouts", f"{stage_prefix}/screen", done=idx, total=len(task_ids)
            )

    tier_counts: dict[str, int] = {}
    for rec in records:
        tier_counts[rec.qualification_tier] = tier_counts.get(rec.qualification_tier, 0) + 1

    evolve_ids = [r.task_id for r in records if r.route_to_evolve_inbox]
    triage_ids = [r.task_id for r in records if r.route_to_fn_triage]
    summary = QualificationSummary(
        primary_model=qwen4_model,
        reference_model=(reference_model or DEFAULT_REFERENCE_MODEL)
        if reference_rollout_fn
        else None,
        total_tasks=len(records),
        rl_informative_count=sum(1 for r in records if r.rl_informative),
        training_admissible_count=sum(1 for r in records if r.training_admissible),
        saturated_easy_count=len(evolve_ids),
        quarantine_unsolved_count=len(triage_ids),
        incomplete_void_count=sum(1 for r in records if r.qualification_tier == "incomplete_void"),
        tier_counts=tier_counts,
        evolve_inbox_task_ids=evolve_ids,
        fn_triage_task_ids=triage_ids,
        records=records,
    )

    if event_writer is not None:
        event_writer.stage_finished(
            "rollouts", f"{stage_prefix}/screen", done=len(records), total=len(records)
        )

    return summary, qwen4_attempts


def write_evolve_inbox(
    path: Path,
    summary: QualificationSummary,
    *,
    bundle_paths_by_task: dict[str, str] | None = None,
    sibling_candidates: Sequence[SiblingCandidate] | None = None,
    max_cosine_similarity: float = 0.85,
) -> int:
    """Write `saturated_easy` tasks to `evolve_inbox.jsonl` (optionally ordered via `DeitaFiltering`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    bpaths = bundle_paths_by_task or {}
    saturated = [rec for rec in summary.records if rec.route_to_evolve_inbox]

    if sibling_candidates and saturated:
        sat_ids = {r.task_id for r in saturated}
        matching_sibs = [s for s in sibling_candidates if s.candidate_id in sat_ids]
        if matching_sibs:
            ranked = DeitaFiltering(max_cosine_similarity=max_cosine_similarity).rank_and_filter(
                matching_sibs
            )
            order = {
                r.candidate_id: (0 if r.selected_after_diversity else 1, idx)
                for idx, r in enumerate(ranked)
            }
            saturated.sort(key=lambda r: (order.get(r.task_id, (2, len(order))), r.task_id))

    lines: list[str] = []
    for rec in saturated:
        row = {
            "task_id": rec.task_id,
            "parent_id": rec.parent_id or rec.task_id,
            "split_group_id": rec.split_group_id,
            "bundle_sha256": rec.bundle_sha256,
            "bundle_path": bpaths.get(rec.task_id),
            "pool": rec.pool,
            "interaction_profile": rec.interaction_profile,
            "model": rec.qwen4.model,
            "pass_rate": rec.qwen4.pass_rate,
            "solved": rec.qwen4.solved,
            "valid": rec.qwen4.valid,
            "reason": "saturated_easy",
        }
        lines.append(json.dumps(row))
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


# ---------------------------------------------------------------------------
# Strict Cryptographic Bound Qualification & Matrix Verification
# ---------------------------------------------------------------------------


def build_execution_identity(
    *,
    run_prefix: str,
    model_id: str,
    model_revision: str,
    openenv_revision: str,
    manifest_sha256: str,
    bundle_sha256: str,
    protocol_spec: Mapping[str, Any] | None = None,
    protocol_sha256: str | None = None,
) -> ExecutionIdentity:
    """Build and validate a cryptographic `ExecutionIdentity`."""
    if protocol_sha256 is None:
        if protocol_spec is None:
            raise ValueError("Provide either `protocol_spec` or `protocol_sha256`")
        protocol_sha256 = hashlib.sha256(
            json.dumps(protocol_spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
    return ExecutionIdentity(
        run_prefix=run_prefix,
        model_id=model_id,
        model_revision=model_revision,
        openenv_revision=openenv_revision,
        manifest_sha256=manifest_sha256,
        bundle_sha256=bundle_sha256,
        protocol_sha256=protocol_sha256,
    )


def _validate_completion_turns(turns: Any) -> None:
    if not isinstance(turns, list) or not turns:
        raise ValueError("Missing completion-token trace")
    for tokens in turns:
        if not isinstance(tokens, list) or any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError("Malformed completion-token trace")
    if not any(turns):
        raise ValueError("Empty completion-token trace")


def capture_trace_evidence(trace: Any) -> TraceEvidence:
    """Digest completion token IDs across turns into a verified `TraceEvidence` record."""
    raw_turns = getattr(trace, "turns", trace)
    turns = [list(getattr(turn, "completion_token_ids", turn)) for turn in raw_turns]
    _validate_completion_turns(turns)
    raw = json.dumps(turns, separators=(",", ":")).encode("utf-8")
    return TraceEvidence(
        sha256=hashlib.sha256(raw).hexdigest(),
        model_calls=len(turns),
        generated_tokens=sum(len(t) for t in turns),
    )


def _validate_identity_mapping(identity: ExecutionIdentity | Mapping[str, Any]) -> dict[str, Any]:
    id_dict = identity.model_dump() if isinstance(identity, ExecutionIdentity) else dict(identity)
    if not isinstance(id_dict.get("run_prefix"), str) or not id_dict["run_prefix"].strip():
        raise ValueError("Missing versioned run_prefix")
    if not isinstance(id_dict.get("model_id"), str) or not id_dict["model_id"].strip():
        raise ValueError("Missing model_id")
    for key in ("manifest_sha256", "bundle_sha256", "protocol_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", str(id_dict.get(key, ""))):
            raise ValueError(f"Expected 64-hex immutable {key}")
    for key in ("model_revision", "openenv_revision"):
        if not re.fullmatch(r"[0-9a-f]{40}", str(id_dict.get(key, ""))):
            raise ValueError(f"Expected 40-hex immutable {key}")
    return id_dict


def load_verified_execution_manifest(
    run_dir: Path,
    identity: ExecutionIdentity | Mapping[str, Any],
    *,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Load and cryptographically verify `wave_bundle.tar.gz` and/or `execution_manifest.json`."""
    id_dict = _validate_identity_mapping(identity)
    bundle_path = run_dir / "wave_bundle.tar.gz"
    exec_mf_path = manifest_path or (run_dir / "execution_manifest.json")
    mf_bytes: bytes | None = None

    if bundle_path.is_file():
        with bundle_path.open("rb") as fh:
            b_sha = hashlib.file_digest(fh, "sha256").hexdigest()
        if b_sha != id_dict["bundle_sha256"]:
            raise ValueError(
                f"Execution bundle SHA256 mismatch in {run_dir}: {b_sha} != {id_dict['bundle_sha256']}"
            )
        with tarfile.open(bundle_path, "r:gz") as tf:
            members = [m for m in tf.getmembers() if m.name == "manifest.json"]
            if len(members) != 1 or not members[0].isfile():
                raise ValueError(f"Expected single regular manifest.json in {bundle_path}")
            extracted = tf.extractfile(members[0])
            if extracted is None:
                raise ValueError(f"Unreadable manifest.json in {bundle_path}")
            mf_bytes = extracted.read()

    if exec_mf_path.is_file():
        disk_bytes = exec_mf_path.read_bytes()
        if mf_bytes is not None and disk_bytes != mf_bytes:
            raise ValueError(
                f"execution_manifest.json differs from wave_bundle.tar.gz manifest.json in {run_dir}"
            )
        mf_bytes = disk_bytes

    if mf_bytes is None:
        raise ValueError(f"Missing wave_bundle.tar.gz or execution_manifest.json in {run_dir}")

    if hashlib.sha256(mf_bytes).hexdigest() != id_dict["manifest_sha256"]:
        raise ValueError(f"Execution manifest SHA256 mismatch in {run_dir}")
    return json.loads(mf_bytes.decode("utf-8"))


def validate_bound_slot(
    record: Mapping[str, Any],
    *,
    task_id: str,
    slot: int,
    identity: ExecutionIdentity | Mapping[str, Any],
    rung: Mapping[str, Any],
    k_full: int = 8,
) -> None:
    """Validate one bound rollout slot against execution identity, trace digest, and 3-role receipts."""
    id_dict = _validate_identity_mapping(identity)
    rec_id = record.get("identity")
    if isinstance(rec_id, ExecutionIdentity):
        rec_id = rec_id.model_dump()
    if rec_id != id_dict:
        raise ValueError("Slot does not belong to this execution identity")

    rec_task = record.get("task_name", record.get("task_id"))
    if (
        rec_task != task_id
        or record.get("result_task_name") != task_id
        or rung["task_id"] != task_id
    ):
        raise ValueError("Wrong requested or executed task")
    if type(record.get("slot")) is not int or record["slot"] != slot or not 0 <= slot < k_full:
        raise ValueError(f"Wrong calibration slot {record.get('slot')!r}, expected {slot}")

    reward = record.get("reward")
    if record.get("result_ok") is not True or "error" not in record or record["error"] is not None:
        raise ValueError("Rollout did not finish cleanly")
    if type(reward) not in (float, int) or reward not in (0, 1):
        raise ValueError("Missing or non-binary verifier reward")

    for field_name in ("model_calls", "generated_tokens"):
        if type(record.get(field_name)) is not int or record[field_name] < 1:
            raise ValueError(f"Expected positive {field_name}")

    proof = record.get("trace_evidence")
    if isinstance(proof, TraceEvidence):
        proof = proof.model_dump()
    if not isinstance(proof, Mapping) or not re.fullmatch(
        r"[0-9a-f]{64}", str(proof.get("sha256", ""))
    ):
        raise ValueError("Missing completion trace digest")
    if any(
        type(proof.get(k)) is not int or proof[k] != record[k]
        for k in ("model_calls", "generated_tokens")
    ):
        raise ValueError("Slot counters do not match trace evidence")

    roles = record.get("role_receipts")
    trial_name = record.get("trial_name")
    if (
        not isinstance(roles, list)
        or len(roles) != 3
        or not isinstance(trial_name, str)
        or not trial_name.strip()
    ):
        raise ValueError("Slot requires its named trial and three role receipts")
    norm_roles = [r.model_dump() if hasattr(r, "model_dump") else r for r in roles]
    _, _, tests = match_role_receipts(
        norm_roles,
        task_id=task_id,
        trial_name=trial_name,
        workspace_sha256=str(rung["expected_workspace_tree_sha256"]),
        tests_sha256=str(rung["tests_tree_sha256"]),
    )
    if tests.get("leaks_after_check") != []:
        raise ValueError("Missing clean verifier tests leak check")


def validate_bound_matrix(
    records: Iterable[Mapping[str, Any]],
    *,
    rungs_by_id: Mapping[str, Mapping[str, Any]],
    identity: ExecutionIdentity | Mapping[str, Any],
    k_full: int = 8,
) -> None:
    """Validate a complete `len(rungs_by_id) x k_full` bound matrix with zero reused trials or sandboxes."""
    if not rungs_by_id:
        raise ValueError("Cannot confirm an empty cohort")
    expected = {(tid, slot) for tid in rungs_by_id for slot in range(k_full)}
    seen: set[tuple[str, int]] = set()
    trials: set[str] = set()
    sandboxes: set[str] = set()
    for record in records:
        tid = record.get("task_name", record.get("task_id"))
        slot = record.get("slot")
        if (
            type(tid) is not str
            or type(slot) is not int
            or (tid, slot) not in expected
            or (tid, slot) in seen
        ):
            raise ValueError(f"Unexpected or duplicate calibration slot {(tid, slot)}")
        validate_bound_slot(
            record,
            task_id=tid,
            slot=slot,
            identity=identity,
            rung=rungs_by_id[tid],
            k_full=k_full,
        )
        role_ids = {
            (r.sandbox_id if hasattr(r, "sandbox_id") else r["sandbox_id"])
            for r in record["role_receipts"]
        }
        tname = str(record["trial_name"])
        if tname in trials or role_ids & sandboxes:
            raise ValueError("Trial or sandbox reused across calibration draws")
        seen.add((tid, slot))
        trials.add(tname)
        sandboxes.update(role_ids)
    if missing := expected - seen:
        raise ValueError(f"Missing calibration slots: {sorted(missing)!r}")


def qualify_strict_mixed_cohort(
    cohort_run_pairs: Sequence[tuple[Path, Path]],
    *,
    expected_model_id: str | None = None,
    expected_model_revision: str | None = None,
    expected_openenv_revision: str | None = None,
    expected_harness: str | None = None,
    expected_harbor_version: str | None = None,
    requested_task_ids: Sequence[str] | None = None,
    canary_manifest: Mapping[str, Any] | None = None,
    min_tasks: int = 1,
    max_tasks: int = 32,
    k_full: int = 8,
    sibling_candidates: Sequence[SiblingCandidate] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Qualify a strictly mixed (`1 <= solved <= k_full - 1`) cohort bound to shipped execution manifests."""
    if min_tasks < 1 or max_tasks < min_tasks:
        raise ValueError(f"Invalid task bounds [{min_tasks}, {max_tasks}]")
    if not cohort_run_pairs:
        raise ValueError("At least one qualified (cohort_dir, run_dir) pair is required")

    qualified_by_tid: dict[str, dict[str, Any]] = {}
    rungs_by_id: dict[str, dict[str, Any]] = {}

    for cohort_dir, run_dir in cohort_run_pairs:
        cohort_manifest = json.loads((cohort_dir / "manifest.json").read_text(encoding="utf-8"))
        cohort_rungs_by_id = {r["task_id"]: r for r in cohort_manifest["rungs"]}
        gate_rows = {
            json.loads(ln)["task_id"]: json.loads(ln)
            for ln in (cohort_dir / "gate_results.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }
        exec_doc = json.loads((run_dir / "execution_identity.json").read_text(encoding="utf-8"))
        identity = _validate_identity_mapping(exec_doc["identity"])
        protocol = exec_doc["protocol_spec"]
        rehashed = hashlib.sha256(
            json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if rehashed != identity["protocol_sha256"]:
            raise ValueError(f"Protocol SHA256 mismatch in {run_dir}")

        if expected_model_id and identity["model_id"] != expected_model_id:
            raise ValueError(f"Model mismatch in {run_dir}: {identity['model_id']!r}")
        if expected_model_revision and identity["model_revision"] != expected_model_revision:
            raise ValueError(
                f"Model revision mismatch in {run_dir}: {identity['model_revision']!r}"
            )
        if expected_openenv_revision and identity["openenv_revision"] != expected_openenv_revision:
            raise ValueError(
                f"OpenEnv revision mismatch in {run_dir}: {identity['openenv_revision']!r}"
            )
        if expected_harness and protocol.get("harness") != expected_harness:
            raise ValueError(f"Harness mismatch in {run_dir}: {protocol.get('harness')!r}")
        if expected_harbor_version and protocol.get("harbor_version") != expected_harbor_version:
            raise ValueError(
                f"Harbor version mismatch in {run_dir}: {protocol.get('harbor_version')!r}"
            )

        shipped_mf = load_verified_execution_manifest(run_dir, identity)
        shipped_ids = shipped_mf.get("admitted_task_ids", [])
        shipped_rungs_list = shipped_mf.get("rungs", [])
        if not shipped_ids or len(set(shipped_ids)) != len(shipped_ids):
            raise ValueError(f"Invalid shipped admitted_task_ids in {run_dir}")
        shipped_rungs = {r["task_id"]: r for r in shipped_rungs_list}
        if set(shipped_rungs) != set(shipped_ids) or len(shipped_rungs_list) != len(shipped_ids):
            raise ValueError(f"Shipped rungs do not match admitted_task_ids in {run_dir}")

        for tid, sr in shipped_rungs.items():
            cr = cohort_rungs_by_id.get(tid)
            if cr is None:
                raise ValueError(
                    f"Shipped task {tid} missing from source cohort manifest {cohort_dir}"
                )
            for digest_key in (
                "expected_workspace_tree_sha256",
                "tests_tree_sha256",
                "oracle_tree_sha256",
                "instruction_sha256",
                "task_toml_sha256",
                "archive_sha256",
                "docker_image",
            ):
                if sr.get(digest_key) != cr.get(digest_key):
                    raise ValueError(
                        f"Digest {digest_key} drifted between cohort and shipped manifest for {tid}"
                    )
            g = gate_rows.get(tid)
            if not (
                g
                and g.get("admitted") is True
                and g.get("gate_receipt", {}).get("all_controls_passed") is True
            ):
                raise ValueError(f"Shipped task {tid} lacks passing gate receipt in {cohort_dir}")
            if g.get("expected_workspace_tree_sha256") != sr["expected_workspace_tree_sha256"]:
                raise ValueError(f"Gate workspace SHA mismatch for {tid}")

        records = json.loads((run_dir / "validated_matrix.json").read_text(encoding="utf-8"))
        validate_bound_matrix(records, rungs_by_id=shipped_rungs, identity=identity, k_full=k_full)

        by_task: dict[str, list[dict[str, Any]]] = {tid: [] for tid in shipped_rungs}
        for rec in records:
            by_task[rec.get("task_name", rec.get("task_id"))].append(rec)

        for tid, slots in by_task.items():
            if tid in qualified_by_tid:
                raise ValueError(f"Duplicate calibrated task_id across cohorts: {tid}")
            sr = shipped_rungs[tid]
            solves = sum(int(s["reward"]) for s in slots)
            if 1 <= solves <= k_full - 1:
                qualified_by_tid[tid] = {
                    "task_id": tid,
                    "parent_id": sr.get("parent_id", tid),
                    "depth": sr.get("depth", 1),
                    "calib_run_prefix": identity["run_prefix"],
                    "calib_valid": k_full,
                    "calib_solved": solves,
                    "calib_pass_rate": round(solves / float(k_full), 4),
                    "expected_workspace_tree_sha256": sr["expected_workspace_tree_sha256"],
                    "tests_tree_sha256": sr["tests_tree_sha256"],
                    "oracle_tree_sha256": sr.get("oracle_tree_sha256"),
                    "instruction_sha256": sr.get("instruction_sha256"),
                    "task_toml_sha256": sr.get("task_toml_sha256"),
                    "archive_sha256": sr.get("archive_sha256"),
                }
                rungs_by_id[tid] = sr

    if requested_task_ids is not None:
        if len(set(requested_task_ids)) != len(requested_task_ids):
            raise ValueError("requested_task_ids contains duplicates")
        unqualified = [tid for tid in requested_task_ids if tid not in qualified_by_tid]
        if unqualified:
            raise ValueError(
                f"Requested tasks are NOT strictly mixed (1..{k_full - 1}/{k_full}) with validated evidence: {unqualified}"
            )
        selected = [qualified_by_tid[tid] for tid in requested_task_ids]
    else:
        candidates_list = list(qualified_by_tid.values())
        if sibling_candidates:
            sib_match = [s for s in sibling_candidates if s.candidate_id in qualified_by_tid]
            if sib_match:
                ranked = DeitaFiltering(max_cosine_similarity=0.92).rank_and_filter(sib_match)
                rank_order = {
                    r.candidate_id: (0 if r.selected_after_diversity else 1, i)
                    for i, r in enumerate(ranked)
                }
                candidates_list.sort(
                    key=lambda x: (
                        rank_order.get(x["task_id"], (2, len(rank_order))),
                        abs(int(x["calib_solved"]) - (k_full / 2.0)),
                        str(x["task_id"]),
                    )
                )
            else:
                candidates_list.sort(
                    key=lambda x: (
                        0 if int(x["depth"]) > 0 else 1,
                        abs(int(x["calib_solved"]) - (k_full / 2.0)),
                        str(x["task_id"]),
                    )
                )
        else:
            candidates_list.sort(
                key=lambda x: (
                    0 if int(x["depth"]) > 0 else 1,
                    abs(int(x["calib_solved"]) - (k_full / 2.0)),
                    str(x["task_id"]),
                )
            )
        selected = candidates_list[:max_tasks]

    if not (min_tasks <= len(selected) <= max_tasks):
        raise ValueError(
            f"Strict mixed cohort requires {min_tasks}..{max_tasks} tasks (1..{k_full - 1}/{k_full} solved); "
            f"found {len(selected)}: {[s['task_id'] for s in selected]}"
        )
    selected_rungs = {s["task_id"]: rungs_by_id[s["task_id"]] for s in selected}

    if canary_manifest is not None:
        c_ids = canary_manifest.get("admitted_task_ids", [])
        c_rungs = {r["task_id"]: r for r in canary_manifest.get("rungs", [])}
        if c_ids != [s["task_id"] for s in selected] or set(c_rungs) != set(selected_rungs):
            raise ValueError("Canary manifest admitted_task_ids/rungs mismatch qualified selection")
        for tid, sr in selected_rungs.items():
            cr = c_rungs[tid]
            for digest_key in (
                "expected_workspace_tree_sha256",
                "tests_tree_sha256",
                "oracle_tree_sha256",
                "instruction_sha256",
                "task_toml_sha256",
                "archive_sha256",
                "docker_image",
            ):
                if cr.get(digest_key) != sr.get(digest_key):
                    raise ValueError(
                        f"Canary rung digest {digest_key} mismatch against calibrated rung for {tid}"
                    )

    return selected, selected_rungs
