"""Explicit `task_index` routing and spawn-picklable 3-role guarded session helpers.

All exported classes and functions live at module top level with zero instance locks
so they pickle cleanly across `multiprocessing` `spawn` worker processes. Optional
`harbor_env` / `openenv` dependencies are imported lazily only when creating live sessions.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import pathlib
import random
import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any

from tasksmith.runtime_guard import match_role_receipts

_AUDIT_LOCK = threading.Lock()


def index_server_rows_by_task_name(
    server_prompt_rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Index Harbor server prompt rows by unique `task_name` and integer `task_index`."""
    by_name: dict[str, dict[str, Any]] = {}
    seen_idx: set[int] = set()
    for r in server_prompt_rows:
        tname = r.get("task_name")
        tidx = r.get("task_index")
        if not isinstance(tname, str) or not tname or type(tidx) is not int:
            raise ValueError(f"Malformed server prompt row: {r!r}")
        if tname in by_name or tidx in seen_idx:
            raise ValueError(f"Duplicate server task_name={tname!r} or task_index={tidx}")
        by_name[tname] = dict(r)
        seen_idx.add(tidx)
    return by_name


def select_round_robin_engine_index(task_index: int, slot: int, n_engines: int) -> int:
    """Assign `(task_index, slot)` deterministically across `n_engines` inference engines."""
    if n_engines < 1:
        raise ValueError(f"n_engines must be >= 1, got {n_engines}")
    if type(task_index) is not int or task_index < 0 or type(slot) is not int or slot < 0:
        raise ValueError(f"Expected non-negative integer task_index/slot, got {(task_index, slot)}")
    return (task_index + slot) % n_engines


def build_indexed_prompt_rows(
    server_prompt_rows: Sequence[Mapping[str, Any]],
    qualified_selected: Sequence[Mapping[str, Any]],
    *,
    min_tasks: int = 1,
    max_tasks: int | None = None,
    require_mixed_k8: bool = False,
) -> list[dict[str, Any]]:
    """Attach explicit `(task_index, task_name)` envelopes so identical sibling prompts stay unambiguous."""
    n = len(qualified_selected)
    if n < min_tasks or (max_tasks is not None and n > max_tasks):
        raise ValueError(f"Expected {min_tasks}..{max_tasks} qualified tasks, got {n}")
    selected_ids = [str(r["task_id"]) for r in qualified_selected]
    if len(set(selected_ids)) != len(selected_ids):
        raise ValueError("Duplicate task_id in qualified_selected")
    if require_mixed_k8:
        for q in qualified_selected:
            if q.get("calib_valid") != 8 or not (1 <= int(q.get("calib_solved", 0)) <= 7):
                raise ValueError(f"Unqualified non-mixed task in selection: {q!r}")

    by_name = index_server_rows_by_task_name(server_prompt_rows)
    out_rows: list[dict[str, Any]] = []
    for q in qualified_selected:
        tid = str(q["task_id"])
        if tid not in by_name:
            raise ValueError(f"Selected task {tid!r} missing from server prompt rows")
        sr = by_name[tid]
        p = sr.get("prompt")
        if (
            not isinstance(p, list)
            or len(p) != 1
            or not isinstance(p[0], dict)
            or p[0].get("role") != "user"
            or not isinstance(p[0].get("content"), str)
        ):
            raise ValueError(f"Unexpected prompt shape for {tid!r}: {p!r}")
        row: dict[str, Any] = {
            "task_index": sr["task_index"],
            "task_name": tid,
            "prompt": [
                {
                    "role": "user",
                    "content": p[0]["content"],
                    "task_index": sr["task_index"],
                    "task_name": tid,
                }
            ],
        }
        for opt_key in ("calib_solved", "calib_valid", "calib_pass_rate"):
            if opt_key in q:
                row[opt_key] = q[opt_key]
        out_rows.append(row)
    return out_rows


def resolve_indexed_prompt_to_server_row(
    prompt: Sequence[Mapping[str, Any]],
    server_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Resolve an indexed prompt envelope back to its exact Harbor server row by `task_index`."""
    if not isinstance(prompt, Sequence) or len(prompt) != 1 or not isinstance(prompt[0], Mapping):
        raise ValueError(f"Expected 1-element prompt envelope, got {prompt!r}")
    msg = prompt[0]
    tidx = msg.get("task_index")
    tname = msg.get("task_name")
    content = msg.get("content")
    if (
        type(tidx) is not int
        or not isinstance(tname, str)
        or not tname
        or not isinstance(content, str)
    ):
        raise ValueError(f"Missing explicit task_index/task_name in prompt envelope: {msg!r}")

    matches = [dict(r) for r in server_rows if r.get("task_index") == tidx]
    if len(matches) != 1:
        raise ValueError(f"Expected 1 server row with task_index={tidx}, found {len(matches)}")
    sr = matches[0]
    if sr.get("task_name") != tname or sr["prompt"][0]["content"] != content:
        raise ValueError(
            f"Server row mismatch for task_index={tidx}: expected {tname!r}, got {sr.get('task_name')!r}"
        )
    return sr


def build_shuffled_row_map(
    indexed_rows: Sequence[Mapping[str, Any]], *, seed: int = 0
) -> dict[str, dict[str, Any]]:
    """Build deterministic shuffled row-index -> task metadata mapping for RL group telemetry."""
    order = list(indexed_rows)
    rng = random.Random(seed)
    rng.shuffle(order)
    row_map: dict[str, dict[str, Any]] = {}
    for row_idx, row in enumerate(order):
        row_map[str(row_idx)] = {
            "task_id": row["task_name"],
            "task_index": row["task_index"],
            "calib_solved": row.get("calib_solved"),
            "calib_pass_rate": row.get("calib_pass_rate"),
        }
    return row_map


def create_indexed_session(factory: Any, row: Mapping[str, Any]) -> Any:
    """Create a Harbor session bound to an explicit server `task_index` (handles identical sibling prompts)."""
    from harbor_env.harness import HarborSession

    matches = [r for r in factory.prompt_rows() if r["task_index"] == row["task_index"]]
    if len(matches) != 1 or matches[0] != row or type(row["task_index"]) is not int:
        raise ValueError("Task index/name/prompt do not match one server row")
    prompt = row["prompt"]
    if (
        len(prompt) != 1
        or prompt[0].get("role") != "user"
        or not isinstance(prompt[0].get("content"), str)
    ):
        raise ValueError("Expected single user instruction in prompt row")
    return HarborSession(
        env=factory.new_client(),
        owns_env=True,
        split=factory._split,
        task_index=row["task_index"],
        instruction=prompt[0]["content"],
        harness=factory.harness,
        sandbox=factory.sandbox,
        llm_url=factory.llm_url,
        model=factory.model,
        reward_key=factory.reward_key,
        api_key=factory.api_key,
        auth_header=factory.auth_header,
        agent_timeout_sec=factory.agent_timeout_sec,
        agent_step_limit=factory.agent_step_limit,
        sampling=factory.sampling,
    )


@dataclasses.dataclass
class VerifiedVerifyResult:
    env_reward: float | None


def verify_binary_reward_and_same_trial_roles(
    *,
    task_id: str,
    result_obj: Any,
    raw_env_reward: Any,
    rung: Mapping[str, Any],
    role_receipts: Sequence[Mapping[str, Any]],
) -> tuple[float | None, list[dict[str, Any]] | None, str | None]:
    """Validate binary reward and exact same-trial 3-role Harbor receipts before admitting a rollout."""
    if (
        result_obj is None
        or not getattr(result_obj, "ok", False)
        or getattr(result_obj, "error", None)
    ):
        return None, None, f"rollout_not_ok:{getattr(result_obj, 'error', 'missing_result')}"
    if getattr(result_obj, "task_name", None) != task_id:
        return (
            None,
            None,
            f"task_name_mismatch:{getattr(result_obj, 'task_name', None)!r}!={task_id!r}",
        )
    trial_name = getattr(result_obj, "trial_name", "")
    if not isinstance(trial_name, str) or not trial_name:
        return None, None, "missing_trial_name"
    if raw_env_reward is None or isinstance(raw_env_reward, bool):
        return None, None, f"missing_or_bool_reward:{raw_env_reward!r}"
    try:
        rew_f = float(raw_env_reward)
    except (TypeError, ValueError):
        return None, None, f"non_numeric_reward:{raw_env_reward!r}"
    if rew_f not in (0.0, 1.0):
        return None, None, f"non_binary_reward:{rew_f!r}"

    try:
        matched = match_role_receipts(
            role_receipts,
            task_id=task_id,
            trial_name=trial_name,
            workspace_sha256=str(rung["expected_workspace_tree_sha256"]),
            tests_sha256=str(rung["tests_tree_sha256"]),
        )
    except Exception as exc:
        return None, None, f"role_guard_mismatch:{type(exc).__name__}:{exc}"

    return rew_f, matched, None


def pure_binary_verified_reward(outcome: Any) -> float | None:
    """Module-level picklable binary reward function (`{0.0, 1.0}`, else `None`)."""
    rew = getattr(outcome, "env_reward", None)
    if rew is None or isinstance(rew, bool):
        return None
    completion = getattr(outcome, "completion", None) or ()
    if any(
        "[safeagents] blocked call" in str(m.get("content"))
        for m in completion
        if isinstance(m, Mapping)
    ):
        return 0.0
    val = float(rew)
    if val not in (0.0, 1.0):
        return None
    return val


class RoleGuardedSession:
    """Module-top-level picklable session wrapper gating `.verify()` on binary reward + 3-role receipts."""

    def __init__(
        self,
        inner: Any,
        task_id: str,
        rung: dict[str, Any],
        role_receipts_dir: str,
        audit_jsonl_path: str | None = None,
    ) -> None:
        self._inner = inner
        self._task_id = task_id
        self._rung = rung
        self._role_receipts_dir = str(role_receipts_dir)
        self._audit_jsonl_path = str(audit_jsonl_path) if audit_jsonl_path else None

    def wait_for_completion(self) -> int:
        return int(self._inner.wait_for_completion())

    def fetch_training_trace(self) -> Any:
        return self._inner.fetch_training_trace()

    def verify(self, completion: Any) -> VerifiedVerifyResult:
        inner_v = self._inner.verify(completion)
        raw_rew = getattr(inner_v, "env_reward", None)
        res_obj = getattr(self._inner, "result", None)
        receipts_root = pathlib.Path(self._role_receipts_dir)
        receipts: list[dict[str, Any]] = []
        if receipts_root.is_dir():
            for rp in sorted(receipts_root.glob(f"{self._task_id}__*.json")):
                with contextlib.suppress(Exception):
                    receipts.append(json.loads(rp.read_text(encoding="utf-8")))

        verified_rew, matched_roles, reject_reason = verify_binary_reward_and_same_trial_roles(
            task_id=self._task_id,
            result_obj=res_obj,
            raw_env_reward=raw_rew,
            rung=self._rung,
            role_receipts=receipts,
        )
        if self._audit_jsonl_path:
            audit_rec = {
                "ts": time.time(),
                "task_id": self._task_id,
                "trial_name": getattr(res_obj, "trial_name", None),
                "raw_env_reward": raw_rew,
                "verified_reward": verified_rew,
                "reject_reason": reject_reason,
                "agent_sandbox_id": matched_roles[0]["sandbox_id"] if matched_roles else None,
                "verifier_sandbox_id": matched_roles[1]["sandbox_id"] if matched_roles else None,
            }
            audit_p = pathlib.Path(self._audit_jsonl_path)
            with contextlib.suppress(Exception), _AUDIT_LOCK:
                audit_p.parent.mkdir(parents=True, exist_ok=True)
                with audit_p.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(audit_rec) + "\n")
        return VerifiedVerifyResult(env_reward=verified_rew)

    def close(self) -> None:
        self._inner.close()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        inner = self.__dict__.get("_inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)
