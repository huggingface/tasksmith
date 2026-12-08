"""Two-stage sequential K=2 -> K=8 calibration runner and pass-rate-gated GRPO reward."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

from tasksmith.models import (
    CalibrationSummary,
    CalibrationTaskRecord,
    CanonicalRolloutOutcome,
    RolloutAttempt,
    SiblingCandidate,
)
from tasksmith.pipectl_events import PipectlEventWriter
from tasksmith.rank import DeitaFiltering

RolloutFn = Callable[[str, int, str], RolloutAttempt]


def classify_rollout_outcome(
    solved: int,
    valid: int,
    *,
    min_valid: int = 8,
    min_mixed_passes: int = 1,
    max_mixed_passes: int = 7,
) -> CanonicalRolloutOutcome:
    """Map solved/valid rollout counts to canonical pipectl outcomes."""
    if valid < min_valid:
        return "insufficient"
    if solved == 0:
        return "all_fail"
    if solved >= valid or solved > max_mixed_passes:
        return "all_pass"
    if min_mixed_passes <= solved <= max_mixed_passes:
        return "mixed"
    return "all_pass" if solved > 0 else "all_fail"


def _checked_attempt(attempt: RolloutAttempt, task_id: str, slot: int) -> RolloutAttempt:
    if (attempt.task_id, attempt.slot) != (task_id, slot):
        raise ValueError(
            f"Received {attempt.task_id!r} slot {attempt.slot}, expected {task_id!r} slot {slot}"
        )
    if attempt.error or attempt.reward is None or not math.isfinite(attempt.reward):
        return attempt.model_copy(update={"valid": False})
    return attempt


def index_rollout_slots(
    task_id: str, attempts: Sequence[RolloutAttempt]
) -> dict[int, RolloutAttempt]:
    """Bind each receipt to its original task and slot. Ambiguous retries require reconciliation."""
    slots: dict[int, RolloutAttempt] = {}
    for attempt in attempts:
        if attempt.slot in slots:
            raise ValueError(f"Duplicate rollout slot {attempt.slot} for {task_id!r}")
        slots[attempt.slot] = _checked_attempt(attempt, task_id, attempt.slot)
    return slots


def _mean_metric(attempts: Sequence[RolloutAttempt], attr: str) -> float | None:
    vals = [float(value) for a in attempts if a.valid and (value := getattr(a, attr)) is not None]
    return round(sum(vals) / len(vals), 2) if vals else None


def run_two_stage_calibration(
    task_ids: Sequence[str],
    rollout_fn: RolloutFn,
    *,
    parent_by_task: dict[str, str] | None = None,
    parent_pass_rates: dict[str, float] | None = None,
    parent_valid_counts: dict[str, int] | None = None,
    arm_by_task: dict[str, str] | None = None,
    operator_by_task: dict[str, str] | None = None,
    sibling_Map: dict[str, SiblingCandidate] | None = None,
    k_screen: int = 2,
    k_full: int = 8,
    promote_budget: int | None = None,
    drop_k2_all_pass: bool = True,
    event_writer: PipectlEventWriter | None = None,
    stage_prefix: str = "calibrate",
) -> tuple[CalibrationSummary, dict[str, list[RolloutAttempt]]]:
    """Screen candidates and confirm a difficulty outcome only after all full-stage slots are valid.

    Supply previously confirmed baselines in parent_pass_rates. When some of those baselines
    are partial, also pass every parent's valid count in parent_valid_counts: a parent with
    fewer than k_full valid attempts gives no comparison. A parent that has a pass rate and
    no count is an error, because its baseline can be neither trusted nor ruled out.
    """
    if k_screen < 1 or k_full <= k_screen:
        raise ValueError(
            f"Require 1 <= k_screen < k_full, got k_screen={k_screen}, k_full={k_full}"
        )

    if len(set(task_ids)) != len(task_ids):
        raise ValueError("Duplicate calibration task IDs")
    if promote_budget is not None and promote_budget < 0:
        raise ValueError("promote_budget must be non-negative")

    parent_by_task = parent_by_task or {}
    parent_pass_rates = parent_pass_rates or {}
    if parent_valid_counts is not None:
        uncounted = sorted(
            {
                pid
                for pid in parent_by_task.values()
                if pid in parent_pass_rates and pid not in parent_valid_counts
            }
        )
        if uncounted:
            raise ValueError(
                f"parent_valid_counts has no entry for {len(uncounted)} parent(s) with a pass "
                f"rate: {', '.join(uncounted[:5])}"
            )
    arm_by_task = arm_by_task or {}
    operator_by_task = operator_by_task or {}
    attempts_by_task: dict[str, list[RolloutAttempt]] = {tid: [] for tid in task_ids}

    if event_writer is not None:
        event_writer.stage_started(
            "rollouts", f"{stage_prefix}/k2_screen", total=len(task_ids) * k_screen
        )

    # Stage 1: K=2 screening
    done_k2 = 0
    for tid in task_ids:
        for slot in range(k_screen):
            att = _checked_attempt(rollout_fn(tid, slot, "k2"), tid, slot)
            attempts_by_task[tid].append(att)
            done_k2 += 1
        if event_writer is not None:
            event_writer.stage_progress(
                "rollouts",
                f"{stage_prefix}/k2_screen",
                done=done_k2,
                total=len(task_ids) * k_screen,
            )

    if event_writer is not None:
        event_writer.stage_finished(
            "rollouts", f"{stage_prefix}/k2_screen", done=done_k2, total=len(task_ids) * k_screen
        )

    # Determine promotion set from K=2 (optionally ordered by Deita sibling ranker)
    eligible_for_k8: list[str] = []
    dropped_all_pass: set[str] = set()
    k2_stats: dict[str, tuple[int, int, float | None]] = {}
    for tid in task_ids:
        atts = attempts_by_task[tid]
        valid = sum(1 for a in atts if a.valid)
        solved = sum(1 for a in atts if a.valid and a.solved)
        rate = round(solved / valid, 4) if valid == k_screen else None
        k2_stats[tid] = (valid, solved, rate)
        if drop_k2_all_pass and valid == k_screen and solved == k_screen:
            dropped_all_pass.add(tid)
            continue
        eligible_for_k8.append(tid)

    if sibling_Map and eligible_for_k8:
        updated_siblings: list[SiblingCandidate] = []
        for tid in eligible_for_k8:
            if tid in sibling_Map:
                sc = sibling_Map[tid].model_copy(update={"k2_pass_rate": k2_stats[tid][2]})
                updated_siblings.append(sc)
        if updated_siblings:
            ranker = DeitaFiltering(max_cosine_similarity=0.92, top_k=promote_budget)
            ranked = ranker.rank_and_filter(updated_siblings)
            ranked_keep = [r.candidate_id for r in ranked if r.selected_after_diversity]
            remaining = [t for t in eligible_for_k8 if t not in set(ranked_keep)]
            eligible_for_k8 = ranked_keep + remaining

    if promote_budget is not None:
        promoted_set = set(eligible_for_k8[:promote_budget])
    else:
        promoted_set = set(eligible_for_k8)

    # Stage 2: +6 rollouts to reach K=8 on promoted candidates
    extra_draws = k_full - k_screen
    total_s2 = len(promoted_set) * extra_draws
    if event_writer is not None:
        event_writer.stage_started("rollouts", f"{stage_prefix}/k8_confirm", total=total_s2)

    done_s2 = 0
    for tid in task_ids:
        if tid not in promoted_set:
            continue
        for slot in range(k_screen, k_full):
            att = _checked_attempt(rollout_fn(tid, slot, "k8"), tid, slot)
            attempts_by_task[tid].append(att)
            done_s2 += 1
        if event_writer is not None:
            event_writer.stage_progress(
                "rollouts", f"{stage_prefix}/k8_confirm", done=done_s2, total=total_s2
            )

    if event_writer is not None:
        event_writer.stage_finished(
            "rollouts", f"{stage_prefix}/k8_confirm", done=done_s2, total=total_s2
        )

    # Compile CalibrationTaskRecords & CalibrationSummary
    records: list[CalibrationTaskRecord] = []
    hardened_flags: list[bool] = []
    for tid in task_ids:
        atts = attempts_by_task[tid]
        k2_v, k2_s, k2_r = k2_stats[tid]
        tot_v = sum(1 for a in atts if a.valid)
        tot_s = sum(1 for a in atts if a.valid and a.solved)
        pr = round(tot_s / tot_v, 4) if tot_v == k_full else None

        promoted = tid in promoted_set
        outcome = classify_rollout_outcome(
            tot_s, tot_v, min_valid=k_full, max_mixed_passes=k_full - 1
        )
        pid = parent_by_task.get(tid)
        p_rate = parent_pass_rates.get(pid) if pid else None
        if (
            p_rate is not None
            and parent_valid_counts is not None
            and parent_valid_counts[pid] != k_full
        ):
            # A partial baseline cannot confirm a difference.
            p_rate = None
        delta_pr = round(pr - p_rate, 4) if pr is not None and p_rate is not None else None
        hardened: bool | None = None
        if delta_pr is not None:
            hardened = delta_pr < 0.0
            hardened_flags.append(hardened)

        records.append(
            CalibrationTaskRecord(
                task_id=tid,
                parent_id=pid,
                arm=arm_by_task.get(tid, ""),
                operator=operator_by_task.get(tid, ""),
                promoted_to_k8=promoted,
                k2_drop_reason=None
                if promoted
                else ("all_pass" if tid in dropped_all_pass else "promote_budget"),
                k2_valid=k2_v,
                k2_solved=k2_s,
                k2_pass_rate=k2_r,
                total_valid=tot_v,
                total_solved=tot_s,
                graded_with_valid_trace=sum(a.valid and a.trace_valid is True for a in atts),
                graded_with_rejected_trace=sum(a.valid and a.trace_valid is False for a in atts),
                pass_rate=pr,
                outcome=outcome,
                mean_turns=_mean_metric(atts, "turns"),
                mean_tool_calls=_mean_metric(atts, "tool_calls"),
                mean_tokens=_mean_metric(atts, "generated_tokens"),
                parent_pass_rate=p_rate,
                delta_pass_rate=delta_pr,
                hardened_directionally=hardened,
            )
        )

    rollouts_exec = sum(len(v) for v in attempts_by_task.values())
    naive_k8 = len(task_ids) * k_full
    savings = round(1.0 - (rollouts_exec / naive_k8), 4) if naive_k8 > 0 else 0.0

    mixed_n = sum(1 for r in records if r.outcome == "mixed")
    all_pass_n = sum(1 for r in records if r.outcome == "all_pass")
    all_fail_n = sum(1 for r in records if r.outcome == "all_fail")
    # A task the screen did not promote has too few attempts by design. Only a promoted task
    # is insufficient: its full stage ran and lacks valid attempts.
    insuff_n = sum(1 for r in records if r.outcome == "insufficient" and r.promoted_to_k8)
    dir_rate = round(sum(hardened_flags) / len(hardened_flags), 4) if hardened_flags else None

    summary = CalibrationSummary(
        total_candidates=len(task_ids),
        screened_at_k2=len(task_ids),
        promoted_to_k8=len(promoted_set),
        dropped_at_k2=len(task_ids) - len(promoted_set),
        dropped_k2_all_pass=sum(1 for r in records if r.k2_drop_reason == "all_pass"),
        dropped_over_budget=sum(1 for r in records if r.k2_drop_reason == "promote_budget"),
        rollouts_executed=rollouts_exec,
        naive_k8_rollouts=naive_k8,
        rollout_savings_fraction=savings,
        mixed_count=mixed_n,
        all_pass_count=all_pass_n,
        all_fail_count=all_fail_n,
        insufficient_count=insuff_n,
        mixed_yield=round(mixed_n / len(task_ids), 4) if task_ids else 0.0,
        directional_hardening_rate=dir_rate,
        records=records,
    )
    return summary, attempts_by_task


def evaluate_k2_screen_efficiency(
    full_k8_attempts: dict[str, Sequence[RolloutAttempt]],
    *,
    k_screen: int = 2,
    k_full: int = 8,
    promoted_tasks: set[str] | None = None,
) -> dict[str, Any]:
    """Estimate the screen policy's draws and measure mixed-task recall on fully observed tasks."""
    if k_screen < 1 or k_full <= k_screen:
        raise ValueError(
            f"Require 1 <= k_screen < k_full, got k_screen={k_screen}, k_full={k_full}"
        )
    if promoted_tasks is not None and not promoted_tasks.issubset(full_k8_attempts):
        raise ValueError("Unknown task in promotion set")

    true_mixed = retained_mixed = 0
    promoted = complete = 0
    observed = valid_count = 0
    false_drops_by_pass_count: dict[int, int] = {}
    for tid, attempts in full_k8_attempts.items():
        slots = index_rollout_slots(tid, attempts)
        observed += sum(slot < k_full for slot in slots)
        valid = {slot: a for slot, a in slots.items() if slot < k_full and a.valid}
        valid_count += len(valid)
        if promoted_tasks is None:
            was_promoted = not all(slot in valid and valid[slot].solved for slot in range(k_screen))
        else:
            was_promoted = tid in promoted_tasks
        promoted += int(was_promoted)
        if len(valid) != k_full:
            continue
        complete += 1
        solved = sum(a.solved for a in valid.values())
        if 0 < solved < k_full:
            true_mixed += 1
            if was_promoted:
                retained_mixed += 1
            else:
                false_drops_by_pass_count[solved] = false_drops_by_pass_count.get(solved, 0) + 1

    n_tasks = len(full_k8_attempts)
    used_draws = n_tasks * k_screen + promoted * (k_full - k_screen)
    naive_draws = n_tasks * k_full
    return {
        "tasks": n_tasks,
        "complete_tasks": complete,
        "incomplete_tasks": n_tasks - complete,
        "observed_rollouts": observed,
        "valid_rollouts": valid_count,
        "true_mixed": true_mixed,
        "retained_mixed": retained_mixed,
        "mixed_recall": round(retained_mixed / true_mixed, 4) if true_mixed else None,
        "promoted_to_k8": promoted,
        "dropped_at_k2": n_tasks - promoted,
        "policy_requested_rollouts": used_draws,
        "rollouts_used": used_draws,
        "naive_k8_rollouts": naive_draws,
        "rollout_savings_fraction": round(1.0 - used_draws / naive_draws, 4)
        if naive_draws
        else 0.0,
        "false_drops_by_k8_passes": false_drops_by_pass_count,
    }


def _quantile_sorted(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def adjusted_group_rewards(
    outcomes: Sequence[float | None],
    tokens: Sequence[int | float | None],
    tool_calls: Sequence[int | float | None] | None = None,
    *,
    min_pass_rate: float = 0.5,
    quantile: float = 0.5,
    max_deduction: float = 0.2,
    delta: float = 0.0,
    s: float = 1.0,
    gamma: float = 1.0,
    tool_weight: float = 0.25,
    success_threshold: float = 1.0,
) -> list[float | None]:
    """Pass-rate-gated group-relative length & tool-call reward regularization for GRPO.

    Leaves hard groups (`pass_rate <= min_pass_rate`) completely untouched so exploration
    on complex evolved tasks is never penalized for multi-turn reasoning or tool inspection.
    """
    n = len(outcomes)
    if len(tokens) != n or (tool_calls is not None and len(tool_calls) != n):
        raise ValueError("outcomes, tokens, and tool_calls must have identical length")

    base = [None if r is None else float(r) for r in outcomes]
    scored = [i for i, r in enumerate(base) if r is not None]
    if not scored or max_deduction <= 0.0:
        return base

    passing = [i for i in scored if (base[i] or 0.0) >= success_threshold]
    if not passing or (len(passing) / len(scored)) <= min_pass_rate:
        return base

    tok_vals = sorted(float(tokens[i]) for i in passing if tokens[i] is not None)
    ref_tok = _quantile_sorted(tok_vals, quantile) if tok_vals else None

    ref_tool: float | None = None
    if tool_calls is not None and tool_weight > 0.0:
        t_vals = sorted(float(tool_calls[i]) for i in passing if tool_calls[i] is not None)
        if t_vals:
            ref_tool = _quantile_sorted(t_vals, quantile)

    def _ramp(val: float | int | None, ref: float | None) -> float | None:
        if val is None or ref is None:
            return None
        excess = (0.0 if float(val) <= 0.0 else s) if ref <= 0.0 else (float(val) / ref - 1.0)
        return min(1.0, max(0.0, (excess - delta) / (s - delta))) ** gamma

    adjusted = list(base)
    for idx in passing:
        p_tok = _ramp(tokens[idx], ref_tok)
        p_tool = _ramp(tool_calls[idx] if tool_calls is not None else None, ref_tool)
        if p_tok is not None and p_tool is not None:
            factor = (1.0 - tool_weight) * p_tok + tool_weight * p_tool
        else:
            factor = p_tok if p_tok is not None else (p_tool if p_tool is not None else 0.0)
        adjusted[idx] = float(base[idx] or 0.0) - max_deduction * factor
    return adjusted
