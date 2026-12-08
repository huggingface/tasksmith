"""Append-only pipectl v1 stage, job, and decision event writer (zero cost fields)."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from pathlib import Path

from tasksmith.models import PipectlEvent, PipectlEventKind, PipectlPhase


def _sanitize_actor_filename(actor_str: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", actor_str.strip("/")) or "tasksmith"


class PipectlEventWriter:
    """Writes append-only JSONL events conforming to pipectl schema v1."""

    def __init__(
        self,
        events_dir: Path,
        *,
        campaign: str,
        actor_thread: str | None = None,
        actor_name: str | None = None,
        actor_agent: str = "tasksmith",
    ) -> None:
        raw_env = os.environ.get("PIPECTL_ACTOR", "").strip()
        if raw_env and "/" in raw_env and not actor_thread:
            t_part, n_part = raw_env.split("/", 1)
            actor_thread = t_part
            actor_name = actor_name or n_part
        self.campaign = campaign
        self.actor = {
            "thread": actor_thread or "local",
            "name": actor_name or "tasksmith-cli",
            "agent": actor_agent,
        }
        self.events_dir = events_dir
        self.events_dir.mkdir(parents=True, exist_ok=True)
        fname = _sanitize_actor_filename(f"{self.actor['thread']}_{self.actor['name']}") + ".jsonl"
        self.event_file = self.events_dir / fname

    def emit(
        self,
        *,
        phase: PipectlPhase,
        stage: str,
        kind: PipectlEventKind,
        counts: dict[str, int] | None = None,
        job: dict[str, str] | None = None,
        decision: str | None = None,
        message: str | None = None,
        refs: Sequence[str | Path] = (),
    ) -> PipectlEvent:
        ev = PipectlEvent(
            campaign=self.campaign,
            phase=phase,
            stage=stage,
            kind=kind,
            actor=self.actor,
            job=job,
            counts=counts,
            decision=decision,
            message=message,
            refs=[{"path": str(r)} for r in refs],
        )
        payload = ev.model_dump(exclude_none=True)
        with self.event_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return ev

    def stage_started(
        self, phase: PipectlPhase, stage: str, *, total: int | None = None
    ) -> PipectlEvent:
        return self.emit(
            phase=phase,
            stage=stage,
            kind="stage_started",
            counts={"done": 0, "total": total} if total is not None else None,
        )

    def stage_progress(
        self, phase: PipectlPhase, stage: str, *, done: int, total: int
    ) -> PipectlEvent:
        return self.emit(
            phase=phase, stage=stage, kind="stage_progress", counts={"done": done, "total": total}
        )

    def stage_finished(
        self,
        phase: PipectlPhase,
        stage: str,
        *,
        done: int,
        total: int,
        status: str = "ok",
        refs: Sequence[str | Path] = (),
    ) -> PipectlEvent:
        return self.emit(
            phase=phase,
            stage=stage,
            kind="stage_finished",
            counts={"done": done, "total": total},
            message=f"status={status}",
            refs=refs,
        )

    def job_tracked(
        self, phase: PipectlPhase, stage: str, *, provider: str, job_id: str
    ) -> PipectlEvent:
        return self.emit(
            phase=phase,
            stage=stage,
            kind="job_tracked",
            job={"provider": provider, "id": job_id},
        )
