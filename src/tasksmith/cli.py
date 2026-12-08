"""Command-line interface for standalone `tasksmith` (`seed`, `evolve`, `generate`, `gate`, `rank`, `calibrate`, `qualify`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from tasksmith import __version__
from tasksmith.calibrate import (
    evaluate_k2_screen_efficiency,
    index_rollout_slots,
    run_two_stage_calibration,
)
from tasksmith.gate import (
    HFSandboxBackend,
    LocalSubprocessBackend,
    run_five_control_gate,
    scrub_git_and_normalize_mtimes,
)
from tasksmith.llm import (
    DEFAULT_AUTHOR_MODEL,
    DEFAULT_HF_ROUTER_URL,
    DEFAULT_QUALIFY_MODEL,
    DEFAULT_QWEN4_MAX_TOKENS,
    DEFAULT_REVIEWER_FALLBACK,
    DEFAULT_REVIEWER_MODEL,
    RouterLLMClient,
    TrajectoryLogger,
    load_secret,
)
from tasksmith.models import RolloutAttempt, SiblingCandidate
from tasksmith.pipectl_events import PipectlEventWriter
from tasksmith.qualify import (
    DEFAULT_REFERENCE_MODEL,
    load_qwen4_attempts_jsonl,
    load_verified_execution_manifest,
    qualify_tasks_qwen4,
    run_qwen4_blind_rollout,
    validate_bound_matrix,
    write_evolve_inbox,
)
from tasksmith.rank import DeitaFiltering, extract_structural_features
from tasksmith.seed import HoldoutScreener, seed_from_harbor_bundle, seed_from_record
from tasksmith.track1 import evolve_track1_bundle
from tasksmith.track2 import evolve_track2_bundle


def _cmd_seed(args: argparse.Namespace) -> int:
    screener = HoldoutScreener.from_manifests(args.holdout) if args.holdout else HoldoutScreener()
    inp = Path(args.input)

    envelopes = []
    if inp.is_dir() and (inp / "task.toml").is_file():
        envelopes.append(seed_from_harbor_bundle(inp))
    elif inp.is_dir():
        for td in sorted(inp.glob("*/task.toml")):
            envelopes.append(seed_from_harbor_bundle(td.parent))
    elif inp.suffix == ".jsonl":
        for line in inp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                envelopes.append(seed_from_record(json.loads(line)))
    else:
        data = json.loads(inp.read_text(encoding="utf-8"))
        if isinstance(data, list):
            envelopes.extend(seed_from_record(r) for r in data)
        else:
            envelopes.append(seed_from_record(data))

    results: list[dict[str, Any]] = []
    all_passed = True
    for env in envelopes:
        screen = screener.screen_envelope(env)
        if not screen.passed:
            all_passed = False
        results.append({"envelope": env.model_dump(), "holdout_screen": screen.model_dump()})

    out_txt = json.dumps(results if len(results) != 1 else results[0], indent=2) + "\n"
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(out_txt, encoding="utf-8")
    else:
        sys.stdout.write(out_txt)
    return 0 if all_passed else 1


def _make_sandbox_backend(args: argparse.Namespace):
    if args.backend == "local":
        return LocalSubprocessBackend(python_executable=sys.executable)
    token = load_secret("HF_SANDBOX_TOKEN", env_file=args.env_file, fallback_keys=("HF_TOKEN",))
    return HFSandboxBackend(
        sandbox_token=token,
        namespace=args.namespace,
        flavor=args.sandbox_flavor,
        max_concurrent_sandboxes=args.concurrency,
    )


def _cmd_evolve(args: argparse.Namespace) -> int:
    if args.ablation_count is not None and (
        args.track != "track1" or args.operator != "subgraph_ablation" or args.ablation_count < 1
    ):
        raise SystemExit(
            "--ablation-count requires Track 1 subgraph_ablation and a positive integer"
        )
    screener = HoldoutScreener.from_manifests(args.holdout) if args.holdout else None
    inf_token = load_secret(
        "HF_INFERENCE_TOKEN", env_file=args.env_file, fallback_keys=("HF_TOKEN",)
    )
    llm = RouterLLMClient(token=inf_token, endpoint_url=args.router_url)
    sbx = _make_sandbox_backend(args)

    parent_dir = Path(args.parent).resolve()
    child_dir = Path(args.output).resolve()

    if screener is not None:
        parent_screen = screener.screen_bundle(parent_dir)
        if not parent_screen.passed:
            raise SystemExit(f"Parent bundle failed holdout screen: {parent_screen.violations}")

    writer = (
        PipectlEventWriter(Path(args.events_dir), campaign=args.campaign)
        if args.events_dir
        else None
    )
    if writer:
        writer.stage_started("generation", f"{args.track}/{args.operator}", total=1)

    qwen4_client: RouterLLMClient | None = None
    max_escalations = args.max_escalations
    if args.anti_triviality:
        q4_url = args.qwen4_url or args.router_url
        if q4_url == args.router_url:
            q4_token = inf_token
        else:
            try:
                q4_token = load_secret(
                    "QWEN4_API_KEY",
                    env_file=args.env_file,
                    fallback_keys=("HF_INFERENCE_TOKEN", "HF_TOKEN"),
                )
            except RuntimeError:
                q4_token = "EMPTY"
        qwen4_client = RouterLLMClient(token=q4_token, endpoint_url=q4_url)
        if max_escalations == 0:
            max_escalations = 1

    if args.track == "track1":
        receipt, meta = evolve_track1_bundle(
            parent_dir,
            child_dir,
            operator_name=args.operator,
            llm_client=llm,
            sandbox_backend=sbx,
            author_model=args.author_model,
            reviewer_model=args.reviewer_model,
            fallback_reviewer_model=args.reviewer_fallback,
            effort=args.effort,
            ablation_count=args.ablation_count,
            screener=screener,
            max_repairs=args.max_repairs,
            blind_valid_alternative=args.blind_valid_alt,
            execution_before_parity=args.execution_before_parity,
            qwen4_client=qwen4_client,
            qwen4_model=args.qwen4_model,
            qwen4_max_turns=args.qwen4_max_turns,
            qwen4_max_tokens=args.qwen4_max_tokens,
            qwen4_k_screen=args.qwen4_k_screen,
            qwen4_temperature=args.qwen4_temperature,
            qwen4_screen_parallel=args.qwen4_screen_parallel,
            max_escalations=max_escalations,
        )
    else:
        receipt, meta = evolve_track2_bundle(
            parent_dir,
            child_dir,
            operator_name=args.operator,
            llm_client=llm,
            sandbox_backend=sbx,
            author_model=args.author_model,
            reviewer_model=args.reviewer_model,
            fallback_reviewer_model=args.reviewer_fallback,
            effort=args.effort,
            pinned_image_override=args.pinned_image,
            network_mode=args.network_mode,
            verifier_mode=args.verifier_mode,
            screener=screener,
            max_repairs=args.max_repairs,
            blind_valid_alternative=args.blind_valid_alt,
            execution_before_parity=args.execution_before_parity,
            qwen4_client=qwen4_client,
            qwen4_model=args.qwen4_model,
            qwen4_max_turns=args.qwen4_max_turns,
            qwen4_max_tokens=args.qwen4_max_tokens,
            qwen4_k_screen=args.qwen4_k_screen,
            qwen4_temperature=args.qwen4_temperature,
            qwen4_screen_parallel=args.qwen4_screen_parallel,
            max_escalations=max_escalations,
        )

    if writer:
        writer.stage_finished(
            "generation",
            f"{args.track}/{args.operator}",
            done=1 if receipt.all_controls_passed else 0,
            total=1,
            status="ok" if receipt.all_controls_passed else "failed",
            refs=[child_dir],
        )

    out_payload = {"gate_receipt": receipt.model_dump(), "evolution_metadata": meta}
    if args.receipt_out:
        Path(args.receipt_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.receipt_out).write_text(
            json.dumps(out_payload, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(out_payload, indent=2))
    return 0 if receipt.all_controls_passed else 1


def _cmd_gate(args: argparse.Namespace) -> int:
    bundle_dir = Path(args.bundle).resolve()
    if args.normalize_first:
        scrub_git_and_normalize_mtimes(bundle_dir)

    screener = HoldoutScreener.from_manifests(args.holdout) if args.holdout else None
    sbx = _make_sandbox_backend(args)

    llm: RouterLLMClient | None = None
    if not args.skip_parity_judge:
        inf_token = load_secret(
            "HF_INFERENCE_TOKEN", env_file=args.env_file, fallback_keys=("HF_TOKEN",)
        )
        llm = RouterLLMClient(token=inf_token, endpoint_url=args.router_url)

    traj = TrajectoryLogger(Path(args.trajectory)) if args.trajectory else None
    receipt = run_five_control_gate(
        bundle_dir,
        sandbox_backend=sbx,
        llm_client=llm,
        author_model=args.author_model,
        reviewer_model=args.reviewer_model,
        fallback_reviewer_model=args.reviewer_fallback,
        screener=screener,
        trajectory=traj,
        execution_before_parity=args.execution_before_parity,
        require_noop_passing_baseline=args.require_noop_baseline,
    )
    text = json.dumps(receipt.model_dump(), indent=2) + "\n"
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0 if receipt.all_controls_passed else 1


def _cmd_rank(args: argparse.Namespace) -> int:
    inp = Path(args.input)
    candidates: list[SiblingCandidate] = []
    if inp.is_dir():
        for td in sorted(inp.glob("*/task.toml")):
            bdir = td.parent
            feats = extract_structural_features(bdir)
            inst = (
                (bdir / "instruction.md").read_text(encoding="utf-8")
                if (bdir / "instruction.md").is_file()
                else ""
            )
            candidates.append(
                SiblingCandidate(
                    candidate_id=bdir.name,
                    parent_id=bdir.name,
                    instruction=inst,
                    features=feats,
                )
            )
    else:
        for line in inp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                candidates.append(SiblingCandidate.model_validate_json(line))

    ranker = DeitaFiltering(max_cosine_similarity=args.max_cosine_sim, top_k=args.top_k)
    ranked = ranker.rank_and_filter(candidates)
    out_txt = json.dumps([r.model_dump() for r in ranked], indent=2) + "\n"
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(out_txt, encoding="utf-8")
    else:
        sys.stdout.write(out_txt)
    return 0


def _write_solution_index(path: Path, slots: dict[str, dict[int, RolloutAttempt]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / "solutions.jsonl"
        with staged.open("w", encoding="utf-8") as index:
            for tid in sorted(slots):
                for _, attempt in sorted(slots[tid].items()):
                    if attempt.valid and attempt.solved:
                        fields = {"task_id", "slot", "reward", "trace_valid", "solution"}
                        index.write(attempt.model_dump_json(include=fields) + "\n")
        staged.replace(path)


def _cmd_calibrate(args: argparse.Namespace) -> int:
    """Replay or evaluate K=2 -> K=8 calibration over an attempts JSONL file."""
    from tasksmith.calibrate import index_rollout_slots

    attempts_path = Path(args.attempts)
    by_task: dict[str, list[RolloutAttempt]] = {}
    for line in attempts_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        att = RolloutAttempt.model_validate_json(line)
        by_task.setdefault(att.task_id, []).append(att)

    slots = {tid: index_rollout_slots(tid, attempts) for tid, attempts in by_task.items()}

    def _replay_rollout(tid: str, slot: int, stage: str) -> RolloutAttempt:
        if attempt := slots[tid].get(slot):
            return attempt.model_copy(update={"stage": stage})
        return RolloutAttempt(task_id=tid, slot=slot, stage=stage, valid=False, solved=False)  # type: ignore[arg-type]

    writer = (
        PipectlEventWriter(Path(args.events_dir), campaign=args.campaign)
        if args.events_dir
        else None
    )
    summary, replayed = run_two_stage_calibration(
        sorted(by_task.keys()),
        _replay_rollout,
        k_screen=args.k_screen,
        k_full=args.k_full,
        promote_budget=args.promote_budget,
        event_writer=writer,
    )
    efficiency = evaluate_k2_screen_efficiency(
        by_task,
        k_screen=args.k_screen,
        k_full=args.k_full,
        promoted_tasks={r.task_id for r in summary.records if r.promoted_to_k8},
    )
    # Missing receipts are callbacks in the policy replay but are not executed draws.
    observed = sum(a.slot in slots[tid] for tid, attempts in replayed.items() for a in attempts)
    summary = summary.model_copy(update={"rollouts_executed": observed})
    payload = {"summary": summary.model_dump(), "k2_screen_efficiency": efficiency}
    if args.solutions_output:
        solution_path = Path(args.solutions_output)
        if solution_path.resolve() == attempts_path.resolve() or (
            args.output and solution_path.resolve() == Path(args.output).resolve()
        ):
            raise ValueError("Use a separate file for the solution index")
        _write_solution_index(solution_path, slots)
    out_txt = json.dumps(payload, indent=2) + "\n"
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(out_txt, encoding="utf-8")
    else:
        sys.stdout.write(out_txt)
    return 0


def _cmd_qualify(args: argparse.Namespace) -> int:
    """Run model qualification (offline JSONL replay, strict bound matrix, or live blind sandboxes)."""
    if not args.attempts and not args.bundles:
        raise SystemExit("Provide either --attempts <draws.jsonl> or --bundles <bundle_or_dir>")
    if args.strict_bound and not (
        args.attempts and args.execution_identity and args.execution_manifest
    ):
        raise SystemExit(
            "--strict-bound requires --attempts, --execution-identity, and --execution-manifest"
        )

    writer = (
        PipectlEventWriter(Path(args.events_dir), campaign=args.campaign)
        if args.events_dir
        else None
    )
    bundle_paths: dict[str, str] = {}
    meta_by_task: dict[str, dict[str, Any]] = {}
    offline_max_retries = 2

    if args.attempts:
        attempts_path = Path(args.attempts)
        if args.strict_bound:
            exec_doc = json.loads(Path(args.execution_identity).read_text(encoding="utf-8"))
            identity = exec_doc.get("identity", exec_doc)
            exec_mf_path = Path(args.execution_manifest)
            shipped_mf = load_verified_execution_manifest(
                exec_mf_path.parent, identity, manifest_path=exec_mf_path
            )
            shipped_rungs = {r["task_id"]: r for r in shipped_mf.get("rungs", [])}
            if args.gate_results:
                gate_rows = {
                    json.loads(ln)["task_id"]: json.loads(ln)
                    for ln in Path(args.gate_results).read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                }
                for tid, sr in shipped_rungs.items():
                    g = gate_rows.get(tid)
                    if not (
                        g
                        and g.get("admitted") is True
                        and g.get("gate_receipt", {}).get("all_controls_passed") is True
                    ):
                        raise ValueError(f"Task {tid!r} lacks passing gate receipt")
                    if g.get("expected_workspace_tree_sha256") != sr.get(
                        "expected_workspace_tree_sha256"
                    ):
                        raise ValueError(f"Gate workspace SHA mismatch for {tid!r}")
            raw_text = attempts_path.read_text(encoding="utf-8").strip()
            raw_rows = (
                json.loads(raw_text)
                if raw_text.startswith("[")
                else [json.loads(ln) for ln in raw_text.splitlines() if ln.strip()]
            )
            validate_bound_matrix(
                raw_rows, rungs_by_id=shipped_rungs, identity=identity, k_full=args.k_full
            )

        q4_by_task = load_qwen4_attempts_jsonl(
            attempts_path, default_model=args.model, strict_bound=args.strict_bound
        )
        task_ids = sorted(q4_by_task.keys())
        q4_indexed = {tid: index_rollout_slots(tid, atts) for tid, atts in q4_by_task.items()}
        max_slot_seen = max((max(slots) for slots in q4_indexed.values() if slots), default=-1)
        offline_max_retries = max(
            0,
            max_slot_seen - args.k_full + 1,
            max_slot_seen - args.k_screen + 1,
        )

        def _q4_replay(tid: str, slot: int, stage: str) -> RolloutAttempt | None:
            return q4_indexed[tid].get(slot)

        q4_fn = _q4_replay
    else:
        b_inp = Path(args.bundles).resolve()
        bundle_dirs = (
            [b_inp]
            if (b_inp / "task.toml").is_file()
            else sorted(td.parent for td in b_inp.glob("*/task.toml"))
        )
        if not bundle_dirs:
            raise SystemExit(f"No Harbor bundles found under {b_inp}")

        bmap = {bd.name: bd for bd in bundle_dirs}
        task_ids = sorted(bmap.keys())
        for tid, bd in bmap.items():
            env = seed_from_harbor_bundle(bd)
            bundle_paths[tid] = str(bd)
            meta_by_task[tid] = {
                "split_group_id": env.split_group_id,
                "bundle_sha256": env.content_sha256,
                "pool": env.pool,
                "interaction_profile": env.interaction_profile,
            }

        sbx = _make_sandbox_backend(args)
        try:
            tok = load_secret(
                "QWEN4_API_KEY",
                env_file=args.env_file,
                fallback_keys=("HF_INFERENCE_TOKEN", "HF_TOKEN"),
            )
        except RuntimeError:
            tok = "EMPTY"
        q4_llm = RouterLLMClient(token=tok, endpoint_url=args.endpoint_url)
        traj = TrajectoryLogger(Path(args.trajectory)) if args.trajectory else None

        def _q4_live(tid: str, slot: int, stage: str) -> RolloutAttempt:
            return run_qwen4_blind_rollout(
                bmap[tid],
                slot=slot,
                llm_client=q4_llm,
                sandbox_backend=sbx,
                model=args.model,
                stage=stage,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                trajectory=traj,
            )

        q4_fn = _q4_live

    ref_fn = None
    if args.reference_attempts:
        ref_by_task = load_qwen4_attempts_jsonl(
            Path(args.reference_attempts),
            default_model=args.reference_model,
            strict_bound=args.strict_bound,
        )
        ref_indexed = {tid: index_rollout_slots(tid, atts) for tid, atts in ref_by_task.items()}
        ref_max_slot = max((max(slots) for slots in ref_indexed.values() if slots), default=-1)
        offline_max_retries = max(offline_max_retries, ref_max_slot - 4 + 1)

        def _ref_replay(tid: str, slot: int, stage: str) -> RolloutAttempt | None:
            return ref_indexed.get(tid, {}).get(slot)

        ref_fn = _ref_replay

    summary, _ = qualify_tasks_qwen4(
        task_ids,
        q4_fn,
        qwen4_model=args.model,
        reference_rollout_fn=ref_fn,
        reference_model=args.reference_model if ref_fn else None,
        k_screen=args.k_screen,
        k_full=args.k_full,
        min_valid=args.min_valid,
        max_void_retries=offline_max_retries if args.attempts else 2,
        expand_borderline=not args.no_expand_borderline,
        metadata_by_task=meta_by_task,
        event_writer=writer,
    )

    if args.evolve_inbox:
        write_evolve_inbox(
            Path(args.evolve_inbox),
            summary,
            bundle_paths_by_task=bundle_paths,
        )

    out_txt = json.dumps(summary.model_dump(), indent=2) + "\n"
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(out_txt, encoding="utf-8")
    else:
        sys.stdout.write(out_txt)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tasksmith",
        description="Seed intake, two-track complexity evolution, cross-family parity gate, K=2->K=8 RL calibration, and model qualification.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command")

    # 1. seed
    p_seed = sub.add_parser(
        "seed", help="Ingest seeds/bundles into SeedEnvelope and run holdout screening"
    )
    p_seed.add_argument("input", help="Harbor bundle dir, dir of bundles, or JSON/JSONL seed spec")
    p_seed.add_argument(
        "--holdout",
        action="append",
        default=[],
        help="Holdout manifest JSON/JSONL path (repeatable)",
    )
    p_seed.add_argument("--output", "-o", default=None, help="Output JSON path")
    p_seed.set_defaults(func=_cmd_seed)

    # 2. evolve / generate (shared implementation)
    for alias in ("evolve", "generate"):
        p_ev = sub.add_parser(
            alias, help="Run Track 1 or Track 2 complexity evolution + 5-control parity gate"
        )
        p_ev.add_argument("--track", choices=("track1", "track2"), required=True)
        p_ev.add_argument(
            "--operator",
            required=True,
            help="Operator pack name (e.g. subgraph_ablation, solution_first)",
        )
        p_ev.add_argument("--parent", required=True, help="Parent Harbor bundle path")
        p_ev.add_argument("--output", "-o", required=True, help="Output child Harbor bundle path")
        p_ev.add_argument("--effort", choices=("low", "medium", "high"), default="high")
        p_ev.add_argument(
            "--ablation-count",
            type=int,
            help="Require exactly this many additional verifier-tested symbols",
        )
        p_ev.add_argument("--author-model", default=DEFAULT_AUTHOR_MODEL)
        p_ev.add_argument("--reviewer-model", default=DEFAULT_REVIEWER_MODEL)
        p_ev.add_argument("--reviewer-fallback", default=DEFAULT_REVIEWER_FALLBACK)
        p_ev.add_argument("--router-url", default=DEFAULT_HF_ROUTER_URL)
        p_ev.add_argument("--env-file", default=None)
        p_ev.add_argument("--backend", choices=("hf-sandbox", "local"), default="hf-sandbox")
        p_ev.add_argument("--namespace", default=None)
        p_ev.add_argument("--sandbox-flavor", default="cpu-basic")
        p_ev.add_argument("--concurrency", type=int, default=3)
        p_ev.add_argument("--max-repairs", type=int, default=3)
        p_ev.add_argument(
            "--pinned-image", default=None, help="Override sha256-pinned image for Track 2"
        )
        p_ev.add_argument(
            "--network-mode",
            choices=("no-network", "allowlist", "public"),
            default="no-network",
            help="Harbor network_mode written into Track 2 task.toml (default: no-network)",
        )
        p_ev.add_argument(
            "--verifier-mode",
            choices=("auto", "extend", "replace"),
            default="auto",
            help="How Track 2 handles inherited parent verifier helpers (e.g. tests/driver.py)",
        )
        p_ev.add_argument(
            "--blind-valid-alt",
            action="store_true",
            help="Synthesize probes/valid_alternative.sh via a blind cross-family model",
        )
        p_ev.add_argument(
            "--execution-before-parity",
            action="store_true",
            help="Run sandbox controls before blind cross-family parity review",
        )
        p_ev.add_argument(
            "--anti-triviality",
            action="store_true",
            help="Run blind anti-triviality screen + hardening escalation before admission",
        )
        p_ev.add_argument("--qwen4-model", default=DEFAULT_QUALIFY_MODEL)
        p_ev.add_argument(
            "--qwen4-url",
            default=None,
            help="OpenAI-compatible endpoint URL for anti-triviality model (defaults to --router-url)",
        )
        p_ev.add_argument("--qwen4-k-screen", type=int, default=1)
        p_ev.add_argument(
            "--qwen4-temperature",
            type=float,
            default=0.0,
            help="Sampling temperature of the anti-triviality screen (match the qualifier to predict it)",
        )
        p_ev.add_argument(
            "--qwen4-screen-parallel",
            type=int,
            default=1,
            help="Number of anti-triviality draws to run at the same time",
        )
        p_ev.add_argument("--qwen4-max-turns", type=int, default=25)
        p_ev.add_argument("--qwen4-max-tokens", type=int, default=DEFAULT_QWEN4_MAX_TOKENS)
        p_ev.add_argument("--max-escalations", type=int, default=0)
        p_ev.add_argument("--holdout", action="append", default=[])
        p_ev.add_argument("--events-dir", default=None, help="Optional pipectl events directory")
        p_ev.add_argument("--campaign", default="tasksmith")
        p_ev.add_argument("--receipt-out", default=None)
        p_ev.set_defaults(func=_cmd_evolve)

    # 3. gate
    p_gate = sub.add_parser(
        "gate", help="Run 5-control separate-verifier sandbox gate + cross-family parity judge"
    )
    p_gate.add_argument("bundle", help="Harbor task bundle directory")
    p_gate.add_argument("--backend", choices=("hf-sandbox", "local"), default="hf-sandbox")
    p_gate.add_argument("--namespace", default=None)
    p_gate.add_argument("--sandbox-flavor", default="cpu-basic")
    p_gate.add_argument("--concurrency", type=int, default=3)
    p_gate.add_argument("--author-model", default=DEFAULT_AUTHOR_MODEL)
    p_gate.add_argument("--reviewer-model", default=DEFAULT_REVIEWER_MODEL)
    p_gate.add_argument("--reviewer-fallback", default=DEFAULT_REVIEWER_FALLBACK)
    p_gate.add_argument("--router-url", default=DEFAULT_HF_ROUTER_URL)
    p_gate.add_argument("--env-file", default=None)
    p_gate.add_argument("--skip-parity-judge", action="store_true")
    p_gate.add_argument("--execution-before-parity", action="store_true")
    p_gate.add_argument("--require-noop-baseline", action="store_true")
    p_gate.add_argument("--normalize-first", action="store_true")
    p_gate.add_argument("--holdout", action="append", default=[])
    p_gate.add_argument("--trajectory", default=None)
    p_gate.add_argument("--output", "-o", default=None)
    p_gate.set_defaults(func=_cmd_gate)

    # 4. rank
    p_rank = sub.add_parser(
        "rank", help="Rank sibling candidates with Deita Complexity x Quality + cosine filter"
    )
    p_rank.add_argument("input", help="Directory of Harbor bundles or JSONL of SiblingCandidate")
    p_rank.add_argument("--max-cosine-sim", type=float, default=0.85)
    p_rank.add_argument("--top-k", type=int, default=None)
    p_rank.add_argument("--output", "-o", default=None)
    p_rank.set_defaults(func=_cmd_rank)

    # 5. calibrate
    p_cal = sub.add_parser(
        "calibrate", help="Run sequential K=2 -> K=8 calibration over rollout attempts"
    )
    p_cal.add_argument("--attempts", required=True, help="JSONL file of RolloutAttempt records")
    p_cal.add_argument(
        "--solutions-output", help="Write an index of all observed correct solutions to JSONL"
    )
    p_cal.add_argument("--k-screen", type=int, default=2)
    p_cal.add_argument("--k-full", type=int, default=8)
    p_cal.add_argument("--promote-budget", type=int, default=None)
    p_cal.add_argument("--events-dir", default=None)
    p_cal.add_argument("--campaign", default="tasksmith")
    p_cal.add_argument("--output", "-o", default=None)
    p_cal.set_defaults(func=_cmd_calibrate)

    # 6. qualify
    p_qual = sub.add_parser(
        "qualify",
        help="Qualify tasks (offline receipts, strict bound matrices, or live sandboxes) and route saturated tasks to evolve_inbox",
    )
    p_qual.add_argument(
        "--attempts", default=None, help="Rollout/draw JSONL for offline qualification"
    )
    p_qual.add_argument(
        "--reference-attempts",
        default=None,
        help="Optional stronger reference-model rollout JSONL for dual-model tiering",
    )
    p_qual.add_argument(
        "--bundles",
        default=None,
        help="Harbor bundle dir or directory of bundles for live qualification",
    )
    p_qual.add_argument("--model", default=DEFAULT_QUALIFY_MODEL)
    p_qual.add_argument("--reference-model", default=DEFAULT_REFERENCE_MODEL)
    p_qual.add_argument("--endpoint-url", default=DEFAULT_HF_ROUTER_URL)
    p_qual.add_argument("--env-file", default=None)
    p_qual.add_argument("--backend", choices=("hf-sandbox", "local"), default="hf-sandbox")
    p_qual.add_argument("--namespace", default=None)
    p_qual.add_argument("--sandbox-flavor", default="cpu-basic")
    p_qual.add_argument("--concurrency", type=int, default=3)
    p_qual.add_argument("--k-screen", type=int, default=4)
    p_qual.add_argument("--k-full", type=int, default=8)
    p_qual.add_argument("--min-valid", type=int, default=3)
    p_qual.add_argument("--max-turns", type=int, default=35)
    p_qual.add_argument("--max-tokens", type=int, default=DEFAULT_QWEN4_MAX_TOKENS)
    p_qual.add_argument("--temperature", type=float, default=0.7)
    p_qual.add_argument("--no-expand-borderline", action="store_true")
    p_qual.add_argument(
        "--strict-bound",
        action="store_true",
        help="Enforce strict bound execution identity, trace digest, and 3-role receipt validation",
    )
    p_qual.add_argument("--execution-identity", default=None)
    p_qual.add_argument("--execution-manifest", default=None)
    p_qual.add_argument("--gate-results", default=None)
    p_qual.add_argument(
        "--evolve-inbox",
        default=None,
        help="Write `saturated_easy` tasks to JSONL for closed-loop complexity escalation",
    )
    p_qual.add_argument("--trajectory", default=None)
    p_qual.add_argument("--events-dir", default=None)
    p_qual.add_argument("--campaign", default="tasksmith")
    p_qual.add_argument("--output", "-o", default=None)
    p_qual.set_defaults(func=_cmd_qualify)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
