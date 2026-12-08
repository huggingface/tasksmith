"""Pydantic schemas for seed intake, operator packs, 5-control gating, ranking, and calibration."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SeedKind = Literal[
    "git_pr_or_chain",
    "repo_snapshot",
    "advisory_cve_fix",
    "arvo_fix_inversion",
    "paper_or_spec",
    "messy_world",
    "qa_or_trace",
    "harbor_bundle",
]

TrackKind = Literal["track1", "track2"]

EvolutionEffort = Literal["low", "medium", "high"]

NetworkMode = Literal["no-network", "allowlist", "public"]

InteractionProfile = Literal[
    "single_turn_policy",
    "single_file_repair",
    "multi_module_package",
    "full_repo_patch",
    "binary_triage",
    "workbook_recalc",
    "terminal_workflow",
]

ValidationOrigin = Literal["live_gate", "borrowed_receipt"]

CanonicalRolloutOutcome = Literal["mixed", "all_pass", "all_fail", "insufficient"]

# Why the K=2 screen did not promote a task to the full stage.
K2DropReason = Literal["all_pass", "promote_budget"]

QualificationBand = Literal["all_fail", "mixed", "all_pass"]

QualificationTier = Literal[
    "qwen4_mixed",
    "prime_both_mixed",
    "qwen4_mixed_ref_solved",
    "ref_mixed_qwen4_pass",
    "frontier_ref_only",
    "qwen4_only_solved",
    "saturated_easy",
    "quarantine_unsolved",
    "incomplete_void",
]

PipectlPhase = Literal["search", "generation", "validation", "rollouts", "training"]

PipectlEventKind = Literal[
    "stage_started",
    "stage_progress",
    "stage_finished",
    "job_tracked",
    "job_status",
    "decision",
    "heartbeat",
    "alert",
]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GitPrOrChainPayload(StrictModel):
    repo_url: str
    pr_urls: list[str] = Field(min_length=1)
    base_commit: str = Field(min_length=7, max_length=40)
    head_commit: str = Field(min_length=7, max_length=40)
    source_diff_sha256: str | None = None
    language: str = "python"


class RepoSnapshotPayload(StrictModel):
    repo_url: str
    commit_sha: str = Field(min_length=7, max_length=40)
    source_paths: list[str] = Field(min_length=1)
    test_paths: list[str] = Field(default_factory=list)
    anchor_symbols: list[str] = Field(default_factory=list)
    language: str = "python"


class AdvisoryCveFixPayload(StrictModel):
    cve_id: str = Field(min_length=4)
    repo_url: str
    base_commit: str = Field(min_length=7, max_length=40)
    fix_commit: str = Field(min_length=7, max_length=40)
    cwe_ids: list[str] = Field(default_factory=list)
    language: str = "python"
    docker_image: str | None = None


class ArvoFixInversionPayload(StrictModel):
    arvo_id: int = Field(ge=1)
    project: str = Field(min_length=1)
    sanitizer: str = Field(min_length=1)
    error_type: str = Field(min_length=1)
    crash_function: str = Field(min_length=1)
    vulnerable_image: str = Field(min_length=3)
    fix_image: str | None = None
    language: str = "c++"


class PaperOrSpecPayload(StrictModel):
    spec_title: str = Field(min_length=3)
    domain: str = "general"
    sections: list[str] = Field(default_factory=list)
    equations_or_rules: list[str] = Field(min_length=1)
    reference_inputs: dict[str, Any] = Field(default_factory=dict)


class MessyWorldPayload(StrictModel):
    workflow_template: str = Field(min_length=2)
    world_apps: list[str] = Field(min_length=1)
    world_records_count: int = Field(ge=1)
    seed_int: int = 0
    deliverable_dir: str = "/workspace/outputs"


class QaOrTracePayload(StrictModel):
    question: str = Field(min_length=5)
    gold_answer: str | dict[str, Any] | list[Any] | float | int
    trajectory_steps: int = Field(default=0, ge=0)
    tools_used: list[str] = Field(default_factory=list)


class HarborBundlePayload(StrictModel):
    bundle_path: str
    bundle_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    docker_image: str | None = None
    workdir: str = "/workspace"
    has_merged_head_tests_source: bool = False
    historical_pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    historical_solved: int | None = Field(default=None, ge=0)
    historical_attempts: int | None = Field(default=None, ge=0)


SeedPayload = (
    GitPrOrChainPayload
    | RepoSnapshotPayload
    | AdvisoryCveFixPayload
    | ArvoFixInversionPayload
    | PaperOrSpecPayload
    | MessyWorldPayload
    | QaOrTracePayload
    | HarborBundlePayload
)


class SeedEnvelope(StrictModel):
    """Normalized intake record for all supported seed kinds."""

    seed_id: str = Field(min_length=2, max_length=128)
    kind: SeedKind
    track_hint: TrackKind
    license_spdx: str = Field(min_length=2, default="Apache-2.0")
    source_repo: str = ""
    source_dataset: str = ""
    source_pr_url: str = ""
    family_key: str = ""
    split_group_id: str = ""
    pool: str = ""
    interaction_profile: InteractionProfile | None = None
    instruction_preview: str = ""
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload: dict[str, Any]
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_payload_by_kind(self) -> SeedEnvelope:
        validators: dict[SeedKind, type[BaseModel]] = {
            "git_pr_or_chain": GitPrOrChainPayload,
            "repo_snapshot": RepoSnapshotPayload,
            "advisory_cve_fix": AdvisoryCveFixPayload,
            "arvo_fix_inversion": ArvoFixInversionPayload,
            "paper_or_spec": PaperOrSpecPayload,
            "messy_world": MessyWorldPayload,
            "qa_or_trace": QaOrTracePayload,
            "harbor_bundle": HarborBundlePayload,
        }
        cls = validators[self.kind]
        cls.model_validate(self.payload)
        return self


class BorrowedReceipt(StrictModel):
    """Cryptographically bound receipt allowing reuse of prior container gate passes."""

    task_id: str
    bundle_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    docker_image: str
    holdout_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    controls_passed: list[str] = Field(default_factory=list)
    gate_version: str = "1.0.0"
    validated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class HoldoutScreenResult(StrictModel):
    subject_id: str
    passed: bool
    violations: list[str] = Field(default_factory=list)
    checked_manifests: int = 0
    max_shingle_jaccard: float = 0.0


class ContrastiveExample(StrictModel):
    example_id: str
    domain: str
    parent_summary: str
    bad_evolution_anti_pattern: str
    good_evolution_pattern: str
    calibrated_parent_pass_rate: float = Field(ge=0.0, le=1.0)
    calibrated_child_pass_rate: float = Field(ge=0.0, le=1.0)
    sample_instruction: str = Field(min_length=40)


class OperatorSpec(StrictModel):
    track: TrackKind
    name: str
    version: str = "1.0.0"
    effort: EvolutionEffort = "high"
    prompt_text: str
    examples: list[ContrastiveExample] = Field(default_factory=list)


class InformationPartitionReport(StrictModel):
    passed: bool
    word_count: int
    min_words: int = 80
    max_words: int = 180
    leaked_internal_paths: list[str] = Field(default_factory=list)
    leaked_call_chains: list[str] = Field(default_factory=list)
    hint_markers: list[str] = Field(default_factory=list)
    undocumented_test_literals: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)


class ParityVerdict(StrictModel):
    passed: bool
    verdict: Literal["PASS", "FAIL", "ERROR"]
    author_model: str
    reviewer_model: str
    distinct_family_verified: bool
    fn_issues: list[str] = Field(default_factory=list)
    fp_issues: list[str] = Field(default_factory=list)
    brittle_assertions: list[str] = Field(default_factory=list)
    summary: str = ""
    elapsed_sec: float = 0.0


class ControlTrialReceipt(StrictModel):
    control_name: Literal["noop", "oracle", "replay", "known_wrong_probe", "valid_alt_probe"]
    expected_reward: int = Field(ge=0, le=1)
    actual_reward: int | None = None
    passed: bool
    separate_verifier: bool = True
    executed_tests: int = 0
    failed_tests: int = 0
    behavioral_failure_verified: bool = True
    mtimes_normalized: bool = True
    git_objects_scrubbed: bool = True
    egress_blocked: bool = True
    agent_sandbox_id: str | None = None
    verifier_sandbox_id: str | None = None
    wall_sec: float = 0.0
    diagnostic: str = ""


class AntiTrivialityReceipt(StrictModel):
    """Result of the fast blind Qwen4 anti-triviality screen and optional hardening escalation."""

    model: str
    status: Literal["completed", "void", "skipped"]
    k_screen: int = Field(default=1, ge=1)
    valid: int = Field(default=0, ge=0)
    solved: int = Field(default=0, ge=0)
    void: int = Field(default=0, ge=0)
    turns_used: float | None = None
    escalated: bool = False
    hardening_rounds_used: int = Field(default=0, ge=0)
    hard_verified: bool = False
    summary: str = ""


class GateReceipt(StrictModel):
    task_id: str
    bundle_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    spec_test_sha256: str | None = None
    workspace_manifest_sha256: str | None = None
    workspace_tree_sha256: str | None = None
    tests_tree_sha256: str | None = None
    docker_image: str | None = None
    all_controls_passed: bool
    failure_stage: str | None = None
    failure_reason: str | None = None
    static_issues: list[str] = Field(default_factory=list)
    holdout_screen: HoldoutScreenResult
    partition_report: InformationPartitionReport
    parity_verdict: ParityVerdict | None = None
    controls: dict[str, ControlTrialReceipt] = Field(default_factory=dict)
    anti_triviality: AntiTrivialityReceipt | None = None
    validated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class StructuralFeatures(StrictModel):
    oracle_diff_lines: int = Field(ge=0)
    files_touched: int = Field(ge=0)
    unique_cli_tools: int = Field(ge=0)
    verifier_assertions: int = Field(ge=0)
    workspace_file_count: int = Field(ge=0)


class SiblingCandidate(StrictModel):
    candidate_id: str
    parent_id: str
    generation: int = Field(default=1, ge=0)
    operator: str = "parent"
    track: TrackKind = "track1"
    instruction: str
    features: StructuralFeatures
    parent_features: StructuralFeatures | None = None
    gate_passed: bool = True
    partition_passed: bool = True
    k2_pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    parent_pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)


class RankedCandidate(StrictModel):
    candidate_id: str
    parent_id: str
    operator: str
    generation: int
    complexity_score: float
    quality_score: float
    joint_score: float
    selected_after_diversity: bool
    max_cosine_similarity_to_selected: float = 0.0
    rank: int = Field(ge=1)
    features: StructuralFeatures


class SolutionArtifact(StrictModel):
    """Location and digest of the learner submission used by the verifier."""

    ref: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class ExecutionIdentity(StrictModel):
    """Immutable cryptographic execution identity binding a qualification run to model and artifacts."""

    run_prefix: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    model_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    openenv_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bundle_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    protocol_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class TraceEvidence(StrictModel):
    """Digest and token counters captured from a model's completion-token trace."""

    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_calls: int = Field(ge=1)
    generated_tokens: int = Field(ge=1)


class RoleReceipt(StrictModel):
    """Live per-role container verification receipt emitted by the 3-role Harbor runtime guard."""

    task_id: str = Field(min_length=1)
    role: Literal["agent_start", "verifier_init", "verifier_tests_staged"]
    session_id: str = Field(min_length=1)
    sandbox_id: str = Field(min_length=1)
    leaks_after_check: list[str] = Field(default_factory=list)
    expected_workspace_sha256: str | None = None
    stock_workspace_sha256: str | None = None
    final_workspace_sha256: str | None = None
    expected_tests_sha256: str | None = None
    stock_tests_sha256: str | None = None
    final_tests_sha256: str | None = None
    stock_exact_match: bool | None = None
    reconciliation_used: bool | None = None
    ts: str | None = None


class RolloutAttempt(StrictModel):
    task_id: str
    slot: int = Field(ge=0)
    stage: Literal["k2", "k4", "k8", "parent_k8", "anti_triviality", "qualify"] = "k8"
    model: str | None = None
    status: Literal["completed", "void"] | None = None
    reward: float | None = None
    solved: bool = False
    valid: bool = True
    verified_grade: int | None = Field(default=None, strict=True, ge=0, le=1)
    executed_tests: int | None = Field(default=None, ge=0)
    trace_valid: bool | None = None
    trace_error: str | None = None
    finish_reason: str | None = None
    solution: SolutionArtifact | None = None
    trial_name: str | None = None
    result_task_name: str | None = None
    identity: ExecutionIdentity | None = None
    trace_evidence: TraceEvidence | None = None
    role_receipts: list[RoleReceipt] | None = None
    turns: int | None = Field(default=0, ge=0)
    tool_calls: int | None = Field(default=0, ge=0)
    generated_tokens: int | None = Field(default=0, ge=0)
    elapsed_sec: float = Field(default=0.0, ge=0.0)
    error: str | None = None

    @model_validator(mode="after")
    def apply_verified_grade(self) -> RolloutAttempt:
        if self.trace_error:
            if self.trace_valid is True:
                raise ValueError("A rejected training trace cannot be marked valid")
            self.trace_valid = False
        if self.status == "void":
            if self.verified_grade is not None:
                raise ValueError("A void rollout attempt cannot carry a verified_grade")
            self.valid = False
            self.solved = False
            self.reward = None
            return self
        if self.executed_tests == 0 and self.verified_grade is None:
            # Zero executed tests indicates a verifier crash or collection failure: treat as void, never 0.
            self.status = "void"
            self.valid = False
            self.solved = False
            self.reward = None
            return self
        if self.verified_grade is None:
            return self
        if self.error or not self.valid:
            raise ValueError(
                "A verified grade requires a valid verifier result. Use trace_error for capture failures."
            )
        if self.reward is not None and self.reward != self.verified_grade:
            raise ValueError("Reward disagrees with verified_grade")
        solved = self.verified_grade == 1
        if "solved" in self.model_fields_set and self.solved != solved:
            raise ValueError("Solved flag disagrees with verified_grade")
        self.reward = float(self.verified_grade)
        self.solved = solved
        if self.status is None:
            self.status = "completed"
        # A verifier can grade a submission even when capture supplied no counters.
        for field in ("turns", "tool_calls", "generated_tokens"):
            if field not in self.model_fields_set:
                setattr(self, field, None)
        return self


class ModelQualificationStats(StrictModel):
    model: str
    k_target: int = Field(ge=1)
    scheduled: int = Field(ge=0)
    valid: int = Field(ge=0)
    solved: int = Field(ge=0)
    void: int = Field(ge=0)
    pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    band: QualificationBand | None = None
    mean_turns: float | None = None
    mean_tool_calls: float | None = None
    mean_tokens: float | None = None
    truncation_rate: float | None = Field(default=None, ge=0.0, le=1.0)


class QualificationRecord(StrictModel):
    """Per-task Qwen4-first qualification and routing receipt."""

    task_id: str
    parent_id: str | None = None
    split_group_id: str = ""
    bundle_sha256: str | None = None
    pool: str = ""
    interaction_profile: InteractionProfile | None = None
    qwen4: ModelQualificationStats
    reference: ModelQualificationStats | None = None
    qualification_tier: QualificationTier
    training_admissible: bool
    rl_informative: bool
    route_to_evolve_inbox: bool
    route_to_fn_triage: bool
    expanded_to_k_full: bool = False


class QualificationSummary(StrictModel):
    primary_model: str
    reference_model: str | None = None
    total_tasks: int
    rl_informative_count: int
    training_admissible_count: int
    saturated_easy_count: int
    quarantine_unsolved_count: int
    incomplete_void_count: int
    tier_counts: dict[str, int] = Field(default_factory=dict)
    evolve_inbox_task_ids: list[str] = Field(default_factory=list)
    fn_triage_task_ids: list[str] = Field(default_factory=list)
    records: list[QualificationRecord] = Field(default_factory=list)


class CalibrationTaskRecord(StrictModel):
    task_id: str
    parent_id: str | None = None
    arm: str = ""
    operator: str = ""
    promoted_to_k8: bool = False
    k2_drop_reason: K2DropReason | None = None
    k2_valid: int = 0
    k2_solved: int = 0
    k2_pass_rate: float | None = None
    total_valid: int = 0
    total_solved: int = 0
    graded_with_valid_trace: int = 0
    graded_with_rejected_trace: int = 0
    pass_rate: float | None = None
    outcome: CanonicalRolloutOutcome = "insufficient"
    mean_turns: float | None = None
    mean_tool_calls: float | None = None
    mean_tokens: float | None = None
    parent_pass_rate: float | None = None
    delta_pass_rate: float | None = None
    hardened_directionally: bool | None = None


class CalibrationSummary(StrictModel):
    """Counts of one calibration run.

    Every candidate lands in exactly one of five counts: `mixed_count`, `all_pass_count`,
    `all_fail_count`, `insufficient_count` or `dropped_at_k2`. `insufficient_count` holds the
    promoted tasks whose full stage lacks valid attempts. A task the screen chose not to
    promote is in `dropped_at_k2`, split by reason into `dropped_k2_all_pass` and
    `dropped_over_budget`.
    """

    total_candidates: int
    screened_at_k2: int
    promoted_to_k8: int
    dropped_at_k2: int
    dropped_k2_all_pass: int = 0
    dropped_over_budget: int = 0
    rollouts_executed: int
    naive_k8_rollouts: int
    rollout_savings_fraction: float
    mixed_count: int
    all_pass_count: int
    all_fail_count: int
    insufficient_count: int
    mixed_yield: float
    directional_hardening_rate: float | None = None
    records: list[CalibrationTaskRecord] = Field(default_factory=list)


class PipectlEvent(StrictModel):
    """Append-only event log record matching pipectl schema v1 (zero cost fields)."""

    v: Literal[1] = 1
    ts: str = Field(default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"))
    campaign: str
    phase: PipectlPhase
    stage: str
    kind: PipectlEventKind
    actor: dict[str, str]
    job: dict[str, str] | None = None
    counts: dict[str, int] | None = None
    decision: str | None = None
    message: str | None = None
    refs: list[dict[str, str]] = Field(default_factory=list)
