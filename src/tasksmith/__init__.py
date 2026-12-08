"""Tasksmith: seed intake, two-track complexity evolution, parity gating, and RL calibration."""

from __future__ import annotations

from importlib.metadata import version

from tasksmith.models import (
    AntiTrivialityReceipt,
    BorrowedReceipt,
    CalibrationSummary,
    CalibrationTaskRecord,
    ContrastiveExample,
    ControlTrialReceipt,
    ExecutionIdentity,
    GateReceipt,
    InformationPartitionReport,
    ModelQualificationStats,
    OperatorSpec,
    ParityVerdict,
    PipectlEvent,
    QualificationRecord,
    QualificationSummary,
    RankedCandidate,
    RoleReceipt,
    RolloutAttempt,
    SeedEnvelope,
    SeedKind,
    SiblingCandidate,
    SolutionArtifact,
    StructuralFeatures,
    TraceEvidence,
    TrackKind,
)
from tasksmith.submissions import retain_submission

__version__ = version("tasksmith")

__all__ = [
    "AntiTrivialityReceipt",
    "BorrowedReceipt",
    "CalibrationSummary",
    "CalibrationTaskRecord",
    "ContrastiveExample",
    "ControlTrialReceipt",
    "ExecutionIdentity",
    "GateReceipt",
    "InformationPartitionReport",
    "ModelQualificationStats",
    "OperatorSpec",
    "ParityVerdict",
    "PipectlEvent",
    "QualificationRecord",
    "QualificationSummary",
    "RankedCandidate",
    "RoleReceipt",
    "RolloutAttempt",
    "SeedEnvelope",
    "SeedKind",
    "SiblingCandidate",
    "SolutionArtifact",
    "StructuralFeatures",
    "TraceEvidence",
    "TrackKind",
    "__version__",
    "retain_submission",
]
