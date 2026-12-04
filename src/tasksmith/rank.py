"""Native Deita-style joint Complexity x Quality sibling ranker + cosine diversity filter."""

from __future__ import annotations

import ast
import difflib
import hashlib
import math
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from tasksmith.models import RankedCandidate, SiblingCandidate, StructuralFeatures

_CLI_TOOL_CANDIDATES = {
    "awk",
    "bc",
    "cmake",
    "curl",
    "diff",
    "find",
    "flock",
    "g++",
    "gcc",
    "git",
    "grep",
    "gzip",
    "ip",
    "iverilog",
    "jq",
    "make",
    "node",
    "openssl",
    "patch",
    "pytest",
    "python",
    "python3",
    "rg",
    "sed",
    "soffice",
    "sort",
    "sqlite3",
    "tar",
    "tmux",
    "uniq",
    "vvp",
    "xargs",
}
_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")


def _workspace_dir(bundle_dir: Path) -> Path:
    ws = bundle_dir / "environment" / "workspace"
    if ws.is_dir():
        return ws
    src = bundle_dir / "environment" / "source"
    if src.is_dir():
        return src
    return bundle_dir / "environment"


def _count_pytest_assertions(py_text: str) -> int:
    try:
        tree = ast.parse(py_text)
    except SyntaxError:
        return len(re.findall(r"\bassert\b", py_text))
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            count += 1
        elif isinstance(node, ast.Call):
            fn = node.func
            name = (
                fn.id
                if isinstance(fn, ast.Name)
                else (fn.attr if isinstance(fn, ast.Attribute) else "")
            )
            if name in {"raises", "approx", "assertEqual", "assertTrue", "assertAlmostEqual"}:
                count += 1
    return max(count, 1)


def extract_structural_features(bundle_dir: Path) -> StructuralFeatures:
    """Compute structural complexity features directly from a Harbor bundle on disk."""
    ws_dir = _workspace_dir(bundle_dir)
    ws_files = (
        [
            p
            for p in ws_dir.rglob("*")
            if p.is_file()
            and "__pycache__" not in p.parts
            and p.name != "Dockerfile"
            and p.suffix != ".pyc"
        ]
        if ws_dir.is_dir()
        else []
    )

    sol_dir = bundle_dir / "solution"
    solve_sh = (
        (sol_dir / "solve.sh").read_text(encoding="utf-8", errors="ignore")
        if (sol_dir / "solve.sh").is_file()
        else ""
    )
    cli_tools = {
        tok for tok in re.findall(r"\b[a-z0-9_+-]+\b", solve_sh) if tok in _CLI_TOOL_CANDIDATES
    }

    # Estimate oracle diff lines & files touched (reference files vs starter workspace, plus solve.sh body)
    diff_lines = 0
    files_touched = 0
    ref_root = sol_dir / "reference"
    if ref_root.is_dir():
        for ref_file in sorted(p for p in ref_root.rglob("*") if p.is_file()):
            rel = ref_file.relative_to(ref_root)
            files_touched += 1
            starter_file = ws_dir / rel
            a_lines = (
                starter_file.read_text(encoding="utf-8", errors="ignore").splitlines()
                if starter_file.is_file()
                else []
            )
            b_lines = ref_file.read_text(encoding="utf-8", errors="ignore").splitlines()
            diff = list(difflib.unified_diff(a_lines, b_lines, n=0))
            diff_lines += sum(
                1 for ln in diff if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---"))
            )
    else:
        sol_files = (
            [p for p in sol_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
            if sol_dir.is_dir()
            else []
        )
        files_touched = max(1, len(sol_files))
        for sf in sol_files:
            if sf.stat().st_size <= 256_000:
                diff_lines += len(
                    [
                        ln
                        for ln in sf.read_text(encoding="utf-8", errors="ignore").splitlines()
                        if ln.strip() and not ln.strip().startswith("#")
                    ]
                )

    # Count verifier assertions across pytest, expected.json checks, or contract.json expected_passes
    assertions = 0
    tests_dir = bundle_dir / "tests"
    if (tests_dir / "test_outputs.py").is_file():
        assertions += _count_pytest_assertions(
            (tests_dir / "test_outputs.py").read_text(encoding="utf-8", errors="ignore")
        )
    if (tests_dir / "expected.json").is_file():
        import json

        exp = json.loads((tests_dir / "expected.json").read_text(encoding="utf-8"))
        assertions += len(exp.get("checks") or [])
    if (tests_dir / "contract.json").is_file():
        import json

        con = json.loads((tests_dir / "contract.json").read_text(encoding="utf-8"))
        assertions += len(con.get("expected_passes") or [])

    return StructuralFeatures(
        oracle_diff_lines=max(diff_lines, 1),
        files_touched=max(files_touched, 1),
        unique_cli_tools=len(cli_tools),
        verifier_assertions=max(assertions, 1),
        workspace_file_count=len(ws_files),
    )


def _embed_candidate(cand: SiblingCandidate, dim: int = 256) -> np.ndarray:
    """Create a deterministic L2-normalized hashed n-gram + structural vector in numpy."""
    vec = np.zeros(dim + 5, dtype=np.float64)
    tokens = _TOKEN_RE.findall(cand.instruction.lower())
    grams = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    for g in grams:
        digest = hashlib.blake2b(g.encode("utf-8"), digest_size=4).digest()
        idx = int.from_bytes(digest, "little") % dim
        sign = 1.0 if (digest[0] & 1) == 0 else -1.0
        vec[idx] += sign

    text_norm = np.linalg.norm(vec[:dim])
    if text_norm > 1e-12:
        vec[:dim] /= text_norm

    f = cand.features
    struct = np.array(
        [
            math.log1p(f.oracle_diff_lines),
            math.log1p(f.files_touched),
            math.log1p(f.unique_cli_tools),
            math.log1p(f.verifier_assertions),
            math.log1p(f.workspace_file_count),
        ],
        dtype=np.float64,
    )
    s_norm = np.linalg.norm(struct)
    if s_norm > 1e-12:
        vec[dim:] = 0.35 * (struct / s_norm)

    total_norm = np.linalg.norm(vec)
    return vec / total_norm if total_norm > 1e-12 else vec


def _complexity_score(cand: SiblingCandidate) -> float:
    f = cand.features
    base_c = (
        0.30 * math.log1p(f.oracle_diff_lines)
        + 0.25 * math.log1p(f.files_touched * 3.0)
        + 0.15 * math.log1p(f.unique_cli_tools * 2.0)
        + 0.20 * math.log1p(f.verifier_assertions)
        + 0.10 * math.log1p(f.workspace_file_count)
    )
    growth_bonus = 1.0
    if cand.parent_features is not None:
        pf = cand.parent_features
        ratios = [
            (f.oracle_diff_lines + 1.0) / (pf.oracle_diff_lines + 1.0),
            (f.files_touched + 0.5) / (pf.files_touched + 0.5),
            (f.verifier_assertions + 1.0) / (pf.verifier_assertions + 1.0),
        ]
        monotone_dims = sum(1 for r in ratios if r > 1.05)
        growth_bonus = 1.0 + 0.18 * monotone_dims + 0.10 * min(cand.generation, 3)
    return round(base_c * growth_bonus, 6)


def _quality_score(cand: SiblingCandidate) -> float:
    if not cand.gate_passed:
        return 0.05
    q = 1.0 if cand.partition_passed else 0.70
    if cand.k2_pass_rate is not None:
        # Mixed K=2 (0.5) is peak immediate RL signal; 0.0 on an 8/8 parent is also strong hardening;
        # 1.0 (2/2 solved) indicates likely saturation and is sharply down-weighted.
        if 0.0 < cand.k2_pass_rate < 1.0:
            q *= 1.35
        elif cand.k2_pass_rate == 0.0:
            q *= 1.10 if (cand.parent_pass_rate is None or cand.parent_pass_rate >= 0.5) else 0.75
        else:  # k2_pass_rate == 1.0
            q *= 0.35
    return round(q, 6)


class DeitaFiltering:
    """Deita joint Complexity x Quality ranker with greedy cosine-similarity diversity filtering."""

    def __init__(self, *, max_cosine_similarity: float = 0.85, top_k: int | None = None) -> None:
        if not (0.0 < max_cosine_similarity <= 1.0):
            raise ValueError("max_cosine_similarity must be in (0, 1]")
        self.max_cosine_similarity = max_cosine_similarity
        self.top_k = top_k

    def rank_and_filter(self, candidates: Sequence[SiblingCandidate]) -> list[RankedCandidate]:
        if not candidates:
            return []

        scored: list[tuple[SiblingCandidate, float, float, float, np.ndarray]] = []
        for cand in candidates:
            c_score = _complexity_score(cand)
            q_score = _quality_score(cand)
            j_score = round(c_score * q_score, 6)
            emb = _embed_candidate(cand)
            scored.append((cand, c_score, q_score, j_score, emb))

        scored.sort(key=lambda item: (-item[3], -item[1], item[0].candidate_id))

        selected_embs: list[np.ndarray] = []
        results: list[RankedCandidate] = []
        selected_count = 0

        for rank_idx, (cand, c_score, q_score, j_score, emb) in enumerate(scored, 1):
            max_sim = 0.0
            if selected_embs:
                sims = np.dot(np.vstack(selected_embs), emb)
                max_sim = float(np.max(sims))

            under_budget = self.top_k is None or selected_count < self.top_k
            keep = bool(cand.gate_passed and under_budget and max_sim < self.max_cosine_similarity)
            if keep:
                selected_embs.append(emb)
                selected_count += 1

            results.append(
                RankedCandidate(
                    candidate_id=cand.candidate_id,
                    parent_id=cand.parent_id,
                    operator=cand.operator,
                    generation=cand.generation,
                    complexity_score=c_score,
                    quality_score=q_score,
                    joint_score=j_score,
                    selected_after_diversity=keep,
                    max_cosine_similarity_to_selected=round(max_sim, 4),
                    rank=rank_idx,
                    features=cand.features,
                )
            )
        return results
