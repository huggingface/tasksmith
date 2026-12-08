"""Track 2 Operator Engine: Solution-First Recursive Worlds, Workbook Recalculation & Qwen4 Escalation.

Supports:
  - Control: `seta_increase_difficulty` (spec-first design -> bundle synthesis).
  - Workbook Recalculation: `recalc_workbook` (fixed starter workbook + edited-world recalculation).
  - Solution-First DAG & Constraint Evolution: `extend_dag_length`, `tighten_graded_constraint`,
    and `solution_first` (extend `/workspace/` + `solution/` first, observe outputs and idempotency
    in an isolated sandbox with structured binary previews, then align `tests/`, `instruction.md`,
    and probes while carrying full `AuthoringContext` across every stage).
  - Optional cross-family blind `probes/valid_alternative.sh` generation and Qwen4 anti-triviality
    hardening escalation before admission.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from tasksmith.gate import (
    VENDORED_PYTEST_REL,
    HFSandboxBackend,
    LocalSubprocessBackend,
    SandboxBackend,
    generate_blind_valid_alternative,
    local_shell_environment,
    resolve_bundle_workspace_dir,
    resolve_pinned_image,
    run_five_control_gate,
    scrub_git_and_normalize_mtimes,
    vendor_pytest_shim,
)
from tasksmith.inspectors import (
    INSPECTABLE_BINARY_SUFFIXES,
    SANDBOX_OBSERVE_SNAPSHOT_PY,
    inspect_artifact,
)
from tasksmith.llm import (
    DEFAULT_AUTHOR_MODEL,
    DEFAULT_QWEN4_MAX_TOKENS,
    DEFAULT_QWEN4_MODEL,
    DEFAULT_REVIEWER_FALLBACK,
    DEFAULT_REVIEWER_MODEL,
    RouterLLMClient,
    TrajectoryLogger,
)
from tasksmith.models import (
    AntiTrivialityReceipt,
    EvolutionEffort,
    GateReceipt,
    NetworkMode,
    ParityVerdict,
    RolloutAttempt,
)
from tasksmith.operator_loader import format_contrastive_examples, load_operator_pack
from tasksmith.qualify import run_qwen4_anti_triviality_screen
from tasksmith.seed import HoldoutScreener, seta_parent_stem

VerifierMode = Literal["auto", "extend", "replace"]

# Repair and escalation calls re-emit several whole files with reasoning enabled, and reasoning
# tokens count against the output budget. About four in ten of these calls spend the whole budget
# on reasoning whatever its size, and `complete_file_blocks` then retries with reasoning off. A
# larger first budget mostly makes those runaway calls cost more: five in six of the calls that
# do complete fit in 16384 tokens.
_REWRITE_MAX_TOKENS = 16384

_TEXT_SNAPSHOT_SUFFIXES = frozenset(
    {
        ".py",
        ".sh",
        ".md",
        ".txt",
        ".json",
        ".jsonl",
        ".yaml",
        ".yml",
        ".toml",
        ".csv",
        ".tsv",
        ".sql",
        ".xml",
        ".ini",
        ".cfg",
        ".rst",
        ".v",
        ".sv",
    }
)


def _offline_pytest_fallback_snippet(
    *,
    tests_dir: str = "/tests",
    workspace_dir: str = "/workspace",
    junit_path: str = "/logs/verifier/junit.xml",
) -> str:
    """Python source that runs the verifier when the image has no `pytest` executable.

    The vendored fallback directory goes last on `sys.path`, so a real pytest in site-packages
    still wins and the bundled copy is used only when nothing else provides `pytest`.
    """
    vendor_dir = f"{tests_dir}/{Path(VENDORED_PYTEST_REL).parent.name}"
    return (
        f"import sys; sys.path.insert(0, {workspace_dir!r}); sys.path.insert(0, {tests_dir!r}); "
        f"sys.path.append({vendor_dir!r}); import pytest; "
        "raise SystemExit(pytest.main(['-v', '--tb=short', '-p', 'no:cacheprovider', "
        f"'--junitxml={junit_path}', '{tests_dir}/test_outputs.py']))"
    )


def _standardized_offline_pytest_sh() -> str:
    """Render offline separate-verifier `tests/test.sh`.

    Preserves `/tests` on `sys.path` even under `python3 -I` so sibling helper modules
    (`driver.py`, `rules.py`, `verify.py`) import cleanly, and maps pytest collection or
    internal errors (`rc` in 2, 3, 4) to `-1` in `reward.txt` so verifier crashes never
    masquerade as `reward=0`. When the image has no pytest at all, the run falls back to the
    copy vendored at `tests/_vendor/pytest.py`.
    """
    return (
        "#!/usr/bin/env bash\n"
        "set -uo pipefail\n"
        "mkdir -p /logs/verifier\n"
        'echo "0" > /logs/verifier/reward.txt\n\n'
        "export PYTHONDONTWRITEBYTECODE=1\n"
        "export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1\n\n"
        'PYTEST_BIN="/opt/verifier_venv/bin/pytest"\n'
        'if [ ! -x "$PYTEST_BIN" ]; then\n'
        "  if command -v pytest >/dev/null 2>&1; then\n"
        '    PYTEST_BIN="$(command -v pytest)"\n'
        "  else\n"
        '    PYTEST_BIN=""\n'
        "  fi\n"
        "fi\n\n"
        'if [ -n "$PYTEST_BIN" ]; then\n'
        '  PYTHONPATH="/workspace:/tests:${PYTHONPATH:-}" "$PYTEST_BIN" /tests/test_outputs.py -v --tb=short -p no:cacheprovider --junitxml=/logs/verifier/junit.xml\n'
        "  rc=$?\n"
        "else\n"
        f'  python3 -I -c "{_offline_pytest_fallback_snippet()}"\n'
        "  rc=$?\n"
        "fi\n\n"
        'if [ "$rc" -eq 0 ]; then\n'
        '  echo "1" > /logs/verifier/reward.txt\n'
        'elif [ "$rc" -eq 1 ]; then\n'
        '  echo "0" > /logs/verifier/reward.txt\n'
        "else\n"
        '  echo "-1" > /logs/verifier/reward.txt\n'
        "fi\n"
        "exit 0\n"
    )


def _detect_parent_verifier_helpers(tests_dir: Path) -> list[Path]:
    """Return inherited verifier helper modules besides `test.sh` and `test_outputs.py`."""
    if not tests_dir.is_dir():
        return []
    helpers: list[Path] = []
    for p in sorted(tests_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name in {"test.sh", "test_outputs.py"}:
            continue
        if p.suffix in {".py", ".json", ".xlsx", ".sql", ".v", ".sv"}:
            helpers.append(p)
    return helpers


# An `allowlist` task is still offline. The one network it can need is its own loopback interface,
# for a service it starts itself.
LOOPBACK_ALLOWED_HOSTS = ("127.0.0.1",)


def _network_policy_toml(network_mode: str) -> str:
    """Render the network policy lines of one `task.toml` section.

    Some sandbox providers deny loopback connections unless the allowlist names the loopback
    address. The gate's own backend adds it, so a task that leaves it out passes the gate and
    then cannot reach its own service under a harness that reads the policy from `task.toml`.
    """
    lines = f"network_mode = {json.dumps(network_mode)}\n"
    if network_mode == "allowlist":
        lines += f"allowed_hosts = {json.dumps(list(LOOPBACK_ALLOWED_HOSTS))}\n"
    return lines


def _prepare_track2_child_base(
    parent_dir: Path,
    child_dir: Path,
    child_task_id: str,
    *,
    pinned_image_override: str | None = None,
    network_mode: NetworkMode = "no-network",
    verifier_mode: VerifierMode = "auto",
) -> tuple[Path, list[str]]:
    """Copy a Track 2 Harbor bundle into `child_dir` in clean separate-verifier format."""
    if child_dir.exists():
        shutil.rmtree(child_dir)
    shutil.copytree(
        parent_dir, child_dir, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git")
    )

    pinned = pinned_image_override or resolve_pinned_image(parent_dir)
    if not pinned:
        raise ValueError(
            f"Track 2 parent {parent_dir} must specify or receive a sha256-pinned container image"
        )

    # Flatten `environment/workspace/*` -> `environment/*` and remove `environment/Dockerfile`
    # so Harbor uploads `environment/` directly into `/workspace` on `hf-sandbox`!
    env_dir = child_dir / "environment"
    env_dir.mkdir(parents=True, exist_ok=True)
    if (env_dir / "Dockerfile").is_file():
        (env_dir / "Dockerfile").unlink()
    if (env_dir / "workspace").is_dir():
        tmp = child_dir / "_ws_flat_tmp"
        shutil.move(str(env_dir / "workspace"), str(tmp))
        for item in tmp.iterdir():
            dest = env_dir / item.name
            if dest.exists():
                if dest.is_dir():
                    shutil.rmtree(dest)
                else:
                    dest.unlink()
            shutil.move(str(item), str(dest))
        tmp.rmdir()

    old_toml = (
        tomllib.loads((child_dir / "task.toml").read_text(encoding="utf-8"))
        if (child_dir / "task.toml").is_file()
        else {}
    )
    meta = old_toml.get("metadata") or {}
    art_lines = [
        "[[artifacts]]",
        'source = "/workspace"',
        'exclude = ["__pycache__", "*.pyc", ".pytest_cache"]',
        "",
    ]

    cat = str(meta.get("category") or "terminal-workflow")
    lic = str(
        meta.get("license") or (meta.get("apex_gap") or {}).get("source_license") or "Apache-2.0"
    )
    split_group_id = str(
        meta.get("split_group_id")
        or meta.get("parent_family_id")
        or meta.get("family_key")
        or seta_parent_stem(parent_dir.name)
    )
    pool = str(meta.get("pool") or cat)
    is_wb = any(env_dir.rglob("*.xlsx"))
    profile = str(
        meta.get("interaction_profile") or ("workbook_recalc" if is_wb else "terminal_workflow")
    )

    net_lines = _network_policy_toml(network_mode)
    new_toml = (
        'schema_version = "1.3"\n\n'
        "[task]\n"
        f'name = "tasksmith/{child_task_id}"\n\n'
        "[metadata]\n"
        'difficulty = "hard"\n'
        f"category = {json.dumps(cat)}\n"
        f"license = {json.dumps(lic)}\n"
        f"parent_task_id = {json.dumps(parent_dir.name)}\n"
        f"split_group_id = {json.dumps(split_group_id)}\n"
        f"pool = {json.dumps(pool)}\n"
        f"interaction_profile = {json.dumps(profile)}\n\n"
        "[environment]\n"
        f"docker_image = {json.dumps(pinned)}\n"
        'workdir = "/workspace"\n'
        "cpus = 2\n"
        "memory_mb = 4096\n"
        f"{net_lines}\n"
        "[agent]\n"
        "timeout_sec = 1800\n"
        f"{net_lines}\n"
        "[verifier]\n"
        "timeout_sec = 300\n"
        f"{net_lines}"
        'environment_mode = "separate"\n\n'
        "[verifier.environment]\n"
        'workdir = "/workspace"\n'
        f"{net_lines}"
        "cpus = 2\n"
        "memory_mb = 4096\n\n" + "\n".join(art_lines)
    )
    (child_dir / "task.toml").write_text(new_toml, encoding="utf-8")

    # Handle inherited parent verifier helper modules explicitly so dead conflicting files
    # are never left stranded in `tests/` for the blind reviewer.
    tests_dir = child_dir / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    helpers = _detect_parent_verifier_helpers(tests_dir)
    kept_helper_names: list[str] = []
    if verifier_mode == "replace":
        for hp in helpers:
            if hp.suffix in {".py", ".json"}:
                hp.unlink(missing_ok=True)
    else:
        kept_helper_names = [hp.name for hp in helpers]

    test_sh = tests_dir / "test.sh"
    test_sh.write_text(_standardized_offline_pytest_sh(), encoding="utf-8")
    test_sh.chmod(0o755)
    vendor_pytest_shim(child_dir)
    return env_dir, kept_helper_names


def _snapshot_parent_context(parent_dir: Path, max_total_chars: int = 48_000) -> str:
    """Serialize readable text files AND structured binary previews from `parent_dir`."""
    chunks: list[str] = []
    used = 0
    for p in sorted(parent_dir.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or ".git" in p.parts:
            continue
        rel = p.relative_to(parent_dir).as_posix()
        if rel == VENDORED_PYTEST_REL:
            continue
        suf = p.suffix.lower()
        if suf in {".pyc", ".png", ".jpg", ".gz", ".tar", ".whl"}:
            chunks.append(f"### {rel} (binary, {p.stat().st_size} bytes)")
            continue
        if suf in INSPECTABLE_BINARY_SUFFIXES:
            preview = inspect_artifact(p, max_chars=7000)
            block = (
                f"### {rel} (structured binary preview, {p.stat().st_size} bytes — preserved in /workspace/)\n"
                f"```\n{preview}\n```"
                if preview
                else f"### {rel} (binary fixture, {p.stat().st_size} bytes — preserved in /workspace/)"
            )
            if used + len(block) <= max_total_chars:
                chunks.append(block)
                used += len(block)
            else:
                chunks.append(f"### {rel} ({p.stat().st_size} bytes, omitted for context budget)")
            continue
        if suf == ".pdf":
            chunks.append(
                f"### {rel} (PDF fixture, {p.stat().st_size} bytes — preserved in /workspace/)"
            )
            continue
        if p.stat().st_size > 32_000:
            txt = p.read_text(encoding="utf-8", errors="ignore")[:6000] + "\n...[truncated]..."
        else:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        block = f"### {rel}\n```\n{txt.rstrip()}\n```"
        if used + len(block) > max_total_chars:
            chunks.append(f"### {rel} ({p.stat().st_size} bytes, omitted for context budget)")
            continue
        chunks.append(block)
        used += len(block)
    return "\n\n".join(chunks)


@dataclass
class AuthoringContext:
    """Immutable parent contract + live Stage 1/2 artifacts carried through all Track 2 stages.

    Fixes Stage 2 fix and Stage 3 context amnesia so every downstream stage sees the parent
    rules, inherited verifier helpers, Stage 1 emitted workspace docs, all solution scripts,
    and structured binary previews.
    """

    parent_id: str
    child_task_id: str
    artifact_paths: list[str]
    is_workbook_task: bool
    parent_snapshot: str
    parent_spec_docs: dict[str, str] = field(default_factory=dict)
    parent_binary_previews: dict[str, str] = field(default_factory=dict)
    inherited_verifier_helpers: dict[str, str] = field(default_factory=dict)
    stage1_workspace_docs: dict[str, str] = field(default_factory=dict)
    stage1_solution_files: dict[str, str] = field(default_factory=dict)
    observation: dict[str, Any] | None = None

    @classmethod
    def from_parent(
        cls,
        parent_dir: Path,
        child_dir: Path,
        *,
        artifact_paths: list[str],
        kept_verifier_helpers: list[str],
    ) -> AuthoringContext:
        ws_dir = resolve_bundle_workspace_dir(child_dir)
        is_wb = any(ws_dir.rglob("*.xlsx"))
        parent_spec_docs: dict[str, str] = {}
        parent_binary_previews: dict[str, str] = {}
        inherited_helpers: dict[str, str] = {}

        # Capture immutable parent docs (`instruction.md`, `README.md`, `inputs/*.md|json`, `config/*`, `context/*`)
        for rel in ("instruction.md", "README.md"):
            p = parent_dir / rel
            if p.is_file() and p.stat().st_size <= 32_000:
                parent_spec_docs[rel] = p.read_text(encoding="utf-8", errors="ignore")

        parent_ws = resolve_bundle_workspace_dir(parent_dir)
        if parent_ws.is_dir():
            for p in sorted(parent_ws.rglob("*")):
                if not p.is_file() or "__pycache__" in p.parts:
                    continue
                rel = p.relative_to(parent_ws).as_posix()
                suf = p.suffix.lower()
                if suf in INSPECTABLE_BINARY_SUFFIXES:
                    prev = inspect_artifact(p, max_chars=7000)
                    if prev:
                        parent_binary_previews[f"workspace/{rel}"] = prev
                elif (
                    (
                        rel.startswith(("inputs/", "config/", "context/"))
                        or p.name.upper() in {"RULES.MD", "SPEC.MD", "README.MD", "POLICY.JSON"}
                    )
                    and suf in _TEXT_SNAPSHOT_SUFFIXES
                    and p.stat().st_size <= 24_000
                ):
                    parent_spec_docs[f"workspace/{rel}"] = p.read_text(
                        encoding="utf-8", errors="ignore"
                    )

        # Capture inherited parent verifier files (`tests/driver.py`, `tests/rules.py`, `tests/baseline_ref.py`, `tests/tb_*.v`, `tests/test_outputs.py`)
        tests_dir = child_dir / "tests"
        for name in [*kept_verifier_helpers, "test_outputs.py"]:
            hp = tests_dir / name
            if (
                hp.is_file()
                and hp.suffix in {".py", ".json", ".v", ".sv"}
                and hp.stat().st_size <= 28_000
            ):
                inherited_helpers[f"tests/{name}"] = hp.read_text(encoding="utf-8", errors="ignore")

        return cls(
            parent_id=parent_dir.name,
            child_task_id=child_dir.name,
            artifact_paths=artifact_paths,
            is_workbook_task=is_wb,
            parent_snapshot=_snapshot_parent_context(parent_dir),
            parent_spec_docs=parent_spec_docs,
            parent_binary_previews=parent_binary_previews,
            inherited_verifier_helpers=inherited_helpers,
        )

    def refresh_from_child(self, child_dir: Path, ws_dir: Path) -> None:
        """Snapshot all current Stage 1 workspace docs and all `solution/` scripts from `child_dir`."""
        ws_docs: dict[str, str] = {}
        if ws_dir.is_dir():
            for p in sorted(ws_dir.rglob("*")):
                if not p.is_file() or "__pycache__" in p.parts:
                    continue
                suf = p.suffix.lower()
                if suf in _TEXT_SNAPSHOT_SUFFIXES and p.stat().st_size <= 24_000:
                    rel = p.relative_to(ws_dir).as_posix()
                    ws_docs[f"workspace/{rel}"] = p.read_text(encoding="utf-8", errors="ignore")
        self.stage1_workspace_docs = ws_docs

        sol_files: dict[str, str] = {}
        sol_dir = child_dir / "solution"
        if sol_dir.is_dir():
            for p in sorted(sol_dir.rglob("*")):
                if not p.is_file() or "__pycache__" in p.parts:
                    continue
                if p.stat().st_size <= 32_000:
                    rel = p.relative_to(child_dir).as_posix()
                    sol_files[rel] = p.read_text(encoding="utf-8", errors="ignore")
        self.stage1_solution_files = sol_files

    def _format_file_dict(self, mapping: dict[str, str], max_chars: int) -> str:
        parts: list[str] = []
        used = 0
        for rel, body in sorted(mapping.items()):
            block = f"### {rel}\n```\n{body.rstrip()}\n```"
            if used + len(block) > max_chars:
                rem = max(0, max_chars - used - 64)
                if rem > 200:
                    parts.append(f"### {rel}\n```\n{body[:rem].rstrip()}\n...[truncated]...\n```")
                break
            parts.append(block)
            used += len(block)
        return "\n\n".join(parts)

    def render_step2_fix_context(self) -> str:
        """Complete context for `track2_step2_solution_fix` so it repairs the task rather than drifting."""
        sections = [
            f"Parent Task ID: `{self.parent_id}` -> Child Task ID: `{self.child_task_id}`",
            f"Separate-verifier artifact path(s): {json.dumps(self.artifact_paths)}",
        ]
        if self.parent_spec_docs:
            sections.append(
                "## Immutable Parent Specification & Rules\n"
                + self._format_file_dict(self.parent_spec_docs, 12_000)
            )
        if self.parent_binary_previews:
            sections.append(
                "## Starter Binary Fixture Schemas\n"
                + self._format_file_dict(self.parent_binary_previews, 10_000)
            )
        if self.stage1_workspace_docs:
            sections.append(
                "## Current Stage 1 Workspace Docs\n"
                + self._format_file_dict(self.stage1_workspace_docs, 10_000)
            )
        if self.stage1_solution_files:
            sections.append(
                "## Current `solution/` Scripts To Fix\n"
                + self._format_file_dict(self.stage1_solution_files, 14_000)
            )
        return "\n\n".join(sections)

    def render_step3_context(self) -> str:
        """Complete Stage 3 context preserving parent rules, verifier helpers, Stage 1 docs, solution, and observation."""
        sections = [
            f"Parent Task ID: `{self.parent_id}` -> Child Task ID: `{self.child_task_id}`",
            f"Separate-verifier artifact path(s): {json.dumps(self.artifact_paths)}",
        ]
        if self.parent_spec_docs:
            sections.append(
                "## Original Parent Specification & Author Handoff Notes\n"
                + self._format_file_dict(self.parent_spec_docs, 12_000)
            )
        if self.parent_binary_previews:
            sections.append(
                "## Starter Binary Fixture Schemas (Fixed Inputs)\n"
                + self._format_file_dict(self.parent_binary_previews, 10_000)
            )
        if self.inherited_verifier_helpers:
            sections.append(
                "## Inherited Parent Verifier Helpers in `/tests/` (Reuse & Extend!)\n"
                + self._format_file_dict(self.inherited_verifier_helpers, 14_000)
            )
        if self.stage1_workspace_docs:
            sections.append(
                "## Current Workspace Files Emitted / Preserved in Stage 1\n"
                + self._format_file_dict(self.stage1_workspace_docs, 12_000)
            )
        if self.stage1_solution_files:
            sections.append(
                "## Executed `solution/` Scripts\n"
                + self._format_file_dict(self.stage1_solution_files, 14_000)
            )
        if self.observation is not None:
            sections.append(
                "## Observed Ground-Truth Sandbox State After `solve.sh`\n"
                f"```json\n{json.dumps(self.observation, indent=2)[:28000]}\n```"
            )
        return "\n\n".join(sections)

    def render_repair_parent_anchor(self) -> str:
        """Immutable parent rules + binary starter schemas anchored across every repair round."""
        sections: list[str] = []
        if self.parent_spec_docs:
            sections.append(
                "IMMUTABLE PARENT SPECIFICATION & RULES (do not contradict):\n"
                + self._format_file_dict(self.parent_spec_docs, 10_000)
            )
        if self.parent_binary_previews:
            sections.append(
                "STARTER BINARY FIXTURE SCHEMAS (exact existing sheets/cells/tables):\n"
                + self._format_file_dict(self.parent_binary_previews, 8_000)
            )
        return "\n\n".join(sections)


def observe_solution_in_sandbox(
    bundle_dir: Path,
    sandbox_backend: SandboxBackend,
) -> dict[str, Any]:
    """Execute `solution/solve.sh` TWICE inside an isolated sandbox and return observed outputs + previews."""
    if isinstance(sandbox_backend, HFSandboxBackend):
        image = resolve_pinned_image(bundle_dir)
        assert image is not None
        toml_data = tomllib.loads((bundle_dir / "task.toml").read_text(encoding="utf-8"))
        with sandbox_backend.semaphore:
            sbx = None
            try:
                sbx = sandbox_backend._create_sandbox_with_retry(
                    image, "none", f"{bundle_dir.name[:22]}-obs"
                )
                sandbox_backend._stage_workspace(sbx, bundle_dir, toml_data)
                from tasksmith.gate import _pack_tar_gz

                sandbox_backend._upload_b64_tar(
                    sbx, _pack_tar_gz(bundle_dir / "solution"), "/solution"
                )
                sbx.run("chmod +x /solution/solve.sh", shell=True, check=False, timeout=15.0)

                sandbox_backend._write_remote_file(
                    sbx, "/tmp/_obs.py", SANDBOX_OBSERVE_SNAPSHOT_PY, mode="644"
                )
                s0 = sbx.run(
                    "python3 /tmp/_obs.py /workspace", shell=True, check=False, timeout=45.0
                )
                state0 = (
                    json.loads(s0.stdout.strip().splitlines()[-1])
                    if (s0.exit_code == 0 and (s0.stdout or "").strip())
                    else {}
                )

                run1 = sbx.run(
                    "bash /solution/solve.sh",
                    shell=True,
                    cwd="/workspace",
                    check=False,
                    timeout=180.0,
                )
                s1 = sbx.run(
                    "python3 /tmp/_obs.py /workspace --recalc",
                    shell=True,
                    check=False,
                    timeout=90.0,
                )
                state1 = (
                    json.loads(s1.stdout.strip().splitlines()[-1])
                    if (s1.exit_code == 0 and (s1.stdout or "").strip())
                    else {}
                )

                # Run 2: Idempotency verification!
                run2 = sbx.run(
                    "bash /solution/solve.sh",
                    shell=True,
                    cwd="/workspace",
                    check=False,
                    timeout=180.0,
                )
                s2 = sbx.run(
                    "python3 /tmp/_obs.py /workspace", shell=True, check=False, timeout=45.0
                )
                state2 = (
                    json.loads(s2.stdout.strip().splitlines()[-1])
                    if (s2.exit_code == 0 and (s2.stdout or "").strip())
                    else {}
                )

                drifted = sorted(
                    k
                    for k in set(state1) | set(state2)
                    if state1.get(k, {}).get("sha256") != state2.get(k, {}).get("sha256")
                )
                changed_or_created = {
                    k: v
                    for k, v in sorted(state1.items())
                    if state0.get(k, {}).get("sha256") != v.get("sha256")
                }
                return {
                    "run1_rc": run1.exit_code,
                    "run1_stdout": (run1.stdout or "")[-1500:],
                    "run1_stderr": (run1.stderr or "")[-1500:],
                    "run2_rc": run2.exit_code,
                    "idempotent": (
                        run1.exit_code == 0 and run2.exit_code == 0 and len(drifted) == 0
                    ),
                    "non_idempotent_files": drifted,
                    "created_or_modified_files": changed_or_created,
                    "unchanged_starter_file_count": len(state0)
                    - len(set(state0) & set(changed_or_created)),
                }
            finally:
                sandbox_backend._delete_sandbox_safely(sbx)

    # LocalSubprocessBackend fallback for fast unit tests
    ws_src = resolve_bundle_workspace_dir(bundle_dir)
    with tempfile.TemporaryDirectory(prefix="ts-obs-") as tmp:
        tmp_path = Path(tmp)
        ws_tmp = tmp_path / "workspace"
        sol_tmp = tmp_path / "solution"
        shutil.copytree(ws_src, ws_tmp)
        shutil.copytree(bundle_dir / "solution", sol_tmp)
        script = (sol_tmp / "solve.sh").read_text(encoding="utf-8")
        patched = script.replace("/workspace", ws_tmp.as_posix()).replace(
            "/solution", sol_tmp.as_posix()
        )
        run_sh = tmp_path / "_solve.sh"
        run_sh.write_text(patched, encoding="utf-8", newline="\n")
        obs_py = tmp_path / "_obs.py"
        obs_py.write_text(SANDBOX_OBSERVE_SNAPSHOT_PY, encoding="utf-8", newline="\n")
        interpreter = (
            sandbox_backend.python_executable
            if isinstance(sandbox_backend, LocalSubprocessBackend)
            else None
        )
        bash, env = local_shell_environment(tmp_path, interpreter)
        py_exe = interpreter or shutil.which("python3") or "python3"

        def _snap(recalc: bool = False) -> dict[str, Any]:
            cmd = [py_exe, obs_py.as_posix(), ws_tmp.as_posix()]
            if recalc:
                cmd.append("--recalc")
            proc = subprocess.run(
                cmd, env=env, capture_output=True, text=True, timeout=60, check=False
            )
            if proc.returncode == 0 and (proc.stdout or "").strip():
                return json.loads(proc.stdout.strip().splitlines()[-1])
            return {}

        st0 = _snap(recalc=False)
        r1 = subprocess.run(
            [bash, run_sh.as_posix()],
            env=env,
            check=False,
            cwd=str(ws_tmp),
            capture_output=True,
            text=True,
            timeout=60,
        )
        st1 = _snap(recalc=True)
        r2 = subprocess.run(
            [bash, run_sh.as_posix()],
            env=env,
            check=False,
            cwd=str(ws_tmp),
            capture_output=True,
            text=True,
            timeout=60,
        )
        st2 = _snap(recalc=False)
        drifted = sorted(
            k
            for k in set(st1) | set(st2)
            if st1.get(k, {}).get("sha256") != st2.get(k, {}).get("sha256")
        )
        changed_or_created = {
            k: v for k, v in sorted(st1.items()) if st0.get(k, {}).get("sha256") != v.get("sha256")
        }
        return {
            "run1_rc": r1.returncode,
            "run1_stdout": r1.stdout[-1500:],
            "run1_stderr": r1.stderr[-1500:],
            "run2_rc": r2.returncode,
            "idempotent": (r1.returncode == 0 and r2.returncode == 0 and len(drifted) == 0),
            "non_idempotent_files": drifted,
            "created_or_modified_files": changed_or_created,
            "unchanged_starter_file_count": len(st0) - len(set(st0) & set(changed_or_created)),
        }


# Starter-workspace file names that the static check always rejects as a leaked oracle or verifier.
_WORKSPACE_LEAK_NAMES = frozenset({"solve.sh", "test_outputs.py"})


def _apply_track2_files(
    child_dir: Path,
    ws_dir: Path,
    files: dict[str, str],
    *,
    protect_valid_alternative: bool = False,
) -> None:
    """Write generated Track 2 files into `child_dir` while protecting scaffolding and blind probes.

    The oracle and the verifier never belong in the starter workspace. A response cannot delete
    a file, so a copy written there once would fail the static check in every repair round.
    Such copies are not written, and any that exist are removed.
    """
    for rel, body in files.items():
        if rel in {"task.toml", "environment/Dockerfile", "tests/test.sh", VENDORED_PYTEST_REL}:
            continue
        if protect_valid_alternative and rel == "probes/valid_alternative.sh":
            continue
        if (
            rel.startswith(("workspace/", "environment/"))
            and Path(rel).name in _WORKSPACE_LEAK_NAMES
        ):
            continue
        if rel.startswith("environment/workspace/"):
            sub = rel.removeprefix("environment/workspace/")
            dest = ws_dir / sub
        elif rel.startswith("workspace/"):
            sub = rel.removeprefix("workspace/")
            dest = ws_dir / sub
        elif rel.startswith("environment/"):
            sub = rel.removeprefix("environment/")
            dest = ws_dir / sub
        else:
            dest = child_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(body, encoding="utf-8")
        if dest.suffix == ".sh":
            dest.chmod(0o755)
    if ws_dir.is_dir():
        for leaked in [
            p for p in ws_dir.rglob("*") if p.is_file() and p.name in _WORKSPACE_LEAK_NAMES
        ]:
            leaked.unlink()


def _snapshot_child_for_repair(child_dir: Path, *, omit_valid_alternative: bool = False) -> str:
    snap_parts: list[str] = []
    for p in sorted(child_dir.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        rel = p.relative_to(child_dir).as_posix()
        if rel in {"task.toml", "tests/test.sh", VENDORED_PYTEST_REL} or p.suffix == ".pyc":
            continue
        if omit_valid_alternative and rel == "probes/valid_alternative.sh":
            continue
        if p.suffix.lower() in INSPECTABLE_BINARY_SUFFIXES:
            prev = inspect_artifact(p, max_chars=5000)
            if prev:
                rel_out = (
                    "workspace/" + rel.removeprefix("environment/")
                    if rel.startswith("environment/")
                    else rel
                )
                snap_parts.append(f"### {rel_out} (structured binary preview)\n```\n{prev}\n```")
            continue
        if p.suffix.lower() in {".pdf", ".png", ".jpg", ".gz", ".tar"} or p.stat().st_size > 28_000:
            continue
        rel_out = (
            "workspace/" + rel.removeprefix("environment/")
            if rel.startswith("environment/")
            else rel
        )
        snap_parts.append(
            f"<<<FILE: {rel_out}>>>\n{p.read_text(encoding='utf-8', errors='ignore').rstrip()}\n<<<END_FILE>>>"
        )
    return "\n\n".join(snap_parts)[:52000]


def _snapshot_bundle(bundle_dir: Path, previous: Path | None) -> Path:
    """Copy `bundle_dir` to a fresh temporary directory, replacing an earlier snapshot."""
    if previous is not None:
        shutil.rmtree(previous, ignore_errors=True)
    root = Path(tempfile.mkdtemp(prefix="ts-gate-passing-"))
    shutil.copytree(bundle_dir, root / bundle_dir.name)
    return root


def _restore_bundle_snapshot(snapshot_root: Path, bundle_dir: Path) -> None:
    """Replace `bundle_dir` with the bundle saved by `_snapshot_bundle`."""
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    shutil.copytree(snapshot_root / bundle_dir.name, bundle_dir)


def evolve_track2_bundle(
    parent_dir: Path,
    child_dir: Path,
    *,
    operator_name: str,
    llm_client: RouterLLMClient,
    sandbox_backend: SandboxBackend,
    author_model: str = DEFAULT_AUTHOR_MODEL,
    reviewer_model: str = DEFAULT_REVIEWER_MODEL,
    fallback_reviewer_model: str | None = DEFAULT_REVIEWER_FALLBACK,
    effort: EvolutionEffort = "high",
    pinned_image_override: str | None = None,
    network_mode: NetworkMode = "no-network",
    verifier_mode: VerifierMode = "auto",
    screener: HoldoutScreener | None = None,
    operators_root: Path | None = None,
    max_repairs: int = 3,
    max_solution_fixes: int = 2,
    blind_valid_alternative: bool = False,
    execution_before_parity: bool = False,
    anti_triviality_fn: Callable[[Path, int], RolloutAttempt] | None = None,
    qwen4_client: RouterLLMClient | None = None,
    qwen4_model: str = DEFAULT_QWEN4_MODEL,
    qwen4_max_turns: int = 25,
    qwen4_max_tokens: int = DEFAULT_QWEN4_MAX_TOKENS,
    qwen4_k_screen: int = 1,
    qwen4_temperature: float = 0.0,
    qwen4_screen_parallel: int = 1,
    max_escalations: int = 0,
    gate_passing_versions_dir: Path | None = None,
    max_probe_repairs: int = 1,
    max_crashed_probe_regenerations: int = 1,
    trajectory_path: Path | None = None,
) -> tuple[GateReceipt, dict[str, Any]]:
    """Run Track 2 complexity evolution + 5-control parity gate + optional Qwen4 anti-triviality escalation.

    A hardening round replaces a bundle that passed the gate with a harder one. The screen that
    triggers it is a small sample, so the easier version can be the better task. With
    `gate_passing_versions_dir`, each version is saved there as `<child>__h<n>` before round
    `n + 1` rewrites it, and listed under `gate_passing_versions` in the metadata. A full
    qualification can then score every version and keep the one in the wanted band.

    The blind valid-alternative probe is written by another model from the specification alone.
    `max_probe_repairs` is how often that model may fix its own probe after a failed trial. A
    probe that crashes before any test runs says nothing about the task, so it is written again,
    up to `max_crashed_probe_regenerations` times per hardening pass, before the author is asked
    to change a specification that may be correct.
    """
    parent_dir = parent_dir.resolve()
    child_task_id = child_dir.name
    traj = TrajectoryLogger(
        trajectory_path or (child_dir.parent / "trajectories" / f"{child_task_id}.jsonl")
    )

    ws_dir, kept_helpers = _prepare_track2_child_base(
        parent_dir,
        child_dir,
        child_task_id,
        pinned_image_override=pinned_image_override,
        network_mode=network_mode,
        verifier_mode=verifier_mode,
    )

    child_toml = tomllib.loads((child_dir / "task.toml").read_text(encoding="utf-8"))
    artifact_paths = [
        a["source"]
        for a in (child_toml.get("artifacts") or [])
        if isinstance(a, dict) and a.get("source")
    ]
    ctx = AuthoringContext.from_parent(
        parent_dir,
        child_dir,
        artifact_paths=artifact_paths,
        kept_verifier_helpers=kept_helpers,
    )

    if operator_name == "seta_increase_difficulty":
        # Control Arm: Stock SETA spec-first `increase_difficulty`
        op_spec = load_operator_pack(
            "track2",
            "seta_increase_difficulty",
            operators_root=operators_root,
            effort=effort,
            screener=screener,
        )
        ex_block = format_contrastive_examples(op_spec.examples[:1])
        design_resp = llm_client.complete(
            model=author_model,
            messages=[
                {
                    "role": "system",
                    "content": op_spec.prompt_text.strip()
                    + (f"\n\n{ex_block}" if ex_block else ""),
                },
                {
                    "role": "user",
                    "content": (
                        f"Parent Task ID: `{parent_dir.name}`\n"
                        f"Verifier collected artifact path(s): {json.dumps(artifact_paths)}\n\n"
                        f"## Parent Harbor Bundle Files\n{ctx.parent_snapshot}\n\n"
                        "Produce a concise `draft_spec.md` applying `INCREASE_DIFFICULTY`."
                    ),
                },
            ],
            max_tokens=8192,
            temperature=0.3,
            extra_body={"reasoning_effort": "none"},
            trajectory=traj,
            stage_label="track2_seta_design",
        )
        draft_spec = design_resp["content"]

        seta_alt_clause = (
            "and `probes/known_wrong.sh` (incomplete/wrong solution scoring 0; do NOT emit `probes/valid_alternative.sh`)."
            if blind_valid_alternative
            else "`probes/known_wrong.sh` (incomplete/wrong solution scoring 0), and `probes/valid_alternative.sh` (distinct clean implementation scoring 1)."
        )
        build_sys = (
            "You are a Harbor datapoint builder turning a `draft_spec.md` into an executable offline Harbor bundle.\n"
            "STRICT RULES:\n"
            "1. Emit ONLY `<<<FILE: rel/path>>> ... <<<END_FILE>>>` blocks.\n"
            "2. Place starter workspace files under `workspace/...` (mounted at `/workspace/...`).\n"
            f"3. IMPORTANT SEPARATE-VERIFIER RULE: Only {json.dumps(artifact_paths)} is transferred from the agent container to the separate verifier container! Put all deliverables inside {json.dumps(artifact_paths)}.\n"
            "4. `instruction.md` MUST be 90 to 165 words (hard gate: 80..180 words), colleague-handoff style, omitting internal `.py` module paths while putting any schemas/configs into `workspace/`.\n"
            f"5. Emit `solution/solve.sh`, `tests/test_outputs.py` (>= 5 deterministic pytest functions, offline stdlib/preinstalled pkgs only, ZERO undocumented hidden literals!), {seta_alt_clause}"
        )
        build_files = llm_client.complete_file_blocks(
            model=author_model,
            messages=[
                {"role": "system", "content": build_sys},
                {
                    "role": "user",
                    "content": (
                        f"## Draft Spec\n{draft_spec[:12000]}\n\n"
                        f"## Parent Bundle Reference\n{ctx.parent_snapshot[:32000]}\n\n"
                        "Emit all modified/created bundle files using `<<<FILE: ...>>> ... <<<END_FILE>>>` blocks now."
                    ),
                },
            ],
            max_tokens=16384,
            temperature=0.2,
            extra_body={"reasoning_effort": "none"},
            trajectory=traj,
            stage_label="track2_seta_build",
        )
        _apply_track2_files(
            child_dir, ws_dir, build_files, protect_valid_alternative=blind_valid_alternative
        )
        sys_for_repair = build_sys
        if blind_valid_alternative:
            scrub_git_and_normalize_mtimes(child_dir)
            generate_blind_valid_alternative(
                child_dir,
                llm_client=llm_client,
                sandbox_backend=sandbox_backend,
                author_model=author_model,
                alt_model=reviewer_model,
                fallback_alt_model=fallback_reviewer_model,
                max_probe_repairs=max_probe_repairs,
                trajectory=traj,
            )

    else:
        # Solution-First Treatment Arm with clean operator dispatch:
        # - `recalc_workbook` (or `tighten_graded_constraint` on a workbook parent) avoids injecting
        #   generic malformed-row quarantine mandates that contradict fixed starter workbooks.
        # - `extend_dag_length` / `solution_first` composes DAG extension + graded constraint tightening.
        use_workbook_pack = operator_name == "recalc_workbook" or (
            operator_name == "tighten_graded_constraint" and ctx.is_workbook_task
        )
        if use_workbook_pack:
            op_wb = load_operator_pack(
                "track2",
                "recalc_workbook",
                operators_root=operators_root,
                effort=effort,
                screener=screener,
            )
            step1_op_prompt = op_wb.prompt_text.strip()
            step3_op_prompt = op_wb.prompt_text.strip()
            examples_block = format_contrastive_examples(op_wb.examples[:1])
        elif operator_name == "tighten_graded_constraint":
            op_con = load_operator_pack(
                "track2",
                "tighten_graded_constraint",
                operators_root=operators_root,
                effort=effort,
                screener=screener,
            )
            step1_op_prompt = op_con.prompt_text.strip()
            step3_op_prompt = op_con.prompt_text.strip()
            examples_block = format_contrastive_examples(op_con.examples[:1])
        else:
            op_dag = load_operator_pack(
                "track2",
                "extend_dag_length",
                operators_root=operators_root,
                effort=effort,
                screener=screener,
            )
            op_con = load_operator_pack(
                "track2",
                "tighten_graded_constraint",
                operators_root=operators_root,
                effort=effort,
                screener=screener,
            )
            step1_op_prompt = f"{op_dag.prompt_text.strip()}\n\n{op_con.prompt_text.strip()}"
            step3_op_prompt = op_con.prompt_text.strip()
            examples_block = format_contrastive_examples(
                [*op_dag.examples[:1], *op_con.examples[:1]]
            )

        # STEP 1: Extend `/workspace/` + executable `solution/` FIRST!
        step1_sys = (
            f"{step1_op_prompt}\n\n{examples_block}\n\n"
            "SOLUTION-FIRST STAGE 1 INSTRUCTIONS:\n"
            "Before writing `tests/` or finalizing `instruction.md`, design and emit ONLY:\n"
            "- Any NEW or MODIFIED starter files under `workspace/...` (do NOT re-emit unchanged parent files such as `apps.py` or binary `.xlsx`/`.pdf`/`.docx` fixtures — they are already copied into `/workspace/`!),\n"
            "- Complete, deterministic, IDEMPOTENT `solution/solve.sh` (and optional `solution/*.py` helper scripts) that solves BOTH the parent workflow AND the appended dependent downstream stage while respecting all tightened constraints.\n"
            "- Only reference sheets, tables, columns, and cell coordinates that actually exist in the inspected starter fixture previews.\n"
            f"- CRITICAL: Ensure all graded deliverables are written inside {json.dumps(artifact_paths)} (which is what the separate verifier receives) and run cleanly offline with zero network calls.\n"
            "OUTPUT FORMAT (STRICT — NO PROSE OUTSIDE BLOCKS):\n"
            "<<<FILE: workspace/path/to/file>>>\n"
            "<raw contents>\n"
            "<<<END_FILE>>>\n"
            "<<<FILE: solution/solve.sh>>>\n"
            "#!/bin/bash\nset -euo pipefail\n...\n"
            "<<<END_FILE>>>"
        )
        step1_files = llm_client.complete_file_blocks(
            model=author_model,
            messages=[
                {"role": "system", "content": step1_sys},
                {
                    "role": "user",
                    "content": (
                        f"Parent Task ID: `{parent_dir.name}` -> Child Task ID: `{child_task_id}`\n"
                        f"Separate-verifier artifact path(s): {json.dumps(artifact_paths)}\n\n"
                        f"## Parent Harbor Bundle\n{ctx.parent_snapshot}\n\n"
                        "Emit ONLY the new/modified `workspace/...` files and `solution/...` scripts wrapped in `<<<FILE: ...>>> ... <<<END_FILE>>>` blocks now."
                    ),
                },
            ],
            max_tokens=16384,
            temperature=0.2,
            extra_body={"reasoning_effort": "none"},
            trajectory=traj,
            stage_label="track2_step1_solution_first",
        )
        _apply_track2_files(child_dir, ws_dir, step1_files)
        scrub_git_and_normalize_mtimes(child_dir)
        ctx.refresh_from_child(child_dir, ws_dir)

        # STEP 2: Execute `solution/solve.sh` inside isolated Sandbox & observe ground-truth outputs + idempotency!
        ctx.observation = observe_solution_in_sandbox(child_dir, sandbox_backend)
        traj.log("track2_step2_sandbox_observation", ctx.observation)

        # Bounded solution repair carrying FULL `AuthoringContext` (prevents task drift!)
        for sol_fix_idx in range(1, max_solution_fixes + 1):
            if ctx.observation["run1_rc"] == 0 and ctx.observation["idempotent"]:
                break
            fix_files = llm_client.complete_file_blocks(
                model=author_model,
                messages=[
                    {"role": "system", "content": step1_sys},
                    {
                        "role": "user",
                        "content": (
                            f"Your `solution/solve.sh` failed sandbox execution/idempotency check (fix attempt {sol_fix_idx}/{max_solution_fixes}):\n"
                            f"- run1_rc={ctx.observation['run1_rc']}, run2_rc={ctx.observation['run2_rc']}, idempotent={ctx.observation['idempotent']}\n"
                            f"- non_idempotent_files={ctx.observation['non_idempotent_files']}\n"
                            f"- stdout:\n{ctx.observation['run1_stdout']}\n- stderr:\n{ctx.observation['run1_stderr']}\n\n"
                            "Fix the exact error in `solution/solve.sh` (and any `workspace/...` doc if needed) while staying 100% faithful "
                            "to the parent task and starter fixtures below (DO NOT switch to a different domain or example task).\n"
                            "Emit ONLY `<<<FILE: ...>>>` blocks.\n\n"
                            + ctx.render_step2_fix_context()
                        ),
                    },
                ],
                max_tokens=16384,
                temperature=0.1,
                extra_body={"reasoning_effort": "low"},
                trajectory=traj,
                stage_label=f"track2_step2_solution_fix_{sol_fix_idx}",
            )
            _apply_track2_files(child_dir, ws_dir, fix_files)
            scrub_git_and_normalize_mtimes(child_dir)
            ctx.refresh_from_child(child_dir, ws_dir)
            ctx.observation = observe_solution_in_sandbox(child_dir, sandbox_backend)
            traj.log(f"track2_step2_sandbox_observation_post_fix_{sol_fix_idx}", ctx.observation)

        # STEP 3: Align `tests/test_outputs.py`, `instruction.md`, and probes using FULL `AuthoringContext`!
        if use_workbook_pack:
            verifier_rules_bullet = (
                "   - Reuse and extend the inherited workbook verifier helpers in `/tests/` (e.g. `driver.assert_preservation()`, `driver.assert_parent(world)`, `driver.assert_column_d(world, expected_fn)` across all worlds) instead of rewriting recalculation from scratch,\n"
                "   - Verify behavioral recalculated outputs across original and edited worlds (NEVER inspect formula-text substrings like `'Events' in formula`, and NEVER assert malformed quarantine rows that do not exist in the starter workbook),\n"
            )
        elif kept_helpers:
            verifier_rules_bullet = (
                f"   - Reuse or update the inherited verifier helper files in `/tests/` ({kept_helpers}, e.g. `baseline_ref.py`, `tb_*.v`, `driver.py`) so there is zero dead or conflicting code in `/tests/`,\n"
                "   - Assert exact quantitative, behavioral, performance, or cycle-accurate invariants directly from the Observed Ground-Truth Sandbox Outputs and starter specs,\n"
            )
        else:
            verifier_rules_bullet = (
                "   - EXACT ground-truth values, exact record sets/counts (never loose subset checks!), and per-entity allocations directly from the Observed Ground-Truth Sandbox Outputs,\n"
                "   - Adversarial/malformed record quarantine & quantitative conservation invariants,\n"
            )
        alt_probe_rule = (
            "   (Do NOT emit `probes/valid_alternative.sh`; an independent blind cross-family agent will synthesize it.)"
            if blind_valid_alternative
            else (
                "4. `probes/valid_alternative.sh`: `#!/bin/bash\\nset -euo pipefail` script computing the valid deliverables "
                "via an independent Python/shell implementation (NEVER invoking `/solution/`; for workbooks write genuine "
                "recalculating LibreOffice-compatible formulas, never hardcoded numbers) that MUST PASS `tests/test_outputs.py` (reward 1)."
            )
        )

        step3_sys = (
            f"{step3_op_prompt}\n\n"
            "SOLUTION-FIRST STAGE 3 (ALIGN VERIFIER & INSTRUCTION TO OBSERVED EXECUTION):\n"
            "You are given the complete parent specification, starter fixture previews, inherited verifier helpers, "
            "Stage 1 workspace docs, executed `solution/` scripts, and observed ground-truth sandbox outputs.\n"
            "Emit `<<<FILE: ...>>> ... <<<END_FILE>>>` blocks for:\n"
            "1. `instruction.md`: STRICTLY 95 to 155 words (hard gate: 80..180 words!), colleague-handoff style. "
            "Omit internal `.py` module paths discoverable in `/workspace/`, NEVER leak `# BUG` or scaffolding jargon (`No-Op`, `oracle`, `known_wrong`), "
            "and keep all detailed rules, units, grouping, rounding, and schemas in `/workspace/inputs/` (preserving/extending parent `RULES.md` rather than writing a contradicting `SPEC.md`) so `instruction.md` UNION `/workspace/` 100% determines every tested detail!\n"
            "2. `tests/test_outputs.py`: >= 6 deterministic `def test_*():` functions verifying:\n"
            + verifier_rules_bullet
            + "   - Protected-state / non-mutation of `/workspace/inputs/` and absence of duplicate output records.\n"
            "   - CRITICAL SEPARATE-VERIFIER RULE: `/solution/` DOES NOT EXIST inside the verifier container! NEVER reference `/solution/` or assert `/workspace/solve.sh` exists unless the task specifically asks the learner to create a CLI script in `/workspace/`.\n"
            "3. `probes/known_wrong.sh`: `#!/bin/bash\\nset -euo pipefail` script producing a plausible partial/naive output (e.g. omitting downstream stage or violating tightened constraint) that MUST FAIL `tests/test_outputs.py` (reward 0).\n"
            + alt_probe_rule
        )
        emit_list = (
            "`instruction.md`, `tests/test_outputs.py`, and `probes/known_wrong.sh`"
            if blind_valid_alternative
            else "`instruction.md`, `tests/test_outputs.py`, `probes/known_wrong.sh`, and `probes/valid_alternative.sh`"
        )
        step3_files = llm_client.complete_file_blocks(
            model=author_model,
            messages=[
                {"role": "system", "content": step3_sys},
                {
                    "role": "user",
                    "content": (
                        ctx.render_step3_context()
                        + f"\n\nEmit {emit_list} (plus any updated `/workspace/` spec docs if needed) now."
                    ),
                },
            ],
            max_tokens=16384,
            temperature=0.15,
            extra_body={"reasoning_effort": "none"},
            trajectory=traj,
            stage_label="track2_step3_align_tests_and_spec",
        )
        _apply_track2_files(
            child_dir, ws_dir, step3_files, protect_valid_alternative=blind_valid_alternative
        )
        sys_for_repair = step3_sys

        if blind_valid_alternative:
            scrub_git_and_normalize_mtimes(child_dir)
            generate_blind_valid_alternative(
                child_dir,
                llm_client=llm_client,
                sandbox_backend=sandbox_backend,
                author_model=author_model,
                alt_model=reviewer_model,
                fallback_alt_model=fallback_reviewer_model,
                max_probe_repairs=max_probe_repairs,
                trajectory=traj,
            )

    # Gate + Bounded Closed-Loop Repair + Optional Qwen4 Anti-Triviality Escalation
    last_receipt: GateReceipt | None = None
    cached_parity: ParityVerdict | None = None
    cached_spec_test_sha: str | None = None
    total_repair_rounds = 0
    hardening_rounds_used = 0
    last_anti_triv: AntiTrivialityReceipt | None = None
    # While a hardening round rewrites the bundle, the last version that passed the gate is kept
    # here. A round that breaks the gate restores it instead of losing the child.
    fallback_dir: Path | None = None
    fallback_receipt: GateReceipt | None = None
    fallback_screen: AntiTrivialityReceipt | None = None
    restored_gate_passing_bundle = False
    gate_passing_versions: list[dict[str, Any]] = []

    run_anti_triv = anti_triviality_fn is not None or qwen4_client is not None
    max_hardening_passes = (max_escalations + 1) if run_anti_triv else 1

    for hardening_pass in range(max_hardening_passes):
        passed_gate = False
        crashed_probe_regenerations = 0
        for repair_round in range(0, max_repairs + 1):
            scrub_git_and_normalize_mtimes(child_dir)
            last_receipt = run_five_control_gate(
                child_dir,
                sandbox_backend=sandbox_backend,
                llm_client=llm_client,
                author_model=author_model,
                reviewer_model=reviewer_model,
                fallback_reviewer_model=fallback_reviewer_model,
                screener=screener,
                trajectory=traj,
                cached_parity_verdict=cached_parity,
                cached_spec_test_sha256=cached_spec_test_sha,
                execution_before_parity=execution_before_parity,
            )
            if last_receipt.parity_verdict is not None and last_receipt.parity_verdict.passed:
                cached_parity = last_receipt.parity_verdict
                cached_spec_test_sha = last_receipt.spec_test_sha256

            if last_receipt.all_controls_passed:
                passed_gate = True
                break
            if repair_round >= max_repairs:
                break

            # If blind cross-family valid_alternative failed alone after oracle/replay/known_wrong passed,
            # try regenerating ONLY the blind alternate probe once before mutating the spec/verifier.
            # A probe that crashed before any test ran is regenerated in later rounds too.
            alt_ctrl = last_receipt.controls.get("valid_alt_probe")
            alt_crashed = alt_ctrl is not None and alt_ctrl.actual_reward is None
            regenerate_crashed = (
                alt_crashed and crashed_probe_regenerations < max_crashed_probe_regenerations
            )
            if (
                blind_valid_alternative
                and last_receipt.failure_stage == "ctrl_valid_alt_probe"
                and (repair_round == 0 or regenerate_crashed)
            ):
                if repair_round > 0:
                    crashed_probe_regenerations += 1
                _, alt_rec = generate_blind_valid_alternative(
                    child_dir,
                    llm_client=llm_client,
                    sandbox_backend=sandbox_backend,
                    author_model=author_model,
                    alt_model=reviewer_model,
                    fallback_alt_model=fallback_reviewer_model,
                    max_probe_repairs=max_probe_repairs,
                    trajectory=traj,
                )
                total_repair_rounds += 1
                if alt_rec is not None and alt_rec.passed:
                    continue

            obs_block = (
                f"\n\nOBSERVED GROUND-TRUTH SANDBOX OUTPUTS FROM `solution/solve.sh`:\n```json\n{json.dumps(ctx.observation, indent=2)[:20000]}\n```"
                if ctx.observation is not None
                else ""
            )
            parent_anchor = ctx.render_repair_parent_anchor()
            repair_prompt = (
                f"Your Track 2 Harbor bundle `{child_task_id}` FAILED the 5-control + cross-family parity gate at stage "
                f"`{last_receipt.failure_stage}` (round {repair_round + 1}/{max_repairs}).\n\n"
                f"EXACT DIAGNOSTIC:\n{last_receipt.failure_reason}\n\n"
                "Fix the root cause cleanly while preserving:\n"
                f"- `instruction.md` strictly 95..155 words (current words={last_receipt.partition_report.word_count}), zero internal `.py` module paths, zero `# BUG` hints (put verbose schemas/rules into `workspace/inputs/...`!).\n"
                "- 100% spec-to-test parity (`instruction.md` UNION `/workspace/` determines every tested key/path/rule; exact behavioral assertions with zero formula-string shortcuts; NEVER reference `/solution/` inside `tests/`).\n"
                "- `No-Op = 0`, `Oracle = 1`, `Replay = 1`, `Known-Wrong Probe = 0` (syntax-valid behavioral failure), `Valid-Alternative Probe = 1`.\n"
                "Return ONLY the modified `<<<FILE: ...>>> ... <<<END_FILE>>>` blocks."
                + (f"\n\n{parent_anchor}" if parent_anchor else "")
                + obs_block
                + "\n\nCURRENT BUNDLE FILES:\n"
                + _snapshot_child_for_repair(
                    child_dir, omit_valid_alternative=blind_valid_alternative
                )
            )
            prev_spec_sha = last_receipt.spec_test_sha256
            try:
                rep_files = llm_client.complete_file_blocks(
                    model=author_model,
                    messages=[
                        {"role": "system", "content": sys_for_repair},
                        {"role": "user", "content": repair_prompt},
                    ],
                    max_tokens=_REWRITE_MAX_TOKENS,
                    temperature=0.1,
                    extra_body={"reasoning_effort": "low"},
                    trajectory=traj,
                    stage_label=f"track2_repair_p{hardening_pass}_r{repair_round + 1}",
                )
                total_repair_rounds += 1
                _apply_track2_files(
                    child_dir,
                    ws_dir,
                    rep_files,
                    protect_valid_alternative=blind_valid_alternative,
                )
                ctx.refresh_from_child(child_dir, ws_dir)
                if ctx.observation is not None and any(
                    k.startswith("solution/") for k in rep_files
                ):
                    scrub_git_and_normalize_mtimes(child_dir)
                    ctx.observation = observe_solution_in_sandbox(child_dir, sandbox_backend)
                if blind_valid_alternative:
                    from tasksmith.gate import compute_spec_test_sha256

                    if compute_spec_test_sha256(child_dir) != prev_spec_sha:
                        scrub_git_and_normalize_mtimes(child_dir)
                        generate_blind_valid_alternative(
                            child_dir,
                            llm_client=llm_client,
                            sandbox_backend=sandbox_backend,
                            author_model=author_model,
                            alt_model=reviewer_model,
                            fallback_alt_model=fallback_reviewer_model,
                            max_probe_repairs=max_probe_repairs,
                            trajectory=traj,
                        )
            except ValueError:
                break

        if not passed_gate and fallback_dir is not None:
            assert last_receipt is not None
            assert fallback_receipt is not None and fallback_screen is not None
            broke_at = last_receipt.failure_stage
            _restore_bundle_snapshot(fallback_dir, child_dir)
            restored_gate_passing_bundle = True
            last_anti_triv = fallback_screen
            last_receipt = fallback_receipt.model_copy(
                update={
                    "all_controls_passed": False,
                    "failure_stage": "qwen4_anti_triviality_failed",
                    "failure_reason": (
                        f"Hardening round {hardening_rounds_used} failed the gate at `{broke_at}`. "
                        f"Restored the last gate-passing bundle, which {qwen4_model} solved "
                        f"{fallback_screen.solved}/{fallback_screen.valid}."
                    ),
                    "anti_triviality": fallback_screen,
                }
            )
            traj.log(
                "track2_hardening_restored_gate_passing_bundle",
                {"hardening_round": hardening_rounds_used, "broke_at": broke_at},
            )
            break
        if not passed_gate or not run_anti_triv:
            break

        # Stage 4: Fast blind Qwen4 anti-triviality screen
        screen = run_qwen4_anti_triviality_screen(
            child_dir,
            rollout_fn=anti_triviality_fn,
            llm_client=qwen4_client,
            sandbox_backend=sandbox_backend,
            model=qwen4_model,
            k_screen=qwen4_k_screen,
            max_turns=qwen4_max_turns,
            max_tokens=qwen4_max_tokens,
            temperature=qwen4_temperature,
            max_parallel=qwen4_screen_parallel,
            trajectory=traj,
        )
        screen = screen.model_copy(
            update={
                "escalated": hardening_rounds_used > 0,
                "hardening_rounds_used": hardening_rounds_used,
            }
        )
        last_anti_triv = screen
        traj.log(f"track2_qwen4_anti_triviality_p{hardening_pass}", screen.model_dump())

        if screen.status != "completed" or screen.hard_verified:
            assert last_receipt is not None
            last_receipt = last_receipt.model_copy(update={"anti_triviality": screen})
            break

        # Qwen4 solved it trivially! Trigger Hardening Escalation if budget remains.
        if hardening_pass < max_escalations:
            hardening_rounds_used += 1
            harden_prompt = (
                f"ANTI-TRIVIALITY ESCALATION (round {hardening_rounds_used}/{max_escalations}): "
                f"Your Track 2 task `{child_task_id}` passed the 5-control + blind parity gate, "
                f"HOWEVER `{qwen4_model}` solved it trivially ({screen.solved}/{screen.valid}, mean_turns={screen.turns_used}).\n\n"
                "Substantially increase genuine engineering complexity while maintaining 100% spec-to-test parity:\n"
                "1. Add at least TWO coupled hard requirements that interact non-trivially across stages/modules/cells "
                "(e.g., cross-group reset/cap interactions, adversarial boundary conditions, stricter tolerance/conservation "
                "or performance invariants, or a second dependent downstream stage).\n"
                "2. Strip any step-by-step recipe prose or unnecessary hints from `instruction.md` while keeping it strictly "
                "95..155 words and keeping every contract rule unambiguous across `instruction.md` UNION `/workspace/`.\n"
                "3. Update starter workspace docs, `solution/`, `tests/test_outputs.py`, and `probes/` together so all 5 controls "
                "and blind parity pass cleanly.\n"
                "Emit ALL modified files using `<<<FILE: ...>>> ... <<<END_FILE>>>` blocks.\n\n"
                + ctx.render_repair_parent_anchor()
                + "\n\nCURRENT BUNDLE FILES:\n"
                + _snapshot_child_for_repair(
                    child_dir, omit_valid_alternative=blind_valid_alternative
                )
            )
            fallback_dir = _snapshot_bundle(child_dir, fallback_dir)
            fallback_receipt = last_receipt
            fallback_screen = screen
            if gate_passing_versions_dir is not None:
                assert last_receipt is not None
                version_dir = gate_passing_versions_dir / (
                    f"{child_task_id}__h{hardening_rounds_used - 1}"
                )
                if version_dir.exists():
                    shutil.rmtree(version_dir)
                version_dir.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(child_dir, version_dir)
                gate_passing_versions.append(
                    {
                        "hardening_rounds": hardening_rounds_used - 1,
                        "path": str(version_dir),
                        "bundle_sha256": last_receipt.bundle_sha256,
                        "screen_solved": screen.solved,
                        "screen_valid": screen.valid,
                    }
                )
            try:
                hardened_files = llm_client.complete_file_blocks(
                    model=author_model,
                    messages=[
                        {"role": "system", "content": sys_for_repair},
                        {"role": "user", "content": harden_prompt},
                    ],
                    max_tokens=_REWRITE_MAX_TOKENS,
                    temperature=0.2,
                    extra_body={"reasoning_effort": "low"},
                    trajectory=traj,
                    stage_label=f"track2_harden_escalate_{hardening_rounds_used}",
                )
                _apply_track2_files(
                    child_dir,
                    ws_dir,
                    hardened_files,
                    protect_valid_alternative=blind_valid_alternative,
                )
                cached_parity = None
                cached_spec_test_sha = None
                ctx.refresh_from_child(child_dir, ws_dir)
                if ctx.observation is not None and any(
                    k.startswith("solution/") for k in hardened_files
                ):
                    scrub_git_and_normalize_mtimes(child_dir)
                    ctx.observation = observe_solution_in_sandbox(child_dir, sandbox_backend)
                if blind_valid_alternative:
                    scrub_git_and_normalize_mtimes(child_dir)
                    generate_blind_valid_alternative(
                        child_dir,
                        llm_client=llm_client,
                        sandbox_backend=sandbox_backend,
                        author_model=author_model,
                        alt_model=reviewer_model,
                        fallback_alt_model=fallback_reviewer_model,
                        max_probe_repairs=max_probe_repairs,
                        trajectory=traj,
                    )
                continue
            except ValueError as exc:
                assert last_receipt is not None
                # The rewrite may have been applied in part. Put the gate-passing bundle back.
                _restore_bundle_snapshot(fallback_dir, child_dir)
                restored_gate_passing_bundle = True
                last_receipt = last_receipt.model_copy(
                    update={
                        "all_controls_passed": False,
                        "failure_stage": "qwen4_hardening_escalation_error",
                        "failure_reason": str(exc),
                        "anti_triviality": screen,
                    }
                )
                break
        else:
            assert last_receipt is not None
            last_receipt = last_receipt.model_copy(
                update={
                    "all_controls_passed": False,
                    "failure_stage": "qwen4_anti_triviality_failed",
                    "failure_reason": (
                        f"{qwen4_model} still solved task after {hardening_rounds_used} hardening round(s): "
                        f"{screen.solved}/{screen.valid} (mean_turns={screen.turns_used})"
                    ),
                    "anti_triviality": screen,
                }
            )
            break

    assert last_receipt is not None
    if fallback_dir is not None:
        shutil.rmtree(fallback_dir, ignore_errors=True)
    meta = {
        "parent_id": parent_dir.name,
        "child_id": child_task_id,
        "track": "track2",
        "operator": operator_name,
        "network_mode": network_mode,
        "verifier_mode": verifier_mode,
        "inherited_verifier_helpers": kept_helpers,
        "is_workbook_task": ctx.is_workbook_task,
        "solution_first_observed": ctx.observation is not None,
        "solution_idempotent": ctx.observation.get("idempotent") if ctx.observation else None,
        "repair_rounds_used": total_repair_rounds,
        "hardening_rounds_used": hardening_rounds_used,
        "restored_gate_passing_bundle": restored_gate_passing_bundle,
        "gate_passing_versions": gate_passing_versions,
        "anti_triviality": last_anti_triv.model_dump() if last_anti_triv else None,
    }
    return last_receipt, meta
