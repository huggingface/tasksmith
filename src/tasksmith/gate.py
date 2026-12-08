"""5-Control Separate-Verifier Sandbox Gate + Cross-Family Blind Parity Judge (`tasksmith gate`).

Enforces:
  - Static Harbor hygiene: pinned `@sha256:` image, normalized workspace `mtime`s, scrubbed `.git`
    objects, zero `/tests` or `/solution` leaks in `/workspace`, behavioral AST check, holdout screen,
    and Information Partition Rule.
  - Cross-family blind parity judge: independent model family inspects `instruction.md` + `/workspace/`
    manifest + `tests/` *without* `solution/` to reject undocumented hidden literals (SETA Appendix A.3)
    and trivial shortcuts (TMax weak-verifier bug).
  - Separate-verifier execution controls:
      1. `No-Op == 0`
      2. `Oracle == 1` (`executed_tests >= 1`)
      3. `Replay == 1` (`executed_tests >= 1`, second independent sandbox pair)
      4. `Known-Wrong Probe == 0` (verified syntax-valid behavioral rejection)
      5. `Valid-Alternative Probe == 1` (distinct implementation passes all tests)
"""

from __future__ import annotations

import ast
import base64
import contextlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import tomllib
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from tasksmith.inspectors import INSPECTABLE_BINARY_SUFFIXES, inspect_artifact
from tasksmith.llm import (
    DEFAULT_AUTHOR_MODEL,
    DEFAULT_REVIEWER_FALLBACK,
    DEFAULT_REVIEWER_MODEL,
    RouterLLMClient,
    TrajectoryLogger,
    ensure_distinct_model_families,
    extract_json_object,
)
from tasksmith.models import ControlTrialReceipt, GateReceipt, HoldoutScreenResult, ParityVerdict
from tasksmith.partition import audit_information_partition
from tasksmith.runtime_guard import REMOTE_INVENTORY_PY, canonical_tree_inventory
from tasksmith.seed import HoldoutScreener, compute_bundle_sha256

NORMALIZED_MTIME_EPOCH = 1767225600  # 2026-01-01T00:00:00Z
NORMALIZED_MTIME_ISO = "2026-01-01T00:00:00Z"

_HARNESS_DOTDIRS = (".pi", ".pi-agent", ".opencode", ".claude", ".codex")
_PRIVATE_PATH_REF_RE = re.compile(r"(?<![A-Za-z0-9_])/(?:solution|tests)(?:\b|/)")
_STUB_WINDOW_SOURCE_SUFFIXES = frozenset(
    {".py", ".go", ".rs", ".ts", ".tsx", ".js", ".jsx", ".c", ".cc", ".cpp", ".h", ".hpp", ".java"}
)
_BRITTLE_FORMULA_TOKENS = frozenset(
    {
        "events",
        "policy",
        "results",
        "sumifs",
        "sumproduct",
        "roundup",
        "vlookup",
        "xlookup",
        "index(",
        "match(",
    }
)

_PINNED_DIGEST_RE = re.compile(r"^[^\s@]+@sha256:[0-9a-f]{64}$")
_PINNED_FROM_RE = re.compile(
    r"^\s*FROM\s+(?:--platform=\S+\s+)?(\S+@sha256:[0-9a-f]{64})\b", re.I | re.M
)
_IMPORT_OR_SYNTAX_ERR_RE = re.compile(
    r"(?:SyntaxError|IndentationError|TabError|ImportError|ModuleNotFoundError)"
)

_STDLIB_PYTEST_SHIM = '''"""Minimal stdlib pytest shim for offline sandbox containers lacking pytest.

Supports `approx`, `raises`, `fail`, `mark.parametrize`, the built-in `tmp_path` fixture, and
function-scoped `@pytest.fixture` functions defined in the test module, including `yield` fixtures.
"""
from __future__ import annotations
import importlib.util, inspect, itertools, math, re, sys, tempfile, time, traceback, xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path

def fail(msg: str = "") -> None:
    raise AssertionError(msg or "pytest.fail()")

class _Approx:
    def __init__(self, expected, rel=1e-6, abs=1e-12):
        self.expected = expected
        self.rel = 1e-6 if rel is None else rel
        self.abs = 1e-12 if abs is None else abs
    def __eq__(self, other) -> bool:
        try:
            a, e = float(other), float(self.expected)
        except Exception:
            return other == self.expected
        return not math.isnan(a) and abs(a - e) <= max(self.abs, self.rel * abs(e))

def approx(expected, rel=1e-6, abs=1e-12):
    return _Approx(expected, rel=rel, abs=abs)

@contextmanager
def raises(expected_exc, match=None):
    try:
        yield
    except expected_exc as exc:
        if match and not re.search(match, str(exc)):
            raise AssertionError(f"Regex {match!r} did not match {exc!r}") from exc
        return
    raise AssertionError(f"DID NOT RAISE {expected_exc}")

class _Mark:
    def parametrize(self, names, values):
        arg_names = [n.strip() for n in names.split(",")] if isinstance(names, str) else list(names)
        def dec(fn):
            prev = list(getattr(fn, "_ts_params", []))
            prev.append((arg_names, list(values)))
            fn._ts_params = prev
            return fn
        return dec
    def __getattr__(self, _):
        return lambda fn: fn

mark = _Mark()

def fixture(fn=None, **_options):
    def dec(f):
        f._ts_fixture = True
        return f
    return dec(fn) if callable(fn) else dec

def _resolve(name, fixtures, finalizers):
    if name == "tmp_path":
        return Path(tempfile.mkdtemp(prefix="pytest-"))
    if name not in fixtures:
        raise TypeError(f"fixture {name!r} is not supported by the stdlib pytest fallback")
    fn = fixtures[name]
    value = fn(**{n: _resolve(n, fixtures, finalizers) for n in inspect.signature(fn).parameters})
    if inspect.isgenerator(value):
        gen = value
        value = next(gen)
        finalizers.append(gen)
    return value

def _call(obj, kw, fixtures):
    finalizers = []
    try:
        needed = [n for n in inspect.signature(obj).parameters if n not in kw]
        obj(**kw, **{n: _resolve(n, fixtures, finalizers) for n in needed})
    finally:
        for gen in reversed(finalizers):
            next(gen, None)

def _main(argv: list[str]) -> int:
    junit = None
    files = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a.startswith("--junitxml="):
            junit = a.split("=", 1)[1]
        elif a == "--junitxml" and i + 1 < len(argv):
            junit = argv[i + 1]; i += 1
        elif a in ("-p", "--tb", "-k", "--ctrf") and i + 1 < len(argv):
            i += 1
        elif not a.startswith("-"):
            files.append(a)
        i += 1
    suite = ET.Element("testsuite", name="tasksmith_pytest")
    tot = fails = 0
    for f in files:
        p = Path(f)
        spec = importlib.util.spec_from_file_location(p.stem, str(p))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fixtures = {n: o for n, o in vars(mod).items() if getattr(o, "_ts_fixture", False)}
        for name, obj in list(vars(mod).items()):
            if name.startswith("test_") and callable(obj) and name not in fixtures:
                specs = getattr(obj, "_ts_params", None)
                cases = [({}, name)] if not specs else [
                    (
                        dict(zip(specs[0][0], entry if isinstance(entry, tuple) and len(specs[0][0]) > 1 else (entry,))),
                        f"{name}[{idx}]",
                    )
                    for idx, entry in enumerate(specs[0][1])
                ]
                for kw, label in cases:
                    tot += 1
                    tc = ET.SubElement(suite, "testcase", classname=p.stem, name=label)
                    try:
                        _call(obj, kw, fixtures)
                    except Exception as exc:
                        fails += 1
                        fl = ET.SubElement(tc, "failure", message=str(exc))
                        fl.text = traceback.format_exc()
                        print(f"FAILED {label}: {exc}")
                        print(fl.text)
    suite.set("tests", str(tot)); suite.set("failures", str(fails)); suite.set("errors", "0")
    if junit:
        Path(junit).parent.mkdir(parents=True, exist_ok=True)
        ET.ElementTree(suite).write(junit, encoding="utf-8", xml_declaration=True)
    print(f"=== {tot - fails} passed, {fails} failed ===")
    return 0 if fails == 0 and tot > 0 else 1


main = _main

if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
'''

# Where an evolved bundle carries its own copy of the pytest fallback.
VENDORED_PYTEST_REL = "tests/_vendor/pytest.py"
# How long one sandbox may take to become ready before the start is tried again.
SANDBOX_START_TIMEOUT_SEC = 240.0


def vendor_pytest_shim(bundle_dir: Path) -> Path:
    """Write the stdlib pytest fallback into the bundle at `tests/_vendor/pytest.py`.

    `tests/test.sh` falls back to this copy when the verifier image has no pytest. The bundle
    then grades the same way under any harness, instead of scoring `0` wherever the harness does
    not install a shim of its own.
    """
    path = bundle_dir / VENDORED_PYTEST_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_STDLIB_PYTEST_SHIM, encoding="utf-8")
    return path


def scrub_git_and_normalize_mtimes(bundle_dir: Path) -> None:
    """Scrub any `.git` directories/metadata and normalize all file mtimes in a Harbor bundle."""
    for git_entry in list(bundle_dir.rglob(".git")):
        if git_entry.is_dir() and not git_entry.is_symlink():
            shutil.rmtree(git_entry)
        elif git_entry.exists() or git_entry.is_symlink():
            git_entry.unlink()

    for sh in (
        "solution/solve.sh",
        "tests/test.sh",
        "probes/known_wrong.sh",
        "probes/valid_alternative.sh",
    ):
        sp = bundle_dir / sh
        if sp.is_file():
            sp.chmod(sp.stat().st_mode | 0o755)

    for p in sorted(bundle_dir.rglob("*")):
        if p.is_symlink():
            continue
        if "__pycache__" in p.parts:
            if p.is_file():
                p.unlink()
            continue
        with contextlib.suppress(OSError):
            os.utime(p, (NORMALIZED_MTIME_EPOCH, NORMALIZED_MTIME_EPOCH))


def compute_workspace_manifest_sha256(workspace_dir: Path) -> str:
    """Compute a deterministic SHA-256 digest over starter workspace files (excluding Dockerfile/caches)."""
    import hashlib

    h = hashlib.sha256()
    if not workspace_dir.is_dir():
        return h.hexdigest()
    for path in sorted(p for p in workspace_dir.rglob("*") if p.is_file()):
        if (
            "__pycache__" in path.parts
            or ".git" in path.parts
            or path.suffix == ".pyc"
            or path.name == "Dockerfile"
        ):
            continue
        rel = path.relative_to(workspace_dir).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def compute_spec_test_sha256(bundle_dir: Path) -> str:
    """Compute a deterministic digest over `instruction.md`, `/workspace/`, and `tests/` (excluding `solution/` & `probes/`).

    Used to cache blind cross-family parity verdicts across `solution/`-only or probe-only repairs.
    """
    import hashlib

    h = hashlib.sha256()
    inst = bundle_dir / "instruction.md"
    if inst.is_file():
        h.update(b"instruction.md\0")
        h.update(inst.read_bytes())
        h.update(b"\0")
    ws_dir = resolve_bundle_workspace_dir(bundle_dir)
    h.update(b"workspace\0")
    h.update(compute_workspace_manifest_sha256(ws_dir).encode("ascii"))
    h.update(b"\0")
    tests_dir = bundle_dir / "tests"
    if tests_dir.is_dir():
        for path in sorted(p for p in tests_dir.rglob("*") if p.is_file()):
            if "__pycache__" in path.parts or ".git" in path.parts or path.suffix == ".pyc":
                continue
            rel = path.relative_to(bundle_dir).as_posix()
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(path.read_bytes())
            h.update(b"\0")
    return h.hexdigest()


def check_behavioral_pytest_ast(py_source: str) -> list[str]:
    """Reject verifiers that inspect implementation source text or brittle formula-text substrings."""
    try:
        tree = ast.parse(py_source)
    except SyntaxError as exc:
        return [f"SyntaxError in tests/test_outputs.py line {exc.lineno}: {exc.msg}"]

    issues: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            attr = (
                fn.attr
                if isinstance(fn, ast.Attribute)
                else (fn.id if isinstance(fn, ast.Name) else "")
            )
            if attr in {"getsource", "getsourcelines"}:
                issues.append(
                    f"Verifier calls forbidden `{attr}` source inspection at line {node.lineno}"
                )
            # Flag reading mutable workspace `.py` source files as raw text inside verifiers
            if attr in {"read_text", "open"}:
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Constant)
                        and isinstance(sub.value, str)
                        and sub.value.startswith("/workspace/")
                        and sub.value.endswith(".py")
                    ):
                        issues.append(
                            f"Verifier reads mutable workspace Python source `{sub.value}` at line {node.lineno}; assert behavior instead"
                        )
        elif isinstance(node, ast.Assert):
            for sub in ast.walk(node.test):
                if (
                    isinstance(sub, ast.Compare)
                    and len(sub.ops) == 1
                    and isinstance(sub.ops[0], ast.In)
                    and isinstance(sub.left, ast.Constant)
                    and isinstance(sub.left.value, str)
                    and sub.left.value.strip().lower() in _BRITTLE_FORMULA_TOKENS
                ):
                    rhs_names = [
                        n.id.lower()
                        for n in ast.walk(sub.comparators[0])
                        if isinstance(n, ast.Name)
                    ] + [
                        n.attr.lower()
                        for n in ast.walk(sub.comparators[0])
                        if isinstance(n, ast.Attribute)
                    ]
                    if any(
                        tok in rhs_names
                        for tok in ("v", "val", "value", "formula", "cell", "expr", "f")
                    ):
                        issues.append(
                            f"Brittle formula-text substring assertion `{sub.left.value!r} in ...` at line {node.lineno}; verify recalculated values instead"
                        )
    return issues


def resolve_bundle_workspace_dir(bundle_dir: Path) -> Path:
    """Locate the starter workspace directory inside `environment/`."""
    if (bundle_dir / "environment" / "workspace").is_dir():
        return bundle_dir / "environment" / "workspace"
    if (bundle_dir / "environment" / "source").is_dir() and (
        bundle_dir / "environment" / "Dockerfile"
    ).is_file():
        return bundle_dir / "environment" / "source"
    return bundle_dir / "environment"


def resolve_pinned_image(bundle_dir: Path) -> str | None:
    toml_path = bundle_dir / "task.toml"
    if toml_path.is_file():
        td = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        img = (td.get("environment") or {}).get("docker_image")
        if img:
            return str(img).strip()
    df = bundle_dir / "environment" / "Dockerfile"
    if df.is_file():
        m = _PINNED_FROM_RE.search(df.read_text(encoding="utf-8"))
        if m:
            return m.group(1)
    return None


def run_static_hygiene_checks(
    bundle_dir: Path,
    *,
    screener: HoldoutScreener | None = None,
    min_instruction_words: int = 80,
    max_instruction_words: int = 180,
) -> tuple[list[str], HoldoutScreenResult, Any, str | None]:
    """Run static layout, pinned digest, mtime/git hygiene, holdout, and Information Partition checks."""
    issues: list[str] = []
    for req in ("task.toml", "instruction.md", "solution/solve.sh", "tests/test.sh"):
        if not (bundle_dir / req).is_file():
            issues.append(f"Missing required file: {req}")

    for exec_rel in ("solution/solve.sh", "tests/test.sh"):
        p = bundle_dir / exec_rel
        if p.is_file() and not os.access(p, os.X_OK):
            issues.append(f"Script is not executable: {exec_rel}")

    pinned = resolve_pinned_image(bundle_dir)
    if not pinned or not _PINNED_DIGEST_RE.match(pinned):
        issues.append(f"Bundle lacks sha256-pinned container image (got {pinned!r})")

    # Catch Harbor prebuilt-image workspace shadowing: a root `environment/Dockerfile` paired
    # with flattened mutated files and a `[environment].docker_image` causes Harbor to skip upload.
    toml_path = bundle_dir / "task.toml"
    if toml_path.is_file():
        td = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        env_img = (td.get("environment") or {}).get("docker_image")
        env_root = bundle_dir / "environment"
        if (
            env_img
            and (env_root / "Dockerfile").is_file()
            and not (env_root / "source").is_dir()
            and not (env_root / "workspace").is_dir()
            and any(p.name != "Dockerfile" for p in env_root.iterdir())
        ):
            issues.append(
                "Prebuilt docker_image bundle retains environment/Dockerfile alongside loose workspace files (causes Harbor to skip workspace upload)"
            )

    # Scrubbed .git check
    git_leaks = [p.relative_to(bundle_dir).as_posix() for p in bundle_dir.rglob(".git")]
    if git_leaks:
        issues.append(f"Unscrubbed .git objects present: {git_leaks}")

    ws_dir = resolve_bundle_workspace_dir(bundle_dir)
    if not ws_dir.is_dir():
        issues.append("Missing starter workspace directory under environment/")
    else:
        leaked = [
            p.relative_to(ws_dir).as_posix()
            for p in ws_dir.rglob("*")
            if p.is_file()
            and p.name in {"solve.sh", "test_outputs.py", "expected.json", "contract.json"}
        ]
        if leaked:
            issues.append(f"Starter workspace leaks verifier/oracle files: {leaked}")
        unnormalized = [
            p.relative_to(ws_dir).as_posix()
            for p in ws_dir.rglob("*")
            if p.is_file()
            and "__pycache__" not in p.parts
            and int(p.stat().st_mtime) != NORMALIZED_MTIME_EPOCH
        ]
        if unnormalized:
            issues.append(
                f"Workspace file mtimes are not normalized to {NORMALIZED_MTIME_ISO}: {unnormalized[:5]}"
            )

    test_py = bundle_dir / "tests" / "test_outputs.py"
    if test_py.is_file():
        issues.extend(
            check_behavioral_pytest_ast(test_py.read_text(encoding="utf-8", errors="ignore"))
        )

    valid_alt_sh = bundle_dir / "probes" / "valid_alternative.sh"
    if valid_alt_sh.is_file():
        alt_lines = valid_alt_sh.read_text(encoding="utf-8", errors="ignore").splitlines()
        bad_refs: list[str] = []
        for idx, raw_line in enumerate(alt_lines, 1):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            code_part = raw_line.split("#", 1)[0]
            if _PRIVATE_PATH_REF_RE.search(code_part):
                bad_refs.append(f"line {idx}: {stripped[:80]}")
        if bad_refs:
            issues.append(
                f"probes/valid_alternative.sh references forbidden /solution or /tests paths: {bad_refs[:3]}"
            )

    holdout_res = (
        screener.screen_bundle(bundle_dir)
        if screener is not None
        else HoldoutScreenResult(subject_id=bundle_dir.name, passed=True, checked_manifests=0)
    )
    if not holdout_res.passed:
        issues.append(f"Holdout overlap detected: {holdout_res.violations}")

    inst_text = (
        (bundle_dir / "instruction.md").read_text(encoding="utf-8")
        if (bundle_dir / "instruction.md").is_file()
        else ""
    )
    part_report = audit_information_partition(
        inst_text,
        ws_dir,
        bundle_dir / "tests",
        min_words=min_instruction_words,
        max_words=max_instruction_words,
    )
    if not part_report.passed:
        issues.extend(part_report.issues)

    return issues, holdout_res, part_report, pinned


# Hold complete verifier files in one review request. A larger contract requires a
# separate review; truncating its last assertion could turn a hidden requirement into a PASS.
_MAX_VERIFIER_EVIDENCE_CHARS = 320_000


def _pytest_local_imports(
    module: ast.Module, file: Path, source: Path, test_dirs: set[Path]
) -> set[Path]:
    """Collect test-side modules without exposing the upstream implementation in tests/source."""
    found: set[Path] = set()
    for node in ast.walk(module):
        bases = (file.parent, source)
        if isinstance(node, ast.Import):
            names = [entry.name for entry in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = file.parent
                for _ in range(node.level - 1):
                    base = base.parent
                bases = (base,)
            prefix = node.module or ""
            names = [prefix, *(f"{prefix}.{entry.name}".strip(".") for entry in node.names)]
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "pytest_plugins" for t in node.targets
        ):
            try:
                plugins = ast.literal_eval(node.value)
            except (ValueError, TypeError) as exc:
                raise ValueError(
                    f"Cannot resolve dynamic pytest_plugins in {file.relative_to(source)}"
                ) from exc
            names = [plugins] if isinstance(plugins, str) else list(plugins)
        else:
            continue
        for dotted in names:
            if not isinstance(dotted, str) or not all(
                part.isidentifier() for part in dotted.split(".")
            ):
                continue
            for base in bases:
                path = base.joinpath(*dotted.split("."))
                for candidate in (path.with_suffix(".py"), path / "__init__.py"):
                    if candidate.is_file() and any(
                        candidate.is_relative_to(root) for root in test_dirs
                    ):
                        found.add(candidate)
    return found


def _blind_verifier_evidence(tests_dir: Path) -> list[str]:
    """Collect full grader files, contract-selected test modules, applicable fixtures and test imports."""
    blobs: list[str] = []
    seen: set[Path] = set()
    size = 0

    def read(path: Path) -> str:
        nonlocal size
        if not path.is_relative_to(tests_dir) or path.resolve() != path or not path.is_file():
            raise ValueError(f"Missing or unsafe verifier evidence: {path}")
        rel = path.relative_to(tests_dir)
        remaining = _MAX_VERIFIER_EVIDENCE_CHARS - size
        with path.open(encoding="utf-8") as file:
            body = file.read(max(0, remaining) + 1)
        blob = f"### tests/{rel}\n```\n{body}\n```"
        size += len(blob)
        if size > _MAX_VERIFIER_EVIDENCE_CHARS:
            raise ValueError(
                f"Verifier evidence exceeds {_MAX_VERIFIER_EVIDENCE_CHARS} characters at tests/{rel}"
            )
        blobs.append(blob)
        seen.add(path)
        return body

    contract = None
    for path in sorted(tests_dir.iterdir()):
        if path.suffix in {".py", ".sh", ".json", ".v", ".sv"} and path.is_file():
            body = read(path)
            if path.name == "contract.json":
                contract = json.loads(body)
                if not isinstance(contract, dict):
                    raise ValueError("Invalid verifier contract in tests/contract.json")
    if not blobs:
        raise ValueError("No readable verifier found in tests/")

    if contract is None or "test_paths" not in contract:
        return blobs
    selectors = contract["test_paths"]
    if (
        not isinstance(selectors, list)
        or not selectors
        or not all(isinstance(s, str) for s in selectors)
    ):
        raise ValueError("Invalid pytest selectors in tests/contract.json")

    source = tests_dir / "source"
    selected_nodes: dict[Path, list[str]] = {}
    pending: set[Path] = set()
    test_dirs: set[Path] = set()
    for selector in selectors:
        rel = Path(selector.split("::", 1)[0])
        if rel.is_absolute() or ".." in rel.parts or rel.suffix != ".py":
            raise ValueError(f"Unsupported pytest selector: {selector}")
        path = source / rel
        selected_nodes.setdefault(path, []).append(selector)
        pending.add(path)
        for directory in path.parents:
            if directory == source.parent:
                break
            if directory.name.lower() in {"test", "tests", "testing"}:
                test_dirs.add(directory)
            conftest = directory / "conftest.py"
            if conftest.is_file():
                pending.add(conftest)

    while pending:
        path = min(pending)
        pending.remove(path)
        if path in seen:
            continue
        module = ast.parse(read(path), filename=str(path))
        for selector in selected_nodes.get(path, []):
            scope = module.body
            for name in selector.partition("[")[0].split("::")[1:]:
                target = next(
                    (
                        item
                        for item in scope
                        if isinstance(item, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                        and item.name == name
                    ),
                    None,
                )
                if target is None:
                    raise ValueError(f"Cannot locate selected pytest definition: {selector}")
                scope = target.body
        pending.update(_pytest_local_imports(module, path, source, test_dirs) - seen)
        for directory in path.parents:
            if directory == source:
                break
            init = directory / "__init__.py"
            if (
                init.is_file()
                and init not in seen
                and any(directory.is_relative_to(root) for root in test_dirs)
            ):
                pending.add(init)
    return blobs


_MAX_WORKSPACE_CONTEXT_CHARS = 56_000
_WORKSPACE_TEXT_SUFFIXES = {
    ".py",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".sh",
    ".sql",
    ".csv",
    ".txt",
    ".log",
    ".md",
    ".rst",
    ".ini",
    ".cfg",
    ".tsv",
}


_FULL_SPEC_TEXT_SUFFIXES = frozenset({".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".rst"})


def _extract_instruction_identifiers(instruction: str) -> set[str]:
    """Extract backticked or qualified public identifiers from `instruction.md` for stub-window matching."""
    idents: set[str] = set()
    for m in re.finditer(r"`([A-Za-z_][A-Za-z0-9_.]*(?:\(\))?)`", instruction or ""):
        token = m.group(1).rstrip("()")
        short = token.rsplit(".", 1)[-1]
        if len(short) >= 4 and not short.startswith("_"):
            idents.add(short)
    return idents


def _extract_stub_windows(
    text: str, *, identifiers: set[str], max_windows: int = 4, max_chars: int = 3500
) -> str | None:
    """Extract bounded `[-15, +23]` line windows around ablation stubs or instruction identifiers."""
    lines = text.splitlines()
    hit_lines: list[int] = []
    for idx, line in enumerate(lines):
        if "Subgraph reconstruction required:" in line or (
            identifiers
            and any(
                re.search(rf"\b(?:def|class|func|fn|function)\s+{re.escape(ident)}\b", line)
                for ident in identifiers
            )
        ):
            hit_lines.append(idx)
    if not hit_lines:
        return None

    merged: list[tuple[int, int]] = []
    for ln in hit_lines:
        lo = max(0, ln - 15)
        hi = min(len(lines), ln + 24)
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
        if len(merged) >= max_windows:
            break

    chunks = [f"# lines {lo + 1}..{hi}\n" + "\n".join(lines[lo:hi]) for lo, hi in merged]
    out = "\n...\n".join(chunks)
    if len(out) > max_chars:
        return out[:max_chars] + "\n[window truncated]"
    return out


def _blind_workspace_evidence(
    workspace: Path, *, instruction: str = ""
) -> tuple[list[str], list[str]]:
    manifest: list[str] = []
    context: list[str] = []
    previews: list[str] = []
    stub_windows: list[str] = []
    remaining = _MAX_WORKSPACE_CONTEXT_CHARS
    inst_idents = _extract_instruction_identifiers(instruction)
    files = sorted(
        workspace.rglob("*"),
        key=lambda p: (
            p.relative_to(workspace).parts[0] not in {"context", "config", "inputs"},
            p.suffix not in {".md", ".json", ".txt", ".yaml", ".yml", ".toml", ".xlsx"},
            p,
        ),
    )
    for path in files:
        if (
            not path.is_file()
            or "__pycache__" in path.parts
            or path.name == "Dockerfile"
            or path.suffix == ".pyc"
        ):
            continue
        rel = path.relative_to(workspace).as_posix()
        size = path.stat().st_size
        manifest.append(f"{rel} ({size} bytes)")
        suf = path.suffix.lower()
        if suf in INSPECTABLE_BINARY_SUFFIXES:
            if not path.resolve().is_relative_to(workspace):
                raise ValueError(f"Workspace evidence points outside the learner workspace: {rel}")
            preview = inspect_artifact(path, max_chars=8000)
            if preview:
                previews.append(f"### /workspace/{rel} (structured preview)\n```\n{preview}\n```")
            continue
        if suf not in _WORKSPACE_TEXT_SUFFIXES and suf not in _STUB_WINDOW_SOURCE_SUFFIXES:
            continue
        is_context = rel.startswith("context/")
        is_spec_doc = rel.startswith(("inputs/", "config/")) and suf in _FULL_SPEC_TEXT_SUFFIXES
        if not path.resolve().is_relative_to(workspace):
            raise ValueError(f"Workspace evidence points outside the learner workspace: {rel}")
        if not is_context and not is_spec_doc and (len(previews) >= 16 or size > 16000):
            # Large or overflow source modules still get bounded [-15, +23] windows around ablation stubs or public identifiers.
            if suf in _STUB_WINDOW_SOURCE_SUFFIXES and size <= 512_000 and len(stub_windows) < 8:
                with contextlib.suppress(OSError):
                    win = _extract_stub_windows(
                        path.read_text(encoding="utf-8", errors="replace"),
                        identifiers=inst_idents,
                    )
                    if win:
                        stub_windows.append(
                            f"### /workspace/{rel} (stub/identifier windows)\n```\n{win}\n```"
                        )
            continue
        if is_context:
            with path.open(encoding="utf-8", errors="strict") as file:
                body = file.read(remaining + 1)
            remaining -= len(body)
            if remaining < 0:
                raise ValueError(
                    f"Complete learner context exceeds {_MAX_WORKSPACE_CONTEXT_CHARS} characters at {rel}"
                )
            context.append(f"### /workspace/{rel}\n```\n{body}\n```")
        elif is_spec_doc:
            read_cap = min(max(remaining, 3500), 16000)
            with path.open(encoding="utf-8", errors="replace") as file:
                body = file.read(read_cap + 1)
            remaining = max(0, remaining - min(len(body), read_cap))
            suffix = "\n[preview truncated]" if len(body) > read_cap else ""
            context.append(f"### /workspace/{rel}\n```\n{body[:read_cap]}\n```{suffix}")
        else:
            with path.open(encoding="utf-8", errors="replace") as file:
                body = file.read(3501)
            suffix = "\n[preview truncated]" if len(body) > 3500 else ""
            previews.append(f"### /workspace/{rel}\n```\n{body[:3500]}\n```{suffix}")
    return manifest, context + stub_windows + previews


def run_blind_parity_judge(
    bundle_dir: Path,
    *,
    llm_client: RouterLLMClient,
    author_model: str = DEFAULT_AUTHOR_MODEL,
    reviewer_model: str = DEFAULT_REVIEWER_MODEL,
    fallback_reviewer_model: str | None = DEFAULT_REVIEWER_FALLBACK,
    trajectory: TrajectoryLogger | None = None,
) -> ParityVerdict:
    """Cross-family blind reviewer: inspects `instruction.md` + `/workspace/` manifest + `tests/` ONLY (no `solution/`)."""
    ensure_distinct_model_families(author_model, reviewer_model)
    if fallback_reviewer_model:
        ensure_distinct_model_families(author_model, fallback_reviewer_model)

    instruction = (bundle_dir / "instruction.md").read_text(encoding="utf-8")
    try:
        ws_manifest, ws_snippets = _blind_workspace_evidence(
            resolve_bundle_workspace_dir(bundle_dir.resolve()),
            instruction=instruction,
        )
        test_blobs = _blind_verifier_evidence(bundle_dir.resolve() / "tests")
    except (OSError, ValueError, SyntaxError, TypeError, RecursionError) as exc:
        return ParityVerdict(
            passed=False,
            verdict="ERROR",
            author_model=author_model,
            reviewer_model=reviewer_model,
            distinct_family_verified=True,
            summary=f"Incomplete blind review evidence: {exc}",
        )

    system_prompt = (
        "You are an independent, blind cross-family specification-to-verifier auditor for Harbor RL agent environments.\n"
        "CRITICAL BLINDNESS RULE: You are deliberately NOT given `solution/`. You see ONLY what the solving agent can "
        "discover (`instruction.md` + `/workspace/` manifest & starter snippets) and what the hidden verifier grades (`tests/`).\n\n"
        "For pytest contracts, use test_paths, pytest_args, and the grader to identify graded behavior. "
        "Only selected tests and their dependencies are in scope; do not treat unrelated tests in the same file as requirements. "
        "Workspace previews are partial. If assessing a graded assertion requires unprovided fixture data, "
        "dynamic or external helpers, or an omitted workspace definition, return ERROR and name the missing evidence.\n"
        "Audit strictly for three defect classes:\n"
        "1. `fn_issues` (SETA Appendix A.3 undocumented-literal / hidden-requirement bug): Does `tests/` assert ANY "
        "filename, JSON key, CLI flag, rounding/tie-break rule, error string, return schema, or edge-case behavior "
        "that is NOT determined by `instruction.md` UNION `/workspace/`?\n"
        "2. `fp_issues` (TMax weak-verifier / shortcut bug): Could a trivial stub, hardcoded constant, empty output, "
        "or partial fix that ignores the coupled workflow pass `tests/`?\n"
        "3. `brittle_assertions`: Does `tests/` inspect private helper names or implementation source strings rather "
        "than observable behavior?\n\n"
        "Respond with ONLY a single JSON object:\n"
        '{"verdict": "PASS" or "FAIL" or "ERROR", "fn_issues": [str, ...], "fp_issues": [str, ...], '
        '"brittle_assertions": [str, ...], "summary": str}\n'
        "Return `PASS` only when `fn_issues`, `fp_issues`, and `brittle_assertions` are all empty. "
        "Do NOT fail because `instruction.md` is concise if the needed details are present in `/workspace/`!"
    )
    user_prompt = (
        f"Task ID: {bundle_dir.name}\n\n"
        f"## instruction.md\n```markdown\n{instruction[:12000]}\n```\n\n"
        f"## /workspace/ File Manifest (showing {min(120, len(ws_manifest))} of {len(ws_manifest)} files)\n"
        + "\n".join(f"- {m}" for m in ws_manifest[:120])
        + (
            "\n\n## /workspace/ Starter File Previews\n" + "\n\n".join(ws_snippets)
            if ws_snippets
            else ""
        )
        + "\n\n## Hidden Verifier (`tests/`)\n"
        + "\n\n".join(test_blobs)
    )

    models_to_try = [reviewer_model] + (
        [fallback_reviewer_model] if fallback_reviewer_model else []
    )
    last_err: Exception | None = None
    for rev_model in models_to_try:
        try:
            resp = llm_client.complete(
                model=rev_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=4096,
                temperature=0.0,
                timeout=150.0,
                extra_body={"reasoning_effort": "low"},
                trajectory=trajectory,
                stage_label="blind_parity_judge",
            )
            parsed = extract_json_object(resp["content"])
            verdict_raw = str(parsed.get("verdict", "FAIL")).upper().strip()
            fn_issues = [str(x) for x in (parsed.get("fn_issues") or []) if str(x).strip()]
            fp_issues = [str(x) for x in (parsed.get("fp_issues") or []) if str(x).strip()]
            brittle = [str(x) for x in (parsed.get("brittle_assertions") or []) if str(x).strip()]
            passed = verdict_raw == "PASS" and not fn_issues and not fp_issues and not brittle
            return ParityVerdict(
                passed=passed,
                verdict="PASS" if passed else ("ERROR" if verdict_raw == "ERROR" else "FAIL"),
                author_model=author_model,
                reviewer_model=rev_model,
                distinct_family_verified=True,
                fn_issues=fn_issues,
                fp_issues=fp_issues,
                brittle_assertions=brittle,
                summary=str(parsed.get("summary") or ""),
                elapsed_sec=float(resp.get("elapsed_sec") or 0.0),
            )
        except Exception as exc:
            last_err = exc
            continue

    return ParityVerdict(
        passed=False,
        verdict="ERROR",
        author_model=author_model,
        reviewer_model=reviewer_model,
        distinct_family_verified=True,
        summary=f"Blind parity judge request failed: {last_err}",
    )


class SandboxBackend(Protocol):
    """Execution backend for running separate-verifier 5-control checks."""

    def run_separate_verifier_trial(
        self,
        bundle_dir: Path,
        *,
        control_name: str,
        agent_script_path: Path | None,
        expected_reward: int,
    ) -> ControlTrialReceipt: ...


def _summarize_verifier_output(combined_out: str, max_chars: int = 3600) -> str:
    """Extract pytest FAILURES/ERRORS tracebacks first so repair always sees exact AssertionErrors."""
    idx = combined_out.find("== FAILURES ==")
    if idx == -1:
        idx = combined_out.find("== ERRORS ==")
    if idx != -1:
        focused = combined_out[idx:]
        if len(focused) <= max_chars:
            return focused.strip()
        return (focused[: max_chars - 600] + "\n...[truncated]...\n" + focused[-550:]).strip()
    if len(combined_out) <= max_chars:
        return combined_out.strip()
    return (
        combined_out[:900] + "\n...[truncated]...\n" + combined_out[-(max_chars - 950) :]
    ).strip()


def _has_behavioral_diagnostic(stdout: str) -> bool:
    if not _IMPORT_OR_SYNTAX_ERR_RE.search(stdout):
        return True
    # A dependency error in one pytest case does not erase another case's assertion failure.
    failures = stdout.split(" short test summary info ")[0]
    cases = re.split(r"^_{2,} [^\n]+ _{2,}\s*$", failures, flags=re.MULTILINE)[1:]
    return any(case.strip() and not _IMPORT_OR_SYNTAX_ERR_RE.search(case) for case in cases)


def _parse_executed_and_failed_tests(
    junit_xml: str, details_json: str, result_json: str, stdout: str
) -> tuple[int, int, bool]:
    """Extract `(executed_tests, failed_tests, behavioral_failure_verified)` from verifier artifacts."""
    if junit_xml.strip():
        try:
            root = ET.fromstring(junit_xml)
            suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
            tests = sum(int(s.attrib.get("tests", 0)) for s in suites)
            failures = sum(int(s.attrib.get("failures", 0)) for s in suites)
            errors = sum(int(s.attrib.get("errors", 0)) for s in suites)
            skipped = sum(int(s.attrib.get("skipped", 0)) for s in suites)
            has_behavioral = False
            for tc in root.iter("testcase"):
                fl = tc.find("failure")
                if fl is not None:
                    txt = f"{fl.attrib.get('type', '')} {fl.attrib.get('message', '')} {fl.text or ''}"
                    if not _IMPORT_OR_SYNTAX_ERR_RE.search(txt):
                        has_behavioral = True
            return max(0, tests - skipped - errors), failures, has_behavioral
        except ET.ParseError:
            pass

    if details_json.strip():
        try:
            d = json.loads(details_json)
            tot = int(d["total"])
            passed = int(d["passed"])
            if 0 <= passed <= tot:
                return tot, tot - passed, passed < tot and _has_behavioral_diagnostic(stdout)
        except Exception:
            pass

    if result_json.strip():
        try:
            r = json.loads(result_json)
            statuses = r.get("statuses") or {}
            if statuses:
                outcomes = [str(v).lower() for v in statuses.values()]
                fails = outcomes.count("failed")
                return (
                    outcomes.count("passed") + fails,
                    fails,
                    fails > 0 and _has_behavioral_diagnostic(stdout),
                )
        except Exception:
            pass

    m_pass = re.search(r"(\d+)\s+passed", stdout)
    m_fail = re.search(r"(\d+)\s+failed", stdout)
    p_cnt = int(m_pass.group(1)) if m_pass else 0
    f_cnt = int(m_fail.group(1)) if m_fail else 0
    beh_ok = f_cnt > 0 and _has_behavioral_diagnostic(stdout)
    return p_cnt + f_cnt, f_cnt, beh_ok


def local_shell_environment(
    directory: Path, python_executable: str | None
) -> tuple[str, dict[str, str]]:
    """Select a Bash shell and interpreter that share the local workspace."""
    env = os.environ.copy()
    if os.name == "nt" and python_executable is None:
        python_executable = sys.executable
    if python_executable:
        env["PATH"] = f"{Path(python_executable).parent}{os.pathsep}{env.get('PATH', '')}"

    bash = "bash"
    if os.name == "nt":
        # Git Bash understands native drive paths. Windows' WSL launcher uses a
        # separate filesystem and interpreter, so it cannot run this backend.
        git = shutil.which("git")
        if git:
            git_bash = Path(git).resolve().parents[1] / "bin/bash.exe"
            if git_bash.is_file():
                bash = str(git_bash)
        if python_executable:
            python = shlex.quote(Path(python_executable).resolve().as_posix())
            startup = directory / "bash_env"
            startup.write_text(f'python3() {{ {python} "$@"; }}\n', newline="\n")
            env["BASH_ENV"] = startup.as_posix()

    return bash, env


def stage_declared_artifacts(ws_src: Path, agent_ws: Path, ver_ws: Path, bundle_dir: Path) -> None:
    """Populate `ver_ws` with clean starter `ws_src` and overlay ONLY declared `[[artifacts]]` from `agent_ws`.

    Matches separate-verifier artifact transfer in `HFSandboxBackend` (defaulting to `/workspace`
    when `[[artifacts]]` is absent from `task.toml`).
    """
    ver_ws.mkdir(parents=True, exist_ok=True)
    ignore_fn = shutil.ignore_patterns(
        *_HARNESS_DOTDIRS, "Dockerfile", "__pycache__", "*.pyc", ".pytest_cache", ".git"
    )
    if ws_src.is_dir():
        shutil.copytree(ws_src, ver_ws, dirs_exist_ok=True, ignore=ignore_fn, symlinks=True)

    toml_path = bundle_dir / "task.toml"
    artifact_sources: list[str] = []
    if toml_path.is_file():
        with contextlib.suppress(OSError, tomllib.TOMLDecodeError):
            td = tomllib.loads(toml_path.read_text(encoding="utf-8"))
            for a in td.get("artifacts") or []:
                if isinstance(a, dict) and a.get("source"):
                    artifact_sources.append(str(a["source"]).strip())
    if not artifact_sources:
        artifact_sources = ["/workspace"]

    for src_spec in artifact_sources:
        norm = src_spec.rstrip("/") or "/"
        if norm == "/workspace":
            shutil.rmtree(ver_ws)
            shutil.copytree(agent_ws, ver_ws, ignore=ignore_fn, symlinks=True)
            continue
        if not norm.startswith("/workspace/"):
            continue
        rel = norm.removeprefix("/workspace/")
        src_path = (agent_ws / rel).resolve()
        dst_path = (ver_ws / rel).resolve()
        if not src_path.is_relative_to(agent_ws.resolve()) or not dst_path.is_relative_to(
            ver_ws.resolve()
        ):
            continue
        if not (src_path.is_dir() or src_path.is_file()):
            continue
        if dst_path.is_dir():
            shutil.rmtree(dst_path)
        elif dst_path.exists() or dst_path.is_symlink():
            dst_path.unlink()
        if src_path.is_dir():
            shutil.copytree(src_path, dst_path, ignore=ignore_fn, symlinks=True)
        elif src_path.is_file():
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, dst_path)


class LocalSubprocessBackend:
    """Fast separate-directory local subprocess backend for synthetic/public unit testing."""

    def __init__(self, python_executable: str | None = None) -> None:
        self.python_executable = python_executable

    def run_separate_verifier_trial(
        self,
        bundle_dir: Path,
        *,
        control_name: str,
        agent_script_path: Path | None,
        expected_reward: int,
    ) -> ControlTrialReceipt:
        t0 = time.perf_counter()
        ws_src = resolve_bundle_workspace_dir(bundle_dir)
        with (
            tempfile.TemporaryDirectory(prefix=f"ts-agent-{control_name}-") as agent_root_s,
            tempfile.TemporaryDirectory(prefix=f"ts-ver-{control_name}-") as ver_root_s,
        ):
            agent_ws = Path(agent_root_s) / "workspace"
            ver_ws = Path(ver_root_s) / "workspace"
            ver_tests = Path(ver_root_s) / "tests"
            ver_logs = Path(ver_root_s) / "logs" / "verifier"
            agent_ws.mkdir(parents=True)
            ver_logs.mkdir(parents=True)

            if ws_src.is_dir():
                for item in ws_src.iterdir():
                    if item.name == "Dockerfile":
                        continue
                    dest = agent_ws / item.name
                    if item.is_dir():
                        shutil.copytree(item, dest)
                    else:
                        shutil.copy2(item, dest)

            bash, env = local_shell_environment(Path(agent_root_s), self.python_executable)
            env_base = {
                **env,
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": str(agent_ws),
                "WORKSPACE": str(agent_ws),
            }
            if agent_script_path is not None and agent_script_path.is_file():
                sol_copy = Path(agent_root_s) / "solution"
                if control_name != "valid_alt_probe" and (bundle_dir / "solution").is_dir():
                    shutil.copytree(bundle_dir / "solution", sol_copy)
                script_text = agent_script_path.read_text(encoding="utf-8")
                rewritten = script_text.replace("/workspace", agent_ws.as_posix()).replace(
                    "/solution", sol_copy.as_posix()
                )
                local_script = Path(agent_root_s) / "_run_agent.sh"
                local_script.write_text(rewritten, encoding="utf-8", newline="\n")
                proc_a = subprocess.run(
                    [bash, local_script.as_posix()],
                    cwd=str(agent_ws),
                    env=env_base,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if proc_a.returncode != 0:
                    return ControlTrialReceipt(
                        control_name=control_name,  # type: ignore[arg-type]
                        expected_reward=expected_reward,
                        actual_reward=None,
                        passed=False,
                        separate_verifier=True,
                        behavioral_failure_verified=False,
                        wall_sec=round(time.perf_counter() - t0, 4),
                        diagnostic=f"Agent script rc={proc_a.returncode}: {proc_a.stderr[-400:]}",
                    )

            # Separate verifier stage: start from clean starter workspace and overlay ONLY declared `[[artifacts]]`
            # from `agent_ws` (no `/solution`, matching `HFSandboxBackend` separate-verifier isolation).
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

            env_ver = {
                **env_base,
                "PYTHONPATH": os.pathsep.join((str(ver_ws), str(ver_tests))),
                "WORKSPACE": str(ver_ws),
            }
            proc_v = subprocess.run(
                [bash, (ver_tests / "test.sh").as_posix()],
                cwd=str(ver_ws),
                env=env_ver,
                capture_output=True,
                text=True,
                timeout=60,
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
            exec_n, fail_n, beh_ok = _parse_executed_and_failed_tests(
                junit_txt, det_txt, res_txt, (proc_v.stdout or "") + "\n" + (proc_v.stderr or "")
            )
            noop_ok = (fail_n >= 1) if control_name == "noop" else True
            passed = (
                actual == expected_reward
                and exec_n >= 1
                and noop_ok
                and (beh_ok if control_name == "known_wrong_probe" else True)
            )
            return ControlTrialReceipt(
                control_name=control_name,  # type: ignore[arg-type]
                expected_reward=expected_reward,
                actual_reward=actual,
                passed=passed,
                separate_verifier=True,
                executed_tests=exec_n,
                failed_tests=fail_n,
                behavioral_failure_verified=beh_ok,
                wall_sec=round(time.perf_counter() - t0, 4),
                diagnostic=(
                    (proc_v.stdout or "")[-600:] + "\n" + (proc_v.stderr or "")[-400:]
                ).strip(),
            )


def _pack_tar_gz(directory: Path, *, exclude_names: set[str] | None = None) -> bytes:
    skip = exclude_names or set()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for path in sorted(directory.rglob("*")):
            if "__pycache__" in path.parts or path.suffix == ".pyc" or ".git" in path.parts:
                continue
            rel = path.relative_to(directory).as_posix()
            if rel in skip:
                continue
            tar.add(path, arcname=rel)
    return buf.getvalue()


class HFSandboxBackend:
    """Live two-container separate-verifier HF Sandbox backend with polite concurrency & `finally` cleanup."""

    def __init__(
        self,
        *,
        sandbox_token: str,
        namespace: str | None = None,
        flavor: str = "cpu-basic",
        max_concurrent_sandboxes: int = 3,
        label_prefix: str = "tasksmith_gate",
        expected_workspace_tree_sha256: Mapping[str, str] | None = None,
    ) -> None:
        self._token = sandbox_token
        self.namespace = namespace or os.environ.get("HF_NAMESPACE") or None
        self.flavor = flavor
        self.semaphore = threading.Semaphore(max(1, max_concurrent_sandboxes))
        self.label_prefix = label_prefix
        self.expected_workspace_tree_sha256 = dict(expected_workspace_tree_sha256 or {})

    def _create_sandbox_with_retry(self, image: str, network_policy: Any, label: str) -> Any:
        from huggingface_hub import Sandbox

        last_exc: Exception | None = None
        for attempt in range(1, 6):
            try:
                kwargs_sbx: dict[str, Any] = {
                    "image": image,
                    "flavor": self.flavor,
                    "network": network_policy,
                    "idle_timeout": 300,
                    "env": {
                        "PYTHONDONTWRITEBYTECODE": "1",
                        "PYTHONUNBUFFERED": "1",
                        "PYTHONPATH": "/workspace",
                    },
                    "labels": {self.label_prefix: label[:60]},
                    "token": self._token,
                    "forward_hf_token": False,
                    # A busy namespace can take minutes to start a sandbox.
                    "start_timeout": SANDBOX_START_TIMEOUT_SEC,
                }
                if self.namespace:
                    kwargs_sbx["namespace"] = self.namespace
                return Sandbox.create(**kwargs_sbx)
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                if (
                    any(
                        code in msg
                        for code in (
                            "503",
                            "429",
                            "502",
                            "504",
                            "capacity",
                            "timeout",
                            "did not become ready",
                            "ErrImagePull",
                            "Back-off pulling",
                        )
                    )
                    and attempt < 5
                ):
                    time.sleep(min(4.0 * attempt, 20.0))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    @staticmethod
    def _delete_sandbox_safely(sbx: Any) -> None:
        if sbx is None:
            return
        for attempt in range(4):
            try:
                if hasattr(sbx, "delete"):
                    sbx.delete()
                else:
                    sbx.kill()
                return
            except Exception:
                if attempt < 3:
                    time.sleep(1.5)

    @staticmethod
    def _upload_b64_tar(sbx: Any, raw_tar: bytes, target_dir: str) -> None:
        q_target = shlex.quote(target_dir)
        files_api = getattr(sbx, "files", None)
        if files_api is not None and callable(getattr(files_api, "write", None)):
            last_exc: Exception | None = None
            for attempt in range(1, 4):
                try:
                    files_api.write("/tmp/_ts_up.tgz", raw_tar)
                    res = sbx.run(
                        f"mkdir -p {q_target} && "
                        f"(tar --no-same-owner -xzf /tmp/_ts_up.tgz -C {q_target} 2>/dev/null "
                        f"|| tar -xzf /tmp/_ts_up.tgz -C {q_target}) && rm -f /tmp/_ts_up.tgz",
                        shell=True,
                        check=False,
                        timeout=90.0,
                    )
                    if res.exit_code != 0:
                        raise RuntimeError(f"Tar extract into {target_dir} failed: {res.stderr}")
                    return
                except Exception as exc:
                    last_exc = exc
                    msg = str(exc)
                    if (
                        any(k in msg for k in ("502", "503", "504", "timed out", "timeout"))
                        and attempt < 3
                    ):
                        time.sleep(min(2.0 * attempt, 6.0))
                        continue
                    raise
            assert last_exc is not None
            raise last_exc

        b64 = base64.b64encode(raw_tar).decode("ascii")
        # Fallback to stdin base64 for test doubles lacking `sbx.files.write`.
        res = sbx.run(
            f"mkdir -p {q_target} && base64 -d > /tmp/_ts_up.tgz && "
            f"(tar --no-same-owner -xzf /tmp/_ts_up.tgz -C {q_target} 2>/dev/null || tar -xzf /tmp/_ts_up.tgz -C {q_target}) && "
            f"rm -f /tmp/_ts_up.tgz",
            shell=True,
            stdin=b64,
            check=False,
            timeout=90.0,
        )
        if res.exit_code != 0:
            raise RuntimeError(f"Tar extract into {target_dir} failed: {res.stderr}")

    @staticmethod
    def _write_remote_file(sbx: Any, remote_path: str, text: str, mode: str = "755") -> None:
        b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
        res = sbx.run(
            f"mkdir -p $(dirname {shlex.quote(remote_path)}) && base64 -d > {shlex.quote(remote_path)} && chmod {mode} {shlex.quote(remote_path)}",
            shell=True,
            stdin=b64,
            check=False,
            timeout=30.0,
        )
        if res.exit_code != 0:
            raise RuntimeError(f"Writing {remote_path} failed: {res.stderr}")

    def _stage_workspace(
        self, sbx: Any, bundle_dir: Path, toml_data: dict[str, Any]
    ) -> tuple[bool, bool]:
        ws_dir = resolve_bundle_workspace_dir(bundle_dir)
        if ws_dir.is_dir():
            tar_bytes = _pack_tar_gz(ws_dir, exclude_names={"Dockerfile"})
            self._upload_b64_tar(sbx, tar_bytes, "/workspace")

        cli_ep = ((toml_data.get("environment") or {}).get("cli_entrypoint") or "").strip()
        dotdir_rm = " ".join(f"/workspace/{d}" for d in _HARNESS_DOTDIRS)
        cmds = [
            f"rm -rf /workspace/.git /tests /solution /root/fix_binary {dotdir_rm}",
            f"find /workspace -exec touch -d '{NORMALIZED_MTIME_ISO}' {{}} +",
            "find /workspace -maxdepth 2 -name '*.sh' -exec chmod +x {} +",
        ]
        if cli_ep:
            cmds.append(
                f"printf '#!/bin/sh\\nexport PYTHONPATH=/workspace\\nexec python3 -m {shlex.quote(cli_ep)} \"$@\"\\n' "
                f"> /usr/local/bin/{shlex.quote(cli_ep)} && chmod +x /usr/local/bin/{shlex.quote(cli_ep)}"
            )
        sbx.run(" && ".join(cmds), shell=True, check=False, timeout=45.0)
        chk = sbx.run(
            "test ! -e /workspace/.git && test ! -e /tests && test ! -e /solution",
            shell=True,
            check=False,
            timeout=15.0,
        )
        clean_ok = chk.exit_code == 0
        # Strict canonical tree SHA-256 verification when caller pins expected_workspace_tree_sha256.
        pinned_tree_sha = self.expected_workspace_tree_sha256.get(bundle_dir.name)
        if clean_ok and pinned_tree_sha:
            b64_probe = base64.b64encode(REMOTE_INVENTORY_PY.encode("utf-8")).decode("ascii")
            inv_res = sbx.run(
                f'python3 -c "import base64, subprocess, sys; '
                f"code = base64.b64decode('{b64_probe}').decode(); "
                f"sys.exit(subprocess.call([sys.executable, '-c', code, '/workspace']))\"",
                shell=True,
                check=False,
                timeout=30.0,
            )
            if inv_res.exit_code != 0 or not (inv_res.stdout or "").strip():
                clean_ok = False
            else:
                inv_obs = json.loads(inv_res.stdout.strip().splitlines()[-1])
                if inv_obs.get("sha256") != pinned_tree_sha or inv_obs.get("leaks"):
                    clean_ok = False
        # In-sandbox SHA-256 staging check: verify every starter file uploaded cleanly into /workspace.
        if clean_ok and ws_dir.is_dir():
            expected_ws_sha = compute_workspace_manifest_sha256(ws_dir)
            sha_chk = sbx.run(
                'python3 -c \'import hashlib, pathlib; ws=pathlib.Path("/workspace"); h=hashlib.sha256(); '
                'files=[p for p in sorted(ws.rglob("*")) if p.is_file() and "__pycache__" not in p.parts '
                'and ".git" not in p.parts and p.suffix!=".pyc" and p.name!="Dockerfile"]; '
                '[h.update(p.relative_to(ws).as_posix().encode()+b"\\0"+p.read_bytes()+b"\\0") for p in files]; '
                "print(h.hexdigest())'",
                shell=True,
                check=False,
                timeout=30.0,
            )
            if sha_chk.exit_code == 0 and (sha_chk.stdout or "").strip():
                remote_sha = sha_chk.stdout.strip().splitlines()[-1].strip()
                if remote_sha != expected_ws_sha:
                    # Only enforce exact match when the base image has no extra pre-populated repo files
                    # (i.e. verify every local starter file exists with identical digest).
                    local_files = {
                        p.relative_to(ws_dir).as_posix(): __import__("hashlib")
                        .sha256(p.read_bytes())
                        .hexdigest()
                        for p in sorted(ws_dir.rglob("*"))
                        if p.is_file()
                        and "__pycache__" not in p.parts
                        and ".git" not in p.parts
                        and p.suffix != ".pyc"
                        and p.name != "Dockerfile"
                    }
                    per_file = sbx.run(
                        "python3 -c 'import hashlib, json, pathlib, sys; expected=json.loads(sys.stdin.read()); "
                        'ws=pathlib.Path("/workspace"); '
                        "bad=[k for k,v in expected.items() if not (ws/k).is_file() or hashlib.sha256((ws/k).read_bytes()).hexdigest()!=v]; "
                        "print(json.dumps(bad))'",
                        shell=True,
                        stdin=json.dumps(local_files),
                        check=False,
                        timeout=30.0,
                    )
                    if per_file.exit_code == 0 and (per_file.stdout or "").strip():
                        mismatched = json.loads(per_file.stdout.strip().splitlines()[-1])
                        if mismatched:
                            clean_ok = False
        return clean_ok, clean_ok

    def run_separate_verifier_trial(
        self,
        bundle_dir: Path,
        *,
        control_name: str,
        agent_script_path: Path | None,
        expected_reward: int,
    ) -> ControlTrialReceipt:
        t0 = time.perf_counter()
        image = resolve_pinned_image(bundle_dir)
        if not image:
            raise ValueError(f"No pinned image in {bundle_dir}")
        toml_data = tomllib.loads((bundle_dir / "task.toml").read_text(encoding="utf-8"))
        # Enforce task.toml network_mode (`no-network` -> `"none"`, `allowlist` -> loopback-only)
        # while always blocking outbound internet egress.
        raw_net_mode = (
            str((toml_data.get("environment") or {}).get("network_mode") or "allowlist")
            .strip()
            .lower()
        )
        if raw_net_mode in {"no-network", "none"}:
            network_policy: Any = "none"
        else:
            network_policy = {"allow": ["127.0.0.1"]}

        artifacts_cfg = toml_data.get("artifacts") or [{"source": "/workspace"}]
        artifact_sources = [
            str(a.get("source") or "/workspace") for a in artifacts_cfg if isinstance(a, dict)
        ]

        agent_sbx_id: str | None = None
        ver_sbx_id: str | None = None
        collected_tars: list[tuple[str, str, bytes]] = []
        mtimes_ok = True
        git_ok = True

        # Phase A: Agent Sandbox (skipped only for pure No-Op where agent performs zero mutations)
        if agent_script_path is not None and agent_script_path.is_file():
            with self.semaphore:
                sbx_a = None
                try:
                    sbx_a = self._create_sandbox_with_retry(
                        image, network_policy, f"{bundle_dir.name[:22]}-{control_name}-agent"
                    )
                    agent_sbx_id = getattr(sbx_a, "id", getattr(sbx_a, "host_id", None))
                    mtimes_ok, git_ok = self._stage_workspace(sbx_a, bundle_dir, toml_data)
                    if not git_ok:
                        raise RuntimeError(
                            "Could not verify clean agent workspace before running control"
                        )

                    if control_name != "valid_alt_probe" and (bundle_dir / "solution").is_dir():
                        self._upload_b64_tar(
                            sbx_a, _pack_tar_gz(bundle_dir / "solution"), "/solution"
                        )
                    self._write_remote_file(
                        sbx_a,
                        "/tmp/_tasksmith_agent_step.sh",
                        agent_script_path.read_text(encoding="utf-8"),
                    )
                    exec_a = sbx_a.run(
                        "bash /tmp/_tasksmith_agent_step.sh",
                        shell=True,
                        cwd="/workspace",
                        check=False,
                        timeout=180.0,
                    )
                    sbx_a.run(
                        "rm -rf /solution /tmp/_tasksmith_agent_step.sh",
                        shell=True,
                        check=False,
                        timeout=20.0,
                    )
                    if exec_a.exit_code != 0:
                        return ControlTrialReceipt(
                            control_name=control_name,  # type: ignore[arg-type]
                            expected_reward=expected_reward,
                            actual_reward=None,
                            passed=False,
                            separate_verifier=True,
                            behavioral_failure_verified=False,
                            agent_sandbox_id=agent_sbx_id,
                            wall_sec=round(time.perf_counter() - t0, 4),
                            diagnostic=f"Agent phase rc={exec_a.exit_code}: {(exec_a.stdout or '')[-400:]}\n{(exec_a.stderr or '')[-400:]}",
                        )

                    for src_path in artifact_sources:
                        q_src = shlex.quote(src_path)
                        dot_excl = " ".join(f"--exclude={shlex.quote(d)}" for d in _HARNESS_DOTDIRS)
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
                                    (
                                        src_path,
                                        out_lines[0],
                                        base64.b64decode("".join(out_lines[1:])),
                                    )
                                )
                finally:
                    self._delete_sandbox_safely(sbx_a)

        # Phase B: Fresh Separate Verifier Sandbox (never sees /solution!)
        with self.semaphore:
            sbx_v = None
            try:
                sbx_v = self._create_sandbox_with_retry(
                    image, network_policy, f"{bundle_dir.name[:22]}-{control_name}-ver"
                )
                ver_sbx_id = getattr(sbx_v, "id", getattr(sbx_v, "host_id", None))
                v_mtimes_ok, v_git_ok = self._stage_workspace(sbx_v, bundle_dir, toml_data)
                mtimes_ok = mtimes_ok and v_mtimes_ok
                git_ok = git_ok and v_git_ok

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
                        self._upload_b64_tar(sbx_v, raw_bytes, parent_dir_remote)
                    else:
                        sbx_v.run(
                            f"rm -rf {q_src} && mkdir -p {q_src}",
                            shell=True,
                            check=False,
                            timeout=20.0,
                        )
                        self._upload_b64_tar(sbx_v, raw_bytes, src_path)

                # A bundle that vendors its own pytest fallback is graded exactly as shipped.
                # Any other bundle gets the shim installed when the image has no pytest.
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
                    self._write_remote_file(
                        sbx_v, f"{target_sp}/pytest.py", _STDLIB_PYTEST_SHIM, mode="644"
                    )

                self._upload_b64_tar(sbx_v, _pack_tar_gz(bundle_dir / "tests"), "/tests")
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

                artifacts_out = sbx_v.run(
                    "python3 -c 'import json, pathlib; d={}; "
                    '[d.__setitem__(n, pathlib.Path("/logs/verifier/"+n).read_text(errors="ignore")[:32000]) '
                    'for n in ("junit.xml","results.xml","details.json","result.json","stdout.txt","stderr.txt") '
                    'if pathlib.Path("/logs/verifier/"+n).is_file()]; print(json.dumps(d))\'',
                    shell=True,
                    check=False,
                    timeout=20.0,
                )
                art_map: dict[str, str] = {}
                if artifacts_out.exit_code == 0 and (artifacts_out.stdout or "").strip():
                    try:
                        art_map = json.loads(artifacts_out.stdout.strip().splitlines()[-1])
                    except Exception:
                        art_map = {}

                combined_out = (
                    (ver_exec.stdout or "")
                    + "\n"
                    + art_map.get("stdout.txt", "")
                    + "\n"
                    + (ver_exec.stderr or "")
                    + "\n"
                    + art_map.get("stderr.txt", "")
                    + (
                        "\nRESULT_JSON:" + art_map["result.json"]
                        if "result.json" in art_map
                        else ""
                    )
                )
                exec_n, fail_n, beh_ok = _parse_executed_and_failed_tests(
                    art_map.get("junit.xml") or art_map.get("results.xml", ""),
                    art_map.get("details.json", ""),
                    art_map.get("result.json", ""),
                    combined_out,
                )

                noop_ok = (fail_n >= 1) if control_name == "noop" else True
                passed = (
                    actual == expected_reward
                    and exec_n >= 1
                    and noop_ok
                    and mtimes_ok
                    and git_ok
                    and (beh_ok if control_name == "known_wrong_probe" else True)
                )
                return ControlTrialReceipt(
                    control_name=control_name,  # type: ignore[arg-type]
                    expected_reward=expected_reward,
                    actual_reward=actual,
                    passed=passed,
                    separate_verifier=True,
                    executed_tests=exec_n,
                    failed_tests=fail_n,
                    behavioral_failure_verified=beh_ok,
                    mtimes_normalized=mtimes_ok,
                    git_objects_scrubbed=git_ok,
                    egress_blocked=True,
                    agent_sandbox_id=agent_sbx_id,
                    verifier_sandbox_id=ver_sbx_id,
                    wall_sec=round(time.perf_counter() - t0, 4),
                    diagnostic=_summarize_verifier_output(combined_out),
                )
            finally:
                self._delete_sandbox_safely(sbx_v)


def generate_blind_valid_alternative(
    bundle_dir: Path,
    *,
    llm_client: RouterLLMClient,
    sandbox_backend: SandboxBackend | None = None,
    author_model: str = DEFAULT_AUTHOR_MODEL,
    alt_model: str = DEFAULT_REVIEWER_MODEL,
    fallback_alt_model: str | None = DEFAULT_REVIEWER_FALLBACK,
    max_probe_repairs: int = 1,
    trajectory: TrajectoryLogger | None = None,
) -> tuple[Path, ControlTrialReceipt | None]:
    """Generate `probes/valid_alternative.sh` via a blind cross-family model seeing ONLY `instruction.md` + `/workspace/`.

    Never exposes `solution/` or `tests/`. When `sandbox_backend` is provided, immediately tests
    the generated probe and permits bounded probe-only syntax/implementation repair.
    """
    ensure_distinct_model_families(author_model, alt_model)
    if fallback_alt_model:
        ensure_distinct_model_families(author_model, fallback_alt_model)

    bundle_dir = bundle_dir.resolve()
    instruction = (bundle_dir / "instruction.md").read_text(encoding="utf-8")
    ws_manifest, ws_snippets = _blind_workspace_evidence(
        resolve_bundle_workspace_dir(bundle_dir),
        instruction=instruction,
    )

    sys_prompt = (
        "You are an independent engineer solving an offline workspace task from its specification alone.\n"
        "CRITICAL BLINDNESS RULE: You have NO access to any reference solution or hidden tests.\n"
        "Write a standalone, self-contained shell script `probes/valid_alternative.sh` that solves the task "
        "cleanly inside `/workspace` offline.\n"
        "- For spreadsheet/workbook deliverables, write genuine dynamic Excel formulas compatible with headless "
        "LibreOffice Calc (never hardcode computed numbers, and avoid non-CSE array expressions inside SUMPRODUCT "
        "such as `MAX(0, range)` or `ROUNDUP(range, 0)` that produce `#VALUE!`).\n"
        "- NEVER reference `/solution` or `/tests`.\n"
        "- Emit ONLY:\n"
        "<<<FILE: probes/valid_alternative.sh>>>\n"
        "#!/bin/bash\nset -euo pipefail\n...\n"
        "<<<END_FILE>>>"
    )
    user_prompt = (
        f"Task ID: `{bundle_dir.name}`\n\n"
        f"## instruction.md\n```markdown\n{instruction[:12000]}\n```\n\n"
        f"## /workspace/ File Manifest\n"
        + "\n".join(f"- {m}" for m in ws_manifest[:120])
        + (
            "\n\n## /workspace/ Files & Structured Previews\n" + "\n\n".join(ws_snippets)
            if ws_snippets
            else ""
        )
        + "\n\nEmit `probes/valid_alternative.sh` now."
    )

    alt_path = bundle_dir / "probes" / "valid_alternative.sh"
    alt_path.parent.mkdir(parents=True, exist_ok=True)
    models = [alt_model, *([fallback_alt_model] if fallback_alt_model else [])]

    last_receipt: ControlTrialReceipt | None = None
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]

    for attempt in range(0, max_probe_repairs + 1):
        blocks: dict[str, str] | None = None
        last_exc: Exception | None = None
        for idx, mdl in enumerate(models):
            try:
                blocks = llm_client.complete_file_blocks(
                    model=mdl,
                    messages=messages,
                    max_tokens=16384,
                    temperature=0.15 if attempt == 0 else 0.05,
                    extra_body={"reasoning_effort": "low"},
                    trajectory=trajectory,
                    stage_label=f"blind_valid_alt_r{attempt}",
                    # A cut-off model hands over to the next one instead of trying again.
                    retry_truncated=idx == len(models) - 1,
                )
                break
            except Exception as exc:
                last_exc = exc
                continue
        if blocks is None:
            assert last_exc is not None
            raise last_exc

        if "probes/valid_alternative.sh" not in blocks:
            raise ValueError(
                f"Blind valid_alternative response omitted `probes/valid_alternative.sh` (got {sorted(blocks)})"
            )
        script_body = blocks["probes/valid_alternative.sh"]
        alt_path.write_text(script_body, encoding="utf-8")
        alt_path.chmod(0o755)

        if sandbox_backend is None:
            return alt_path, None

        last_receipt = sandbox_backend.run_separate_verifier_trial(
            bundle_dir,
            control_name="valid_alt_probe",
            agent_script_path=alt_path,
            expected_reward=1,
        )
        if trajectory is not None:
            trajectory.log("blind_valid_alt_trial", last_receipt.model_dump())
        if last_receipt.passed or attempt >= max_probe_repairs:
            return alt_path, last_receipt

        # Probe-only repair: show execution failure diagnostic (never hidden test source or solution)
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
            {
                "role": "user",
                "content": (
                    f"Your `probes/valid_alternative.sh` failed verification (actual_reward={last_receipt.actual_reward}).\n"
                    f"Diagnostic:\n{last_receipt.diagnostic[:2400]}\n\n"
                    "Repair ONLY `probes/valid_alternative.sh` so it faithfully satisfies `instruction.md` and `/workspace/` "
                    "(including dynamic recalculation under input changes for workbooks). Emit ONLY `<<<FILE: probes/valid_alternative.sh>>>`.\n\n"
                    f"CURRENT PROBE:\n```bash\n{script_body[:8000]}\n```"
                ),
            },
        ]

    return alt_path, last_receipt


def run_five_control_gate(
    bundle_dir: Path,
    *,
    sandbox_backend: SandboxBackend,
    llm_client: RouterLLMClient | None = None,
    author_model: str = DEFAULT_AUTHOR_MODEL,
    reviewer_model: str = DEFAULT_REVIEWER_MODEL,
    fallback_reviewer_model: str | None = DEFAULT_REVIEWER_FALLBACK,
    screener: HoldoutScreener | None = None,
    min_instruction_words: int = 80,
    max_instruction_words: int = 180,
    trajectory: TrajectoryLogger | None = None,
    cached_parity_verdict: ParityVerdict | None = None,
    cached_spec_test_sha256: str | None = None,
    execution_before_parity: bool = False,
    require_noop_passing_baseline: bool = False,
) -> GateReceipt:
    """Run static hygiene, blind cross-family parity judge, and all 5 separate-verifier controls."""
    bundle_dir = bundle_dir.resolve()
    static_issues, holdout_res, part_report, pinned_img = run_static_hygiene_checks(
        bundle_dir,
        screener=screener,
        min_instruction_words=min_instruction_words,
        max_instruction_words=max_instruction_words,
    )

    known_wrong_sh = bundle_dir / "probes" / "known_wrong.sh"
    valid_alt_sh = bundle_dir / "probes" / "valid_alternative.sh"
    if not known_wrong_sh.is_file():
        static_issues.append(
            "Missing required behavioral counterexample probe: probes/known_wrong.sh"
        )
    if not valid_alt_sh.is_file():
        static_issues.append(
            "Missing required alternative-implementation probe: probes/valid_alternative.sh"
        )

    bundle_sha = compute_bundle_sha256(bundle_dir)
    spec_test_sha = compute_spec_test_sha256(bundle_dir)
    ws_dir_resolved = resolve_bundle_workspace_dir(bundle_dir)
    ws_manifest_sha = compute_workspace_manifest_sha256(ws_dir_resolved)
    ws_tree_sha, _ = canonical_tree_inventory(
        ws_dir_resolved, exclude_names=frozenset({"Dockerfile"})
    )
    tests_tree_sha, _ = canonical_tree_inventory(bundle_dir / "tests")
    if static_issues:
        return GateReceipt(
            task_id=bundle_dir.name,
            bundle_sha256=bundle_sha,
            spec_test_sha256=spec_test_sha,
            workspace_manifest_sha256=ws_manifest_sha,
            workspace_tree_sha256=ws_tree_sha,
            tests_tree_sha256=tests_tree_sha,
            docker_image=pinned_img,
            all_controls_passed=False,
            failure_stage="static_hygiene_or_partition",
            failure_reason="; ".join(static_issues),
            static_issues=static_issues,
            holdout_screen=holdout_res,
            partition_report=part_report,
        )

    def _run_parity() -> ParityVerdict | None:
        if llm_client is None:
            return None
        if (
            cached_parity_verdict is not None
            and cached_parity_verdict.passed
            and cached_spec_test_sha256 == spec_test_sha
        ):
            return cached_parity_verdict
        return run_blind_parity_judge(
            bundle_dir,
            llm_client=llm_client,
            author_model=author_model,
            reviewer_model=reviewer_model,
            fallback_reviewer_model=fallback_reviewer_model,
            trajectory=trajectory,
        )

    parity: ParityVerdict | None = None
    if not execution_before_parity:
        parity = _run_parity()
        if parity is not None and not parity.passed:
            return GateReceipt(
                task_id=bundle_dir.name,
                bundle_sha256=bundle_sha,
                spec_test_sha256=spec_test_sha,
                workspace_manifest_sha256=ws_manifest_sha,
                workspace_tree_sha256=ws_tree_sha,
                tests_tree_sha256=tests_tree_sha,
                docker_image=pinned_img,
                all_controls_passed=False,
                failure_stage="blind_parity_judge",
                failure_reason=json.dumps(
                    {
                        "fn_issues": parity.fn_issues,
                        "fp_issues": parity.fp_issues,
                        "brittle_assertions": parity.brittle_assertions,
                        "summary": parity.summary,
                    }
                ),
                holdout_screen=holdout_res,
                partition_report=part_report,
                parity_verdict=parity,
            )

    control_specs: list[tuple[str, Path | None, int]] = [
        ("noop", None, 0),
        ("oracle", bundle_dir / "solution" / "solve.sh", 1),
        ("replay", bundle_dir / "solution" / "solve.sh", 1),
        ("known_wrong_probe", known_wrong_sh, 0),
        ("valid_alt_probe", valid_alt_sh, 1),
    ]

    controls: dict[str, ControlTrialReceipt] = {}
    for ctrl_name, script_p, exp_rew in control_specs:
        receipt = sandbox_backend.run_separate_verifier_trial(
            bundle_dir,
            control_name=ctrl_name,
            agent_script_path=script_p,
            expected_reward=exp_rew,
        )
        if (
            ctrl_name == "noop"
            and require_noop_passing_baseline
            and receipt.passed
            and not (receipt.executed_tests > receipt.failed_tests >= 1)
        ):
            receipt = receipt.model_copy(
                update={
                    "passed": False,
                    "diagnostic": (
                        "No-Op baseline capability check failed: require executed_tests > failed_tests >= 1 "
                        f"(got executed={receipt.executed_tests}, failed={receipt.failed_tests}).\n"
                        + receipt.diagnostic
                    ),
                }
            )
        controls[ctrl_name] = receipt
        if trajectory is not None:
            trajectory.log("sandbox_control", receipt.model_dump())
        if not receipt.passed:
            return GateReceipt(
                task_id=bundle_dir.name,
                bundle_sha256=bundle_sha,
                spec_test_sha256=spec_test_sha,
                workspace_manifest_sha256=ws_manifest_sha,
                workspace_tree_sha256=ws_tree_sha,
                tests_tree_sha256=tests_tree_sha,
                docker_image=pinned_img,
                all_controls_passed=False,
                failure_stage=f"ctrl_{ctrl_name}",
                failure_reason=(
                    f"{ctrl_name} expected reward={exp_rew}, got actual_reward={receipt.actual_reward}, "
                    f"executed_tests={receipt.executed_tests}, failed_tests={receipt.failed_tests}, "
                    f"behavioral_ok={receipt.behavioral_failure_verified}\n"
                    f"{receipt.diagnostic[:3600]}"
                ),
                holdout_screen=holdout_res,
                partition_report=part_report,
                parity_verdict=parity,
                controls=controls,
            )

    if execution_before_parity:
        parity = _run_parity()
        if parity is not None and not parity.passed:
            return GateReceipt(
                task_id=bundle_dir.name,
                bundle_sha256=bundle_sha,
                spec_test_sha256=spec_test_sha,
                workspace_manifest_sha256=ws_manifest_sha,
                workspace_tree_sha256=ws_tree_sha,
                tests_tree_sha256=tests_tree_sha,
                docker_image=pinned_img,
                all_controls_passed=False,
                failure_stage="blind_parity_judge",
                failure_reason=json.dumps(
                    {
                        "fn_issues": parity.fn_issues,
                        "fp_issues": parity.fp_issues,
                        "brittle_assertions": parity.brittle_assertions,
                        "summary": parity.summary,
                    }
                ),
                holdout_screen=holdout_res,
                partition_report=part_report,
                parity_verdict=parity,
                controls=controls,
            )

    return GateReceipt(
        task_id=bundle_dir.name,
        bundle_sha256=bundle_sha,
        spec_test_sha256=spec_test_sha,
        workspace_manifest_sha256=ws_manifest_sha,
        workspace_tree_sha256=ws_tree_sha,
        tests_tree_sha256=tests_tree_sha,
        docker_image=pinned_img,
        all_controls_passed=True,
        holdout_screen=holdout_res,
        partition_report=part_report,
        parity_verdict=parity,
        controls=controls,
    )
