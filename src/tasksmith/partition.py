"""Information Partition Rule checker (`instruction.md` U `/workspace/` vs `tests/`).

Enforces:
1. Concise colleague-handoff length (`min_words=80 .. max_words=180` by default).
2. Zero solution-leak markers (`# BUG`, `# TODO: fix`, `Hint:`, etc.).
3. Omission of internal workspace source paths (`pkg/submod.py`) and multi-hop call chains
   (`foo() -> bar() -> baz()`) from `instruction.md` when those files are discoverable in `/workspace/`.
4. Zero undocumented test literals: key filenames, CLI flags, and JSON dict keys asserted in
   `tests/` must appear in `instruction.md` U `/workspace/`.
"""

from __future__ import annotations

import ast
import contextlib
import re
from pathlib import Path

from tasksmith.inspectors import INSPECTABLE_BINARY_SUFFIXES, inspect_artifact
from tasksmith.models import InformationPartitionReport

_CALL_CHAIN_RE = re.compile(
    r"\b[A-Za-z_]\w*\s*(?:\(\))?\s*->\s*[A-Za-z_]\w*\s*(?:\(\))?\s*->\s*[A-Za-z_]\w*"
)
_HINT_RE = re.compile(
    r"(?im)(?:^\s*#\s*(?:BUG|FIXME|SOLUTION)\b|\bHINT\s*:|\bTODO\s*:\s*fix\b"
    r"|\bNo-Op\b|\bknown_wrong\b|\bvalid_alternative\b|\bhidden verifier\b|\b5-control\b)"
)
_CONTEXT_RECIPE_RE = re.compile(
    r"(?im)(?:^\s*(?:#+\s*)?(?:algorithm\s+for\b|root\s+cause\s+hint\s*:|implementation\s+steps\s*:|step-by-step\s+recipe\s*:))"
)
_CLI_FLAG_RE = re.compile(r"^--[a-z0-9][a-z0-9-]{2,}$")
_OUTPUT_PATH_RE = re.compile(r"^/(?:workspace|app|results|var|etc|opt)/[A-Za-z0-9_./-]+$")

# Verifier-internal executables whose CLI flags (e.g. LibreOffice `--headless --convert-to --outdir`)
# are test-harness mechanics rather than learner-facing CLI contracts.
_VERIFIER_TOOL_BINARIES = frozenset(
    {
        "libreoffice",
        "soffice",
        "iverilog",
        "vvp",
        "pytest",
        "git",
        "arvo",
        "gcc",
        "g++",
        "clang",
        "clang++",
        "rustc",
        "cargo",
        "go",
        "node",
        "npm",
        "npx",
        "sqlite3",
        "duckdb",
        "openssl",
        "tar",
        "diff",
        "patch",
        "make",
        "cmake",
    }
)
_VERIFIER_HARNESS_FLAGS = frozenset(
    {
        "--headless",
        "--convert-to",
        "--outdir",
        "--norestore",
        "--nolockcheck",
        "--nofirststartwizard",
        "--no-same-owner",
    }
)
_BARE_ENTRYPOINT_NAMES = frozenset(
    {
        "__init__.py",
        "__main__.py",
        "cli.py",
        "apps.py",
        "app.py",
        "main.py",
        "service.py",
        "solver.py",
        "setup.py",
    }
)

# Common boilerplate literals in pytest / runner harnesses that are NOT task-specific hidden contracts
_IGNORED_TEST_LITERALS = {
    "/workspace",
    "/workspace/outputs",
    "/tests",
    "/tests/test_outputs.py",
    "/logs/verifier",
    "/logs/verifier/reward.txt",
    "/logs/verifier/junit.xml",
    "/logs/verifier/metrics.json",
    "/logs/verifier/ctrf.json",
    "/logs/verifier/details.json",
    "--tb=short",
    "--junitxml",
    "--ctrf",
}


def count_words(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def _collect_workspace_inventory(workspace_dir: Path) -> tuple[list[str], str]:
    """Return relative file paths in `/workspace/` and concatenated text of readable and inspectable files."""
    if not workspace_dir.is_dir():
        return [], ""
    rel_paths: list[str] = []
    chunks: list[str] = []
    for p in sorted(workspace_dir.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        rel = p.relative_to(workspace_dir).as_posix()
        rel_paths.append(rel)
        suf = p.suffix.lower()
        if suf in INSPECTABLE_BINARY_SUFFIXES:
            preview = inspect_artifact(p, max_chars=8000)
            if preview:
                chunks.append(preview)
            continue
        if suf in {".pyc", ".png", ".jpg", ".pdf", ".whl", ".gz", ".tar", ".zip"}:
            continue
        if p.stat().st_size <= 256_000:
            with contextlib.suppress(OSError):
                chunks.append(p.read_text(encoding="utf-8", errors="ignore"))
    return rel_paths, "\n".join(rel_paths) + "\n" + "\n".join(chunks)


def _tool_var_bindings(tree: ast.AST) -> set[str]:
    """Identify local variable names bound to verifier-internal helper binaries (e.g. `lo = shutil.which('libreoffice')`)."""
    bound: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        val_consts = [
            Path(sub.value).name.lower()
            for sub in ast.walk(node.value)
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and sub.value.strip()
        ]
        if any(c in _VERIFIER_TOOL_BINARIES for c in val_consts):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    bound.add(tgt.id)
    return bound


def _ignored_verifier_tool_flag_nodes(tree: ast.AST) -> set[int]:
    """Return AST node ids of `--flag` strings passed to internal verifier tools (not learner CLIs)."""
    tool_vars = _tool_var_bindings(tree)
    ignored: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.List, ast.Tuple)) and node.elts:
            first = node.elts[0]
            is_verifier_tool = False
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                bin_name = Path(first.value.strip()).name.lower()
                if bin_name in _VERIFIER_TOOL_BINARIES:
                    is_verifier_tool = True
            elif isinstance(first, ast.Name) and first.id in tool_vars:
                is_verifier_tool = True
            if is_verifier_tool:
                for elt in node.elts[1:]:
                    if (
                        isinstance(elt, ast.Constant)
                        and isinstance(elt.value, str)
                        and _CLI_FLAG_RE.match(elt.value.strip())
                    ):
                        ignored.add(id(elt))
    return ignored


def _extract_contract_literals_from_pytest(py_source: str) -> set[str]:
    """Extract candidate CLI flags and explicit output file paths asserted in a pytest module."""
    try:
        tree = ast.parse(py_source)
    except SyntaxError:
        return set()

    ignored_nodes = _ignored_verifier_tool_flag_nodes(tree)
    candidates: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in ignored_nodes:
                continue
            val = node.value.strip()
            if val in _IGNORED_TEST_LITERALS or val in _VERIFIER_HARNESS_FLAGS:
                continue
            if _CLI_FLAG_RE.match(val) or (_OUTPUT_PATH_RE.match(val) and "." in Path(val).name):
                candidates.add(val)
    return candidates


def audit_information_partition(
    instruction: str,
    workspace_dir: Path,
    tests_dir: Path | None = None,
    *,
    min_words: int = 80,
    max_words: int = 180,
    check_internal_paths: bool = True,
) -> InformationPartitionReport:
    """Audit `instruction.md`, `/workspace/`, and `tests/` against the Information Partition Rule."""
    wc = count_words(instruction)
    issues: list[str] = []
    if wc < min_words:
        issues.append(
            f"instruction.md too short ({wc} words < {min_words}); provide clear handoff context"
        )
    if wc > max_words:
        issues.append(
            f"instruction.md too verbose ({wc} words > {max_words}); relocate raw logs/schemas into /workspace/"
        )

    ws_files, ws_corpus = _collect_workspace_inventory(workspace_dir)

    # Check internal source module path leakage in instruction.md (e.g., `sqlparse/keywords.py` or `pkg/sub/foo.py`)
    # Note: top-level deliverable/input dirs (`/workspace/inputs/apps.py`, `/workspace/outputs/...`, CLI scripts) are allowed.
    leaked_paths: list[str] = []
    if check_internal_paths:
        for rel in ws_files:
            if not rel.endswith((".py", ".go", ".rs", ".ts", ".js")):
                continue
            if rel.startswith(("inputs/", "context/", "bin/", "scripts/")):
                continue
            # Internal package implementation file (has directory nesting like `pkg/mod.py` or `source/pkg/mod.py`)
            cleaned = rel.removeprefix("source/")
            bname = Path(cleaned).name
            if "/" in cleaned and bname not in _BARE_ENTRYPOINT_NAMES:
                if cleaned in instruction:
                    leaked_paths.append(cleaned)
                elif re.search(
                    rf"(?<![A-Za-z0-9_/.-]){re.escape(bname)}(?![A-Za-z0-9_.-])",
                    instruction,
                ):
                    leaked_paths.append(bname)

    if leaked_paths:
        issues.append(
            f"instruction.md leaks internal implementation file paths discoverable in /workspace/: {leaked_paths}"
        )

    leaked_chains = [m.group(0) for m in _CALL_CHAIN_RE.finditer(instruction or "")]
    if leaked_chains:
        issues.append(f"instruction.md leaks internal call chains: {leaked_chains}")

    hints = [m.group(0).strip() for m in _HINT_RE.finditer(instruction or "")]
    if hints:
        issues.append(f"instruction.md contains solution/hint markers: {hints}")

    # Enforce I/O-Only Context Rule on `/workspace/context/*`: reject hint markers and step-by-step recipes.
    context_dir = workspace_dir / "context"
    if context_dir.is_dir():
        for ctx_p in sorted(context_dir.rglob("*")):
            if (
                not ctx_p.is_file()
                or "__pycache__" in ctx_p.parts
                or ctx_p.stat().st_size > 256_000
            ):
                continue
            with contextlib.suppress(OSError):
                ctx_txt = ctx_p.read_text(encoding="utf-8", errors="ignore")
                rel_ctx = ctx_p.relative_to(workspace_dir).as_posix()
                ctx_hints = [m.group(0).strip() for m in _HINT_RE.finditer(ctx_txt)]
                ctx_recipes = [m.group(0).strip() for m in _CONTEXT_RECIPE_RE.finditer(ctx_txt)]
                for marker in [*ctx_hints, *ctx_recipes]:
                    hints.append(f"{rel_ctx}:{marker}")
                if ctx_hints or ctx_recipes:
                    issues.append(
                        f"/workspace/{rel_ctx} violates I/O-only context rule (hints/recipes): {ctx_hints + ctx_recipes}"
                    )

    undocumented: list[str] = []
    if tests_dir is not None and tests_dir.is_dir():
        import json

        observable_universe = (instruction or "") + "\n" + ws_corpus
        observable_low = observable_universe.lower()
        test_files_to_audit: list[Path] = []
        test_py = tests_dir / "test_outputs.py"
        if test_py.is_file():
            test_files_to_audit.append(test_py)
        else:
            contract_p = tests_dir / "contract.json"
            if contract_p.is_file():
                with contextlib.suppress(OSError, json.JSONDecodeError):
                    con = json.loads(contract_p.read_text(encoding="utf-8"))
                    if isinstance(con, dict):
                        seen_tf: set[Path] = set()
                        for sel in con.get("test_paths") or []:
                            if not isinstance(sel, str):
                                continue
                            rel_t = Path(sel.split("::", 1)[0])
                            if rel_t.is_absolute() or ".." in rel_t.parts or rel_t.suffix != ".py":
                                continue
                            cand = tests_dir / "source" / rel_t
                            if cand.is_file() and cand not in seen_tf:
                                seen_tf.add(cand)
                                test_files_to_audit.append(cand)

        all_lits: set[str] = set()
        for tf in test_files_to_audit:
            all_lits.update(
                _extract_contract_literals_from_pytest(
                    tf.read_text(encoding="utf-8", errors="ignore")
                )
            )
        for lit in sorted(all_lits):
            # Check full literal or its basename (e.g. `report.json` for `/workspace/report.json`)
            bname = Path(lit).name.lower()
            if lit.lower() not in observable_low and (
                not lit.startswith("/") or bname not in observable_low
            ):
                undocumented.append(lit)
        if undocumented:
            issues.append(
                f"tests assert literals absent from instruction.md U /workspace/: {undocumented}"
            )

    return InformationPartitionReport(
        passed=len(issues) == 0,
        word_count=wc,
        min_words=min_words,
        max_words=max_words,
        leaked_internal_paths=leaked_paths,
        leaked_call_chains=leaked_chains,
        hint_markers=hints,
        undocumented_test_literals=undocumented,
        issues=issues,
    )
