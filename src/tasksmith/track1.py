"""Track 1 Operator Engine: Real-Artifact Backtracking (`context_relocation`, `subgraph_ablation`).

Key Invariant:
  Reference implementation code in `solution/` ALWAYS comes verbatim from the untouched real human
  repository head (`tests/source/` or reconstructed head tree). LLM authoring/repair NEVER alters
  the human reference code.
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import json
import re
import shutil
import tempfile
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tasksmith.gate import (
    SandboxBackend,
    generate_blind_valid_alternative,
    run_five_control_gate,
    scrub_git_and_normalize_mtimes,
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
    EvolutionEffort,
    GateReceipt,
    ParityVerdict,
    RolloutAttempt,
)
from tasksmith.operator_loader import format_contrastive_examples, load_operator_pack
from tasksmith.qualify import run_qwen4_anti_triviality_screen
from tasksmith.seed import HoldoutScreener

_POLYGLOT_SOURCE_SUFFIXES = frozenset(
    {".py", ".go", ".rs", ".ts", ".tsx", ".js", ".jsx", ".c", ".cc", ".cpp", ".h", ".hpp", ".java"}
)
_POLYGLOT_IDENT_RE = re.compile(
    r"\b(?:func|fn|def|function|class|struct|interface)\s+([A-Za-z_][A-Za-z0-9_]{2,})"
)


def discover_polyglot_coupled_files(
    defective_ws: Path,
    head_ws: Path,
    *,
    source_subdirs: Sequence[str] = (),
    max_coupled: int = 6,
) -> dict[str, Any]:
    """Language-agnostic diff-hunk and symbol-reference discovery for Go/Rust/JS/TS/C/C++/Java/Python repos."""
    roots = [head_ws / sr for sr in source_subdirs if (head_ws / sr).is_dir()] or [head_ws]
    changed_files: list[str] = []
    anchor_idents: set[str] = set()
    all_files: dict[str, str] = {}

    for root in roots:
        for path in sorted(root.rglob("*")):
            if (
                not path.is_file()
                or path.suffix.lower() not in _POLYGLOT_SOURCE_SUFFIXES
                or "__pycache__" in path.parts
                or ".git" in path.parts
                or "node_modules" in path.parts
                or path.stat().st_size > 128_000
            ):
                continue
            rel = path.relative_to(head_ws).as_posix()
            head_txt = path.read_text(encoding="utf-8", errors="ignore")
            all_files[rel] = head_txt
            def_p = defective_ws / rel
            def_txt = def_p.read_text(encoding="utf-8", errors="ignore") if def_p.is_file() else ""
            if def_txt != head_txt:
                changed_files.append(rel)
                for m in _POLYGLOT_IDENT_RE.finditer(head_txt):
                    anchor_idents.add(m.group(1))

    scored: list[tuple[int, str]] = []
    changed_set = set(changed_files)
    for rel, txt in all_files.items():
        if rel in changed_set:
            continue
        hits = sum(1 for ident in anchor_idents if re.search(rf"\b{re.escape(ident)}\b", txt))
        if hits > 0:
            scored.append((hits, rel))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return {
        "changed_files": sorted(changed_set),
        "anchor_identifiers": sorted(anchor_idents)[:40],
        "coupled_files": [rel for _, rel in scored[:max_coupled]],
    }


@dataclass(frozen=True)
class PythonSymbolInfo:
    rel_path: str
    qualname: str
    func_name: str
    class_name: str | None
    lineno: int
    end_lineno: int
    body_start_lineno: int
    calls: tuple[str, ...]
    line_count: int


def _extract_calls(node: ast.AST) -> tuple[str, ...]:
    called: list[str] = []
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            fn = child.func
            if isinstance(fn, ast.Name):
                called.append(fn.id)
            elif isinstance(fn, ast.Attribute):
                called.append(fn.attr)
    return tuple(dict.fromkeys(called))


def _first_stmt_after_docstring(body: list[ast.stmt]) -> int:
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
        and len(body) > 1
    ):
        return body[1].lineno
    return body[0].lineno


def index_python_symbols(
    tree_root: Path, source_subdirs: Sequence[str] | None = None
) -> list[PythonSymbolInfo]:
    """Parse Python files in `tree_root` and index top-level functions and class methods."""
    symbols: list[PythonSymbolInfo] = []
    py_files: list[Path] = []
    if source_subdirs:
        for sub in source_subdirs:
            sp = tree_root / sub
            if sp.is_dir():
                py_files.extend(sorted(sp.rglob("*.py")))
            elif sp.is_file() and sp.suffix == ".py":
                py_files.append(sp)
    else:
        py_files = [
            p
            for p in sorted(tree_root.rglob("*.py"))
            if "tests" not in p.parts
            and "docs" not in p.parts
            and "benchmarks" not in p.parts
            and "__pycache__" not in p.parts
        ]

    for py_file in py_files:
        rel = py_file.relative_to(tree_root).as_posix()
        try:
            source = py_file.read_text(encoding="utf-8")
            mod = ast.parse(source)
        except (OSError, UnicodeDecodeError, SyntaxError):
            continue

        for node in mod.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.end_lineno:
                if node.name.startswith("__") and node.name.endswith("__"):
                    continue
                b_start = _first_stmt_after_docstring(node.body)
                symbols.append(
                    PythonSymbolInfo(
                        rel_path=rel,
                        qualname=node.name,
                        func_name=node.name,
                        class_name=None,
                        lineno=node.lineno,
                        end_lineno=node.end_lineno,
                        body_start_lineno=b_start,
                        calls=_extract_calls(node),
                        line_count=node.end_lineno - node.lineno + 1,
                    )
                )
            elif isinstance(node, ast.ClassDef):
                for item in node.body:
                    if (
                        isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and item.end_lineno
                    ):
                        if item.name in {"__repr__", "__str__", "__hash__"}:
                            continue
                        # Skip property/Init trivial 1-liners
                        if item.name == "__init__" and (item.end_lineno - item.lineno) < 6:
                            continue
                        b_start = _first_stmt_after_docstring(item.body)
                        symbols.append(
                            PythonSymbolInfo(
                                rel_path=rel,
                                qualname=f"{node.name}.{item.name}",
                                func_name=item.name,
                                class_name=node.name,
                                lineno=item.lineno,
                                end_lineno=item.end_lineno,
                                body_start_lineno=b_start,
                                calls=_extract_calls(item),
                                line_count=item.end_lineno - item.lineno + 1,
                            )
                        )
    return symbols


def find_changed_files_and_lines(
    defective_root: Path, head_root: Path, rel_paths: Sequence[str]
) -> dict[str, set[int]]:
    """Return `{rel_path: set_of_changed_1based_head_linenos}` between defective workspace and untouched head."""
    changed: dict[str, set[int]] = {}
    for rel in rel_paths:
        hp = head_root / rel
        dp = defective_root / rel
        if not hp.is_file():
            continue
        h_lines = hp.read_text(encoding="utf-8", errors="ignore").splitlines()
        d_lines = (
            dp.read_text(encoding="utf-8", errors="ignore").splitlines() if dp.is_file() else []
        )
        if h_lines == d_lines:
            continue
        sm = difflib.SequenceMatcher(None, d_lines, h_lines)
        lines_touched: set[int] = set()
        for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
            if tag != "equal":
                for ln in range(max(1, j1 + 1), max(j1 + 2, j2 + 1)):
                    lines_touched.add(ln)
        if lines_touched:
            changed[rel] = lines_touched
    return changed


def discover_coupled_subgraph(
    defective_root: Path,
    head_root: Path,
    *,
    source_subdirs: Sequence[str] | None = None,
    target_extra_symbols: int = 2,
) -> tuple[list[PythonSymbolInfo], list[PythonSymbolInfo], list[str]]:
    """Identify anchor PR symbols and select coupled Rung 2/3 caller/callee symbols in `head_root`.

    Returns `(anchor_symbols, extra_coupled_symbols, changed_files_without_func_symbol)`.
    """
    all_symbols = index_python_symbols(head_root, source_subdirs=source_subdirs)
    candidate_files = sorted(
        {s.rel_path for s in all_symbols}
        | {
            p.relative_to(head_root).as_posix()
            for sub in (source_subdirs or ())
            if (head_root / sub).is_dir()
            for p in (head_root / sub).rglob("*.py")
        }
    )
    changed_map = find_changed_files_and_lines(defective_root, head_root, candidate_files)

    anchors: list[PythonSymbolInfo] = []
    module_level_changed_files: list[str] = []
    for rel, ln_set in changed_map.items():
        matched_in_file = False
        for sym in all_symbols:
            if sym.rel_path == rel and any(sym.lineno <= ln <= sym.end_lineno for ln in ln_set):
                anchors.append(sym)
                matched_in_file = True
        if not matched_in_file:
            module_level_changed_files.append(rel)

    anchor_keys = {(s.rel_path, s.qualname) for s in anchors}
    anchor_names = {s.func_name for s in anchors}
    anchor_callees = {c for s in anchors for c in s.calls}
    anchor_files = {s.rel_path for s in anchors} | set(module_level_changed_files)

    # Also extract identifiers modified in module-level diffs (e.g., regex tables like SQL_REGEX in keywords.py!)
    module_tokens: set[str] = set()
    for rel in module_level_changed_files:
        h_txt = (head_root / rel).read_text(encoding="utf-8", errors="ignore")
        d_txt = (
            (defective_root / rel).read_text(encoding="utf-8", errors="ignore")
            if (defective_root / rel).is_file()
            else ""
        )
        for ln in difflib.unified_diff(d_txt.splitlines(), h_txt.splitlines(), n=2):
            if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---")):
                for tok in ast_like_identifiers(ln):
                    module_tokens.add(tok)

    # Build set of functions called at module top-level (import time) so ablating never crashes conftest import!
    module_import_time_calls: set[str] = set()
    for rel_f in {s.rel_path for s in all_symbols}:
        try:
            mod_ast = ast.parse((head_root / rel_f).read_text(encoding="utf-8", errors="ignore"))
            for stmt in mod_ast.body:
                if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    module_import_time_calls.update(_extract_calls(stmt))
                elif isinstance(stmt, ast.ClassDef):
                    for dec in stmt.decorator_list:
                        module_import_time_calls.update(_extract_calls(dec))
        except Exception:
            pass

    scored_extras: list[tuple[float, PythonSymbolInfo]] = []
    for sym in all_symbols:
        if (sym.rel_path, sym.qualname) in anchor_keys:
            continue
        if sym.func_name in module_import_time_calls or sym.func_name.startswith("_compile"):
            continue
        if sym.line_count < 5 or sym.line_count > 90:
            continue
        if sym.func_name.startswith("__") and sym.func_name != "__call__":
            continue

        score = 0.0
        # Direct call coupling (caller or callee of anchor)
        if sym.func_name in anchor_callees:
            score += 5.0
        if any(c in anchor_names for c in sym.calls):
            score += 6.0
        # References module-level constant/symbol from a module-level PR diff
        if module_tokens:
            sym_src = "\n".join(
                (head_root / sym.rel_path)
                .read_text(encoding="utf-8", errors="ignore")
                .splitlines()[sym.lineno - 1 : sym.end_lineno]
            )
            overlap_toks = sum(1 for t in module_tokens if len(t) >= 4 and t in sym_src)
            if overlap_toks:
                score += 4.0 + min(3.0, overlap_toks * 0.5)
        if score == 0:
            continue
        # Multi-file Rung 3 bonus when coupled across sibling modules
        if score > 0 and sym.rel_path not in anchor_files:
            score += 2.5
        elif sym.rel_path in anchor_files:
            score += 1.5

        # Prefer clean medium-sized behavioral functions (8..45 lines)
        if 8 <= sym.line_count <= 45:
            score += 1.0

        if score > 0:
            scored_extras.append((score, sym))

    scored_extras.sort(key=lambda x: (-x[0], x[1].rel_path, x[1].lineno))

    # Pick diverse coupled symbols (preferring Rung 3 cross-file + Rung 2 caller/callee)
    picked: list[PythonSymbolInfo] = []
    for _sc, sym in scored_extras:
        if len(picked) >= target_extra_symbols:
            break
        picked.append(sym)

    return anchors, picked, module_level_changed_files


def ast_like_identifiers(line: str) -> list[str]:
    import re

    return re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{3,}\b", line)


def ablate_symbols_in_file(source_text: str, symbols_in_file: Sequence[PythonSymbolInfo]) -> str:
    """Replace the executable bodies of `symbols_in_file` with `raise NotImplementedError(...)` preserving docstrings & signatures.

    Resolves exact line boundaries against `source_text`'s own AST by `(class_name, func_name)` so line shifts
    between `defective_ws` and `head_ws` never slice mid-expression.
    """
    if not symbols_in_file:
        return source_text
    target_keys = {(s.class_name, s.func_name): s.qualname for s in symbols_in_file}
    mod = ast.parse(source_text)
    spans: list[tuple[int, int, str]] = []
    for node in mod.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.end_lineno:
            qname = target_keys.get((None, node.name))
            if qname is not None:
                spans.append((_first_stmt_after_docstring(node.body), node.end_lineno, qname))
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.end_lineno:
                    qname = target_keys.get((node.name, item.name))
                    if qname is not None:
                        spans.append(
                            (_first_stmt_after_docstring(item.body), item.end_lineno, qname)
                        )

    if not spans:
        return source_text

    lines = source_text.splitlines(keepends=True)
    for b_start, b_end, qname in sorted(spans, key=lambda x: x[0], reverse=True):
        start_idx = b_start - 1
        if start_idx < 0 or start_idx >= len(lines) or b_end > len(lines):
            continue
        first_body_line = lines[start_idx]
        indent = (
            first_body_line[: len(first_body_line) - len(first_body_line.lstrip(" \t"))] or "    "
        )
        lines[start_idx:b_end] = [
            f'{indent}raise NotImplementedError("Subgraph reconstruction required: {qname}")\n'
        ]
    updated = "".join(lines)
    ast.parse(updated)
    return updated


def materialize_parent_trees(parent_dir: Path) -> tuple[Path, Path, list[str], dict[str, Any]]:
    """Locate `(defective_workspace_root, untouched_head_root, source_roots, toml_data)` for a Track 1 Harbor bundle."""
    toml_data = tomllib.loads((parent_dir / "task.toml").read_text(encoding="utf-8"))
    if (parent_dir / "environment" / "source").is_dir():
        defective_ws = parent_dir / "environment" / "source"
    elif (parent_dir / "environment" / "workspace").is_dir():
        defective_ws = parent_dir / "environment" / "workspace"
    else:
        defective_ws = parent_dir / "environment"

    if (parent_dir / "tests" / "source").is_dir():
        head_ws = parent_dir / "tests" / "source"
    else:
        head_ws = defective_ws

    contract_path = parent_dir / "tests" / "contract.json"
    if contract_path.is_file():
        con = json.loads(contract_path.read_text(encoding="utf-8"))
        source_roots = list(con.get("submitted_roots") or [])
        if not source_roots and con.get("submitted_files"):
            derived: list[str] = []
            for sf in con["submitted_files"]:
                parts = Path(sf).parts
                if parts[0] == "src" and len(parts) >= 2:
                    derived.append(f"src/{parts[1]}")
                elif len(parts) >= 1:
                    derived.append(parts[0])
            source_roots = list(dict.fromkeys(derived))
    else:
        source_roots = [
            p.name
            for p in sorted(defective_ws.iterdir())
            if p.is_dir()
            and not p.name.startswith(".")
            and p.name not in {"tests", "docs", "context"}
        ]
    return defective_ws, head_ws, source_roots, toml_data


def build_merged_head_tree(parent_dir: Path, base_head_ws: Path, dest_dir: Path) -> Path:
    """Construct the exact untouched merged human head tree by overlaying `solution/reference` onto `base_head_ws`."""
    shutil.copytree(
        base_head_ws, dest_dir, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git")
    )
    ref_dir = parent_dir / "solution" / "reference"
    if ref_dir.is_dir():
        for p in sorted(ref_dir.rglob("*")):
            if p.is_file():
                rel = p.relative_to(ref_dir)
                target = dest_dir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, target)
    return dest_dir


def _prepare_harbor_separate_verifier_base(
    parent_dir: Path, child_dir: Path, child_task_id: str
) -> Path:
    """Copy a Track 1 parent into `child_dir` using Harbor's prebuilt-image upload layout (`environment/` without `Dockerfile`)."""
    if child_dir.exists():
        shutil.rmtree(child_dir)
    shutil.copytree(
        parent_dir, child_dir, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git")
    )

    # Convert `environment/Dockerfile` + `environment/source` -> direct `environment/` upload into `/workspace`
    env_dir = child_dir / "environment"
    toml_path = child_dir / "task.toml"
    toml_text = toml_path.read_text(encoding="utf-8")
    toml_data = tomllib.loads(toml_text)
    docker_image = (toml_data.get("environment") or {}).get("docker_image")
    workspace = env_dir
    for name in ("source", "workspace"):
        if (env_dir / name).is_dir():
            workspace = env_dir / name
            break
    if docker_image:
        if (env_dir / "docker-compose.yaml").exists() or (
            workspace / "docker-compose.yaml"
        ).exists():
            raise ValueError("A compose definition cannot be used as a prebuilt workspace overlay")
        if workspace != env_dir:
            tmp_env = child_dir / "_env_upload_tmp"
            shutil.move(str(workspace), str(tmp_env))
            shutil.rmtree(env_dir)
            shutil.move(str(tmp_env), str(env_dir))
        # Harbor skips the entire starter upload when it sees a root Dockerfile.
        # The prebuilt image already supplies the build context's runtime dependencies.
        (env_dir / "Dockerfile").unlink(missing_ok=True)
        workspace = env_dir

    # Update task.toml `[task] name` and ensure `workdir = "/workspace"` under both
    # `[environment]` and `[verifier.environment]` (Harbor 0.25 separate-verifier staging).
    old_name = (toml_data.get("task") or {}).get("name", parent_dir.name)
    prefix = old_name.split("/", 1)[0] if "/" in old_name else "tasksmith"
    new_qname = f"{prefix}/{child_task_id}"
    toml_text = toml_text.replace(f'name = "{old_name}"', f'name = "{new_qname}"', 1)
    if re.search(r"(?m)^\[environment\][ \t]*$", toml_text) and not (
        toml_data.get("environment") or {}
    ).get("workdir"):
        toml_text = re.sub(
            r"(?m)^(\[environment\][ \t]*\r?\n)",
            r'\1workdir = "/workspace"\n',
            toml_text,
            count=1,
        )
    ver_env = ((toml_data.get("verifier") or {}).get("environment")) or {}
    if re.search(r"(?m)^\[verifier\.environment\][ \t]*$", toml_text):
        if not ver_env.get("workdir"):
            toml_text = re.sub(
                r"(?m)^(\[verifier\.environment\][ \t]*\r?\n)",
                r'\1workdir = "/workspace"\n',
                toml_text,
                count=1,
            )
    else:
        if not toml_text.endswith("\n"):
            toml_text += "\n"
        toml_text += '\n[verifier.environment]\nworkdir = "/workspace"\n'
    toml_path.write_text(toml_text, encoding="utf-8")
    return workspace


def _write_untouched_human_solution(
    child_dir: Path, head_ws: Path, rel_files: Sequence[str]
) -> None:
    """Populate `solution/reference/` and `solution/solve.sh` exclusively from untouched human `head_ws` bytes."""
    sol_dir = child_dir / "solution"
    if sol_dir.exists():
        shutil.rmtree(sol_dir)
    ref_dir = sol_dir / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)

    copy_lines = ["#!/bin/sh", "set -eu"]
    for rel in sorted(set(rel_files)):
        src_file = head_ws / rel
        if not src_file.is_file():
            raise FileNotFoundError(
                f"Untouched human reference file missing in head_ws: {src_file}"
            )
        dst_file = ref_dir / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)
        parent_posix = Path(rel).parent.as_posix()
        if parent_posix and parent_posix != ".":
            copy_lines.append(f"mkdir -p -- /workspace/{parent_posix}")
        copy_lines.append(f"cp /solution/reference/{rel} /workspace/{rel}")

    solve_sh = sol_dir / "solve.sh"
    solve_sh.write_text("\n".join(copy_lines) + "\n", encoding="utf-8")
    solve_sh.chmod(0o755)


def _find_upstream_tests_mentioning(
    head_ws: Path, func_names: set[str], existing_test_paths: Sequence[str]
) -> list[str]:
    """Find up to 2 additional offline upstream pytest files in `head_ws/tests` that call newly ablated functions."""
    tests_root = head_ws / "tests"
    if not tests_root.is_dir() or not func_names:
        return []
    already_files = {tp.split("::", 1)[0] for tp in existing_test_paths}
    candidates: list[tuple[int, str]] = []
    for tf in sorted(tests_root.rglob("test_*.py")):
        rel = tf.relative_to(head_ws).as_posix()
        if rel in already_files:
            continue
        txt = tf.read_text(encoding="utf-8", errors="ignore")
        # Skip tests requiring network, hypothesis, or external fixtures
        if any(
            bad in txt
            for bad in ("socket.", "urllib", "requests.", "hypothesis", "pytest.importorskip")
        ):
            continue
        hits = sum(1 for fn in func_names if f"{fn}(" in txt or f".{fn}(" in txt)
        if hits > 0 and tf.stat().st_size <= 35_000:
            candidates.append((hits, rel))
    candidates.sort(key=lambda x: (-x[0], x[1]))
    return [rel for _, rel in candidates[:2]]


def _ensure_package_artifacts_and_submitted_files(
    child_dir: Path,
    source_roots: Sequence[str],
    touched_rels: Sequence[str],
) -> None:
    """Ensure `task.toml` `[[artifacts]]` and `tests/contract.json` cover all `touched_rels`."""
    contract_path = child_dir / "tests" / "contract.json"
    if contract_path.is_file():
        con = json.loads(contract_path.read_text(encoding="utf-8"))
        sub_files = list(con.get("submitted_files") or [])
        changed = False
        for rel in touched_rels:
            if rel not in sub_files:
                sub_files.append(rel)
                changed = True
        if changed:
            con["submitted_files"] = sorted(sub_files)
            contract_path.write_text(json.dumps(con, indent=2) + "\n", encoding="utf-8")

    toml_path = child_dir / "task.toml"
    if toml_path.is_file() and source_roots:
        toml_txt = toml_path.read_text(encoding="utf-8")
        td = tomllib.loads(toml_txt)
        arts = td.get("artifacts") or []
        desired = [f"/workspace/{sr.strip('/')}" for sr in source_roots]
        existing_srcs = [str(a.get("source") or "") for a in arts if isinstance(a, dict)]
        needs_widen = any(
            not any(d == ex or ex.rstrip("/") == d for ex in existing_srcs) for d in desired
        )
        if needs_widen and "[[artifacts]]" in toml_txt:
            head_part = toml_txt.split("[[artifacts]]", 1)[0].rstrip() + "\n\n"
            art_blocks = []
            for d in desired:
                art_blocks.append(
                    f'[[artifacts]]\nsource = {json.dumps(d)}\nexclude = ["__pycache__", "*.pyc", ".pytest_cache"]\n'
                )
            toml_path.write_text(head_part + "\n".join(art_blocks), encoding="utf-8")


def _extract_result_json_from_diag(diag: str) -> dict[str, Any] | None:
    marker = "RESULT_JSON:"
    idx = diag.rfind(marker)
    if idx != -1:
        raw = diag[idx + len(marker) :].strip()
        for ln in raw.splitlines():
            if ln.strip().startswith("{"):
                try:
                    return json.loads(ln.strip())
                except Exception:
                    pass
    return None


def evolve_track1_bundle(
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
    ablation_count: int | None = None,
    screener: HoldoutScreener | None = None,
    operators_root: Path | None = None,
    max_repairs: int = 3,
    blind_valid_alternative: bool = False,
    execution_before_parity: bool = False,
    require_noop_passing_baseline: bool = False,
    anti_triviality_fn: Callable[[Path, int], RolloutAttempt] | None = None,
    qwen4_client: RouterLLMClient | None = None,
    qwen4_model: str = DEFAULT_QWEN4_MODEL,
    qwen4_max_turns: int = 25,
    qwen4_max_tokens: int = DEFAULT_QWEN4_MAX_TOKENS,
    qwen4_k_screen: int = 1,
    qwen4_temperature: float = 0.0,
    qwen4_screen_parallel: int = 1,
    max_escalations: int = 0,
    trajectory_path: Path | None = None,
) -> tuple[GateReceipt, dict[str, Any]]:
    """Run Track 1 complexity evolution (`context_relocation` or `subgraph_ablation`) + 5-control gate + optional Qwen4 check."""
    if operator_name not in {"context_relocation", "subgraph_ablation"}:
        raise ValueError(f"Unsupported Track 1 operator: {operator_name!r}")

    if ablation_count is not None and (operator_name != "subgraph_ablation" or ablation_count < 1):
        raise ValueError("ablation_count requires subgraph_ablation and a positive symbol count")

    parent_dir = parent_dir.resolve()
    child_task_id = child_dir.name
    traj = TrajectoryLogger(
        trajectory_path or (child_dir.parent / "trajectories" / f"{child_task_id}.jsonl")
    )

    op_spec = load_operator_pack(
        "track1",
        operator_name,
        operators_root=operators_root,
        effort=effort,
        screener=screener,
    )
    defective_ws, raw_head_ws, source_roots, _ = materialize_parent_trees(parent_dir)
    parent_inst = (parent_dir / "instruction.md").read_text(encoding="utf-8")

    run_anti_triv = anti_triviality_fn is not None or qwen4_client is not None
    cur_ablation_count = ablation_count
    hardening_rounds_used = 0

    with tempfile.TemporaryDirectory(prefix="ts-head-") as merged_tmp:
        head_ws = build_merged_head_tree(parent_dir, raw_head_ws, Path(merged_tmp) / "head")
        last_good_receipt: GateReceipt | None = None
        last_good_meta: dict[str, Any] | None = None
        backup_dir = Path(merged_tmp) / "prev_child_backup"
        while True:
            try:
                receipt, meta = _evolve_track1_with_head(
                    parent_dir,
                    child_dir,
                    child_task_id=child_task_id,
                    defective_ws=defective_ws,
                    head_ws=head_ws,
                    source_roots=source_roots,
                    parent_inst=parent_inst,
                    op_spec=op_spec,
                    operator_name=operator_name,
                    llm_client=llm_client,
                    sandbox_backend=sandbox_backend,
                    author_model=author_model,
                    reviewer_model=reviewer_model,
                    fallback_reviewer_model=fallback_reviewer_model,
                    effort=effort,
                    ablation_count=cur_ablation_count,
                    screener=screener,
                    max_repairs=max_repairs,
                    blind_valid_alternative=blind_valid_alternative,
                    execution_before_parity=execution_before_parity,
                    require_noop_passing_baseline=require_noop_passing_baseline,
                    traj=traj,
                )
            except ValueError as exc:
                if (
                    hardening_rounds_used > 0
                    and last_good_receipt is not None
                    and last_good_meta is not None
                ):
                    if backup_dir.is_dir():
                        if child_dir.exists():
                            shutil.rmtree(child_dir)
                        shutil.copytree(backup_dir, child_dir)
                    fail_rec = last_good_receipt.model_copy(
                        update={
                            "all_controls_passed": False,
                            "failure_stage": "qwen4_anti_triviality_failed",
                            "failure_reason": (
                                f"Escalation to ablation_count={cur_ablation_count} failed ({exc}); "
                                f"previous rung was solved trivially by {qwen4_model}."
                            ),
                        }
                    )
                    last_good_meta["hardening_rounds_used"] = hardening_rounds_used
                    return fail_rec, last_good_meta
                raise

            if not receipt.all_controls_passed or not run_anti_triv:
                return receipt, meta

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
            traj.log(f"track1_qwen4_anti_triviality_p{hardening_rounds_used}", screen.model_dump())

            if screen.status != "completed" or screen.hard_verified:
                receipt = receipt.model_copy(update={"anti_triviality": screen})
                meta["hardening_rounds_used"] = hardening_rounds_used
                meta["anti_triviality"] = screen.model_dump()
                return receipt, meta

            # Anti-triviality escalation: back up gated child and widen ablation_count by +1
            if operator_name == "subgraph_ablation" and hardening_rounds_used < max_escalations:
                hardening_rounds_used += 1
                last_good_receipt = receipt.model_copy(update={"anti_triviality": screen})
                last_good_meta = {**meta, "anti_triviality": screen.model_dump()}
                if backup_dir.exists():
                    shutil.rmtree(backup_dir)
                shutil.copytree(child_dir, backup_dir)
                cur_ablation_count = len(meta.get("ablated_extra_symbols") or []) + 1
                continue

            receipt = receipt.model_copy(
                update={
                    "all_controls_passed": False,
                    "failure_stage": "qwen4_anti_triviality_failed",
                    "failure_reason": (
                        f"{qwen4_model} solved Track 1 task ({screen.solved}/{screen.valid}, "
                        f"mean_turns={screen.turns_used}) after {hardening_rounds_used} escalation(s)"
                    ),
                    "anti_triviality": screen,
                }
            )
            meta["hardening_rounds_used"] = hardening_rounds_used
            meta["anti_triviality"] = screen.model_dump()
            return receipt, meta


def _evolve_track1_with_head(
    parent_dir: Path,
    child_dir: Path,
    *,
    child_task_id: str,
    defective_ws: Path,
    head_ws: Path,
    source_roots: list[str],
    parent_inst: str,
    op_spec: Any,
    operator_name: str,
    llm_client: RouterLLMClient,
    sandbox_backend: SandboxBackend,
    author_model: str,
    reviewer_model: str,
    fallback_reviewer_model: str | None,
    effort: EvolutionEffort,
    ablation_count: int | None,
    screener: HoldoutScreener | None,
    max_repairs: int,
    blind_valid_alternative: bool,
    execution_before_parity: bool,
    require_noop_passing_baseline: bool,
    traj: TrajectoryLogger,
) -> tuple[GateReceipt, dict[str, Any]]:
    # Prepare child directory base
    ws_dir = _prepare_harbor_separate_verifier_base(parent_dir, child_dir, child_task_id)

    # Determine changed files in original PR
    orig_ref_dir = parent_dir / "solution" / "reference"
    orig_changed_rels = (
        sorted(
            p.relative_to(orig_ref_dir).as_posix() for p in orig_ref_dir.rglob("*") if p.is_file()
        )
        if orig_ref_dir.is_dir()
        else sorted(find_changed_files_and_lines(defective_ws, head_ws, source_roots).keys())
    )

    want_extras = ablation_count or (2 if effort != "low" else 1)
    anchors, coupled_extras, _ = discover_coupled_subgraph(
        defective_ws,
        head_ws,
        source_subdirs=source_roots,
        target_extra_symbols=max(5 if effort != "low" else 2, 2 * want_extras),
    )

    ablated_symbols: list[PythonSymbolInfo] = []
    necessity_controls: list[dict[str, Any]] = []
    touched_rels = list(orig_changed_rels)
    added_test_paths: list[str] = []
    verified_partial_probe_script: str | None = None

    if operator_name == "subgraph_ablation" and coupled_extras:
        contract_path = child_dir / "tests" / "contract.json"
        for sym in coupled_extras:
            if len(ablated_symbols) >= want_extras:
                break
            if not (ws_dir / sym.rel_path).is_file():
                continue
            prev_ws_text = (ws_dir / sym.rel_path).read_text(encoding="utf-8")
            prev_toml = (child_dir / "task.toml").read_text(encoding="utf-8")
            prev_con = (
                contract_path.read_text(encoding="utf-8") if contract_path.is_file() else None
            )

            trial_syms_in_file = [s for s in [*ablated_symbols, sym] if s.rel_path == sym.rel_path]
            base_for_file = (defective_ws / sym.rel_path).read_text(encoding="utf-8")
            trial_text = ablate_symbols_in_file(base_for_file, trial_syms_in_file)
            if trial_text == prev_ws_text:
                continue
            (ws_dir / sym.rel_path).write_text(trial_text, encoding="utf-8")

            trial_touched = list(dict.fromkeys([*touched_rels, sym.rel_path]))
            _ensure_package_artifacts_and_submitted_files(child_dir, source_roots, trial_touched)
            _write_untouched_human_solution(child_dir, head_ws, trial_touched)

            # Build self-contained single-symbol necessity probe (zero `/solution` dependency):
            # restore full merged head EXCEPT keep ONLY `[sym]` ablated so every accepted extra
            # symbol is individually proved necessary to pass the graded tests.
            tmp_partial = child_dir / "probes" / "_partial_check.sh"
            tmp_partial.parent.mkdir(parents=True, exist_ok=True)
            p_lines = ["#!/bin/bash", "set -euo pipefail"]
            for trel in trial_touched:
                p_par = Path(trel).parent.as_posix()
                if p_par and p_par != ".":
                    p_lines.append(f"mkdir -p -- /workspace/{p_par}")
                if sym.rel_path != trel:
                    body_text = (head_ws / trel).read_text(encoding="utf-8")
                else:
                    body_text = ablate_symbols_in_file(
                        (head_ws / trel).read_text(encoding="utf-8"), [sym]
                    )
                eof_tag = f"EOF_TS_{hashlib.sha256(trel.encode('utf-8')).hexdigest()[:10].upper()}"
                while eof_tag in body_text:
                    eof_tag += "_X"
                p_lines.append(
                    f"cat <<'{eof_tag}' > /workspace/{trel}\n{body_text.rstrip()}\n{eof_tag}"
                )
            partial_script_body = "\n".join(p_lines) + "\n"
            tmp_partial.write_text(partial_script_body, encoding="utf-8")
            tmp_partial.chmod(0o755)

            partial_res = sandbox_backend.run_separate_verifier_trial(
                child_dir,
                control_name="known_wrong_probe",
                agent_script_path=tmp_partial,
                expected_reward=0,
            )
            tmp_partial.unlink(missing_ok=True)

            # If existing tests didn't exercise `sym` (actual_reward==1), try adding 1 upstream test file covering `sym`
            added_test_path = None
            if (
                not partial_res.passed
                and partial_res.actual_reward == 1
                and contract_path.is_file()
            ):
                con_data = json.loads(contract_path.read_text(encoding="utf-8"))
                extra_tpaths = _find_upstream_tests_mentioning(
                    head_ws,
                    {sym.func_name},
                    con_data.get("test_paths") or [],
                )
                if extra_tpaths:
                    con_data["test_paths"] = list(
                        dict.fromkeys([*(con_data.get("test_paths") or []), extra_tpaths[0]])
                    )
                    contract_path.write_text(
                        json.dumps(con_data, indent=2) + "\n", encoding="utf-8"
                    )
                    probe_oracle = sandbox_backend.run_separate_verifier_trial(
                        child_dir,
                        control_name="oracle",
                        agent_script_path=child_dir / "solution" / "solve.sh",
                        expected_reward=1,
                    )
                    rj = _extract_result_json_from_diag(probe_oracle.diagnostic)
                    if probe_oracle.passed or (
                        rj and rj.get("returncode") == 0 and rj.get("statuses")
                    ):
                        if not probe_oracle.passed and rj:
                            con_data["expected_passes"] = sorted(
                                k
                                for k, v in (rj.get("statuses") or {}).items()
                                if str(v).lower() == "passed"
                            )
                            contract_path.write_text(
                                json.dumps(con_data, indent=2) + "\n", encoding="utf-8"
                            )
                        tmp_partial.write_text(partial_script_body, encoding="utf-8")
                        tmp_partial.chmod(0o755)
                        partial_res = sandbox_backend.run_separate_verifier_trial(
                            child_dir,
                            control_name="known_wrong_probe",
                            agent_script_path=tmp_partial,
                            expected_reward=0,
                        )
                        tmp_partial.unlink(missing_ok=True)
                        if partial_res.passed:
                            added_test_path = extra_tpaths[0]

            if partial_res.passed:
                # Also verify `noop` executes >= 1 test (no conftest import crash!)
                noop_chk = sandbox_backend.run_separate_verifier_trial(
                    child_dir,
                    control_name="noop",
                    agent_script_path=None,
                    expected_reward=0,
                )
                if noop_chk.passed:
                    ablated_symbols.append(sym)
                    if added_test_path is not None:
                        added_test_paths.append(added_test_path)
                    necessity_controls.append(
                        {
                            "symbol": f"{sym.rel_path}:{sym.qualname}",
                            "probe_sha256": hashlib.sha256(
                                partial_script_body.encode()
                            ).hexdigest(),
                            "partial_oracle": partial_res.model_dump(),
                            "noop": noop_chk.model_dump(),
                        }
                    )
                    touched_rels = trial_touched
                    verified_partial_probe_script = partial_script_body
                    continue

            # Revert un-exercised or import-breaking symbol cleanly and try next candidate!
            (ws_dir / sym.rel_path).write_text(prev_ws_text, encoding="utf-8")
            (child_dir / "task.toml").write_text(prev_toml, encoding="utf-8")
            if prev_con is not None and contract_path.is_file():
                contract_path.write_text(prev_con, encoding="utf-8")

        _ensure_package_artifacts_and_submitted_files(child_dir, source_roots, touched_rels)
        _write_untouched_human_solution(child_dir, head_ws, touched_rels)
    else:
        _write_untouched_human_solution(child_dir, head_ws, touched_rels)

    if operator_name == "subgraph_ablation" and len(ablated_symbols) < (ablation_count or 1):
        raise ValueError(
            f"Verified {len(ablated_symbols)} additional symbols, need {ablation_count or 1} "
            f"for subgraph_ablation of {parent_dir.name}"
        )

    # Gather ground-truth diffs & test excerpts for the authoring model
    diff_chunks: list[str] = []
    ref_snippets: list[str] = []
    for rel in touched_rels:
        d_lines = (
            (ws_dir / rel).read_text(encoding="utf-8", errors="ignore").splitlines()
            if (ws_dir / rel).is_file()
            else []
        )
        h_lines = (head_ws / rel).read_text(encoding="utf-8", errors="ignore").splitlines()
        udiff = "\n".join(
            difflib.unified_diff(
                d_lines,
                h_lines,
                fromfile=f"starter/{rel}",
                tofile=f"oracle_head/{rel}",
                lineterm="",
                n=3,
            )
        )
        diff_chunks.append(udiff[:6000])
        ref_snippets.append(
            f"### Untouched Human Reference `{rel}`\n```python\n"
            + "\n".join(h_lines)[:7000]
            + "\n```"
        )

    test_evidence: list[str] = []
    if (child_dir / "tests" / "contract.json").is_file():
        con_d = json.loads((child_dir / "tests" / "contract.json").read_text(encoding="utf-8"))
        test_evidence.append(f"Selected pytest targets: {json.dumps(con_d.get('test_paths'))}")
        test_evidence.append(
            f"Expected passing test IDs: {json.dumps(con_d.get('expected_passes'))}"
        )
        for tp in (con_d.get("test_paths") or [])[:3]:
            tfile = head_ws / tp.split("::", 1)[0]
            if tfile.is_file():
                test_evidence.append(
                    f"### Upstream Test `{tp.split('::', 1)[0]}`\n```python\n{tfile.read_text(encoding='utf-8', errors='ignore')[:6000]}\n```"
                )
    elif (child_dir / "tests" / "test_outputs.py").is_file():
        test_evidence.append(
            f"### tests/test_outputs.py\n```python\n{(child_dir / 'tests' / 'test_outputs.py').read_text(encoding='utf-8')[:8000]}\n```"
        )

    examples_block = format_contrastive_examples(op_spec.examples)
    forbidden_internal_paths = [
        rel for rel in touched_rels if "/" in rel and not rel.endswith(("__main__.py", "cli.py"))
    ]

    alt_probe_block = (
        "(Do NOT emit `probes/valid_alternative.sh`; an independent blind cross-family model will synthesize it.)\n"
        if blind_valid_alternative
        else (
            "<<<FILE: probes/valid_alternative.sh>>>\n#!/bin/bash\nset -euo pipefail\n"
            "...writes a clean, semantically equivalent alternative implementation (distinct variable/helper structure, "
            "NOT a byte-copy of /solution; replace target `def` via Python `ast` line numbers or write the complete file "
            "— NEVER use fragile multi-line `assert old in text` substring replacement!) into /workspace/<pkg>/... that MUST PASS all tests (reward 1)...\n"
            "<<<END_FILE>>>\n"
        )
    )
    sys_prompt = (
        f"{op_spec.prompt_text.strip()}\n\n"
        f"{examples_block}\n\n"
        "STRICT OUTPUT FORMAT & INFORMATION PARTITION RULES:\n"
        "1. Emit ONLY file blocks wrapped in exact markers:\n"
        "<<<FILE: instruction.md>>>\n...contents...\n<<<END_FILE>>>\n"
        "<<<FILE: context/repro_notes.txt>>>\n...raw logs/inputs/configs relocated out of instruction.md...\n<<<END_FILE>>>\n"
        "<<<FILE: probes/known_wrong.sh>>>\n#!/bin/bash\nset -euo pipefail\n...writes a self-contained syntax-valid Python counterexample/incomplete fix into /workspace/<pkg>/... (NEVER copying /solution) that MUST FAIL the tests (reward 0)...\n<<<END_FILE>>>\n"
        + alt_probe_block
        + "2. `instruction.md` MUST be strictly 90 to 165 words (hard gate: 80..180 words!), written as a natural colleague handoff.\n"
        f"3. NEVER mention internal module file paths {forbidden_internal_paths} or `a() -> b() -> c()` call chains in `instruction.md`! "
        "Name the package/public API and point to `/workspace/context/` for reproduction cases and edge-case logs.\n"
        "4. I/O-ONLY CONTEXT RULE (NO PSEUDOCODE): `/workspace/context/*` may include ONLY public signatures, raw reproduction payloads/tracebacks, "
        "concrete I/O vectors, invariants, and exception types. NEVER include step-by-step implementation algorithms, numbered control-flow recipes, "
        "internal helper delegation recipes, or root-cause hints (`Algorithm for ...`, `Root cause hint:`, `Implementation steps:`, `Step-by-step recipe:`).\n"
        "5. Every single behavior, return shape, exception, or edge case asserted by the upstream tests MUST be 100% determined by `instruction.md` UNION `/workspace/context/...`.\n"
        "6. NEVER output or modify `solution/` or `tests/` — the real human repository commit is the immutable oracle."
    )

    user_prompt = (
        f"Parent Task ID: `{parent_dir.name}` -> Child Task ID: `{child_task_id}`\n"
        f"Operator: `{operator_name}` (effort={effort})\n"
        f"Package roots in `/workspace/`: {json.dumps(source_roots)}\n"
        f"Ablated / modified files: {json.dumps(touched_rels)}\n"
        f"Newly ablated coupled symbols (Rung 2/3): {json.dumps([f'{s.rel_path}:{s.qualname}' for s in ablated_symbols])}\n\n"
        f"## Original Parent `instruction.md` (to de-hint & evolve)\n```markdown\n{parent_inst[:4000]}\n```\n\n"
        "## Starter-vs-Oracle Unified Diff\n```diff\n"
        + "\n\n".join(diff_chunks)
        + "\n```\n\n"
        + "\n\n".join(ref_snippets[:3])
        + "\n\n## Upstream Verifier Evidence\n"
        + "\n\n".join(test_evidence)
    )

    def _apply_author_files(parsed_files: dict[str, str]) -> None:
        for rel, body in parsed_files.items():
            # Enforce Track 1 immutability of solution/ and tests/!
            if rel.startswith(("solution/", "tests/", "task.toml")):
                continue
            if blind_valid_alternative and rel == "probes/valid_alternative.sh":
                continue
            if rel == "instruction.md":
                (child_dir / "instruction.md").write_text(body, encoding="utf-8")
            elif rel.startswith("probes/"):
                dest = child_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(body, encoding="utf-8")
                dest.chmod(0o755)
            elif rel.startswith("context/"):
                # Place context files at `/workspace/context/...` (outside package submitted_roots!)
                dest = ws_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(body, encoding="utf-8")
            elif rel.startswith("environment/context/"):
                sub_rel = rel.removeprefix("environment/")
                dest = ws_dir / sub_rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(body, encoding="utf-8")

    # Initial authoring call
    author_files = llm_client.complete_file_blocks(
        model=author_model,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=16384,
        temperature=0.2,
        extra_body={"reasoning_effort": "none"},
        trajectory=traj,
        stage_label=f"track1_author_{operator_name}",
    )
    _apply_author_files(author_files)
    if blind_valid_alternative:
        scrub_git_and_normalize_mtimes(child_dir)
        generate_blind_valid_alternative(
            child_dir,
            llm_client=llm_client,
            sandbox_backend=sandbox_backend,
            author_model=author_model,
            alt_model=reviewer_model,
            fallback_alt_model=fallback_reviewer_model,
            max_probe_repairs=1,
            trajectory=traj,
        )

    last_receipt: GateReceipt | None = None
    cached_parity: ParityVerdict | None = None
    cached_spec_test_sha: str | None = None
    for repair_round in range(0, max_repairs + 1):
        # Always re-verify human solution immutability, sandbox-verified partial probe, & normalize mtimes before gating
        _write_untouched_human_solution(child_dir, head_ws, touched_rels)
        if verified_partial_probe_script is not None:
            kw_path = child_dir / "probes" / "known_wrong.sh"
            kw_path.parent.mkdir(parents=True, exist_ok=True)
            kw_path.write_text(verified_partial_probe_script, encoding="utf-8")
            kw_path.chmod(0o755)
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
            require_noop_passing_baseline=require_noop_passing_baseline,
        )
        if last_receipt.parity_verdict is not None and last_receipt.parity_verdict.passed:
            cached_parity = last_receipt.parity_verdict
            cached_spec_test_sha = last_receipt.spec_test_sha256
        if last_receipt.all_controls_passed or repair_round >= max_repairs:
            break

        # Snapshot mutable Track 1 artifacts (`instruction.md`, `context/*`, `probes/*`) for bounded repair
        cur_inst = (
            (child_dir / "instruction.md").read_text(encoding="utf-8")
            if (child_dir / "instruction.md").is_file()
            else ""
        )
        ctx_blocks: list[str] = []
        if (ws_dir / "context").is_dir():
            for cp in sorted((ws_dir / "context").rglob("*")):
                if cp.is_file():
                    rel_c = cp.relative_to(ws_dir).as_posix()
                    ctx_blocks.append(
                        f"<<<FILE: {rel_c}>>>\n{cp.read_text(encoding='utf-8', errors='ignore').rstrip()}\n<<<END_FILE>>>"
                    )
        probe_names = (
            ("probes/known_wrong.sh",)
            if blind_valid_alternative
            else ("probes/known_wrong.sh", "probes/valid_alternative.sh")
        )
        probe_blocks: list[str] = []
        for pname in probe_names:
            pp = child_dir / pname
            if pp.is_file():
                probe_blocks.append(
                    f"<<<FILE: {pname}>>>\n{pp.read_text(encoding='utf-8', errors='ignore').rstrip()}\n<<<END_FILE>>>"
                )

        probe_repair_rule = (
            "- `probes/known_wrong.sh` syntax-valid Python that FAILS at least one test (reward 0). Do NOT emit `probes/valid_alternative.sh` (synthesized blindly by the cross-family model).\n"
            if blind_valid_alternative
            else "- `probes/known_wrong.sh` syntax-valid Python that FAILS at least one test (reward 0), and `probes/valid_alternative.sh` clean alternative Python that PASSES all tests (reward 1).\n"
        )
        repair_msg = (
            f"Gate check FAILED at stage `{last_receipt.failure_stage}` (round {repair_round + 1}/{max_repairs}).\n"
            f"EXACT DIAGNOSTIC:\n{last_receipt.failure_reason}\n\n"
            "Fix the exact issue cleanly while keeping:\n"
            f"- `instruction.md` strictly between 90 and 165 words (current words={last_receipt.partition_report.word_count}), zero internal file paths {forbidden_internal_paths}, zero call chains.\n"
            "- I/O-Only Context Rule: `/workspace/context/*` contains ONLY public signatures, raw reproduction payloads/tracebacks, concrete I/O vectors, invariants, and exception types (ZERO implementation algorithms or step-by-step recipes).\n"
            "- Complete behavioral specification across `instruction.md` UNION `context/...` so the blind parity judge passes with 0 FN/FP issues.\n"
            + probe_repair_rule
            + "Emit ONLY the modified `<<<FILE: ...>>> ... <<<END_FILE>>>` blocks (`instruction.md`, `context/...`, `probes/...`).\n\n"
            f"CURRENT FILES:\n<<<FILE: instruction.md>>>\n{cur_inst.rstrip()}\n<<<END_FILE>>>\n\n"
            + "\n\n".join(ctx_blocks + probe_blocks)
        )
        prev_spec_sha = last_receipt.spec_test_sha256
        try:
            rep_files = llm_client.complete_file_blocks(
                model=author_model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                    {"role": "user", "content": repair_msg},
                ],
                max_tokens=16384,
                temperature=0.1,
                extra_body={"reasoning_effort": "low"},
                trajectory=traj,
                stage_label=f"track1_repair_r{repair_round + 1}",
            )
            _apply_author_files(rep_files)
            if blind_valid_alternative:
                from tasksmith.gate import compute_spec_test_sha256

                if (
                    compute_spec_test_sha256(child_dir) != prev_spec_sha
                    or last_receipt.failure_stage == "ctrl_valid_alt_probe"
                ):
                    scrub_git_and_normalize_mtimes(child_dir)
                    generate_blind_valid_alternative(
                        child_dir,
                        llm_client=llm_client,
                        sandbox_backend=sandbox_backend,
                        author_model=author_model,
                        alt_model=reviewer_model,
                        fallback_alt_model=fallback_reviewer_model,
                        max_probe_repairs=1,
                        trajectory=traj,
                    )
        except ValueError:
            break

    assert last_receipt is not None
    meta = {
        "parent_id": parent_dir.name,
        "child_id": child_task_id,
        "track": "track1",
        "operator": operator_name,
        "anchor_symbols": [f"{s.rel_path}:{s.qualname}" for s in anchors],
        "requested_ablation_count": ablation_count,
        "necessity_controls": necessity_controls,
        "ablated_extra_symbols": [f"{s.rel_path}:{s.qualname}" for s in ablated_symbols],
        "touched_files": touched_rels,
        "added_test_paths": added_test_paths,
        "human_solution_untouched": True,
        "repair_rounds_used": repair_round,
    }
    return last_receipt, meta
