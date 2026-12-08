"""Same-trial 3-role Harbor runtime guard and canonical tree inventory hashing.

Provides:
  - Deterministic canonical tree inventory hashing (`canonical_tree_inventory`, `diff_inventories`)
    covering path, 4-digit octal mode, and file SHA-256 in compact sorted JSON.
  - `REMOTE_INVENTORY_PY` in-container probe checking `/workspace` and `/tests` digests plus leaks.
  - Harbor 0.25 `verifier_session_id` (`<=63`-char SHA-1 truncation) and strict 3-role receipt
    verification (`match_role_receipts`) proving distinct agent and verifier sandboxes, matching
    workspace and test tree digests, and zero leaks across all three roles.
  - Optional `install_harbor_role_guard` hook (lazy-importing `harbor` only when called).
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shlex
import stat
import time
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REMOTE_INVENTORY_PY = r"""
import hashlib, json, pathlib, stat, sys
root = pathlib.Path(sys.argv[1])
inv = {}
if root.is_dir():
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        st = p.lstat()
        mode = format(stat.S_IMODE(st.st_mode), "04o")
        if stat.S_ISLNK(st.st_mode):
            inv[rel] = {"kind": "symlink", "mode": mode}
        elif stat.S_ISDIR(st.st_mode):
            inv[rel] = {"kind": "dir", "mode": mode}
        elif stat.S_ISREG(st.st_mode):
            inv[rel] = {"kind": "file", "mode": mode, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
canon = json.dumps(inv, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
sha = hashlib.sha256(canon).hexdigest()
if sys.argv[1] == "/workspace":
    leaks = [x for x in ("/tests", "/solution", "/probes") if pathlib.Path(x).exists() and any(pathlib.Path(x).iterdir())]
else:
    leaks = [x for x in ("/solution", "/probes") if pathlib.Path(x).exists()]
print(json.dumps({"sha256": sha, "entries": inv, "leaks": leaks}))
"""


def canonical_tree_inventory(
    root: Path,
    *,
    overrides: Mapping[str, Path] | None = None,
    exclude_names: frozenset[str] = frozenset(),
) -> tuple[str, dict[str, dict[str, str]]]:
    """Compute canonical SHA-256 and per-path entry metadata (kind, 4-digit octal mode, file sha256).

    Mode bits come from the host's `lstat`. Windows has no POSIX permission bits and reports
    synthesized values (`0666` or `0444` for files, `0777` for directories). A digest computed on
    Windows therefore matches a sandbox tree only when the same host uploaded that tree, and never
    a tree built independently on POSIX.
    """
    inv: dict[str, dict[str, str]] = {}
    if root.is_dir():
        for p in sorted(root.rglob("*")):
            if "__pycache__" in p.parts or ".git" in p.parts or p.suffix == ".pyc":
                continue
            rel = p.relative_to(root).as_posix()
            if rel in exclude_names or p.name in exclude_names:
                continue
            st = p.lstat()
            mode = format(stat.S_IMODE(st.st_mode), "04o")
            if stat.S_ISLNK(st.st_mode):
                inv[rel] = {"kind": "symlink", "mode": mode}
            elif stat.S_ISDIR(st.st_mode):
                inv[rel] = {"kind": "dir", "mode": mode}
            elif stat.S_ISREG(st.st_mode):
                inv[rel] = {
                    "kind": "file",
                    "mode": mode,
                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                }

    if overrides:
        for rel, src in sorted(overrides.items()):
            norm_rel = Path(rel).as_posix()
            if norm_rel in exclude_names:
                continue
            st = src.lstat()
            mode = format(stat.S_IMODE(st.st_mode), "04o")
            if stat.S_ISLNK(st.st_mode):
                inv[norm_rel] = {"kind": "symlink", "mode": mode}
            elif stat.S_ISDIR(st.st_mode):
                inv[norm_rel] = {"kind": "dir", "mode": mode}
            elif stat.S_ISREG(st.st_mode):
                inv[norm_rel] = {
                    "kind": "file",
                    "mode": mode,
                    "sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
                }

    canon = json.dumps(inv, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(canon).hexdigest(), inv


def diff_inventories(
    expected: Mapping[str, Any], actual: Mapping[str, Any]
) -> tuple[list[str], list[str], list[str]]:
    """Return sorted `(missing, unexpected, changed)` paths between expected and actual tree inventories."""
    missing = sorted(k for k in expected if k not in actual)
    unexpected = sorted(k for k in actual if k not in expected)
    changed = sorted(k for k in (set(expected) & set(actual)) if expected[k] != actual[k])
    return missing, unexpected, changed


def verifier_session_id(trial_name: str, key: str = "trial") -> str:
    """Match Harbor 0.25 `Trial._separate_verifier_session_id` with `<=63`-char SHA-1 truncation."""
    raw = f"{trial_name}__verifier__{key}"
    safe = "".join(c if c.isalnum() or c in "-._" else "_" for c in raw)
    if len(safe) <= 63:
        return safe
    return safe[:53].rstrip("-._") + "__" + hashlib.sha1(safe.encode("utf-8")).hexdigest()[:8]


def _only_receipt(rows: list[dict[str, Any]], role: str, **fields: str) -> dict[str, Any]:
    matched = [
        r for r in rows if r.get("role") == role and all(r.get(k) == v for k, v in fields.items())
    ]
    if len(matched) != 1:
        raise ValueError(f"Expected one {role} receipt matching {fields!r}; found {len(matched)}")
    return matched[0]


def match_role_receipts(
    receipts: Iterable[Mapping[str, Any]],
    *,
    task_id: str,
    trial_name: str,
    workspace_sha256: str,
    tests_sha256: str,
    verifier_key: str = "trial",
) -> list[dict[str, Any]]:
    """Join `agent_start`, `verifier_init`, and `verifier_tests_staged` receipts for one trial.

    Enforces:
      - Exact task and session identity across all three roles.
      - Distinct, non-empty `sandbox_id`s between agent and separate verifier.
      - Exact `/workspace` digest match on both agent and verifier initialization.
      - Exact `/tests` digest match on `verifier_tests_staged`.
      - Empty `leaks_after_check == []` on all three receipts.
    """
    if not trial_name or not task_id:
        raise ValueError("Missing trial or task identity")

    rows = [dict(r) for r in receipts if r.get("task_id") == task_id]
    agent = _only_receipt(rows, "agent_start", session_id=f"{trial_name}__env")
    verifier = _only_receipt(
        rows, "verifier_init", session_id=verifier_session_id(trial_name, key=verifier_key)
    )
    for role_rec in (agent, verifier):
        sbx_id = role_rec.get("sandbox_id")
        if not isinstance(sbx_id, str) or not sbx_id.strip():
            raise ValueError("Missing live sandbox ID")
        if role_rec.get("leaks_after_check") != []:
            raise ValueError("Unverified workspace leak check")
        if (
            role_rec.get("expected_workspace_sha256") != workspace_sha256
            or role_rec.get("final_workspace_sha256") != workspace_sha256
        ):
            raise ValueError("Workspace digest mismatch")

    if agent["sandbox_id"] == verifier["sandbox_id"]:
        raise ValueError("Agent and separate verifier shared a sandbox")

    tests = _only_receipt(rows, "verifier_tests_staged", sandbox_id=verifier["sandbox_id"])
    if tests.get("session_id", verifier["session_id"]) != verifier["session_id"]:
        raise ValueError("Staged tests name a different verifier session")
    if tests.get("leaks_after_check") != []:
        raise ValueError("Unverified verifier tests leak check")
    if (
        tests.get("expected_tests_sha256") != tests_sha256
        or tests.get("final_tests_sha256") != tests_sha256
    ):
        raise ValueError("Staged tests digest mismatch")

    return [agent, verifier, tests]


def install_harbor_role_guard(
    manifest_path: Path,
    *,
    wave_root: Path,
    receipts_dir: Path,
) -> None:
    """Install optional Harbor 0.25 3-role inventory verification hooks (lazy-imports `harbor`)."""
    import harbor.environments.hf_sandbox as hf_sandbox
    import harbor.environments.tar_transfer as tar_transfer
    import harbor.verifier.verifier as verifier_mod
    from harbor.models.trial.paths import EnvironmentPaths

    receipts_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rungs_by_id: dict[str, dict[str, Any]] = {r["task_id"]: r for r in manifest.get("rungs", [])}

    orig_remote_unpack = tar_transfer.remote_unpack_command

    def _patched_remote_unpack(*args: Any, **kwargs: Any) -> str:
        cmd = orig_remote_unpack(*args, **kwargs)
        return (
            cmd.replace("tar -xzf ", "tar --no-same-owner -xzf ")
            if "--no-same-owner" not in cmd
            else cmd
        )

    tar_transfer.remote_unpack_command = _patched_remote_unpack
    hf_sandbox.remote_unpack_command = _patched_remote_unpack

    async def _inspect_remote_tree(env: Any, remote_dir: str) -> dict[str, Any]:
        b64 = base64.b64encode(REMOTE_INVENTORY_PY.encode("utf-8")).decode("ascii")
        cmd = (
            f'python3 -c "import base64, subprocess, sys; '
            f"code = base64.b64decode('{b64}').decode(); "
            f"sys.exit(subprocess.call([sys.executable, '-c', code, {remote_dir!r}]))\""
        )
        res = await env.exec(cmd, user="root")
        if res.return_code != 0 or not (res.stdout or "").strip():
            raise RuntimeError(
                f"Remote inventory check failed on {remote_dir}: rc={res.return_code} stderr={res.stderr}"
            )
        return json.loads(res.stdout.strip().splitlines()[-1])

    async def _reconcile_workspace_if_needed(
        env: Any, rung: dict[str, Any], actual_entries: dict[str, Any]
    ) -> None:
        expected_entries = rung["workspace_entries"]
        overrides = rung.get("workspace_archive_overrides") or {}
        missing, unexpected, changed = diff_inventories(expected_entries, actual_entries)

        for rel in sorted(unexpected, key=lambda s: -len(s)):
            await env.exec(f"rm -rf -- {shlex.quote('/workspace/' + rel)}", user="root")

        for rel, prov_rel in overrides.items():
            if rel in missing or rel in changed:
                src_file = wave_root / prov_rel
                if src_file.is_file():
                    raw_b64 = base64.b64encode(src_file.read_bytes()).decode("ascii")
                    mode = expected_entries[rel]["mode"]
                    remote_target = f"/workspace/{rel}"
                    remote_parent = Path(remote_target).parent.as_posix()
                    await env.exec(
                        f"mkdir -p -- {shlex.quote(remote_parent)} && "
                        f"echo '{raw_b64}' | base64 -d > {shlex.quote(remote_target)} "
                        f"&& chmod {mode} {shlex.quote(remote_target)}",
                        user="root",
                    )

        mode_cmds = []
        for rel in missing + changed:
            if rel in expected_entries:
                m = expected_entries[rel]["mode"]
                if expected_entries[rel]["kind"] == "dir":
                    mode_cmds.append(f"mkdir -p -- {shlex.quote('/workspace/' + rel)}")
                mode_cmds.append(f"chmod {m} -- {shlex.quote('/workspace/' + rel)}")
        if mode_cmds:
            await env.exec(" && ".join(mode_cmds), user="root")

    orig_start = hf_sandbox.HFSandboxEnvironment.start

    async def _guarded_start(self: Any, force_build: bool) -> None:
        await orig_start(self, force_build)
        cand_names = [
            getattr(self, "environment_name", ""),
            self.environment_dir.parent.name if getattr(self, "environment_dir", None) else "",
        ]
        tid = next(
            (n.split("/")[-1] for n in cand_names if n and n.split("/")[-1] in rungs_by_id), None
        )
        if tid is None:
            return

        rung = rungs_by_id[tid]
        role = (
            "verifier_init"
            if "verifier" in str(getattr(self, "session_id", "")).lower()
            else "agent_start"
        )
        sbx_id = getattr(getattr(self, "_sandbox", None), "id", None)

        stock_obs = await _inspect_remote_tree(self, "/workspace")
        expected_sha = rung["expected_workspace_tree_sha256"]
        missing, unexpected, changed = diff_inventories(
            rung["workspace_entries"], stock_obs["entries"]
        )
        stock_matched = (stock_obs["sha256"] == expected_sha) and not stock_obs["leaks"]
        reconciled_used = False
        final_sha = stock_obs["sha256"]

        if stock_obs["leaks"]:
            await self.exec(
                "rm -rf /tests /solution /probes && mkdir -p /logs/verifier", user="root"
            )
            stock_obs = await _inspect_remote_tree(self, "/workspace")
            stock_matched = (stock_obs["sha256"] == expected_sha) and not stock_obs["leaks"]
            final_sha = stock_obs["sha256"]

        if not stock_matched:
            reconciled_used = True
            await _reconcile_workspace_if_needed(self, rung, stock_obs["entries"])
            post_obs = await _inspect_remote_tree(self, "/workspace")
            final_sha = post_obs["sha256"]
            p_miss, p_unexp, p_chg = diff_inventories(
                rung["workspace_entries"], post_obs["entries"]
            )
            if final_sha != expected_sha or post_obs["leaks"]:
                raise RuntimeError(
                    f"Workspace hash mismatch on {tid} ({role}) even after reconciliation: "
                    f"got {final_sha}, want {expected_sha}, missing={p_miss}, unexpected={p_unexp}, "
                    f"changed={p_chg}, leaks={post_obs['leaks']}"
                )

        receipt = {
            "ts": datetime.now(UTC).isoformat(),
            "task_id": tid,
            "role": role,
            "session_id": getattr(self, "session_id", ""),
            "sandbox_id": sbx_id,
            "expected_workspace_sha256": expected_sha,
            "stock_workspace_sha256": stock_obs["sha256"],
            "final_workspace_sha256": final_sha,
            "stock_exact_match": stock_obs["sha256"] == expected_sha,
            "reconciliation_used": reconciled_used,
            "stock_missing": missing,
            "stock_unexpected": unexpected,
            "stock_changed": changed,
            "leaks_after_check": [],
        }
        safe_sid = re.sub(
            r"[^A-Za-z0-9_.-]+", "_", str(getattr(self, "session_id", "") or "nosid")
        )[:48]
        r_file = receipts_dir / f"{tid}__{role}__{safe_sid}__{time.time_ns()}.json"
        r_file.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    hf_sandbox.HFSandboxEnvironment.start = _guarded_start  # type: ignore[method-assign]

    orig_verify = verifier_mod.Verifier.verify

    async def _guarded_verify(self: Any) -> Any:
        tid = self.task.short_name.split("/")[-1]
        if tid not in rungs_by_id:
            tid = self.task.paths.task_dir.name
        if tid not in rungs_by_id:
            return await orig_verify(self)

        rung = rungs_by_id[tid]
        env_paths = EnvironmentPaths.for_os(self.environment.os)
        test_source_dirs, _, host_test_path = self._resolve_tests()

        if not self._skip_tests_upload:
            from harbor.utils.file_staging import selected_directory

            self.task.file_filter.require_included(host_test_path)
            for source_dir in test_source_dirs:
                selection = self.task.file_filter.select(source_dir)
                if selection.relative_paths:
                    with selected_directory(selection) as sel_dir:
                        await self.environment.upload_dir(
                            source_dir=sel_dir, target_dir=str(env_paths.tests_dir)
                        )

        tests_obs = await _inspect_remote_tree(self.environment, "/tests")
        exp_tests_sha = rung["tests_tree_sha256"]
        t_miss, t_unexp, t_chg = diff_inventories(rung["tests_entries"], tests_obs["entries"])
        tests_reconciled = False
        final_t_sha = tests_obs["sha256"]

        if tests_obs["leaks"]:
            await self.environment.exec("rm -rf /solution /probes", user="root")
            tests_obs = await _inspect_remote_tree(self.environment, "/tests")
            final_t_sha = tests_obs["sha256"]

        if final_t_sha != exp_tests_sha:
            tests_reconciled = True
            m_cmds = [
                f"chmod {meta['mode']} -- {shlex.quote('/tests/' + rel)}"
                for rel, meta in rung["tests_entries"].items()
                if rel in t_chg
            ]
            if m_cmds:
                await self.environment.exec(" && ".join(m_cmds), user="root")
            post_t = await _inspect_remote_tree(self.environment, "/tests")
            final_t_sha = post_t["sha256"]
            if final_t_sha != exp_tests_sha or post_t["leaks"]:
                raise RuntimeError(
                    f"Verifier /tests hash mismatch on {tid}: got {final_t_sha}, want {exp_tests_sha}, "
                    f"missing={t_miss}, unexpected={t_unexp}, changed={t_chg}, leaks={post_t['leaks']}"
                )
        elif tests_obs["leaks"]:
            raise RuntimeError(
                f"Verifier /tests leak check failed on {tid}: leaks={tests_obs['leaks']}"
            )

        v_receipt = {
            "ts": datetime.now(UTC).isoformat(),
            "task_id": tid,
            "role": "verifier_tests_staged",
            "session_id": getattr(self.environment, "session_id", ""),
            "sandbox_id": getattr(getattr(self.environment, "_sandbox", None), "id", None),
            "expected_tests_sha256": exp_tests_sha,
            "stock_tests_sha256": tests_obs["sha256"],
            "final_tests_sha256": final_t_sha,
            "stock_exact_match": tests_obs["sha256"] == exp_tests_sha,
            "reconciliation_used": tests_reconciled,
            "stock_missing": t_miss,
            "stock_unexpected": t_unexp,
            "stock_changed": t_chg,
            "leaks_after_check": [],
        }
        safe_vsid = re.sub(
            r"[^A-Za-z0-9_.-]+", "_", str(getattr(self.environment, "session_id", "") or "nosid")
        )[:48]
        v_file = receipts_dir / f"{tid}__verifier_tests_staged__{safe_vsid}__{time.time_ns()}.json"
        v_file.write_text(json.dumps(v_receipt, indent=2) + "\n", encoding="utf-8")

        prev_skip = self._skip_tests_upload
        self._skip_tests_upload = True
        try:
            return await orig_verify(self)
        finally:
            self._skip_tests_upload = prev_skip

    verifier_mod.Verifier.verify = _guarded_verify  # type: ignore[method-assign]
