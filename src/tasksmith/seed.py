"""SeedEnvelope intake and multi-manifest HoldoutScreener (`tasksmith seed`)."""

from __future__ import annotations

import hashlib
import json
import re
import tomllib
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tasksmith.models import (
    BorrowedReceipt,
    HoldoutScreenResult,
    InteractionProfile,
    SeedEnvelope,
    TrackKind,
)

_WORD_RE = re.compile(r"[a-z0-9]+")
_PINNED_FROM_RE = re.compile(
    r"^\s*FROM\s+(?:--platform=\S+\s+)?(\S+)", re.IGNORECASE | re.MULTILINE
)
_GITHUB_SLUG_IN_TEXT_RE = re.compile(
    r"(?:https?://(?:www\.)?|git@)github\.com[:/]([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?(?:[\s\"'<>/?#]|$)",
    re.IGNORECASE,
)

# Common OSS-Fuzz and upstream package aliases for two-phase holdout screening.
OSS_FUZZ_REPO_ALIASES: dict[str, str] = {
    "librabbitmq": "alanxz/rabbitmq-c",
    "rabbitmq-c": "alanxz/rabbitmq-c",
    "pcapplusplus": "the-tcpdump-group/libpcap",
    "libpcap": "the-tcpdump-group/libpcap",
    "libtiff": "libtiff/libtiff",
    "jsoncpp": "open-source-parsers/jsoncpp",
    "nlohmann_json": "nlohmann/json",
    "hiredis": "redis/hiredis",
    "libical": "libical/libical",
    "libspng": "randy408/libspng",
    "fasthttp": "valyala/fasthttp",
    "gitpython": "gitpython-developers/gitpython",
}


def resolve_repo_alias(repo_or_name: str) -> str:
    """Resolve OSS-Fuzz or package aliases into canonical `owner/repo` slugs."""
    slug = normalize_repo_slug(repo_or_name)
    if slug in OSS_FUZZ_REPO_ALIASES:
        return OSS_FUZZ_REPO_ALIASES[slug]
    short = slug.rsplit("/", 1)[-1]
    if short in OSS_FUZZ_REPO_ALIASES:
        return OSS_FUZZ_REPO_ALIASES[short]
    return slug


def extract_workspace_repo_identities(workspace_dir: Path) -> set[str]:
    """Inspect starter workspace manifests to recover repo identities hidden behind `unknown` metadata."""
    identities: set[str] = set()
    if not workspace_dir.is_dir():
        return identities

    manifest_names = {
        "go.mod",
        "package.json",
        "Cargo.toml",
        "pom.xml",
        "pyproject.toml",
        "setup.cfg",
    }
    checked = 0
    for path in sorted(workspace_dir.rglob("*")):
        if checked >= 40:
            break
        if not path.is_file():
            continue
        is_git_cfg = path.name == "config" and path.parent.name == ".git"
        if not is_git_cfg and path.name not in manifest_names:
            continue
        if path.stat().st_size > 128_000:
            continue
        checked += 1
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for m in _GITHUB_SLUG_IN_TEXT_RE.finditer(text):
            slug = normalize_repo_slug(m.group(1))
            if slug:
                identities.add(slug)
                identities.add(resolve_repo_alias(slug))
        if path.name == "go.mod":
            m_mod = re.search(
                r"^\s*module\s+github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", text, re.M
            )
            if m_mod:
                identities.add(normalize_repo_slug(m_mod.group(1)))
    return {s for s in identities if s}


def normalize_identifier(value: str) -> str:
    """Normalize an identifier to lowercase alphanumeric tokens joined by hyphens."""
    return "-".join(_WORD_RE.findall((value or "").lower()))


def normalize_prose(value: str) -> str:
    return " ".join(_WORD_RE.findall((value or "").lower()))


def prose_sha256(value: str) -> str:
    return hashlib.sha256(normalize_prose(value).encode("utf-8")).hexdigest()


def word_shingles(value: str, n: int = 7, max_sample: int = 250) -> set[str]:
    words = _WORD_RE.findall((value or "").lower())
    if len(words) < n:
        return set()
    grams = sorted({" ".join(words[i : i + n]) for i in range(len(words) - n + 1)})
    if len(grams) > max_sample:
        step = max(1, len(grams) // max_sample)
        grams = grams[::step][:max_sample]
    return set(grams)


def seta_parent_stem(task_id: str) -> str:
    return re.sub(r"__(b|d)\d+$", "", task_id or "")


def normalize_repo_slug(repo_or_url: str) -> str:
    text = (repo_or_url or "").strip().rstrip("/")
    text = re.sub(r"^https?://(?:www\.)?github\.com/", "", text, flags=re.IGNORECASE)
    if text.endswith(".git"):
        text = text[:-4]
    parts = [p for p in text.split("/") if p]
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[1]}".lower()
    return text.lower()


def normalize_pr_url(url: str) -> str:
    text = (url or "").strip().rstrip("/")
    m = re.match(
        r"^https?://(?:www\.)?github\.com/([^/]+/[^/]+/pull/\d+)", text, flags=re.IGNORECASE
    )
    if m:
        return f"https://github.com/{m.group(1).lower()}"
    return text.lower()


def compute_bundle_sha256(bundle_dir: Path) -> str:
    """Compute a deterministic SHA-256 digest over all regular files in a Harbor bundle."""
    h = hashlib.sha256()
    for path in sorted(p for p in bundle_dir.rglob("*") if p.is_file()):
        if "__pycache__" in path.parts or path.suffix == ".pyc" or ".git" in path.parts:
            continue
        rel = path.relative_to(bundle_dir).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def seed_from_harbor_bundle(
    bundle_dir: Path,
    *,
    track_hint: TrackKind | None = None,
    historical_solved: int | None = None,
    historical_attempts: int | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> SeedEnvelope:
    """Ingest an existing Harbor task directory into a normalized `SeedEnvelope`."""
    bundle_dir = bundle_dir.resolve()
    toml_path = bundle_dir / "task.toml"
    if not toml_path.is_file():
        raise FileNotFoundError(f"Missing task.toml in Harbor bundle: {bundle_dir}")

    toml_data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    inst_path = bundle_dir / "instruction.md"
    instruction = inst_path.read_text(encoding="utf-8") if inst_path.is_file() else ""

    env_cfg = toml_data.get("environment") or {}
    docker_image = env_cfg.get("docker_image")
    if not docker_image and (bundle_dir / "environment" / "Dockerfile").is_file():
        df_txt = (bundle_dir / "environment" / "Dockerfile").read_text(encoding="utf-8")
        m = _PINNED_FROM_RE.search(df_txt)
        if m:
            docker_image = m.group(1)

    meta = toml_data.get("metadata") or {}
    r2e = meta.get("repo2env") or {}
    apex = meta.get("apex_gap") or {}

    has_merged_head = (bundle_dir / "tests" / "source").is_dir() and (
        (bundle_dir / "solution" / "reference").is_dir()
        or (bundle_dir / "tests" / "contract.json").is_file()
    )
    inferred_track: TrackKind = track_hint or ("track1" if (has_merged_head or r2e) else "track2")

    source_pr_url = str(r2e.get("source_url") or meta.get("source_pr_url") or "")
    source_repo = str(r2e.get("repository") or meta.get("source_repo") or "")
    if not source_repo and source_pr_url:
        source_repo = normalize_repo_slug(source_pr_url)
    source_dataset = str(apex.get("source") or meta.get("source_dataset") or "")
    license_spdx = str(
        meta.get("license") or apex.get("source_license") or r2e.get("license") or "Apache-2.0"
    )
    family_key = str(
        apex.get("template_family")
        or meta.get("family_key")
        or source_repo
        or seta_parent_stem(bundle_dir.name)
    )
    split_group_id = str(
        meta.get("split_group_id")
        or meta.get("parent_family_id")
        or (
            f"{resolve_repo_alias(source_repo)}@{r2e.get('base_commit')}"
            if source_repo and r2e.get("base_commit")
            else ""
        )
        or family_key
        or seta_parent_stem(bundle_dir.name)
    )
    pool = str(meta.get("pool") or meta.get("category") or "")
    raw_profile = meta.get("interaction_profile")
    inferred_profile: InteractionProfile | None = None
    if isinstance(raw_profile, str) and raw_profile:
        inferred_profile = raw_profile  # type: ignore[assignment]
    elif has_merged_head or r2e:
        inferred_profile = "full_repo_patch"
    elif any((bundle_dir / "environment").rglob("*.xlsx")):
        inferred_profile = "workbook_recalc"
    elif pool:
        inferred_profile = "terminal_workflow"

    bundle_sha = compute_bundle_sha256(bundle_dir)
    hist_rate: float | None = None
    if historical_solved is not None and historical_attempts and historical_attempts > 0:
        hist_rate = round(historical_solved / historical_attempts, 4)

    return SeedEnvelope(
        seed_id=bundle_dir.name,
        kind="harbor_bundle",
        track_hint=inferred_track,
        license_spdx=license_spdx,
        source_repo=source_repo,
        source_dataset=source_dataset,
        source_pr_url=source_pr_url,
        family_key=family_key,
        split_group_id=split_group_id,
        pool=pool,
        interaction_profile=inferred_profile,
        instruction_preview=instruction[:500],
        content_sha256=bundle_sha,
        payload={
            "bundle_path": str(bundle_dir),
            "bundle_sha256": bundle_sha,
            "docker_image": docker_image,
            "workdir": str(env_cfg.get("workdir") or "/workspace"),
            "has_merged_head_tests_source": has_merged_head,
            "historical_pass_rate": hist_rate,
            "historical_solved": historical_solved,
            "historical_attempts": historical_attempts,
        },
        metadata={**(extra_metadata or {})},
    )


def seed_from_record(record: dict[str, Any]) -> SeedEnvelope:
    """Build a `SeedEnvelope` from a structured JSON/dict specification for any supported seed kind."""
    if "content_sha256" not in record:
        canonical = json.dumps(record.get("payload", record), sort_keys=True).encode("utf-8")
        record = {**record, "content_sha256": hashlib.sha256(canonical).hexdigest()}
    if "track_hint" not in record:
        kind = record.get("kind")
        record = {
            **record,
            "track_hint": (
                "track1"
                if kind
                in ("git_pr_or_chain", "repo_snapshot", "advisory_cve_fix", "arvo_fix_inversion")
                else "track2"
            ),
        }
    if not record.get("split_group_id"):
        payload = record.get("payload") or {}
        repo = str(
            record.get("source_repo") or payload.get("repo_url") or payload.get("project") or ""
        )
        split_id = (
            resolve_repo_alias(repo)
            if repo
            else str(record.get("family_key") or seta_parent_stem(str(record.get("seed_id") or "")))
        )
        record = {**record, "split_group_id": split_id}
    return SeedEnvelope.model_validate(record)


def validate_borrowed_receipt(
    bundle_dir: Path,
    receipt: BorrowedReceipt,
    *,
    holdout_manifest_sha256: str,
    required_controls: Sequence[str] = ("noop", "oracle", "replay"),
) -> bool:
    """Verify that a borrowed validation receipt still matches the bundle, image, and holdout manifest."""
    if receipt.holdout_manifest_sha256 != holdout_manifest_sha256:
        return False
    if compute_bundle_sha256(bundle_dir) != receipt.bundle_sha256:
        return False
    toml_path = bundle_dir / "task.toml"
    if toml_path.is_file():
        td = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        img = str((td.get("environment") or {}).get("docker_image") or "").strip()
        if img and img != receipt.docker_image:
            return False
    return set(required_controls).issubset(set(receipt.controls_passed))


def assert_zero_split_overlap(splits: dict[str, Sequence[str]]) -> None:
    """Raise ValueError if any `split_group_id` appears in more than one dataset split."""
    seen: dict[str, str] = {}
    collisions: list[str] = []
    for split_name, group_ids in sorted(splits.items()):
        for gid in set(group_ids):
            if not gid:
                continue
            prev = seen.get(gid)
            if prev is not None and prev != split_name:
                collisions.append(f"{gid!r} in both {prev!r} and {split_name!r}")
            else:
                seen[gid] = split_name
    if collisions:
        raise ValueError(f"Cross-split group overlap detected: {collisions[:10]}")


class HoldoutScreener:
    """Zero-overlap holdout screener across benchmark manifests, dev panels, and instruction shingles."""

    def __init__(self) -> None:
        self.manifest_count = 0
        self._manifest_digests: list[str] = []
        self.raw_ids: set[str] = set()
        self.norm_ids: set[str] = set()
        self.family_keys: set[str] = set()
        self.seta_stems: set[str] = set()
        self.holdout_repos: set[str] = set()
        self.holdout_prs: set[str] = set()
        self.excluded_sources: set[str] = set()
        self.distinctive_slugs: set[str] = set()
        self.instruction_hashes: set[str] = set()
        self.shingle_index: dict[str, list[str]] = defaultdict(list)
        self.shingle_sizes: dict[str, int] = {}

    @property
    def manifest_sha256(self) -> str:
        """Deterministic digest over all loaded holdout manifests (for borrowed-receipt invalidation)."""
        h = hashlib.sha256()
        for d in sorted(self._manifest_digests):
            h.update(d.encode("utf-8"))
            h.update(b"\n")
        return h.hexdigest()

    def _add_holdout_repo(self, repo: str) -> None:
        slug = normalize_repo_slug(repo)
        if slug:
            self.holdout_repos.add(slug)
            resolved = resolve_repo_alias(slug)
            if resolved:
                self.holdout_repos.add(resolved)

    def _add_task_id(self, task_id: str, *, distinct_slug: bool = False) -> None:
        cleaned = (task_id or "").strip()
        if not cleaned:
            return
        low = cleaned.lower()
        self.raw_ids.add(low)
        short = low.rsplit("/", 1)[-1]
        self.raw_ids.add(short)
        norm = normalize_identifier(short)
        if norm:
            self.norm_ids.add(norm)
        if distinct_slug and len(short) >= 12 and "-" in short:
            self.distinctive_slugs.add(short)

    def add_instruction(self, ref_id: str, text: str) -> None:
        if len((text or "").strip()) < 40:
            return
        self.instruction_hashes.add(prose_sha256(text))
        sh = word_shingles(text, n=7)
        if sh:
            self.shingle_sizes[ref_id] = len(sh)
            for gram in sh:
                if len(self.shingle_index[gram]) < 30:
                    self.shingle_index[gram].append(ref_id)

    def load_manifest(self, path: Path) -> None:
        """Ingest a JSON or JSONL holdout manifest into the exclusion index."""
        if not path.is_file():
            raise FileNotFoundError(f"Holdout manifest not found: {path}")
        self.manifest_count += 1
        self._manifest_digests.append(hashlib.sha256(path.read_bytes()).hexdigest())

        if path.suffix == ".jsonl":
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                tid = str(row.get("task_id") or row.get("id") or row.get("name") or "")
                self._add_task_id(tid)
                if row.get("instruction"):
                    self.add_instruction(tid or path.stem, str(row["instruction"]))
            return

        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            for entry in data:
                if isinstance(entry, str):
                    self._add_task_id(entry)
                elif isinstance(entry, dict):
                    tid = str(entry.get("task_id") or entry.get("name") or entry.get("id") or "")
                    self._add_task_id(tid)
                    if entry.get("instruction"):
                        self.add_instruction(tid or path.stem, str(entry["instruction"]))
            return

        if not isinstance(data, dict):
            return

        # 1. Terminal-Bench / holdouts.json format
        for ds in data.get("strict_holdout_datasets") or []:
            self.excluded_sources.add(str(ds).strip().lower())
            self.holdout_repos.add(normalize_repo_slug(str(ds)))
        for row in data.get("tb4_1_tasks") or []:
            if isinstance(row, dict):
                self._add_task_id(str(row.get("name") or ""), distinct_slug=True)
                self._add_task_id(str(row.get("short_name") or ""), distinct_slug=True)
        for name in data.get("tb2_1_task_names") or []:
            self._add_task_id(str(name), distinct_slug=True)

        # 2. Dev panel format (tasks + disjointness_guards)
        guards = data.get("disjointness_guards") or {}
        for tid in guards.get("excluded_termgrade_task_ids") or []:
            self._add_task_id(str(tid))
        for tid in guards.get("excluded_seta_task_ids") or []:
            self._add_task_id(str(tid))
            self.seta_stems.add(seta_parent_stem(str(tid)).lower())
        for stem in guards.get("excluded_seta_parent_stems") or []:
            self.seta_stems.add(str(stem).strip().lower())
        for kg in guards.get("excluded_smoldataenvs_kaggle_datasets_in_panel") or []:
            self.excluded_sources.add(str(kg).strip().lower())
            self.family_keys.add(str(kg).strip().lower())

        for row in data.get("tasks") or []:
            if isinstance(row, dict):
                for k in ("task_id", "name", "short_name"):
                    if row.get(k):
                        self._add_task_id(str(row[k]))
                if row.get("family_key"):
                    self.family_keys.add(str(row["family_key"]).strip().lower())
                if row.get("instruction"):
                    self.add_instruction(
                        str(row.get("task_id") or "panel"), str(row["instruction"])
                    )

        # 3. Benchmark profile format (swe-bench-verified, sec-bench-pro, cwe-bench, apex-agents, original-benchmarks)
        for key in (
            "holdout_repos",
            "all_excluded_repo_slugs",
            "excluded_repos",
            "private_repo_origin",
        ):
            vals = data.get(key)
            if isinstance(vals, dict):
                for v in vals.values():
                    self._add_holdout_repo(str(v))
            elif isinstance(vals, list):
                for repo in vals:
                    self._add_holdout_repo(str(repo))
        for pr in data.get("holdout_prs") or []:
            self.holdout_prs.add(normalize_pr_url(str(pr)))
        for tid in data.get("holdout_task_ids") or []:
            self._add_task_id(str(tid))
        for src in data.get("excluded_sources") or []:
            if isinstance(src, str):
                self.excluded_sources.add(src.strip().lower())
            elif isinstance(src, dict):
                for k in ("repo", "name", "dataset", "source"):
                    if src.get(k):
                        self.excluded_sources.add(str(src[k]).strip().lower())
        for bench in data.get("benchmarks") or []:
            if isinstance(bench, dict):
                hd = bench.get("holdout_dataset")
                if isinstance(hd, dict) and hd.get("repo"):
                    self.excluded_sources.add(str(hd["repo"]).strip().lower())
                if bench.get("repository"):
                    self._add_holdout_repo(str(bench["repository"]))

    @classmethod
    def from_manifests(cls, paths: Sequence[Path | str]) -> HoldoutScreener:
        screener = cls()
        for p in paths:
            screener.load_manifest(Path(p))
        return screener

    def screen_fields(
        self,
        *,
        subject_id: str,
        qualified_name: str = "",
        source_repo: str = "",
        source_dataset: str = "",
        source_pr_url: str = "",
        family_key: str = "",
        instruction: str = "",
        shingle_jaccard_limit: float = 0.35,
    ) -> HoldoutScreenResult:
        violations: list[str] = []

        for cand in (
            subject_id,
            qualified_name,
            qualified_name.rsplit("/", 1)[-1] if qualified_name else "",
        ):
            if not cand:
                continue
            low = cand.lower()
            norm = normalize_identifier(low.rsplit("/", 1)[-1])
            stem = seta_parent_stem(low.rsplit("/", 1)[-1])
            if low in self.raw_ids:
                violations.append(f"holdout_id_match:{cand}")
            elif norm and len(norm) >= 6 and norm in self.norm_ids:
                violations.append(f"holdout_normalized_id_match:{norm}")
            if stem and stem in self.seta_stems:
                violations.append(f"holdout_seta_stem_match:{stem}")

        if source_repo:
            for slug in (normalize_repo_slug(source_repo), resolve_repo_alias(source_repo)):
                if slug and slug in self.holdout_repos:
                    violations.append(f"holdout_repo_match:{slug}")
                if slug and slug in self.excluded_sources:
                    violations.append(f"excluded_source_repo:{slug}")

        if source_dataset:
            ds_low = source_dataset.strip().lower()
            if ds_low in self.excluded_sources:
                violations.append(f"excluded_dataset_match:{ds_low}")

        if source_pr_url:
            pr_norm = normalize_pr_url(source_pr_url)
            if pr_norm in self.holdout_prs:
                violations.append(f"holdout_pr_match:{pr_norm}")
            pr_repo = normalize_repo_slug(source_pr_url)
            if pr_repo and pr_repo in self.holdout_repos:
                violations.append(f"holdout_pr_repo_match:{pr_repo}")

        if family_key and family_key.strip().lower() in self.family_keys:
            violations.append(f"holdout_family_key_match:{family_key}")

        max_jacc = 0.0
        if len((instruction or "").strip()) >= 40:
            inst_low = instruction.lower()
            for slug in sorted(self.distinctive_slugs):
                if slug in inst_low:
                    violations.append(f"holdout_slug_in_instruction:{slug}")
                    break
            if prose_sha256(instruction) in self.instruction_hashes:
                violations.append("holdout_exact_instruction_hash")
            elif self.shingle_index:
                sh = word_shingles(instruction, n=7)
                if len(sh) >= 8:
                    hits: Counter[str] = Counter()
                    for g in sh:
                        for ref_id in self.shingle_index.get(g, ()):
                            hits[ref_id] += 1
                    if hits:
                        best_ref, ov = hits.most_common(1)[0]
                        denom = len(sh) + self.shingle_sizes.get(best_ref, 0) - ov
                        max_jacc = round(ov / denom, 4) if denom > 0 else 0.0
                        if ov >= 8 and max_jacc >= shingle_jaccard_limit:
                            violations.append(
                                f"holdout_instruction_near_dup:{best_ref}:jaccard={max_jacc}"
                            )

        deduped = list(dict.fromkeys(violations))
        return HoldoutScreenResult(
            subject_id=subject_id,
            passed=len(deduped) == 0,
            violations=deduped,
            checked_manifests=self.manifest_count,
            max_shingle_jaccard=max_jacc,
        )

    def screen_envelope(self, env: SeedEnvelope) -> HoldoutScreenResult:
        pr_url = env.source_pr_url
        if not pr_url and env.kind == "git_pr_or_chain":
            prs = env.payload.get("pr_urls") or []
            pr_url = str(prs[0]) if prs else ""
        return self.screen_fields(
            subject_id=env.seed_id,
            source_repo=env.source_repo or str(env.payload.get("repo_url") or ""),
            source_dataset=env.source_dataset,
            source_pr_url=pr_url,
            family_key=env.family_key,
            instruction=env.instruction_preview,
        )

    def screen_bundle(self, bundle_dir: Path) -> HoldoutScreenResult:
        env = seed_from_harbor_bundle(bundle_dir)
        toml_data = tomllib.loads((bundle_dir / "task.toml").read_text(encoding="utf-8"))
        qname = str((toml_data.get("task") or {}).get("name") or "")
        full_inst = (
            (bundle_dir / "instruction.md").read_text(encoding="utf-8")
            if (bundle_dir / "instruction.md").is_file()
            else ""
        )
        res = self.screen_fields(
            subject_id=bundle_dir.name,
            qualified_name=qname,
            source_repo=env.source_repo,
            source_dataset=env.source_dataset,
            source_pr_url=env.source_pr_url,
            family_key=env.family_key,
            instruction=full_inst,
        )
        # Phase 2: inspect starter workspace manifests (.git/config, go.mod, package.json, etc.)
        # to catch holdout repos hidden behind `unknown` metadata or OSS-Fuzz aliases.
        ws_ids = extract_workspace_repo_identities(bundle_dir / "environment")
        extra_violations: list[str] = []
        for ident in sorted(ws_ids):
            if ident in self.holdout_repos:
                extra_violations.append(f"workspace_manifest_holdout_repo:{ident}")
        if not extra_violations:
            return res
        merged = list(dict.fromkeys([*res.violations, *extra_violations]))
        return res.model_copy(update={"passed": False, "violations": merged})
