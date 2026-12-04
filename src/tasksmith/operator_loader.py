"""Versioned operator pack loader (`operators/<track>/<operator>/prompt.md` + `examples.json`)."""

from __future__ import annotations

import json
from pathlib import Path

from tasksmith.models import ContrastiveExample, EvolutionEffort, OperatorSpec, TrackKind
from tasksmith.seed import HoldoutScreener


def default_operators_root() -> Path:
    """Locate bundled operator packs in a source checkout or installed wheel."""
    pkg_dir = Path(__file__).resolve().parent
    bundled = pkg_dir / "_bundled_operators"
    if bundled.is_dir():
        return bundled
    repo_root_ops = pkg_dir.parents[1] / "operators"
    if repo_root_ops.is_dir():
        return repo_root_ops
    raise FileNotFoundError("Could not locate tasksmith operator packs directory")


def load_operator_pack(
    track: TrackKind,
    operator_name: str,
    *,
    operators_root: Path | None = None,
    effort: EvolutionEffort = "high",
    screener: HoldoutScreener | None = None,
    max_examples: int = 2,
) -> OperatorSpec:
    """Load `prompt.md` and calibrated contrastive `examples.json`, screening examples against holdouts."""
    root = operators_root or default_operators_root()
    op_dir = root / track / operator_name
    prompt_path = op_dir / "prompt.md"
    examples_path = op_dir / "examples.json"

    if not prompt_path.is_file():
        raise FileNotFoundError(f"Operator prompt not found: {prompt_path}")

    prompt_text = prompt_path.read_text(encoding="utf-8")
    version = "1.0.0"
    examples: list[ContrastiveExample] = []

    if examples_path.is_file():
        raw = json.loads(examples_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            version = str(raw.get("version") or version)
            items = raw.get("examples") or []
        elif isinstance(raw, list):
            items = raw
        else:
            items = []

        for item in items:
            ex = ContrastiveExample.model_validate(item)
            if screener is not None:
                res = screener.screen_fields(
                    subject_id=ex.example_id,
                    instruction=ex.sample_instruction,
                )
                if not res.passed:
                    raise ValueError(
                        f"Contrastive example {ex.example_id!r} failed holdout screen: {res.violations}"
                    )
            examples.append(ex)
            if len(examples) >= max_examples:
                break

    return OperatorSpec(
        track=track,
        name=operator_name,
        version=version,
        effort=effort,
        prompt_text=prompt_text,
        examples=examples,
    )


def format_contrastive_examples(examples: list[ContrastiveExample]) -> str:
    if not examples:
        return ""
    blocks: list[str] = ["## Calibrated Contrastive Evolution Examples"]
    for idx, ex in enumerate(examples, 1):
        blocks.append(
            f"### Example {idx} ({ex.domain}: calibrated parent {ex.calibrated_parent_pass_rate:.0%} -> "
            f"child {ex.calibrated_child_pass_rate:.0%})\n"
            f"- **Parent baseline:** {ex.parent_summary}\n"
            f"- **ANTI-PATTERN (do NOT do):** {ex.bad_evolution_anti_pattern}\n"
            f"- **TARGET PATTERN (do this):** {ex.good_evolution_pattern}\n"
            f"- **Colleague-handoff `instruction.md` style:**\n```markdown\n{ex.sample_instruction.strip()}\n```"
        )
    return "\n\n".join(blocks)
