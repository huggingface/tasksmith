"""OpenAI-compatible LLM Router client, cross-family guard, secret redaction, and JSONL trajectory logger."""

from __future__ import annotations

import contextlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_HF_ROUTER_URL = "https://router.huggingface.co/v1/chat/completions"

DEFAULT_AUTHOR_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
DEFAULT_REVIEWER_MODEL = "zai-org/GLM-5.3"
DEFAULT_REVIEWER_FALLBACK = "moonshotai/Kimi-K3.1-Pro"
DEFAULT_QUALIFY_MODEL = "Qwen/Qwen3-32B"
DEFAULT_QWEN4_MODEL = DEFAULT_QUALIFY_MODEL
DEFAULT_QWEN4_MAX_TOKENS = 24576

_SECRET_RE = re.compile(
    r"hf_[A-Za-z0-9]{16,}|sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{16,}"
    r"|github_pat_[A-Za-z0-9_]{16,}|AKIA[0-9A-Z]{16}|(?i:bearer)\s+[A-Za-z0-9._~+/=-]{16,}"
)

_FILE_BLOCK_RE = re.compile(
    r"<<<FILE:\s*([^\n>]+?)\s*>>>\r?\n(.*?)\r?\n<<<END_FILE>>>",
    re.DOTALL,
)
_FILE_HEADER_RE = re.compile(r"^<<<FILE:\s*([^\n>]+?)\s*>>>[ \t]*\r?$", re.MULTILINE)

_FAMILY_ALIASES = {
    "deepseek-ai": "deepseek",
    "deepseek": "deepseek",
    "qwen": "qwen",
    "alibaba": "qwen",
    "zai-org": "glm",
    "thudm": "glm",
    "glm": "glm",
    "moonshotai": "kimi",
    "kimi": "kimi",
    "mistralai": "mistral",
    "meta-llama": "llama",
    "google": "gemini",
    "openai": "openai",
    "anthropic": "anthropic",
    "thinkingmachines": "inkling",
}


def redact_secrets(text: str) -> str:
    """Strip token-like credentials before writing logs, exceptions, or trajectories."""
    return _SECRET_RE.sub("[REDACTED]", text or "")


def model_family(model_id: str) -> str:
    """Resolve canonical model family from a Hub or provider model identifier."""
    cleaned = (model_id or "").strip().lower()
    if "/" in cleaned:
        org, name = cleaned.split("/", 1)
        if org in _FAMILY_ALIASES:
            return _FAMILY_ALIASES[org]
    else:
        name = cleaned
    for prefix, fam in _FAMILY_ALIASES.items():
        if name.startswith(prefix) or prefix in name:
            return fam
    return cleaned.split("/", 1)[0] if "/" in cleaned else cleaned


def ensure_distinct_model_families(author_model: str, reviewer_model: str) -> tuple[str, str]:
    """Enforce that authoring and blind parity-judge models come from distinct model families."""
    fam_a = model_family(author_model)
    fam_r = model_family(reviewer_model)
    if not fam_a or not fam_r or fam_a == fam_r:
        raise ValueError(
            f"Cross-family parity gate requires distinct model families; got author={author_model!r} ({fam_a}) "
            f"and reviewer={reviewer_model!r} ({fam_r})"
        )
    return fam_a, fam_r


def load_secret(
    key_name: str,
    *,
    env_file: Path | str | None = None,
    fallback_keys: tuple[str, ...] = (),
) -> str:
    """Read a secret from environment variables or an explicit `.env` file without logging its value.

    Checks `key_name` in `os.environ` and `env_file` FIRST before falling back to `fallback_keys`.
    """
    kv: dict[str, str] = {}
    if env_file is not None:
        ef = Path(env_file)
        if not ef.is_file():
            raise FileNotFoundError(f"Env file not found: {ef}")
        for raw_line in ef.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip().strip('"').strip("'")

    for candidate in (key_name, *fallback_keys):
        val = os.environ.get(candidate, "").strip()
        if val:
            return val
        if kv.get(candidate):
            return kv[candidate]
    raise RuntimeError(f"Required secret {key_name} is not set in environment or env_file")


class TrajectoryLogger:
    """Append-only JSONL logger for authoring, repair, sandbox execution, and parity-judge turns."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, stage: str, payload: dict[str, Any]) -> None:
        record = {
            "ts": datetime.now(UTC).isoformat(),
            "stage": stage,
            **payload,
        }
        serialized = redact_secrets(json.dumps(record, ensure_ascii=False))
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(serialized + "\n")


class RouterLLMClient:
    """Stdlib HTTP client for HF Inference Router (or any OpenAI-compatible chat endpoint)."""

    def __init__(
        self,
        *,
        token: str,
        endpoint_url: str = DEFAULT_HF_ROUTER_URL,
        default_timeout: float = 240.0,
        max_retries: int = 3,
    ) -> None:
        if not token or not token.strip():
            raise ValueError("RouterLLMClient requires a non-empty bearer token")
        self._token = token.strip()
        self.endpoint_url = endpoint_url
        self.default_timeout = default_timeout
        self.max_retries = max_retries

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int = 12288,
        temperature: float = 0.2,
        timeout: float | None = None,
        extra_body: dict[str, Any] | None = None,
        trajectory: TrajectoryLogger | None = None,
        stage_label: str = "llm_call",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if extra_body:
            payload.update(extra_body)

        raw_body = json.dumps(payload).encode("utf-8")
        req_timeout = timeout if timeout is not None else self.default_timeout
        last_err: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            req = urllib.request.Request(
                self.endpoint_url,
                data=raw_body,
                headers={
                    "Authorization": f"Bearer {self._token}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=req_timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                elapsed = round(time.perf_counter() - t0, 3)
                choices = data.get("choices") or []
                if not choices:
                    raise RuntimeError(f"Empty choices returned by {model}")
                msg = choices[0].get("message") or {}
                content = msg.get("content")
                if content is None or not str(content).strip():
                    # Some reasoning models return reasoning_content if max_tokens truncated content
                    raise RuntimeError(
                        f"Empty message content from {model} (finish_reason={choices[0].get('finish_reason')})"
                    )
                result = {
                    "model": model,
                    "content": str(content),
                    "finish_reason": choices[0].get("finish_reason"),
                    "usage": data.get("usage") or {},
                    "elapsed_sec": elapsed,
                }
                if trajectory is not None:
                    trajectory.log(
                        stage_label,
                        {
                            "model": model,
                            "messages": messages,
                            "response": result["content"],
                            "finish_reason": result["finish_reason"],
                            "usage": result["usage"],
                            "elapsed_sec": elapsed,
                        },
                    )
                return result
            except urllib.error.HTTPError as exc:
                err_body = ""
                with contextlib.suppress(Exception):
                    err_body = redact_secrets(exc.read().decode("utf-8", errors="replace")[:500])
                # If reasoning_effort isn't supported by a model, retry once without extra_body
                if exc.code in (400, 422) and extra_body and "reasoning_effort" in extra_body:
                    stripped = {k: v for k, v in extra_body.items() if k != "reasoning_effort"}
                    return self.complete(
                        model=model,
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        timeout=req_timeout,
                        extra_body=stripped or None,
                        trajectory=trajectory,
                        stage_label=stage_label,
                    )
                last_err = RuntimeError(f"LLM Router HTTP {exc.code} for {model}: {err_body}")
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(min(2.5 * attempt, 10.0))
                    continue
                raise last_err from None
            except Exception as exc:
                safe_msg = redact_secrets(f"{type(exc).__name__}: {exc}")
                last_err = RuntimeError(f"LLM Router call failed for {model}: {safe_msg}")
                if attempt < self.max_retries:
                    time.sleep(min(2.5 * attempt, 10.0))
                    continue
                raise last_err from None

        assert last_err is not None
        raise last_err

    def complete_turn(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = DEFAULT_QWEN4_MAX_TOKENS,
        temperature: float = 0.7,
        timeout: float | None = None,
        extra_body: dict[str, Any] | None = None,
        trajectory: TrajectoryLogger | None = None,
        stage_label: str = "agent_turn",
    ) -> dict[str, Any]:
        """Execute one OpenAI-compatible chat turn supporting tool_calls (vLLM or HF Inference Router)."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if extra_body:
            payload.update(extra_body)

        raw_body = json.dumps(payload).encode("utf-8")
        req_timeout = timeout if timeout is not None else self.default_timeout
        last_err: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            req = urllib.request.Request(
                self.endpoint_url,
                data=raw_body,
                headers={
                    "Authorization": f"Bearer {self._token}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=req_timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                elapsed = round(time.perf_counter() - t0, 3)
                choices = data.get("choices") or []
                if not choices:
                    raise RuntimeError(f"Empty choices returned by {model}")
                msg = choices[0].get("message") or {}
                content = msg.get("content")
                tool_calls = msg.get("tool_calls") or []
                finish_reason = choices[0].get("finish_reason")
                result = {
                    "model": model,
                    "message": msg,
                    "content": "" if content is None else str(content),
                    "tool_calls": tool_calls,
                    "finish_reason": finish_reason,
                    "usage": data.get("usage") or {},
                    "elapsed_sec": elapsed,
                }
                if trajectory is not None:
                    trajectory.log(
                        stage_label,
                        {
                            "model": model,
                            "finish_reason": finish_reason,
                            "tool_call_count": len(tool_calls),
                            "usage": result["usage"],
                            "elapsed_sec": elapsed,
                        },
                    )
                return result
            except urllib.error.HTTPError as exc:
                err_body = ""
                with contextlib.suppress(Exception):
                    err_body = redact_secrets(exc.read().decode("utf-8", errors="replace")[:500])
                last_err = RuntimeError(f"LLM Router HTTP {exc.code} for {model}: {err_body}")
                if (
                    exc.code in (408, 409, 425, 429, 500, 502, 503, 504)
                    and attempt < self.max_retries
                ):
                    time.sleep(min(2.5 * attempt, 10.0))
                    continue
                raise last_err from None
            except Exception as exc:
                safe_msg = redact_secrets(f"{type(exc).__name__}: {exc}")
                last_err = RuntimeError(f"LLM Router call failed for {model}: {safe_msg}")
                if attempt < self.max_retries:
                    time.sleep(min(2.5 * attempt, 10.0))
                    continue
                raise last_err from None

        assert last_err is not None
        raise last_err

    def complete_file_blocks(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int = 16384,
        temperature: float = 0.15,
        timeout: float | None = None,
        extra_body: dict[str, Any] | None = None,
        trajectory: TrajectoryLogger | None = None,
        stage_label: str = "llm_file_blocks",
    ) -> dict[str, str]:
        """Call `complete()` expecting `<<<FILE: ...>>>` blocks, retrying once if prose omitted/truncated markers."""
        augmented = [dict(m) for m in messages]
        if augmented and augmented[-1].get("role") == "user":
            augmented[-1]["content"] = (
                augmented[-1]["content"].rstrip()
                + "\n\nCRITICAL OUTPUT RULE: Begin line 1 of your response IMMEDIATELY with `<<<FILE: ...>>>` "
                "(emit ZERO prose, ZERO analysis, and ZERO scratchpad text outside `<<<FILE: path>>> ... <<<END_FILE>>>` blocks)."
            )

        last_parse_err: Exception | None = None
        for attempt in range(2):
            call_msgs = augmented
            if attempt == 1:
                call_msgs = [
                    *augmented,
                    {
                        "role": "user",
                        "content": (
                            "FORMAT ERROR: Your previous response omitted `<<<FILE: path>>>` blocks or truncated in prose. "
                            "Start line 1 IMMEDIATELY with `<<<FILE: relative/path>>>` followed by file contents and `<<<END_FILE>>>`. "
                            "Include ZERO prose."
                        ),
                    },
                ]
            resp = self.complete(
                model=model,
                messages=call_msgs,
                max_tokens=max_tokens,
                temperature=temperature if attempt == 0 else 0.0,
                timeout=timeout,
                extra_body=extra_body,
                trajectory=trajectory,
                stage_label=stage_label if attempt == 0 else f"{stage_label}_fmt_retry",
            )
            try:
                return parse_file_blocks(resp["content"])
            except ValueError as exc:
                last_parse_err = exc
                continue
        assert last_parse_err is not None
        raise last_parse_err


def _validate_rel_block_path(raw_rel: str) -> str:
    cleaned = raw_rel.strip().strip("`").strip()
    if cleaned.startswith("./"):
        cleaned = cleaned[2:]
    p = Path(cleaned)
    if not cleaned or p.is_absolute() or ".." in p.parts:
        raise ValueError(f"Unsafe relative path in generated file block: {raw_rel!r}")
    return p.as_posix()


def parse_file_blocks(text: str) -> dict[str, str]:
    """Parse `<<<FILE: rel/path>>> ... <<<END_FILE>>>` blocks with strict path traversal checks."""
    files: dict[str, str] = {}
    for match in _FILE_BLOCK_RE.finditer(text or ""):
        rel = _validate_rel_block_path(match.group(1))
        body = match.group(2)
        if not body.endswith("\n"):
            body += "\n"
        files[rel] = body

    if files:
        return files

    # Resilient fallback when `<<<FILE: path>>>` headers are emitted without `<<<END_FILE>>>`
    headers = list(_FILE_HEADER_RE.finditer(text or ""))
    for idx, hm in enumerate(headers):
        rel = _validate_rel_block_path(hm.group(1))
        start = hm.end() + (1 if hm.end() < len(text) and text[hm.end()] == "\n" else 0)
        end = headers[idx + 1].start() if idx + 1 < len(headers) else len(text)
        chunk = text[start:end].rstrip()
        if chunk.endswith("<<<END_FILE>>>"):
            chunk = chunk[: -len("<<<END_FILE>>>")].rstrip()
        elif chunk.endswith("\n>>>"):
            chunk = chunk[:-4].rstrip()
        if not chunk.endswith("\n"):
            chunk += "\n"
        files[rel] = chunk

    if not files:
        raise ValueError("No `<<<FILE: ...>>>` blocks found in model output")
    return files


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first valid JSON object from an LLM response."""
    cleaned = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*\n(.*?)\n```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(cleaned[idx:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    raise ValueError(f"Could not parse JSON object from model response: {cleaned[:280]!r}")
