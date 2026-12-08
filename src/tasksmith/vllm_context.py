"""Count model-visible chat tokens with the vLLM chat-completions renderer."""

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol


class HTTPResponse(Protocol):
    status_code: int

    def json(self) -> dict: ...


@dataclass(frozen=True)
class RenderedPrompt:
    count: int
    token_ids: list[int] | None


async def render_vllm_prompt(
    post: Callable[..., Awaitable[HTTPResponse]],
    request: dict,
    *,
    context_window: int,
) -> RenderedPrompt:
    """Render without decoding; recover an exact input count from native length errors.

    Pass an async HTTP client's post method bound to the engine root. Sampling one
    token is reserved only on the rendering request. The caller's inference request
    is never changed. Reject lower bounds, character counts and unrelated errors.
    """
    if type(context_window) is not int or context_window < 2:
        raise ValueError("Invalid served context window")
    query = dict(request)
    for name in (
        "max_tokens",
        "max_completion_tokens",
        "max_output_tokens",
        "min_tokens",
        "stream_options",
    ):
        query.pop(name, None)
    query.update(max_tokens=1, stream=False)
    response = await post("/v1/chat/completions/render", json=query)
    body = response.json()
    if response.status_code == 200:
        ids = body.get("token_ids") if isinstance(body, dict) else None
        if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError("Invalid token IDs from vLLM chat renderer")
        return RenderedPrompt(len(ids), ids)
    error = body.get("error", body) if isinstance(body, dict) else {}
    message = str(error.get("message", "")) if isinstance(error, dict) else ""
    match = re.search(
        r"maximum context length is (\d+) tokens\. However, your prompt contains (\d+) input tokens, which exceeds this limit",
        message,
    )
    if response.status_code == 400 and match:
        window, count = map(int, match.groups())
        if window == context_window and count > window:
            return RenderedPrompt(count, None)
    if (
        response.status_code == 400
        and re.search(r"max_tokens must be at least 1, got 0\.", message)
        and isinstance(error, dict)
        and error.get("param", error.get("parameter")) in (None, "max_tokens")
    ):
        # Input-length validation ran first, so the input did not exceed the window.
        # If truncating it to window-1 leaves exactly that many tokens and restores
        # the requested one-token reservation, the original occupied the final slot.
        check = await post(
            "/v1/chat/completions/render",
            json={**query, "truncate_prompt_tokens": context_window - 1},
        )
        clipped = check.json()
        ids = clipped.get("token_ids") if isinstance(clipped, dict) else None
        if (
            check.status_code == 200
            and isinstance(ids, list)
            and len(ids) == context_window - 1
            and all(type(i) is int and i >= 0 for i in ids)
        ):
            return RenderedPrompt(context_window, None)
    raise ValueError(
        f"Exact vLLM chat render unavailable (HTTP {response.status_code}): {message[:240]}"
    )
