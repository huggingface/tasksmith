import asyncio
from copy import deepcopy
from dataclasses import dataclass

import pytest

from tasksmith.vllm_context import render_vllm_prompt


@dataclass
class Response:
    status_code: int
    body: dict

    def json(self):
        return self.body


def render(request, replies, window=128):
    seen = []

    async def post(path, *, json):
        seen.append((path, json))
        return replies[len(seen) - 1]

    return asyncio.run(render_vllm_prompt(post, request, context_window=window)), seen


def test_counts_chat_render_and_preserves_original_inference_request():
    request = {
        "model": "fixture",
        "messages": [{"role": "user", "content": "Read the workbook."}],
        "tools": [{"type": "function", "function": {"name": "read"}}],
        "chat_template_kwargs": {"reasoning_effort": "none"},
        "max_completion_tokens": 64,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    original = deepcopy(request)
    result, [(path, query)] = render(request, [Response(200, {"token_ids": [11, 12, 13]})])
    assert result.count == 3 and result.token_ids == [11, 12, 13]
    assert path == "/v1/chat/completions/render" and query["max_tokens"] == 1
    assert not query["stream"] and "max_completion_tokens" not in query
    assert "stream_options" not in query
    assert all(query[k] == request[k] for k in ("messages", "tools", "chat_template_kwargs"))
    assert request == original


def test_reads_exact_native_count_from_an_oversized_prompt():
    response = Response(
        400,
        {
            "error": {
                "message": (
                    "This model's maximum context length is 128 tokens. However, your prompt contains "
                    "143 input tokens, which exceeds this limit even without any output tokens."
                )
            }
        },
    )
    result, _ = render({"messages": []}, [response])
    assert result.count == 143 and result.token_ids is None


def test_full_window_requires_a_corroborating_render():
    full = Response(
        400, {"error": {"message": "max_tokens must be at least 1, got 0.", "param": "max_tokens"}}
    )
    result, calls = render({"messages": []}, [full, Response(200, {"token_ids": list(range(127))})])
    assert result.count == 128 and result.token_ids is None
    assert calls[1][1]["truncate_prompt_tokens"] == 127
    with pytest.raises(ValueError):
        render({"messages": []}, [full, Response(200, {"token_ids": [15]})])


@pytest.mark.parametrize(
    "reply",
    [
        Response(200, {"token_ids": [True]}),
        Response(400, {"error": {"message": "Invalid tool call"}}),
        Response(503, {"error": {"message": "Unavailable"}}),
    ],
)
def test_rejects_unmeasured_requests(reply):
    with pytest.raises(ValueError):
        render({"messages": []}, [reply])
