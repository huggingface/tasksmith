import asyncio
import json
from copy import deepcopy

from tasksmith.context_budget import MARKER, fit_tool_observations


async def count_rendered(request):
    # Stand in for a serving tokenizer that counts tools and formatting as well as messages.
    return len(json.dumps(request, ensure_ascii=False).encode())


def bounded(request, context_window, generation_tokens=128, cap=8192):
    return asyncio.run(
        fit_tool_observations(
            request,
            count_tokens=count_rendered,
            context_window=context_window,
            generation_tokens=generation_tokens,
            per_tool_bytes=cap,
        )
    )


def test_fitting_read_is_identical_even_when_a_single_tool_exceeds_the_cap():
    request = {"messages": [{"role": "tool", "content": "row\n" * 2300}]}
    result = bounded(request, 16384)
    assert result.request is request
    assert result.fits and result.changed_message_indices == ()
    assert result.prompt_tokens == result.original_prompt_tokens


def test_oversized_read_preserves_tool_identifiers_messages_and_utf8_boundaries():
    content = [
        {"type": "text", "text": "first line\n" + "表" * 1000},
        {"type": "image_url", "image_url": {"url": "fixture:chart"}},
        {"type": "text", "text": "∑" * 900 + "\nlast line"},
    ]
    request = {
        "tools": [{"type": "function", "function": {"name": "read"}}],
        "messages": [
            {"role": "system", "content": "Use the supplied data."},
            {"role": "user", "content": "Summarize the observations."},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "r", "type": "function", "function": {"name": "read", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "r", "content": content},
        ],
    }
    original = deepcopy(request)
    result = bounded(request, 1400, cap=512)
    assert result.fits and result.original_prompt_tokens > 1400
    assert result.prompt_tokens + result.generation_tokens <= 1400
    assert request == original
    assert result.request["messages"][:3] == request["messages"][:3]
    assert result.request["tools"] == request["tools"]
    returned = result.request["messages"][3]
    assert returned["tool_call_id"] == "r"
    parts = returned["content"]
    assert parts[1] == content[1]
    text = parts[0]["text"] + parts[2]["text"]
    assert text.startswith("first line\n") and text.endswith("\nlast line")
    assert text.count(MARKER) == 1 and "\ufffd" not in text
    assert result.changed_message_indices == (3,)
    assert result.retained_tool_bytes == len(text.encode()) <= 512


def test_history_is_budgeted_jointly_and_short_results_survive():
    contents = ["a" * 1200, "OK", "b" * 1350, "c" * 1400]
    request = {
        "messages": [
            {"role": "tool", "tool_call_id": str(i), "content": content}
            for i, content in enumerate(contents)
        ]
    }
    result = bounded(request, 1400, cap=1200)
    assert result.fits and result.prompt_tokens + 128 <= 1400
    assert result.tool_messages == 4 and result.changed_message_indices == (0, 2, 3)
    assert result.request["messages"][1] == request["messages"][1]


def test_unfit_protected_content_is_reported():
    request = {
        "messages": [
            {"role": "user", "content": "spec" * 400},
            {"role": "tool", "content": "data" * 800},
        ]
    }
    result = bounded(request, 1200)
    assert result.fits is False
    assert result.request["messages"][0] == request["messages"][0]
    assert result.prompt_tokens + result.generation_tokens > 1200
