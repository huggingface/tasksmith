"""Fit text tool observations to a model's measured context budget."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

MARKER = "\n[Tool output shortened. Reread a bounded range or rerun with a row or line limit.]\n"


@dataclass(frozen=True)
class BudgetedRequest:
    request: dict
    original_prompt_tokens: int
    prompt_tokens: int
    generation_tokens: int
    tool_messages: int
    changed_message_indices: tuple[int, ...]
    original_tool_bytes: int
    retained_tool_bytes: int
    fits: bool


def _clip(parts, limit):
    """Keep head and tail across text blocks; preserve every block and its position."""
    size = sum(map(len, parts))
    if size <= limit:
        return None
    room = max(0, limit - len(MARKER.encode()))
    left, right = room - room // 4, room // 4
    end = size - right
    offset = 0
    marked = False
    result = []
    for raw in parts:
        stop = offset + len(raw)
        head = raw[: max(0, left - offset)].decode("utf-8", errors="ignore")
        tail = raw[max(0, end - offset) :].decode("utf-8", errors="ignore")
        if not marked and stop > left:
            head += MARKER
            marked = True
        result.append(head + tail)
        offset = stop
    return result


async def fit_tool_observations(
    request: dict,
    *,
    count_tokens: Callable[[dict], Awaitable[int]],
    context_window: int,
    generation_tokens: int,
    per_tool_bytes: int = 8192,
) -> BudgetedRequest:
    """Apply a per-tool byte cap and reserve generation space using the deployed tokenizer.

    The counter must render the full candidate with the model's actual chat template,
    tools and generation prefix. An infeasible result leaves the smallest annotated
    view for inspection. Callers must check fits before requesting a completion.
    """
    minimum = len(MARKER.encode())
    if not (
        type(context_window) is int
        and type(generation_tokens) is int
        and 0 < generation_tokens < context_window
    ):
        raise ValueError("Invalid generation or context budget")
    if type(per_tool_bytes) is not int or per_tool_bytes < minimum:
        raise ValueError("Tool byte cap cannot hold the truncation notice")

    messages = request["messages"]
    groups = []
    tool_messages = 0
    for i, message in enumerate(messages):
        if message.get("role") != "tool":
            continue
        tool_messages += 1
        content = message.get("content")
        if isinstance(content, str):
            fields = [(None, content.encode("utf-8"))]
        elif isinstance(content, list):
            fields = [
                (j, part["text"].encode("utf-8"))
                for j, part in enumerate(content)
                if isinstance(part, dict)
                and part.get("type") == "text"
                and isinstance(part.get("text"), str)
            ]
        else:
            fields = []
        if fields:
            groups.append((i, fields))

    total = sum(len(raw) for _, fields in groups for _, raw in fields)
    ceiling = context_window - generation_tokens

    async def measured(candidate):
        count = await count_tokens(candidate)
        if type(count) is not int or count < 0:
            raise ValueError("Invalid rendered token count")
        return count

    original = await measured(request)
    if original <= ceiling:
        return BudgetedRequest(
            request,
            original,
            original,
            generation_tokens,
            tool_messages,
            (),
            total,
            total,
            True,
        )

    async def view(limit):
        result = messages.copy()
        changed = []
        retained = total
        for i, fields in groups:
            clipped = _clip([raw for _, raw in fields], limit)
            if clipped is None:
                continue
            changed.append(i)
            retained += sum(len(text.encode()) for text in clipped) - sum(
                len(raw) for _, raw in fields
            )
            message = messages[i]
            if fields[0][0] is None:
                content = clipped[0]
            else:
                content = message["content"].copy()
                for (j, _), text in zip(fields, clipped, strict=True):
                    content[j] = {**content[j], "text": text}
            result[i] = {**message, "content": content}
        candidate = {**request, "messages": result} if changed else request
        count = await measured(candidate) if changed else original
        return BudgetedRequest(
            candidate,
            original,
            count,
            generation_tokens,
            tool_messages,
            tuple(changed),
            total,
            retained,
            count <= ceiling,
        )

    candidate = await view(per_tool_bytes)
    if candidate.fits or not groups:
        return candidate
    smallest = await view(minimum)
    if not smallest.fits:
        return smallest
    # Search a common per-message ceiling. Smaller observations stay byte-identical.
    low, high = minimum + 1, per_tool_bytes - 1
    best = smallest
    while low <= high:
        middle = (low + high) // 2
        candidate = await view(middle)
        if candidate.fits:
            best, low = candidate, middle + 1
        else:
            high = middle - 1
    return best
