"""Qwen4-35B-A3B model configuration for Miles."""

import json
import re

from .base import HFModelConfiguration, ParsedResponse, ToolCall

_TOOL_START = "<tool_call>"
_TOOL_END = "</tool_call>"
_FUNCTION = re.compile(r"\s*<function=([^>\r\n]+)>(.*?)</function>\s*", re.DOTALL)
_PARAMETER = re.compile(
    r"<parameter=([^>\r\n]+)>(?:\r?\n)?(.*?)(?:\r?\n)?</parameter>", re.DOTALL
)


def parse_qwen4_response(text: str) -> ParsedResponse:
    """Parse decoded Qwen4 output, including a completion after think prefill.

    Decoded text has lost the original token IDs, so literal delimiter text
    is ambiguous. Incomplete tool calls are omitted.
    """
    text = text.lstrip().removeprefix("<|im_start|>assistant")
    text = text.split("<|im_end|>", 1)[0].lstrip()
    head, separator, remainder = text.partition("</think>")
    thinking = None
    if separator and (text.startswith("<think>") or _TOOL_START not in head):
        thinking = head.removeprefix("<think>").strip() or None
        text = remainder
    elif text.startswith("<think>"):
        return ParsedResponse(thinking=text.removeprefix("<think>").strip() or None)

    content, *tool_blocks = text.split(_TOOL_START)
    tool_calls = []
    for block in tool_blocks:
        body, end, _ = block.partition(_TOOL_END)
        function = _FUNCTION.fullmatch(body) if end else None
        if function is None:
            continue
        name, params = function.groups()
        arguments = {}
        for key, value in _PARAMETER.findall(params):
            try:
                arguments[key] = json.loads(value)
            except ValueError:
                arguments[key] = value
        tool_calls.append(ToolCall(name=name, arguments=arguments))

    return ParsedResponse(
        content=content.strip(), tool_calls=tool_calls, thinking=thinking
    )


class Qwen4_35B(HFModelConfiguration):
    """Qwen4-35B-A3B BF16 checkpoint with architecture supplied by Miles."""

    model_name = "Qwen/Qwen4-35B-A3B"
    revision = "849378c8db0d4537b7c6731738147378729d8920"
    response_parser = staticmethod(parse_qwen4_response)
