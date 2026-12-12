"""The reasoning and tool-call parsers on hand-picked completions, streamed in chunks and
parsed whole."""

from __future__ import annotations

import json

import pytest
from pydantic import JsonValue

from ftmetal.server.api_models import Tool
from ftmetal.server.function_call_parser import FunctionCallParser
from ftmetal.server.reasoning_parser import ReasoningParser

# (parser, force_reasoning, streamed chunks, reasoning, content streamed, content one-shot):
# chunk edges split the markers so the hold-back has to reassemble them.
REASONING_CASES: list[tuple[str, bool, list[str], str, str, str]] = [
    (
        "qwen3",
        True,
        ["Let me", " th", "ink.</th", "ink>\n\nAns", "wer <th", "e end"],
        "Let me think.",
        "\n\nAnswer <the end",
        "Answer <the end",
    ),
    ("qwen3", False, ["<thi", "nk>abc</think>", "def"], "abc", "def", "def"),
    ("qwen3", False, ["no ", "block <", "th"], "", "no block <th", "no block <th"),
    ("qwen3", True, ["still ", "thinking </thi"], "still thinking </thi", "", ""),
    # A tool call right after an unclosed think goes to the tool parser.
    (
        "qwen3",
        True,
        ["I need a shell.<tool_", "call><function=run></function></tool_call>"],
        "I need a shell.",
        "<tool_call><function=run></function></tool_call>",
        "<tool_call><function=run></function></tool_call>",
    ),
    # Once the think is closed, a tool marker inside it is only text.
    (
        "qwen3",
        True,
        ["Mention <tool_call> only.</th", "ink>Visible"],
        "Mention <tool_call> only.",
        "Visible",
        "Visible",
    ),
    (
        "gemma4",
        False,
        ["<|channel>thou", "ght\nLet me think.<chan", "nel|>The answer."],
        "Let me think.",
        "The answer.",
        "The answer.",
    ),
    ("gemma4", False, ["Just ", "the answer."], "", "Just the answer.", "Just the answer."),
    ("gemma4", True, ["Thinking<channel|>", "Done"], "Thinking", "Done", "Done"),
    ("flint", False, ["<thi", "nk>Let me th", "ink.</think>Done"], "Let me think.", "Done", "Done"),
    (
        "deepseekv32",
        True,
        ["reason ", "<｜DSML｜function_calls>", "<｜DSML｜invoke"],
        "reason ",
        "<｜DSML｜function_calls><｜DSML｜invoke",
        "<｜DSML｜function_calls><｜DSML｜invoke",
    ),
    (
        "gpt_oss",
        False,
        [
            "<|channel|>analysis<|message|>think",
            "ing<|end|><|start|>assistant<|channel|>final<|message|>hi",
            " there<|return|>",
        ],
        "thinking",
        "hi there",
        "hi there",
    ),
    ("minimax_m3", False, ["\n</mm:th", "ink>Hello"], "", "Hello", "Hello"),
    # Inkling 2 writes every segment's role token; a tool segment loses its header and stays
    # delimited for the tool parser.
    (
        "inkling2",
        False,
        [
            "<|message_model|><|content_thin",
            "king|>Let me think.<|end_mes",
            "sage|><|message_model|><|content_text|>The ans",
            "wer.<|end_message|><|content_model_end_sampling|>",
        ],
        "Let me think.",
        "The answer.",
        "The answer.",
    ),
    (
        "inkling2",
        False,
        [
            "<|message_model|><|content_thinking|>A tool.<|end_message|><|message_model|>get_wea",
            'ther<|content_invoke_tool_json|>{"name":"get_weather","args":{}}<|end_message|>',
        ],
        "A tool.",
        '<|content_invoke_tool_json|>{"name":"get_weather","args":{}}<|end_message|>',
        '<|content_invoke_tool_json|>{"name":"get_weather","args":{}}<|end_message|>',
    ),
    # A tool segment the generation left open still closes for the tool parser.
    (
        "inkling2",
        False,
        [
            "<|message_model|>get_weather<|content_invoke_tool_json|>",
            '{"name":"get_weather","args":{}}',
        ],
        "",
        '<|content_invoke_tool_json|>{"name":"get_weather","args":{}}<|end_message|>',
        '<|content_invoke_tool_json|>{"name":"get_weather","args":{}}<|end_message|>',
    ),
    # The end token spelled inside one of a tool call's JSON strings is the string's text,
    # escaped for the tool parser.
    (
        "inkling2",
        False,
        [
            '<|message_model|>get_weather<|content_invoke_tool_json|>{"args":{"city":"a\\"<|end_mes',
            'sage|>b"}}<|end_message|>',
        ],
        "",
        '<|content_invoke_tool_json|>{"args":{"city":"a\\"\\u003c|end_message|>b"}}<|end_message|>',
        '<|content_invoke_tool_json|>{"args":{"city":"a\\"\\u003c|end_message|>b"}}<|end_message|>',
    ),
    # Unless a new segment follows it: the JSON's string never closed, and the turn goes on.
    (
        "inkling2",
        False,
        [
            '<|message_model|>write<|content_invoke_tool_json|>{"args":{"path":"C:\\"}}<|end_message|>',
            "<|message_model|><|content_text|>Done.<|end_message|>",
        ],
        "",
        '<|content_invoke_tool_json|>{"args":{"path":"C:\\"}}<|end_message|>Done.',
        '<|content_invoke_tool_json|>{"args":{"path":"C:\\"}}<|end_message|>Done.',
    ),
    # A tool segment that breaks off inside a string stays open.
    (
        "inkling2",
        False,
        ['<|message_model|>get_weather<|content_invoke_tool_json|>{"args":{"city":"Par'],
        "",
        '<|content_invoke_tool_json|>{"args":{"city":"Par',
        '<|content_invoke_tool_json|>{"args":{"city":"Par',
    ),
    # A content marker that starts within a header's span and arrives split is still its end.
    (
        "inkling2",
        False,
        ["<|message_model|>" + "x" * 250 + "<|content_", "text|>Hello<|end_message|>"],
        "",
        "Hello",
        "Hello",
    ),
    # No content marker within a header's span: text, and a marker split after it is still one.
    (
        "inkling2",
        False,
        ["<|message_model|>" + "x" * 300 + "<|end_mes", "sage|>tail"],
        "",
        "x" * 300 + "tail",
        "x" * 300 + "tail",
    ),
]


@pytest.mark.parametrize(
    ("name", "force_reasoning", "chunks", "reasoning", "content", "content_one_shot"),
    REASONING_CASES,
)
def test_reasoning_parser_splits_reasoning_from_content(
    name: str,
    force_reasoning: bool,
    chunks: list[str],
    reasoning: str,
    content: str,
    content_one_shot: str,
) -> None:
    streamed = ReasoningParser(name, force_reasoning=force_reasoning)
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    for chunk in chunks:
        reasoning_delta, content_delta = streamed.parse_stream_chunk(chunk)
        reasoning_parts.append(reasoning_delta)
        content_parts.append(content_delta)
    reasoning_delta, content_delta = streamed.flush()
    assert "".join([*reasoning_parts, reasoning_delta]) == reasoning
    assert "".join([*content_parts, content_delta]) == content
    one_shot = ReasoningParser(name, force_reasoning=force_reasoning)
    assert one_shot.parse_non_stream("".join(chunks)) == (reasoning.strip(), content_one_shot)


TOOL_DICTS: list[dict[str, JsonValue]] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "parameters": {"type": "object", "properties": {"zone": {"type": "string"}}},
        },
    },
]
TOOLS = [Tool.model_validate(tool) for tool in TOOL_DICTS]
QWEN3_CODER_PARIS = (
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
    "</function>\n</tool_call>"
)
QWEN3_CODER_CET = (
    "<tool_call>\n<function=get_time>\n<parameter=zone>\nCET\n</parameter>\n</function>\n"
    "</tool_call>"
)

# (parser, streamed chunks, content around the calls, the calls as (name, arguments))
TOOL_CALL_CASES: list[tuple[str, list[str], str, list[tuple[str, dict[str, JsonValue]]]]] = [
    (
        "qwen3_coder",
        [
            "Let me check.\n<tool_",
            "call>\n<function=get_weather>\n<parameter=city>\nPar",
            "is\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>",
        ],
        "Let me check.",
        [("get_weather", {"city": "Paris", "days": 3})],
    ),
    (
        "qwen3_coder",
        [QWEN3_CODER_PARIS, "\n", QWEN3_CODER_CET],
        "",
        [("get_weather", {"city": "Paris"}), ("get_time", {"zone": "CET"})],
    ),
    ("qwen3_coder", ["No tools ", "needed."], "No tools needed.", []),
    (
        "qwen25",
        [
            '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}\n',
            "</tool_call>",
        ],
        "",
        [("get_weather", {"city": "Paris", "days": 3})],
    ),
    (
        "gemma4",
        ['Checking.<|tool_call>call:get_weather{city:<|"|>Par', 'is<|"|>,days:3}<tool_call|>'],
        "Checking.",
        [("get_weather", {"city": "Paris", "days": 3})],
    ),
    (
        "inkling2",
        [
            'Checking.<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Par',
            'is","days":3}}<|end_mes',
            'sage|><|content_invoke_tool_json|>{"name":"get_time","args":{"zone":"CET"}}',
            "<|end_message|>",
        ],
        "Checking.",
        [("get_weather", {"city": "Paris", "days": 3}), ("get_time", {"zone": "CET"})],
    ),
    # The end token of a string arrives escaped; the text between blocks is kept.
    (
        "inkling2",
        [
            'Checking.<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"a\\u003c|end_mes',
            'sage|>b","days":3}}<|end_message|>Then.<|content_invoke_tool_json|>',
            '{"name":"get_time","args":{"zone":"CET"}}<|end_message|>Done.',
        ],
        "Checking.Then.Done.",
        [("get_weather", {"city": "a<|end_message|>b", "days": 3}), ("get_time", {"zone": "CET"})],
    ),
]


# (the args text a generation was cut off in, what the client has received when the stream ends)
CUT_ARGS = [
    ('{"days":3,"city":"Par', '{"days":3,"city":"Par"}'),
    # A backslash is held until what it escapes arrives.
    ('{"code":"a\\n\\', '{"code":"a\\n"}'),
    ('{"on":tr', '{"on":true}'),
    # Nothing appended closes these: they stay as sent.
    ('{"days":3,"city"', '{"days":3,"city"'),
]


@pytest.mark.parametrize(("cut", "received"), CUT_ARGS)
def test_an_inkling2_call_cut_off_closes_the_arguments_it_streamed(cut: str, received: str) -> None:
    parser = FunctionCallParser(TOOLS, "inkling2")
    block = '<|content_invoke_tool_json|>{"name":"get_weather","args":' + cut
    events = [event for char in block for event in parser.parse_stream_events(char)]
    sent = [item.parameters for kind, items in events if kind == "calls" for item in items]
    sent += [item.parameters for item in parser.finalize_stream()]
    assert "".join(sent) == received
    # the block is not parsed into a second call
    assert parser.recover_truncated_call() == [] and parser.finish_stream() == ""


def test_an_inkling2_call_streams_its_args_object_and_nothing_after_it() -> None:
    parser = FunctionCallParser(TOOLS, "inkling2")
    block = '<|content_invoke_tool_json|>{"name":"get_weather","args":{"a":{"b":"}"}},"extra":1}'
    events = [event for char in block for event in parser.parse_stream_events(char)]
    events += parser.parse_stream_events("<|end_message|>")
    sent = [item.parameters for kind, items in events if kind == "calls" for item in items]
    assert "".join(sent) == '{"a":{"b":"}"}}'


def test_an_inkling2_call_whose_name_is_not_json_is_dropped() -> None:
    parser = FunctionCallParser(TOOLS, "inkling2")
    events = parser.parse_stream_events(
        '<|content_invoke_tool_json|>{"name":"bad\\x","args":{}}<|end_message|>Done.'
    )
    assert events == [("text", "Done.")]


def test_an_inkling2_call_of_mismatched_brackets_does_not_stop_the_stream() -> None:
    parser = FunctionCallParser(TOOLS, "inkling2")
    events = parser.parse_stream_events(
        '<|content_invoke_tool_json|>{"name":"get_weather","args":{"days":[1,'
    )
    events += parser.parse_stream_events("2}}<|end_message|>Done.")
    text = [payload for kind, payload in events if kind == "text"]
    assert "".join(text) + parser.finish_stream() == "Done."


def test_an_inkling2_call_cut_inside_a_string_leaks_none_of_it() -> None:
    """One-shot: the end token spelled in the cut call's string is not where content resumes."""
    text = (
        '<|message_model|>get_time<|content_invoke_tool_json|>{"name":"get_time","args":'
        '{"zone":"CET"}}<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>'
        '{"name":"get_weather","args":{"city":"a<|end_message|>b'
    )
    _, content = ReasoningParser("inkling2").parse_non_stream(text)
    one_shot = FunctionCallParser(TOOLS, "inkling2").parse_non_stream(content)
    assert one_shot.normal_text == "" and [call.name for call in one_shot.calls] == ["get_time"]


@pytest.mark.parametrize(("name", "chunks", "content", "calls"), TOOL_CALL_CASES)
def test_tool_call_parser_extracts_calls(
    name: str, chunks: list[str], content: str, calls: list[tuple[str, dict[str, JsonValue]]]
) -> None:
    streamed = FunctionCallParser(TOOLS, name)
    assert streamed.supports_streaming() and streamed.args_fragments_prefix_stable()
    text: list[str] = []
    names: dict[int, str | None] = {}
    arguments: dict[int, str] = {}
    for chunk in chunks:
        for kind, payload in streamed.parse_stream_events(chunk):
            if kind == "text":
                text.append(payload)
            else:
                for fragment in payload:
                    names.setdefault(fragment.tool_index, fragment.name)
                    arguments[fragment.tool_index] = (
                        arguments.get(fragment.tool_index, "") + fragment.parameters
                    )
    text.append(streamed.finish_stream())
    assert "".join(text).strip() == content
    assert [(names[i], json.loads(arguments[i])) for i in sorted(names)] == calls
    one_shot = FunctionCallParser(TOOLS, name).parse_non_stream("".join(chunks))
    assert one_shot.normal_text.strip() == content
    assert [(call.name, json.loads(call.parameters)) for call in one_shot.calls] == calls
