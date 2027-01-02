#!/usr/bin/env python3
# /// script
# requires-python = "==3.12.*"
# dependencies = ["regex==2026.9.29"]
# ///
"""Record what vLLM's Muse parsers read from Muse Glimmer 1.5 outputs.

vLLM serves the model with `--reasoning-parser muse_glimmer --tool-call-parser
muse_glimmer`. This runs those parsers from a vLLM checkout you supply, with the serving-layer modules
they import replaced by minimal stand-ins, the way the non-streaming API does: the
reasoning parser over the output, then the tool parser over what it leaves. Dev-only:
the output is committed, and `cargo test` never runs Python.

    uv run --script dev/muse_gen_vllm_fixtures.py \\
        --vllm-src /path/to/vllm --vllm-commit <commit sha of the checkout>

Writes `tests/fixtures/muse/vllm_parser_cases.json`. The generator executes the vLLM
code it is pointed at: run it only on a checkout you trust.
"""

import argparse
import hashlib
import importlib.util
import json
import logging
import pathlib
import sys
import types

CRATE = pathlib.Path(__file__).resolve().parent.parent
OUT = CRATE / "tests" / "fixtures" / "muse" / "vllm_parser_cases.json"
FILES = [
    "vllm/tool_parsers/schema_types.py",
    "vllm/tool_parsers/muse_tool_parser.py",
    "vllm/reasoning/muse_reasoning_parser.py",
    "vllm/tool_parsers/muse_glimmer_tool_parser.py",
    "vllm/reasoning/muse_glimmer_reasoning_parser.py",
]

# ---------------------------------------------------------------- stand-ins


class Record:
    def __init__(self, **members):
        self.__dict__.update(members)


class Base:
    def __init__(self, tokenizer, tools=None, *args, **kwargs):
        self.model_tokenizer = tokenizer


def stand_in(name, *members, **given):
    module = types.ModuleType(name)
    for member in members:
        setattr(module, member, type(member, (Record,), {}))
    module.__dict__.update(given)
    sys.modules[name] = module


def install_stand_ins():
    for package in [
        "openai",
        "openai.types",
        "vllm",
        "vllm.entrypoints",
        "vllm.entrypoints.generate",
        "vllm.entrypoints.generate.base",
        "vllm.entrypoints.openai",
        "vllm.entrypoints.openai.chat_completion",
        "vllm.entrypoints.openai.responses",
        "vllm.renderers",
        "vllm.tool_parsers",
        "vllm.reasoning",
    ]:
        stand_in(package)
    stand_in("openai.types.responses", "ToolChoiceCustom", "ToolChoiceFunction")
    stand_in("transformers", "PreTrainedTokenizerBase")
    stand_in(
        "vllm.entrypoints.generate.base.protocol",
        "DeltaFunctionCall",
        "DeltaMessage",
        "DeltaToolCall",
        "ExtractedToolCallInformation",
        "FunctionCall",
        "ToolCall",
    )
    stand_in(
        "vllm.entrypoints.openai.chat_completion.protocol",
        "ChatCompletionNamedToolChoiceParam",
        "ChatCompletionRequest",
    )
    stand_in("vllm.entrypoints.openai.responses.protocol", "ResponsesRequest")
    stand_in("vllm.logger", init_logger=logging.getLogger)
    stand_in("vllm.renderers.chat_utils", make_tool_call_id=lambda: "id")
    stand_in("vllm.tool_parsers.abstract_tool_parser", "Tool", ToolParser=Base)
    stand_in("vllm.reasoning.abs_reasoning_parsers", ReasoningParser=Base)


def load(source, file):
    name = file.removesuffix(".py").replace("/", ".")
    spec = importlib.util.spec_from_file_location(name, source / file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- cases

TOOLS = [
    {"type": "function", "function": {"name": "edit", "parameters": {"type": "object", "properties": {
        "new": {"type": "string"}, "lines": {"type": "array"}, "all": {"type": "boolean"},
        "n": {"type": "integer"}}}}},
    {"type": "function", "function": {"name": "sea.tide", "parameters": {"type": "object", "properties": {
        "at": {"type": "integer"}}}}},
]
S = "<|start|>assistant"


def call(name, arguments=(), inner=None):
    values = "".join(
        f'<atem:parameter name="{key}">{value}</atem:parameter>\n' for key, value in arguments
    )
    return (
        f'<atem:function_calls>\n<atem:invoke name="{inner or name}">\n{values}</atem:invoke>\n'
        "</atem:function_calls>"
    )


TIDE = call("sea.tide", [("at", "12")])
EDIT = call("edit", [("new", "a\n  <b> & \"c\"\n"), ("lines", '[1, {"a": "é"}]'), ("all", "true")])
ONE = '<atem:invoke name="sea.tide">\n<atem:parameter name="at">1</atem:parameter>\n</atem:invoke>'


def cases():
    # The trained form.
    yield "trained/answer", " to=user<|message|>Sunny.\n"
    yield "trained/reasoning and answer", f" to=self<|message|>Hm.\n<|eom|>{S} to=user<|message|>Sunny."
    yield "trained/call", f" to=sea.tide<|message|>{TIDE}"
    yield "trained/call with every type", f" to=edit<|message|>{EDIT}"
    yield "trained/no arguments", f" to=edit<|message|>{call('edit')}"
    yield (
        "trained/whole turn",
        f" to=self<|message|>Two.<|eom|>{S} to=commentary<|message|>Looking.<|eom|>"
        f"{S} to=edit<|message|>{EDIT}<|eom|>{S} to=self<|message|>And.<|eom|>{S} to=sea.tide<|message|>{TIDE}",
    )
    yield "trained/parallel calls", f" to=edit<|message|>{EDIT}<|eom|>{S} to=sea.tide<|message|>{TIDE}"
    yield "trained/two commentaries", f" to=commentary<|message|>A.<|eom|>{S} to=commentary<|message|>B.<|eom|>{S} to=user<|message|>C."
    yield "trained/a call spelled in reasoning", f" to=self<|message|>I write {TIDE}<|eom|>{S} to=user<|message|>No."
    yield "trained/a call spelled in the answer", f" to=user<|message|>Write {TIDE}"
    yield "trained/text that is a string", f" to=edit<|message|>{call('edit', [('new', '12')])}"
    yield "trained/spaces kept", f" to=edit<|message|>{call('edit', [('new', '  '), ('n', '3')])}"
    # Out of it.
    yield "form/no recipient", f"<|message|>Hm.<|eom|>{S} to=user<|message|>Sunny."
    yield "form/no recipient later", f" to=self<|message|>Hm.<|eom|>{S}<|message|>More.<|eom|>{S} to=user<|message|>Sunny."
    yield "form/no end before a header", f" to=self<|message|>Hm.{S} to=sea.tide<|message|>{TIDE}"
    yield "form/bare header in reasoning", f" to=self<|message|>Hm. to=sea.tide<|message|>{TIDE}"
    yield "form/no space in the header", f"to=self<|message|>Hm.<|eom|>{S}to=user<|message|>Sunny."
    yield "form/two calls in a message", f" to=sea.tide<|message|><atem:function_calls>\n{ONE}\n{ONE}\n</atem:function_calls>"
    yield "form/text before a call", f" to=sea.tide<|message|>Now.\n{TIDE}"
    yield "form/text after a call", f" to=sea.tide<|message|>{TIDE}\nDone."
    yield "form/no block around a call", f" to=sea.tide<|message|>{ONE}"
    yield "form/block left open", f" to=sea.tide<|message|><atem:function_calls>\n{ONE}"
    yield "form/call left open", " to=sea.tide<|message|><atem:function_calls>\n<atem:invoke name=\"sea.tide\">\n"
    yield "form/extra attribute", f" to=sea.tide<|message|>{TIDE.replace('name=\"at\"', 'name=\"at\" type=\"x\"')}"
    yield "form/a value with its own end", f" to=edit<|message|>{call('edit', [('new', 'a</atem:parameter>b')])}"
    yield "form/undeclared argument", f" to=sea.tide<|message|>{call('sea.tide', [('x', '1')])}"
    yield "form/malformed value", f" to=sea.tide<|message|>{call('sea.tide', [('at', 'noon')])}"
    yield "form/an escaped name", f" to=edit<|message|>{call('edit', [('a&amp;b', 'x')])}"
    yield "form/undeclared tool", f" to=rm<|message|>{call('rm', [('path', '/')])}"
    yield "form/tool named twice", f" to=edit.edit<|message|>{call('edit.edit', [('new', 'x')])}"
    yield "form/recipient is another tool", f" to=edit<|message|>{TIDE}"
    yield "form/undeclared recipient of a declared call", f" to=rm<|message|>{TIDE}"
    yield "form/developer", f" to=developer<|message|>Psst.<|eom|>{S} to=user<|message|>Sunny."
    yield "form/answer goes on", f" to=user<|message|>A.<|eom|>{S} to=user<|message|>B."
    yield "form/empty messages", f" to=self<|message|><|eom|>{S} to=commentary<|message|><|eom|>{S} to=user<|message|>A."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vllm-src", type=pathlib.Path, required=True)
    parser.add_argument("--vllm-commit", required=True)
    args = parser.parse_args()
    install_stand_ins()
    *_, tool_module, reasoning_module = [load(args.vllm_src, file) for file in FILES]
    tools = [
        Record(function=Record(name=t["function"]["name"], parameters=t["function"]["parameters"]))
        for t in TOOLS
    ]
    request = Record(tools=tools)
    out = []
    for name, output in cases():
        output += "<|eot|>"
        reasoning, left = reasoning_module.MuseGlimmerReasoningParser(None).extract_reasoning(output, request)
        read = tool_module.MuseGlimmerToolParser(None, tools).extract_tool_calls(left or "", request)
        calls = [[c.function.name, json.loads(c.function.arguments)] for c in read.tool_calls]
        out.append({
            "name": name,
            "output": output,
            "reasoning": reasoning or "",
            "content": read.content or "",
            "calls": calls,
        })
    meta = {
        "generator": "dev/muse_gen_vllm_fixtures.py",
        "vllm_commit": args.vllm_commit,
        "sha256": {
            file: hashlib.sha256((args.vllm_src / file).read_bytes()).hexdigest() for file in FILES
        },
    }
    lines = ",\n".join(json.dumps(case, ensure_ascii=False) for case in out)
    OUT.write_text(
        f'{{"meta": {json.dumps(meta)},\n"tools": {json.dumps(TOOLS)},\n"cases": [\n{lines}\n]}}\n'
    )
    print(f"{len(out)} cases")


if __name__ == "__main__":
    main()
