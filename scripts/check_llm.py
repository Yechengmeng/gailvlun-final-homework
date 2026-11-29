"""Probe the configured model without displaying credentials or raw replies."""

import base64
import json
import re
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from backend.llm import assistant_message, load_config, make_client, safe_error

PDF = ROOT / "[HIT教材]概率论与数理统计第三版.pdf"
PROBE_TOOL = {
    "type": "function",
    "function": {
        "name": "probe_add",
        "description": "Return the sum of two integers.",
        "parameters": {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
            "additionalProperties": False,
        },
    },
}


def text_probe(complete):
    message = complete([{"role": "user", "content": "Reply with the literal text HIT_OK only."}])
    return "HIT_OK" in (message.content or ""), "expected HIT_OK in final content"


def tool_probe(complete):
    messages = [{
        "role": "user",
        "content": "Call probe_add with a=17 and b=42. After the tool returns, report its result as HIT_TOOL=59.",
    }]
    message = complete(messages, tools=[PROBE_TOOL])
    calls = message.tool_calls or []
    if len(calls) != 1 or calls[0].function.name != "probe_add" or not calls[0].id:
        return False, "expected one native tool call with name probe_add and an id"
    call = calls[0]
    try:
        args = json.loads(call.function.arguments)
    except (json.JSONDecodeError, TypeError):
        return False, "native tool call arguments are not valid JSON"
    if args != {"a": 17, "b": 42}:
        return False, "native tool call arguments differ from the requested integers"
    messages.extend([
        assistant_message(message),
        {"role": "tool", "tool_call_id": call.id, "content": json.dumps({"sum": args["a"] + args["b"]})},
    ])
    final = complete(messages)
    return "59" in (final.content or ""), "continuation did not report the tool result"


def image_probe(complete):
    with pymupdf.open(PDF) as textbook:
        page = textbook[45]
        width, height = page.rect.width, page.rect.height
        clip = pymupdf.Rect(width * .32, height * .52, width * .96, height * .68)
        png = page.get_pixmap(clip=clip, dpi=144, alpha=False).tobytes("png")
    data = base64.b64encode(png).decode("ascii")
    message = complete([{
        "role": "user",
        "content": [
            {"type": "text", "text": "请只转写图中蓝色「例」后的题号，例如 1.2.3；看不清就答看不清。"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}},
        ],
    }])
    content = (message.content or "").replace("．", ".").replace("。", ".")
    return bool(re.search(r"(?<!\d)2\s*\.\s*3\s*\.\s*2(?!\d)", content)), "image accepted but the reference number was not read correctly"


def main():
    config = load_config()
    if config is None:
        print("SKIPPED: fill LLM_BASE_URL, LLM_API_KEY and LLM_MODEL in local .env.")
        return 0

    client = make_client(config)

    def complete(messages, **kwargs):
        response = client.chat.completions.create(
            model=config.model, messages=messages, max_tokens=2048, **kwargs,
        )
        return response.choices[0].message

    failures = 0
    for name, probe in [("text", text_probe), ("function_calling", tool_probe), ("image_input", image_probe)]:
        try:
            success, detail = probe(complete)
        except Exception as error:
            success, detail = False, safe_error(error, config)
        failures += not success
        print(f"{name}: PASS" if success else f"{name}: FAIL — {detail}", flush=True)
    client.close()
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
