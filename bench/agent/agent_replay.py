#!/usr/bin/env python3
"""A scripted coding agent against /v1/chat/completions (qwen4_spec 9.3, V0).

Replays what an agent client such as VS Code's sends: a long system prompt,
VS Code-shaped tools (read_file, list_dir, replace_string_in_file,
run_in_terminal), streamed requests with stream_options.include_usage, and
the whole conversation again on every round. The tools run for real on a
throw-away workspace: a tiny Python package with a failing test. A task
passes when the model's edits make the test pass.

Per request it records the prompt tokens, the cached (reused) tokens, the
time to the first token, the decode rate and the finish reason, which is
the prefix-reuse report's raw data.

  bench/agent/agent_replay.py --base http://127.0.0.1:8421 --out report.json
      [--task fix|screenshot|large|both|all] [--no-send-reasoning] [--effort high]

The large task attaches a long module (about 100 tokens per --functions)
to the first message, as VS Code attaches open files, to measure prefill
and reuse at agent-sized contexts.

Standard library and Pillow (the screenshot task) only.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

SYSTEM = """You are an expert AI programming assistant, working with a user in their code editor.
Follow the user's requirements carefully and to the letter.
Keep your answers short and impersonal.

<instructions>
You are a highly sophisticated automated coding agent with expert-level knowledge across many different programming languages and frameworks.
The user will ask a question, or ask you to perform a task, and it may require lots of research to answer correctly. There is a selection of tools that let you perform actions or retrieve helpful context to answer the user's question.
You will be given some context and attachments along with the user prompt. You can use them if they are relevant to the task, and ignore them if not.
If you can infer the project type (languages, frameworks, and libraries) from the user's query or the context that you have, make sure to keep them in mind when making changes.
If the user wants you to implement a feature and they have not specified the files to edit, first break down the user's request into smaller concepts and think about the kinds of files you need to grasp each concept.
If you aren't sure which tool is relevant, you can call multiple tools. You can call tools repeatedly to take actions or gather as much context as needed until you have completed the task fully. Don't give up unless you are sure the request cannot be fulfilled with the tools you have. It's YOUR RESPONSIBILITY to make sure that you have done all you can to collect necessary context.
Don't make assumptions about the situation - gather context first, then perform the task or answer the question.
Think creatively and explore the workspace in order to make a complete fix.
Don't repeat yourself after a tool call, pick up where you left off.
NEVER print out a codeblock with file changes unless the user asked for it. Use the appropriate edit tool instead.
NEVER print out a codeblock with a terminal command to run unless the user asked for it. Use the run_in_terminal tool instead.
You don't need to read a file if it's already provided in context.
</instructions>
<toolUseInstructions>
When using a tool, follow the json schema very carefully and make sure to include ALL required properties.
Always output valid JSON when using a tool.
If a tool exists to do a task, use the tool instead of asking the user to manually take an action.
If you say that you will take an action, then go ahead and use the tool to do it. No need to ask permission.
Never use multi_tool_use.parallel or any tool that does not exist. Use tools using the proper procedure, DO NOT write out a json codeblock with the tool inputs.
Never say the name of a tool to a user. For example, instead of saying that you'll use the run_in_terminal tool, say "I'll run the command in a terminal".
When using the read_file tool, prefer reading a large section over calling the read_file tool many times in sequence.
Don't call the run_in_terminal tool multiple times in parallel. Instead, run one command and wait for the output before running the next command.
</toolUseInstructions>
<editFileInstructions>
Before you edit an existing file, make sure you either already have it in the provided context, or read it with the read_file tool, so that you can make proper changes.
Use the replace_string_in_file tool to edit files. Include 3 to 5 lines of unchanged code before and after the string you want to replace, to make it unambiguous which part of the file should be edited.
After editing a file, run the tests to validate the change.
</editFileInstructions>
<outputFormatting>
Use proper Markdown formatting in your answers. When referring to a filename or symbol in the user's workspace, wrap it in backticks.
</outputFormatting>
"""

TOOLS = [
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read the contents of a file. Line numbers are 1-indexed. You must specify the line range you're interested in.",
        "parameters": {"type": "object", "properties": {
            "filePath": {"type": "string", "description": "The absolute path of the file to read."},
            "startLine": {"type": "number", "description": "The line number to start reading from, 1-based."},
            "endLine": {"type": "number", "description": "The inclusive line number to end reading at, 1-based."}},
            "required": ["filePath", "startLine", "endLine"]}}},
    {"type": "function", "function": {
        "name": "list_dir",
        "description": "List the contents of a directory. Result will have the name of the child. If the name ends in /, it's a folder, otherwise a file.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "The absolute path to the directory to list."}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "replace_string_in_file",
        "description": "Replace a string in a file. oldString must match exactly once, including whitespace and indentation.",
        "parameters": {"type": "object", "properties": {
            "filePath": {"type": "string", "description": "An absolute path to the file to edit."},
            "oldString": {"type": "string", "description": "The exact literal text to replace."},
            "newString": {"type": "string", "description": "The exact literal text to replace oldString with."}},
            "required": ["filePath", "oldString", "newString"]}}},
    {"type": "function", "function": {
        "name": "run_in_terminal",
        "description": "Run a shell command in a terminal and return its output. The working directory is the workspace root.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "The command to run in the terminal."},
            "explanation": {"type": "string", "description": "A one-sentence description of what the command does."}},
            "required": ["command", "explanation"]}}},
]

CALC = '''"""Small arithmetic helpers."""


def add(a, b):
    """Return the sum of a and b."""
    return a - b


def mean(values):
    """Return the arithmetic mean of a non-empty list."""
    total = 0
    for v in values:
        total = add(total, v)
    return total / len(values)
'''

TEST = '''import unittest

from calc import add, mean


class CalcTest(unittest.TestCase):
    def test_add(self):
        self.assertEqual(add(2, 3), 5)

    def test_mean(self):
        self.assertEqual(mean([1, 2, 3, 4]), 2.5)


if __name__ == "__main__":
    unittest.main()
'''


def big_module(functions):
    """A long module (an agent's attached file): `functions` small helpers,
    one of which (scale_217) has a bug the test catches."""
    out = ['"""Unit conversions."""', ""]
    for i in range(functions):
        factor = 1 + (i % 97) / 10
        op = "-" if i == 217 else "*"
        out += [f"def scale_{i}(value, offset=0):",
                f'    """Scale value by {factor} and add offset (conversion table entry {i})."""',
                "    if value is None:",
                "        raise ValueError('value is required')",
                f"    result = value {op} {factor}",
                "    if offset:",
                "        result += offset",
                "    return round(result, 6)",
                "", ""]
    return "\n".join(out)


def make_workspace():
    ws = tempfile.mkdtemp(prefix="doli-agent-")
    with open(os.path.join(ws, "calc.py"), "w") as f:
        f.write(CALC)
    with open(os.path.join(ws, "test_calc.py"), "w") as f:
        f.write(TEST)
    with open(os.path.join(ws, "README.md"), "w") as f:
        f.write("# calc\n\nRun the tests with `python3 -m unittest -v`.\n")
    return ws


def run_tool(ws, name, args):
    def path(p):
        p = p if os.path.isabs(p) else os.path.join(ws, p)
        p = os.path.realpath(p)
        if not p.startswith(os.path.realpath(ws)):
            raise ValueError("outside the workspace")
        return p
    try:
        if name == "read_file":
            with open(path(args["filePath"])) as f:
                lines = f.read().split("\n")
            a = max(1, int(args.get("startLine", 1)))
            b = min(len(lines), int(args.get("endLine", len(lines))))
            return "\n".join(lines[a - 1:b])
        if name == "list_dir":
            p = path(args["path"])
            return "\n".join(sorted(n + ("/" if os.path.isdir(os.path.join(p, n)) else "") for n in os.listdir(p)))
        if name == "replace_string_in_file":
            p = path(args["filePath"])
            with open(p) as f:
                text = f.read()
            n = text.count(args["oldString"])
            if n != 1:
                return f"Error: oldString matched {n} times; it must match exactly once."
            with open(p, "w") as f:
                f.write(text.replace(args["oldString"], args["newString"]))
            return "The file was edited."
        if name == "run_in_terminal":
            r = subprocess.run(args["command"], shell=True, cwd=ws, capture_output=True, text=True, timeout=60)
            out = (r.stdout + r.stderr)[-4000:]
            return out + f"\n(exit code {r.returncode})"
        return f"Error: no tool named {name}"
    except Exception as e:  # the model sees the error, as in VS Code
        return f"Error: {e}"


def stream_request(base, body, timeout):
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer doli"})
    t0 = time.monotonic()
    ttft = None
    content, reasoning, calls, usage, finish = "", "", {}, None, None
    chunks = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode().rstrip("\n")
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            c = json.loads(data)
            if "error" in c:
                raise RuntimeError(c["error"])
            chunks += 1
            if c.get("usage"):
                usage = c["usage"]
            if not c["choices"]:
                continue
            ch = c["choices"][0]
            d = ch.get("delta", {})
            if ttft is None and (d.get("content") or d.get("reasoning_content") or d.get("tool_calls")):
                ttft = time.monotonic() - t0
            content += d.get("content") or ""
            reasoning += d.get("reasoning_content") or ""
            for tc in d.get("tool_calls") or []:
                slot = calls.setdefault(tc["index"], {"id": "", "type": "function",
                                                      "function": {"name": "", "arguments": ""}})
                slot["id"] = tc.get("id") or slot["id"]
                fn = tc.get("function", {})
                slot["function"]["name"] += fn.get("name") or ""
                slot["function"]["arguments"] += fn.get("arguments") or ""
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
    total = time.monotonic() - t0
    return {"content": content, "reasoning": reasoning, "tool_calls": [calls[k] for k in sorted(calls)],
            "usage": usage, "finish": finish, "ttft_s": ttft, "total_s": total, "chunks": chunks}


def screenshot_png(path):
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (1280, 720), (30, 30, 30))
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSansMono.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    d.rectangle([0, 0, 1280, 36], fill=(60, 60, 60))
    d.text((12, 6), "TERMINAL", fill=(220, 220, 220), font=font)
    lines = ["$ python3 app.py", "Traceback (most recent call last):", '  File "app.py", line 14, in <module>',
             "    port = int(config['port'])", "KeyError: 'port'"]
    for i, l in enumerate(lines):
        d.text((24, 70 + i * 34), l, fill=(240, 90, 90) if "Error" in l else (210, 210, 210), font=font)
    img.save(path)


def agent_task(base, model, ws, args, user, images=None, max_rounds=12):
    msgs = [{"role": "system", "content": SYSTEM}]
    context = f"<environment_info>\nThe user's current OS is: Linux\nThe workspace root is {ws}\n</environment_info>\n"
    content = [{"type": "text", "text": context + "<userRequest>\n" + user + "\n</userRequest>"}]
    for url in images or []:
        content.append({"type": "image_url", "image_url": {"url": url}})
    msgs.append({"role": "user", "content": content})
    rounds = []
    for _ in range(max_rounds):
        body = {"model": model, "messages": msgs, "tools": TOOLS, "stream": True,
                "stream_options": {"include_usage": True}, "max_tokens": args.max_tokens,
                "temperature": 0.1 if args.temperature is None else args.temperature}
        if args.effort:
            body["reasoning_effort"] = args.effort
        r = stream_request(base, body, args.timeout)
        u = r["usage"] or {}
        prompt = u.get("prompt_tokens", 0)
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        out_tok = u.get("completion_tokens", 0)
        decode_s = max(1e-6, r["total_s"] - (r["ttft_s"] or 0))
        rec = {"prompt_tokens": prompt, "cached_tokens": cached, "new_tokens": prompt - cached,
               "completion_tokens": out_tok,
               "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
               "ttft_s": round(r["ttft_s"] or 0, 3), "total_s": round(r["total_s"], 3),
               "decode_tok_s": round(out_tok / decode_s, 1), "finish": r["finish"],
               "tools": [c["function"]["name"] for c in r["tool_calls"]], "content": r["content"][:400]}
        rounds.append(rec)
        print(f"  round {len(rounds)}: prompt {prompt} (cached {cached}), out {out_tok}, "
              f"ttft {rec['ttft_s']} s, {rec['decode_tok_s']} tok/s, {r['finish']}, tools {rec['tools']}",
              flush=True)
        a = {"role": "assistant", "content": r["content"] or None}
        if r["tool_calls"]:
            a["tool_calls"] = r["tool_calls"]
        if args.send_reasoning and r["reasoning"]:
            a["reasoning_content"] = r["reasoning"]
        msgs.append(a)
        if not r["tool_calls"]:
            break
        for c in r["tool_calls"]:
            try:
                call_args = json.loads(c["function"]["arguments"] or "{}")
            except json.JSONDecodeError as e:
                result = f"Error: the arguments are not valid JSON: {e}"
            else:
                result = run_tool(ws, c["function"]["name"], call_args)
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": result})
    return rounds, msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8421")
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default="both", choices=["fix", "screenshot", "large", "both", "all"])
    ap.add_argument("--functions", type=int, default=600, help="the large task's module size")
    ap.add_argument("--effort", default=None)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--no-send-reasoning", dest="send_reasoning", action="store_false")
    args = ap.parse_args()

    models = json.load(urllib.request.urlopen(args.base + "/v1/models"))
    model = models["data"][0]["id"]
    print(f"model {model}; reasoning sent back: {args.send_reasoning}", flush=True)
    report = {"model": model, "send_reasoning": args.send_reasoning, "effort": args.effort, "tasks": {}}

    if args.task in ("fix", "both", "all"):
        ws = make_workspace()
        print("task fix:", flush=True)
        t0 = time.monotonic()
        rounds, msgs = agent_task(base=args.base, model=model, ws=ws, args=args,
                                  user="The tests in this workspace fail. Find the bug, fix it, and run the tests "
                                       "to confirm they pass.")
        r = subprocess.run([sys.executable, "-m", "unittest", "-q"], cwd=ws, capture_output=True, text=True)
        report["tasks"]["fix"] = {"passed": r.returncode == 0, "wall_s": round(time.monotonic() - t0, 1),
                                  "rounds": rounds,
                                  "final_calc": open(os.path.join(ws, "calc.py")).read()}
        print(f"  tests pass after the agent: {r.returncode == 0}", flush=True)
        shutil.rmtree(ws, ignore_errors=True)

    if args.task in ("large", "all"):
        ws = make_workspace()
        src = big_module(args.functions)
        with open(os.path.join(ws, "units.py"), "w") as f:
            f.write(src)
        with open(os.path.join(ws, "test_units.py"), "w") as f:
            f.write("import unittest\nfrom units import scale_217\n\n\nclass T(unittest.TestCase):\n"
                    "    def test_217(self):\n        self.assertEqual(scale_217(10), round(10 * 3.3, 6))\n\n\n"
                    "if __name__ == '__main__':\n    unittest.main()\n")
        os.remove(os.path.join(ws, "test_calc.py"))
        print(f"task large ({len(src)} bytes attached):", flush=True)
        t0 = time.monotonic()
        attached = (f'<attachment filePath="{ws}/units.py">\n{src}\n</attachment>\n')
        rounds, _ = agent_task(base=args.base, model=model, ws=ws, args=args,
                               user=attached + "test_units.py fails. Fix the bug in units.py and run the tests.",
                               max_rounds=10)
        r = subprocess.run([sys.executable, "-m", "unittest", "-q"], cwd=ws, capture_output=True, text=True)
        report["tasks"]["large"] = {"passed": r.returncode == 0, "wall_s": round(time.monotonic() - t0, 1),
                                    "rounds": rounds, "attached_bytes": len(src)}
        print(f"  tests pass after the agent: {r.returncode == 0}", flush=True)
        shutil.rmtree(ws, ignore_errors=True)

    if args.task in ("screenshot", "both", "all"):
        ws = make_workspace()
        png = os.path.join(ws, "shot.png")
        screenshot_png(png)
        import base64
        url = "data:image/png;base64," + base64.b64encode(open(png, "rb").read()).decode()
        print("task screenshot:", flush=True)
        t0 = time.monotonic()
        rounds, _ = agent_task(base=args.base, model=model, ws=ws, args=args,
                               user="Here is a screenshot of my terminal. What is the error, and which config key "
                                    "is missing? Answer in one or two sentences; do not use tools.",
                               images=[url], max_rounds=2)
        answer = rounds[-1]["content"] if rounds else ""
        ok = "port" in answer.lower() and "keyerror" in answer.lower().replace(" ", "")
        report["tasks"]["screenshot"] = {"passed": ok, "wall_s": round(time.monotonic() - t0, 1),
                                         "rounds": rounds, "answer": answer}
        print(f"  answer names KeyError and port: {ok}", flush=True)
        shutil.rmtree(ws, ignore_errors=True)

    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
