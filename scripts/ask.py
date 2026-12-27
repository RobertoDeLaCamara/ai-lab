#!/usr/bin/env python3
"""Ask the local Ollama model a question, optionally with piped context.

Usage:
    scripts/ask.py "explain what set_seed does"
    git diff main | scripts/ask.py "review this diff: bugs and unclear names only"
    scripts/ask.py --think "is this split leaking data?" < experiments/01-reproducibility/train.py

Environment:
    OLLAMA_HOST   default http://localhost:11434
    OLLAMA_MODEL  default gemma4:12b

Uses keep_alive=-1, so asking never unloads a pinned model (see `just llm-unload`).
Standard library only: it works without `uv sync`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request


def build_messages(prompt: str, context: str | None, system: str | None) -> list[dict]:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    content = prompt if not context else f"{prompt}\n\n<context>\n{context}\n</context>"
    messages.append({"role": "user", "content": content})
    return messages


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("prompt", help="question or instruction")
    parser.add_argument("--model", default=os.environ.get("OLLAMA_MODEL", "gemma4:12b"))
    parser.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
    parser.add_argument("--system", help="system prompt")
    parser.add_argument("--think", action="store_true", help="enable the model's thinking mode")
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()

    context = None if sys.stdin.isatty() else sys.stdin.read()
    payload = {
        "model": args.model,
        "messages": build_messages(args.prompt, context, args.system),
        "stream": True,
        "think": args.think,
        "keep_alive": -1,
    }
    req = urllib.request.Request(
        f"{args.host.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=args.timeout) as resp:
        for line in resp:
            chunk = json.loads(line)
            if "error" in chunk:
                print(f"\nollama error: {chunk['error']}", file=sys.stderr)
                return 1
            sys.stdout.write(chunk.get("message", {}).get("content", ""))
            sys.stdout.flush()
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
