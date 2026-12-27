#!/usr/bin/env python3
"""Pin, unload or list models in Ollama. Standard library only (no curl needed).

Usage:
    scripts/ollama_ctl.py ps
    scripts/ollama_ctl.py pin [MODEL]      # keep in VRAM until unloaded
    scripts/ollama_ctl.py unload [MODEL]   # free its VRAM now

Environment:
    OLLAMA_HOST   default http://localhost:11434
    OLLAMA_MODEL  default gemma4:12b
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request


def call(host: str, path: str, payload: dict | None = None, timeout: float = 300) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        f"{host.rstrip('/')}{path}", data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["ps", "pin", "unload"])
    parser.add_argument("model", nargs="?", default=os.environ.get("OLLAMA_MODEL", "gemma4:12b"))
    parser.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
    args = parser.parse_args()

    if args.action == "ps":
        models = call(args.host, "/api/ps")["models"]
        for m in models:
            print(f"{m['name']}  vram={m['size_vram'] / 1e9:.2f} GB  expires={m['expires_at']}")
        if not models:
            print("no models loaded")
        return 0

    keep_alive = -1 if args.action == "pin" else 0
    call(args.host, "/api/generate", {"model": args.model, "keep_alive": keep_alive})
    print(f"{'pinned' if keep_alive else 'unloaded'} {args.model}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
