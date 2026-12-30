#!/usr/bin/env python3
"""Fail-fast validation for a Mooncake 2P+2D smoke run."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path


SUCCESS = "Successfully received all KVs and hidden states, skip model forwarding"
FALLBACK_MARKERS = (
    "Failed to receive",
    "redo model forwarding",
    "Transfer Return Error",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("/workspace"))
    parser.add_argument("--result", type=Path)
    parser.add_argument("--proxy", default="http://127.0.0.1:8000")
    return parser.parse_args()


def require_health(url: str) -> None:
    with urllib.request.urlopen(f"{url}/health", timeout=10) as response:
        if response.status != 200:
            raise RuntimeError(f"health check returned {response.status}: {url}")


def main() -> None:
    args = parse_args()
    require_health(args.proxy)

    prefill = (args.base / "logs" / "prefill.log").read_text(
        encoding="utf-8", errors="replace"
    )
    decode = (args.base / "logs" / "decode.log").read_text(
        encoding="utf-8", errors="replace"
    )
    if "KV send DONE" not in prefill:
        raise RuntimeError("prefill log has no successful KV send")
    success_count = decode.count(SUCCESS)
    if success_count == 0:
        raise RuntimeError("decode log has no successful Mooncake KV receive")
    fallback = [marker for marker in FALLBACK_MARKERS if marker in decode]
    if fallback:
        raise RuntimeError(f"decode fallback/error markers found: {fallback}")

    result_count = None
    if args.result is not None:
        rows = [json.loads(line) for line in args.result.read_text(encoding="utf-8").splitlines()]
        if not rows or any(row.get("status_code") != 200 for row in rows):
            raise RuntimeError("result JSONL is empty or contains non-200 responses")
        result_count = len(rows)

    print(
        json.dumps(
            {
                "proxy_health": 200,
                "decode_success_rank_lines": success_count,
                "fallback_markers": 0,
                "result_rows": result_count,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"validation failed: {exc}", file=sys.stderr)
        raise

