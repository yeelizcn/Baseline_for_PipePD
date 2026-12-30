#!/usr/bin/env python3
"""Replay a small WildChat prefix against the Mooncake PD proxy."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import requests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/completions")
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--max-tokens-cap", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    trace_path = args.dataset / "requests.jsonl"
    if args.count < 1 or args.max_tokens_cap < 1:
        raise ValueError("count and max-tokens-cap must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    completed = 0
    with trace_path.open(encoding="utf-8") as source, args.output.open(
        "w", encoding="utf-8"
    ) as sink:
        for line in source:
            if completed >= args.count:
                break
            record = json.loads(line)
            payload = {
                "model": "Qwen/Qwen2.5-7B-Instruct",
                "prompt": record["prompt"],
                "max_tokens": min(record["max_new_tokens"], args.max_tokens_cap),
                "temperature": 0,
                "stream": False,
            }
            started = time.perf_counter()
            response = requests.post(args.url, json=payload, timeout=600)
            elapsed = time.perf_counter() - started
            result = {
                "request_id": record["request_id"],
                "status_code": response.status_code,
                "elapsed_s": elapsed,
                "input_token_length": record["input_token_length"],
                "requested_output_tokens": payload["max_tokens"],
            }
            try:
                body = response.json()
            except ValueError:
                body = {"raw": response.text[:2000]}
            result["response"] = body
            sink.write(json.dumps(result, ensure_ascii=False) + "\n")
            sink.flush()
            print(
                json.dumps(
                    {
                        "request_id": record["request_id"],
                        "status_code": response.status_code,
                        "elapsed_s": round(elapsed, 3),
                        "usage": body.get("usage") if isinstance(body, dict) else None,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            response.raise_for_status()
            completed += 1

    if completed != args.count:
        raise RuntimeError(f"Trace ended after {completed} records")
    print(f"completed={completed} output={args.output}")


if __name__ == "__main__":
    main()
