#!/usr/bin/env python3
"""Time one chat completion and print tokens per second.

This script measures generation speed. It asks for a fixed number of
tokens, waits for the full JSON reply, and uses the server's usage
counts when they are present.
"""

import argparse
import json
import time
import urllib.error
import urllib.request


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument(
        "--prompt",
        default="What is the capital of France? Answer in one sentence.",
    )
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()

    body = {
        "model": args.model,
        "temperature": 0,
        "max_tokens": args.max_tokens,
        "stream": False,
        "messages": [{"role": "user", "content": args.prompt}],
    }
    request = urllib.request.Request(
        args.url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            payload = json.loads(response.read().decode())
            status = response.status
    except urllib.error.HTTPError as error:
        raise SystemExit(f"HTTP {error.code}: {error.read().decode()}") from error
    elapsed = time.perf_counter() - started

    usage = payload.get("usage") or {}
    completion_tokens = usage.get("completion_tokens")
    answer = payload["choices"][0]["message"]["content"]
    tokens_per_second = (
        round(completion_tokens / elapsed, 3) if completion_tokens else None
    )

    print(
        json.dumps(
            {
                "http_status": status,
                "answer": answer,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": completion_tokens,
                "wall_time_s": round(elapsed, 3),
                "tokens_per_second": tokens_per_second,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
