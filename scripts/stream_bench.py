#!/usr/bin/env python3
"""Measure streaming latency and throughput for one vLLM chat server."""

import argparse
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed


def stream_once(url: str, model: str, prompt: str, max_tokens: int, timeout: int) -> dict:
    body = {
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "messages": [{"role": "user", "content": prompt}],
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    first_token_at = None
    token_times = []
    text = []
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            delta = chunk["choices"][0].get("delta") or {}
            piece = delta.get("content") or ""
            if not piece:
                continue
            now = time.perf_counter()
            if first_token_at is None:
                first_token_at = now
            token_times.append(now)
            text.append(piece)
    finished = time.perf_counter()
    gaps = [b - a for a, b in zip(token_times, token_times[1:])]
    completion_tokens = len(token_times)
    return {
        "answer": "".join(text),
        "stream_chunks": completion_tokens,
        "ttft_s": None if first_token_at is None else round(first_token_at - started, 4),
        "inter_token_latency_s": None if not gaps else round(statistics.mean(gaps), 4),
        "wall_time_s": round(finished - started, 4),
        "tokens_per_second": None
        if finished == started
        else round(completion_tokens / (finished - started), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="Write eight short sentences about GPU memory.")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--requests", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()

    started = time.perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [
            pool.submit(
                stream_once,
                args.url,
                args.model,
                args.prompt,
                args.max_tokens,
                args.timeout,
            )
            for _ in range(args.requests)
        ]
        for future in as_completed(futures):
            results.append(future.result())
    elapsed = time.perf_counter() - started
    total_chunks = sum(item["stream_chunks"] for item in results)
    ttfts = [item["ttft_s"] for item in results if item["ttft_s"] is not None]
    itls = [
        item["inter_token_latency_s"]
        for item in results
        if item["inter_token_latency_s"] is not None
    ]
    summary = {
        "requests": args.requests,
        "concurrency": args.concurrency,
        "max_tokens": args.max_tokens,
        "wall_time_s": round(elapsed, 4),
        "total_stream_chunks": total_chunks,
        "aggregate_tokens_per_second": round(total_chunks / elapsed, 3) if elapsed else None,
        "mean_ttft_s": round(statistics.mean(ttfts), 4) if ttfts else None,
        "mean_inter_token_latency_s": round(statistics.mean(itls), 4) if itls else None,
        "results": results,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
