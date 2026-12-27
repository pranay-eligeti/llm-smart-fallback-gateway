"""Measure gateway overhead, failover cost and both real backends.

    python benchmark.py --hf-model PATH_OR_HUB_ID   ->  results/benchmark.json

Overhead and failover use instant HTTP fixtures, so they measure the gateway and
the OS network stack only. Backend latency uses the real models.
"""
import argparse
import json
import os
import platform
import socket
import statistics
import tempfile
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from demo import fixture
from gateway import Gateway, Provider, make_server
from local_hf_server import DEFAULT_MODEL, TransformersEngine
from local_hf_server import make_server as make_hf_server

PROMPTS = ["In one sentence, what does a load balancer do?",
           "In one sentence, what is a cache?",
           "In one sentence, what is a message queue?",
           "In one sentence, what is a database index?",
           "In one sentence, what is a circuit breaker in software?"]


def summary(values):
    ordered = sorted(values)
    rank = lambda f: ordered[max(0, -(-int(f * 100) * len(ordered) // 100) - 1)]
    return {"n": len(ordered), "mean_ms": round(statistics.fmean(ordered), 2),
            "p50_ms": round(rank(.5), 2), "p95_ms": round(rank(.95), 2),
            "max_ms": round(ordered[-1], 2)}


def timed(function):
    start = time.perf_counter()
    result = function()
    return (time.perf_counter() - start) * 1000, result


def serve(server):
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    return server


def overhead(log, rounds=200):
    upstream = fixture("overhead")
    provider = Provider("fixture", f"http://127.0.0.1:{upstream.server_port}/v1/chat/completions",
                        "fixture")
    gateway = Gateway([provider], log, rpm=10**9, token_budget=10**12)
    server = serve(make_server(gateway, {"bench": "bench"}, port=0))
    body = json.dumps({"messages": [{"role": "user", "content": PROMPTS[0]}]}).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{server.server_port}/v1/chat/completions", body,
        {"Authorization": "Bearer bench"})
    messages = [{"role": "user", "content": PROMPTS[0]}]
    direct = [timed(lambda: provider.call(messages, 64))[0] for _ in range(rounds)]
    through = [timed(lambda: urllib.request.urlopen(request, timeout=10).read())[0]
               for _ in range(rounds)]
    for item in (server, upstream):
        item.shutdown()
        item.server_close()
    return {"direct_to_fixture": summary(direct), "through_gateway": summary(through),
            "added_p50_ms": round(summary(through)["p50_ms"] - summary(direct)["p50_ms"], 2)}


def failover(log, trials=5):
    upstream = fixture("secondary")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        dead_port = probe.getsockname()[1]  # closed again: nothing listens here
    closed, opened = [], []
    for _ in range(trials):
        primary = Provider("dead", f"http://127.0.0.1:{dead_port}/v1/chat/completions", "m",
                           connect_timeout_s=1, max_retries=1)
        secondary = Provider("live", f"http://127.0.0.1:{upstream.server_port}/v1/chat/completions",
                             "fixture")
        gateway = Gateway([primary, secondary], log, failure_threshold=2)
        messages = [{"role": "user", "content": "hi"}]
        closed.append(timed(lambda: gateway.chat("bench", messages))[0])
        opened.append(timed(lambda: gateway.chat("bench", messages))[0])
    upstream.shutdown()
    upstream.server_close()
    return {"connect_timeout_s": 1, "retries_on_primary": 1,
            "request_with_dead_primary_circuit_closed": summary(closed),
            "request_with_dead_primary_circuit_open": summary(opened)}


def backend(gateway, name, max_tokens):
    def ask(prompt):
        elapsed, (status, payload) = timed(lambda: gateway.chat(
            "bench", [{"role": "user", "content": prompt}], max_tokens, name, 0))
        return {"status": status, "latency_ms": round(elapsed, 1),
                "usage": payload.get("usage") if status == 200 else None,
                "finish_reason": payload["choices"][0]["finish_reason"] if status == 200 else None,
                "answer": payload["choices"][0]["message"]["content"] if status == 200 else None}

    warmup = ask(PROMPTS[0])
    runs = [ask(prompt) for prompt in PROMPTS]
    good = [r for r in runs if r["status"] == 200]
    out_tokens = sum(r["usage"]["completion_tokens"] for r in good if r["usage"])
    seconds = sum(r["latency_ms"] for r in good) / 1000
    return {"max_tokens": max_tokens, "warmup_latency_ms": warmup["latency_ms"],
            "succeeded": len(good), "of": len(runs),
            "latency": summary([r["latency_ms"] for r in good]) if good else None,
            "output_tokens_per_s_end_to_end": round(out_tokens / seconds, 2) if seconds else None,
            "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hf-model", default=os.environ.get("HF_MODEL_PATH", DEFAULT_MODEL))
    parser.add_argument("--ollama", default=os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434"))
    args = parser.parse_args()
    out = Path(__file__).parent / "results" / "benchmark.json"
    report = {"command": "python benchmark.py",
              "started": datetime.now(timezone.utc).isoformat(),
              "environment": {"os": platform.system(), "python": platform.python_version(),
                              "cpu_threads": os.cpu_count(), "hf_torch_threads": 4,
                              "note": "single laptop that was also running other work; "
                                      "inference lock held during the run"}}
    with tempfile.TemporaryDirectory() as directory:
        log = Path(directory) / "events.jsonl"
        report["gateway_overhead_fixture"] = overhead(log)
        print("overhead done", flush=True)
        report["failover_fixture"] = failover(log)
        print("failover done", flush=True)
        engine = TransformersEngine(args.hf_model)
        hf = serve(make_hf_server(engine, "SmolLM2-360M-Instruct", port=0, log=lambda _: None))
        providers = [
            Provider("ollama-qwen3", args.ollama + "/api/chat", "qwen3:4b", kind="ollama",
                     timeout_s=180),
            Provider("hf-smollm2", f"http://127.0.0.1:{hf.server_port}/v1/chat/completions",
                     "SmolLM2-360M-Instruct", timeout_s=180)]
        gateway = Gateway(providers, log, rpm=10**6, token_budget=10**9, deadline_s=400)
        report["backends"] = {}
        for provider in providers:
            report["backends"][provider.name] = backend(gateway, provider.name, 48)
            print(provider.name, "done", flush=True)
            out.parent.mkdir(exist_ok=True)
            out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
        hf.shutdown()
        hf.server_close()


if __name__ == "__main__":
    main()
