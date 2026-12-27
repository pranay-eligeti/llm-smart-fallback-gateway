"""Recorded end-to-end demo against two real local inference runtimes.

Starts three processes (the transformers server, an Ollama-compatible forwarder
standing in front of the shared Ollama, and the gateway), stages a real outage by
killing the forwarder, then restores it. Writes:

    results/demo_run.json          step-by-step evidence
    results/demo_llm_events.jsonl  the gateway's telemetry for this run

    python demo_real.py --hf-model PATH_OR_HUB_ID
"""
import argparse
import json
import os
import platform
import secrets
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
GATEWAY, HF, FORWARD = 8101, 8102, 8111
EVENTS = RESULTS / "demo_llm_events.jsonl"


def port_open(port):
    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def spawn(name, *args, env=None):
    log = (ROOT / "runs" / f"demo_{name}.log").open("w", encoding="utf-8")
    return subprocess.Popen([sys.executable, "-u", *args], cwd=ROOT, env=env,
                            stdout=log, stderr=subprocess.STDOUT)


def wait_port(port, process, limit_s):
    end = time.monotonic() + limit_s
    while time.monotonic() < end:
        if process.poll() is not None:
            raise RuntimeError(f"process for port {port} exited early, see runs/*.log")
        if port_open(port):
            return
        time.sleep(1)
    raise RuntimeError(f"port {port} did not open within {limit_s}s")


def call(path, key, body=None):
    request = urllib.request.Request(
        f"http://127.0.0.1:{GATEWAY}{path}",
        None if body is None else json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    start = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=400) as response:
            status, payload = response.status, json.load(response)
            headers = response.headers
    except urllib.error.HTTPError as exc:
        status, payload, headers = exc.code, json.load(exc), exc.headers
    return {"http_status": status, "client_ms": round((time.monotonic() - start) * 1000),
            "retry_after": headers.get("Retry-After"), "body": payload}


def events_for(request_id):
    rows = [json.loads(line) for line in EVENTS.read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if r["request_id"] == request_id]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hf-model", default=os.environ.get("HF_MODEL_PATH"))
    args = parser.parse_args()
    for port in (GATEWAY, HF, FORWARD):
        if port_open(port):
            parser.error(f"port {port} is already in use")
    RESULTS.mkdir(exist_ok=True)
    (ROOT / "runs").mkdir(exist_ok=True)
    EVENTS.unlink(missing_ok=True)

    research, intern = secrets.token_urlsafe(18), secrets.token_urlsafe(18)
    env = {**os.environ, "GATEWAY_KEY_RESEARCH": research, "GATEWAY_KEY_INTERN": intern,
           "OLLAMA_CHAT_URL": f"http://127.0.0.1:{FORWARD}/api/chat"}
    steps, processes = [], {}

    def step(title, data):
        steps.append({"step": title, "at": datetime.now(timezone.utc).isoformat(), **data})
        print(f"[{len(steps)}] {title}", flush=True)

    def chat(title, key, prompt, **extra):
        result = call("/v1/chat/completions", key,
                      {"messages": [{"role": "user", "content": prompt}],
                       "max_tokens": 48, "temperature": 0, **extra})
        body = result["body"]
        request_id = body.get("request_id") or body.get("gateway", {}).get("request_id")
        record = {"http_status": result["http_status"], "client_ms": result["client_ms"]}
        if result["http_status"] == 200:
            record.update(gateway=body["gateway"], usage=body.get("usage"),
                          answer=body["choices"][0]["message"]["content"],
                          finish_reason=body["choices"][0]["finish_reason"])
        else:
            record.update(error=body.get("error"), retry_after=result["retry_after"])
        record["attempts"] = [
            {k: r[k] for k in ("provider", "status", "error_type", "latency_ms", "failover")}
            for r in events_for(request_id)] if request_id and EVENTS.exists() else []
        step(title, record)
        return record

    def health():
        return call("/v1/providers/health", research)["body"]

    def wait_state(wanted, limit_s=90):
        end = time.monotonic() + limit_s
        while time.monotonic() < end:
            snapshot = health()
            if snapshot["ollama-qwen3"]["state"] == wanted:
                return snapshot
            time.sleep(1)
        raise RuntimeError(f"primary never became {wanted}: {health()}")

    try:
        model = ["--model", args.hf_model] if args.hf_model else []
        processes["hf"] = spawn("hf", "local_hf_server.py", *model, "--port", str(HF))
        wait_port(HF, processes["hf"], 400)
        processes["forwarder"] = spawn("forwarder", "scripts/ollama_forwarder.py",
                                       "--port", str(FORWARD))
        wait_port(FORWARD, processes["forwarder"], 30)
        processes["gateway"] = spawn("gateway", "gateway.py", "--port", str(GATEWAY), "--log",
                                     str(EVENTS), "--health-interval", "5", env=env)
        wait_port(GATEWAY, processes["gateway"], 30)
        time.sleep(3)
        step("health at start", {"providers": health()})

        chat("success via primary (Ollama qwen3:4b)", research,
             "In one short sentence, what does a load balancer do?")

        victim = processes["forwarder"]
        killed_at = time.monotonic()
        victim.kill()
        victim.wait(timeout=20)
        # On Windows a venv launcher's child interpreter can outlive it briefly.
        while port_open(FORWARD) and time.monotonic() - killed_at < 20:
            time.sleep(0.1)
        if port_open(FORWARD):
            raise RuntimeError("primary endpoint is still accepting connections")
        step("outage: killed the primary endpoint process",
             {"killed_pid": victim.pid, "return_code": victim.returncode,
              "ms_until_port_closed": round((time.monotonic() - killed_at) * 1000),
              "port_8111_accepting": False})

        chat("failover to secondary (transformers SmolLM2)", research,
             "In one short sentence, what does a cache do?")
        step("circuit opened by health probes", {"providers": wait_state("open")})
        chat("open circuit: primary skipped, no wasted attempt", research,
             "In one short sentence, what is a queue?")

        processes["forwarder"] = spawn("forwarder", "scripts/ollama_forwarder.py",
                                       "--port", str(FORWARD))
        wait_port(FORWARD, processes["forwarder"], 30)
        step("primary restored", {"providers": wait_state("half_open")})
        chat("recovery: trial request served by primary again", research,
             "In one short sentence, what is a hash table?")
        step("health after recovery", {"providers": health()})

        step("authentication: wrong key", {"http_status": call(
            "/v1/chat/completions", "not-a-key",
            {"messages": [{"role": "user", "content": "hi"}]})["http_status"]})
        for number in range(1, 5):
            chat(f"rate limit: intern request {number} of 4 (limit 3 per minute)", intern,
                 "Say hello.", model="hf-smollm2", max_tokens=8)
        step("usage: research", {"usage": call("/v1/usage", research)["body"]})
        step("usage: intern", {"usage": call("/v1/usage", intern)["body"]})
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=20)

    log = (ROOT / "runs" / "demo_hf.log").read_text(encoding="utf-8", errors="replace")
    correlation = [line for line in log.splitlines() if line.startswith("completion ")]
    rows = [json.loads(line) for line in EVENTS.read_text(encoding="utf-8").splitlines()]
    hf_attempts = {r["attempt_id"] for r in rows if r["provider"] == "hf-smollm2"}
    matched = sum(any(f"X-Attempt-ID={a} " in line for line in correlation) for a in hf_attempts)
    report = {
        "command": "python demo_real.py",
        "environment": {"os": platform.system(), "python": platform.python_version(),
                        "cpu_threads": os.cpu_count(),
                        "note": "single laptop; other inference workloads were running"},
        "backends": {"ollama-qwen3": "Ollama runtime, qwen3:4b, reached through a forwarder",
                     "hf-smollm2": "Hugging Face transformers on CPU, SmolLM2-360M-Instruct"},
        "steps": steps,
        "correlation": {"secondary_attempts_in_telemetry": len(hf_attempts),
                        "found_in_secondary_server_log": matched,
                        "secondary_server_log_lines": correlation},
        "telemetry_rows": len(rows),
    }
    (RESULTS / "demo_run.json").write_text(json.dumps(report, indent=2) + "\n",
                                           encoding="utf-8", newline="\n")
    shutil.copyfile(EVENTS, ROOT / "runs" / "llm_events.jsonl")
    print(f"wrote results/demo_run.json and {len(rows)} telemetry rows")


if __name__ == "__main__":
    main()
