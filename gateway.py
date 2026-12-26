"""Local OpenAI-compatible gateway; no external dependency."""
import argparse
import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


@dataclass
class Provider:
    name: str
    url: str
    model: str
    key: str = ""
    input_price: float | None = None  # USD per million tokens
    output_price: float | None = None

    def call(self, messages, max_tokens):
        body = json.dumps(dict(model=self.model, messages=messages,
                               max_tokens=max_tokens, stream=False)).encode()
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        req = urllib.request.Request(self.url, body, headers)
        with urllib.request.urlopen(req, timeout=20) as res:
            result = json.load(res)
        if not result.get("choices"):
            raise ValueError("Invalid provider response")
        return result


class Gateway:
    def __init__(self, providers, log, rpm=30, token_budget=10000):
        self.providers, self.log = providers, Path(log)
        self.rpm, self.token_budget = rpm, token_budget
        self.lock = threading.Lock()
        self.usage = {}
        self.log.parent.mkdir(parents=True, exist_ok=True)

    def record(self, event):
        with self.lock, self.log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

    def chat(self, team, messages, max_tokens=128):
        request_id = uuid.uuid4().hex
        # Conservative admission: byte count + output cap, reconciled with measured usage.
        reservation = len(json.dumps(messages).encode()) + max_tokens
        now = time.monotonic()
        with self.lock:
            state = self.usage.setdefault(team, {"times": [], "tokens": 0})
            state["times"] = [t for t in state["times"] if now - t < 60]
            if len(state["times"]) >= self.rpm or state["tokens"] + reservation > self.token_budget:
                return 429, {"error": "team rate limit or session token budget exceeded"}
            state["times"].append(now)
            state["tokens"] += reservation
        charged = 0
        try:
            for index, provider in enumerate(self.providers):
                start = time.monotonic()
                event = dict(request_id=request_id, timestamp=time.time(), team=team,
                             provider=provider.name, model=provider.model, attempt=index+1)
                try:
                    result = provider.call(messages, max_tokens)
                    usage = result.get("usage") or {}
                    inp, out = usage.get("prompt_tokens"), usage.get("completion_tokens")
                    measured = isinstance(inp, int) and isinstance(out, int) and inp >= 0 and out >= 0
                    charged = inp + out if measured else reservation
                    priced = provider.input_price is not None and provider.output_price is not None
                    cost = (inp * provider.input_price + out * provider.output_price) / 1e6 if measured and priced else None
                    event.update(status="ok", input_tokens=inp if measured else None,
                                 output_tokens=out if measured else None, cost_usd=cost,
                                 usage_measured=measured)
                    result["gateway"] = {"provider": provider.name, "attempt": index+1, "request_id": request_id}
                    return 200, result
                except urllib.error.HTTPError as exc:
                    event.update(status="error", error=f"http_{exc.code}")
                    if exc.code not in (408, 429, 500, 502, 503, 504):
                        return 502, {"error": "non-retryable upstream error"}
                except (OSError, ValueError) as exc:
                    event.update(status="error", error=type(exc).__name__)
                finally:
                    event["latency_ms"] = round((time.monotonic()-start)*1000, 2)
                    self.record(event)
            return 503, {"error": "all upstream providers unavailable"}
        finally:
            with self.lock:
                state["tokens"] += charged - reservation


def make_server(gateway, team_keys, host="127.0.0.1", port=8000):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, payload):
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.reply(200 if self.path == "/health" else 404,
                       {"status": "up"} if self.path == "/health" else {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.reply(404, {"error":"not found"})
            team = team_keys.get(self.headers.get("Authorization", "").removeprefix("Bearer "))
            if team is None:
                return self.reply(401, {"error": "unauthorized"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 65536:
                    raise ValueError()
                body = json.loads(self.rfile.read(length))
                messages, cap = body["messages"], body.get("max_tokens", 128)
                if not isinstance(messages, list) or not messages or not all(
                    isinstance(m, dict) and m.get("role") in ("user","system","assistant")
                    and isinstance(m.get("content"), str) for m in messages):
                    raise ValueError()
                if type(cap) is not int or not 1 <= cap <= 2048 or body.get("stream"):
                    raise ValueError()
            except (ValueError, KeyError, TypeError):
                return self.reply(400, {"error": "invalid request; streaming unsupported"})
            self.reply(*gateway.chat(team, messages, cap))

        def log_message(self, *args):
            pass
    return ThreadingHTTPServer((host, port), Handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--log", default="runs/events.jsonl")
    args = parser.parse_args()
    if not os.environ.get("GATEWAY_KEY"):
        parser.error("Set GATEWAY_KEY first; no default credentials.")
    providers = []
    for tag in ("PRIMARY", "SECONDARY"):
        url, model = os.environ.get(tag+"_URL"), os.environ.get(tag+"_MODEL")
        if not url or not model:
            parser.error(f"Set {tag}_URL and {tag}_MODEL")
        providers.append(Provider(tag.lower(), url, model, os.environ.get(tag+"_KEY",""),
                                  float(os.environ[tag+"_INPUT_PRICE"]) if tag+"_INPUT_PRICE" in os.environ else None,
                                  float(os.environ[tag+"_OUTPUT_PRICE"]) if tag+"_OUTPUT_PRICE" in os.environ else None))
    make_server(Gateway(providers, args.log), {os.environ["GATEWAY_KEY"]:"local"}, port=args.port).serve_forever()
