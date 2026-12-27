"""Local OpenAI-compatible LLM gateway with routing, failover and per-team limits.

Standard library only:  python gateway.py --config gateway.config.json
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from policy import Breaker, Ledger, TeamPolicy
from providers import Provider, UpstreamError

__all__ = ["Gateway", "Provider", "make_server", "load_config"]

MAX_BODY_BYTES = 65_536
MAX_OUTPUT_TOKENS = 2048
ROLES = ("system", "user", "assistant")
UNSUPPORTED = ("tools", "tool_choice", "functions", "response_format")


def usage_of(result: dict) -> dict:
    usage = result.get("usage")
    return usage if isinstance(usage, dict) else {}


def price(provider: Provider, result: dict, inp, out) -> tuple[float | None, str]:
    """A provider-reported cost wins; otherwise measured tokens x configured price."""
    reported = usage_of(result).get("cost")
    if type(reported) in (int, float) and reported >= 0:
        return float(reported), "reported"
    if inp is None or provider.input_price is None or provider.output_price is None:
        return None, "unavailable"
    return (inp * provider.input_price + out * provider.output_price) / 1e6, "configured_price"


def estimate(provider: Provider, prompt_bytes: int, max_tokens: int) -> float:
    """Upper-end cost of one call at configured prices; 0 for an unpriced provider."""
    if provider.input_price is None or provider.output_price is None:
        return 0.0
    return (prompt_bytes * provider.input_price + max_tokens * provider.output_price) / 1e6


class Gateway:
    def __init__(self, providers, log, rpm=30, token_budget=10_000, *, teams=None, routes=None,
                 default_route=None, project="01-llm-gateway", failure_threshold=3,
                 cooldown_s=30.0, deadline_s=120.0, backoff_s=0.2):
        self.providers = list(providers)
        self.by_name = {p.name: p for p in self.providers}
        if len(self.by_name) != len(self.providers):
            raise ValueError("provider names must be unique")
        self.routes = {name: list(chain) for name, chain in (routes or {}).items()}
        for name, chain in self.routes.items():
            if not chain or set(chain) - set(self.by_name):
                raise ValueError(f"route {name!r} is empty or names an unknown provider")
        self.default_route = default_route
        if default_route and default_route not in self.routes:
            raise ValueError("default_route is not a configured route")
        self.ledger = Ledger(TeamPolicy(rpm, token_budget), teams)
        self.breaker = Breaker(self.by_name, failure_threshold, cooldown_s)
        self.project, self.deadline_s, self.backoff_s = project, deadline_s, backoff_s
        self.log = Path(log)
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self._stop = threading.Event()

    # -- telemetry ---------------------------------------------------------
    def record(self, event):
        with self.lock, self.log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

    # -- health ------------------------------------------------------------
    def probe_all(self, timeout=2.0):
        for provider in self.providers:
            self.breaker.probe_result(provider.name, *provider.probe(timeout))
        return self.health()

    def start_health_monitor(self, interval_s=10.0, timeout=2.0):
        def loop():
            while not self._stop.is_set():
                self.probe_all(timeout)
                self._stop.wait(interval_s)
        threading.Thread(target=loop, daemon=True).start()

    def close(self):
        self._stop.set()

    def health(self):
        snapshot = self.breaker.snapshot()
        for name, entry in snapshot.items():
            entry["model"] = self.by_name[name].model
        return snapshot

    # -- routing -----------------------------------------------------------
    def resolve(self, model):
        """Map the requested ``model`` to an ordered provider chain, or None."""
        if model in (None, "", "auto"):
            name = self.default_route or ("auto" if "auto" in self.routes else None)
            return [self.by_name[n] for n in self.routes[name]] if name else list(self.providers)
        if model in self.routes:
            return [self.by_name[n] for n in self.routes[model]]
        if model in self.by_name:
            return [self.by_name[model]]
        return None

    def models(self):
        names = dict.fromkeys(["auto", *self.routes, *self.by_name])
        return {"object": "list", "data": [{"id": n, "object": "model", "owned_by": "gateway"}
                                           for n in names]}

    # -- request handling ----------------------------------------------------
    def chat(self, team, messages, max_tokens=128, model=None, temperature=None, request_id=None):
        request_id = request_id or uuid.uuid4().hex
        chain = self.resolve(model)
        if chain is None:
            return 404, {"error": "unknown model or route", "request_id": request_id}
        # Conservative admission: byte count + output cap, reconciled with measured usage.
        prompt_bytes = len(json.dumps(messages).encode())
        reservation = prompt_bytes + max_tokens
        # Held while in flight, so parallel requests cannot all pass the cost budget check.
        hold = max((estimate(p, prompt_bytes, max_tokens) for p in chain), default=0.0)
        denied, retry_after = self.ledger.admit(team, reservation, hold)
        if denied:
            return 429, {"error": denied, "retry_after_s": retry_after, "request_id": request_id}
        charged, spent = 0, 0.0
        deadline = time.monotonic() + self.deadline_s
        # Skip open circuits; if every circuit is open, try the chain anyway.
        candidates = [p for p in chain if self.breaker.allow(p.name)] or chain
        attempt = 0
        try:
            for provider in candidates:
                for retry in range(provider.max_retries + 1):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.05:  # too little left to be worth an attempt
                        return 504, {"error": "gateway deadline exceeded", "request_id": request_id}
                    attempt += 1
                    attempt_id = uuid.uuid4().hex
                    failover = provider.name != chain[0].name
                    event = {"ts": datetime.now(timezone.utc).isoformat(), "project": self.project,
                             "request_id": request_id, "attempt_id": attempt_id, "team": team,
                             "provider": provider.name, "model": provider.model, "status": "error",
                             "error_type": "internal_error", "latency_ms": 0.0,
                             "input_tokens": None, "output_tokens": None,
                             "token_basis": "unavailable", "cost_usd": None,
                             "cost_basis": "unavailable", "failover": failover, "attempt": attempt}
                    if provider.price_note:
                        event["price_note"] = provider.price_note
                    start = time.monotonic()
                    try:
                        result = provider.call(
                            messages, max_tokens, temperature=temperature, timeout=remaining,
                            headers={"X-Request-ID": request_id, "X-Attempt-ID": attempt_id})
                    except UpstreamError as exc:
                        event["error_type"] = exc.error_type
                        if not exc.failover:  # bad request, not an unhealthy provider
                            return 502, {"error": "upstream rejected the request",
                                         "upstream_error": exc.error_type, "request_id": request_id}
                        self.breaker.failure(provider.name, exc.error_type)
                        retry_same = (exc.retryable and retry < provider.max_retries
                                      and not self.breaker.is_open(provider.name))
                    else:
                        usage = usage_of(result)
                        inp, out = usage.get("prompt_tokens"), usage.get("completion_tokens")
                        measured = all(type(v) is int and v >= 0 for v in (inp, out))
                        if not measured:
                            inp = out = None
                        cost, basis = price(provider, result, inp, out)
                        charged = inp + out if measured else reservation
                        # No usage from a priced backend: the budget is charged the estimate.
                        spent = (cost if cost is not None
                                 else estimate(provider, prompt_bytes, max_tokens))
                        event.update(status="ok", error_type=None, input_tokens=inp,
                                     output_tokens=out, cost_usd=cost, cost_basis=basis,
                                     token_basis="measured" if measured else "unavailable")
                        self.breaker.success(provider.name)
                        result["gateway"] = {
                            "request_id": request_id, "attempt_id": attempt_id,
                            "provider": provider.name, "model": provider.model,
                            "attempt": attempt, "failover": failover,
                            "cost_usd": cost, "cost_basis": basis}
                        return 200, result
                    finally:
                        event["latency_ms"] = round((time.monotonic() - start) * 1000, 2)
                        self.record(event)
                    if not retry_same:
                        break
                    time.sleep(min(self.backoff_s * 2 ** retry, max(0.0, deadline - time.monotonic())))
            return 503, {"error": "all upstream providers unavailable", "request_id": request_id}
        finally:
            self.ledger.settle(team, reservation, charged, spent, hold)


def parse_request(body):
    """Validate the OpenAI-style request subset. Raises ValueError with a safe message."""
    if not isinstance(body, dict):
        raise ValueError("body must be a JSON object")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages or not all(
            isinstance(m, dict) and m.get("role") in ROLES and isinstance(m.get("content"), str)
            for m in messages):
        raise ValueError("messages must be a non-empty list of {role, content} with text content")
    cap = body.get("max_tokens", body.get("max_completion_tokens", 128))
    if type(cap) is not int or not 1 <= cap <= MAX_OUTPUT_TOKENS:
        raise ValueError(f"max_tokens must be an integer from 1 to {MAX_OUTPUT_TOKENS}")
    if body.get("stream"):
        raise ValueError("streaming is not supported")
    if any(body.get(k) is not None for k in UNSUPPORTED):
        raise ValueError("tools and response_format are not supported")
    temperature = body.get("temperature")
    if temperature is not None and (type(temperature) not in (int, float)
                                    or not 0 <= temperature <= 2):
        raise ValueError("temperature must be between 0 and 2")
    model = body.get("model")
    if model is not None and not isinstance(model, str):
        raise ValueError("model must be a string")
    return ([{"role": m["role"], "content": m["content"]} for m in messages],
            cap, model, temperature)


def make_server(gateway, team_keys, host="127.0.0.1", port=8100):
    def authenticate(header):
        token = header.removeprefix("Bearer ").encode()
        found = None
        for key, team in team_keys.items():  # constant-time compare against every key
            if hmac.compare_digest(token, key.encode()):
                found = team
        return found

    class Handler(BaseHTTPRequestHandler):
        timeout = 30  # drop clients that stall while sending

        def reply(self, code, payload, headers=None):
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                return self.reply(200, {"status": "up"})
            team = authenticate(self.headers.get("Authorization", ""))
            if team is None:
                return self.reply(401, {"error": "unauthorized"})
            if self.path == "/v1/models":
                return self.reply(200, gateway.models())
            if self.path == "/v1/usage":
                return self.reply(200, gateway.ledger.usage(team))
            if self.path == "/v1/providers/health":
                return self.reply(200, gateway.health())
            self.reply(404, {"error": "not found"})

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self.reply(400, {"error": "invalid Content-Length"})
            # Read the body before rejecting: closing with unread bytes can reset
            # the connection on Windows and hide the status code from the client.
            raw = self.rfile.read(length) if 0 < length <= MAX_BODY_BYTES else b""
            unread = min(length, 4_000_000) if length > MAX_BODY_BYTES else 0
            while unread > 0 and (chunk := self.rfile.read(min(unread, 65_536))):
                unread -= len(chunk)
            if self.path != "/v1/chat/completions":
                return self.reply(404, {"error": "not found"})
            team = authenticate(self.headers.get("Authorization", ""))
            if team is None:
                return self.reply(401, {"error": "unauthorized"})
            if length > MAX_BODY_BYTES:
                return self.reply(413, {"error": "request body too large"})
            try:
                messages, cap, model, temperature = parse_request(json.loads(raw))
            except (ValueError, RecursionError) as exc:  # RecursionError: absurdly deep JSON
                bad_json = isinstance(exc, (json.JSONDecodeError, RecursionError))
                message = "invalid JSON" if bad_json else str(exc)
                return self.reply(400, {"error": message})
            request_id = uuid.uuid4().hex
            code, payload = gateway.chat(team, messages, cap, model, temperature, request_id)
            headers = {"X-Request-ID": request_id}
            if code == 429 and payload.get("retry_after_s"):
                headers["Retry-After"] = str(payload["retry_after_s"])
            self.reply(code, payload, headers)

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer((host, port), Handler)


def load_config(path, env=None):
    """Build (gateway, team_keys, settings) from a JSON file; secrets come from env vars."""
    env = os.environ if env is None else env
    path = Path(path)
    cfg = json.loads(path.read_text(encoding="utf-8"))
    providers = []
    for p in cfg["providers"]:
        # url_env / model_env / key_env keep endpoints and secrets out of the file.
        url = env.get(p.get("url_env", ""), p.get("url"))
        model = env.get(p.get("model_env", ""), p.get("model"))
        key = env.get(p.get("key_env", ""), "")
        if not url or not model or (p.get("key_env") and not key):
            if p.get("optional"):
                continue
            raise ValueError(f"provider {p['name']}: url, model or key is not set")
        providers.append(Provider(
            p["name"], url, model, key,
            p.get("input_price_per_mtok"), p.get("output_price_per_mtok"),
            kind=p.get("type", "openai"), timeout_s=p.get("timeout_s", 60),
            connect_timeout_s=p.get("connect_timeout_s", 5),
            max_retries=p.get("max_retries", 1), health_url=p.get("health_url"),
            price_note=p.get("price_note"), options=p.get("options", {})))
    if not providers:
        raise ValueError("no providers are enabled")
    names = {p.name for p in providers}
    configured = {p["name"] for p in cfg["providers"]}
    routes = {}
    for route, chain in cfg.get("routes", {}).items():
        if set(chain) - configured:
            raise ValueError(f"route {route!r} names an unknown provider")
        enabled = [n for n in chain if n in names]  # drop disabled optional providers
        if enabled:
            routes[route] = enabled
    teams, keys = {}, {}
    for team, t in cfg["teams"].items():
        key = env.get(t["key_env"], "")
        if not key:
            continue  # a team without a configured key simply cannot sign in
        if key in keys:
            raise ValueError("two teams share the same API key")
        keys[key] = team
        teams[team] = TeamPolicy(t.get("rpm", 30), t.get("token_budget", 10_000),
                                 t.get("cost_budget_usd"), t.get("budget_window_s"))
    if not keys:
        raise ValueError("set at least one team key, e.g. " +
                         next(iter(cfg["teams"].values()))["key_env"])
    health = cfg.get("health", {})
    log = Path(cfg.get("log", "runs/llm_events.jsonl"))
    gateway = Gateway(
        providers, log if log.is_absolute() else path.parent / log, teams=teams, routes=routes,
        default_route=cfg.get("default_route"),
        failure_threshold=health.get("failure_threshold", 3),
        cooldown_s=health.get("cooldown_s", 30), deadline_s=cfg.get("deadline_s", 120))
    settings = {**cfg.get("listen", {}), "health_interval_s": health.get("interval_s", 10),
                "probe_timeout_s": health.get("probe_timeout_s", 2)}
    return gateway, keys, settings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(Path(__file__).with_name("gateway.config.json")))
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--log", help="override the telemetry file")
    parser.add_argument("--health-interval", type=float, help="seconds between probes; 0 disables")
    args = parser.parse_args(argv)
    try:
        gateway, keys, settings = load_config(args.config)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f"configuration: {exc}")
    if args.log:
        gateway.log = Path(args.log)
        gateway.log.parent.mkdir(parents=True, exist_ok=True)
    host = args.host or settings.get("host", "127.0.0.1")
    port = args.port or settings.get("port", 8100)
    interval = (settings["health_interval_s"] if args.health_interval is None
                else args.health_interval)
    if interval:
        gateway.start_health_monitor(interval, settings["probe_timeout_s"])
    server = make_server(gateway, keys, host, port)
    print(f"gateway on http://{host}:{port}/v1/chat/completions; providers: "
          f"{', '.join(gateway.by_name)}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        gateway.close()
        server.server_close()


if __name__ == "__main__":
    main()
