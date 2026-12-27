"""Behaviour tests against scripted HTTP fixtures. No model weights or network needed."""
import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from gateway import Gateway, Provider, load_config, make_server
from policy import Breaker, Ledger, TeamPolicy
from providers import partial_answer

SCHEMA = {"ts", "project", "request_id", "attempt_id", "team", "provider", "model", "status",
          "error_type", "latency_ms", "input_tokens", "output_tokens", "token_basis",
          "cost_usd", "cost_basis", "failover"}
OK = {"choices": [{"message": {"role": "assistant", "content": "fixture reply"}}],
      "usage": {"prompt_tokens": 100, "completion_tokens": 50}}
HELLO = [{"role": "user", "content": "private-prompt-text"}]


class Fixture:
    """Scripted upstream: each step is (status, payload[, delay_s]); the last one repeats."""

    def __init__(self, *steps):
        self.steps, self.requests = list(steps) or [(200, OK)], []
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            def serve(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                fixture.requests.append((self.path, dict(self.headers), json.loads(raw or "null")))
                status, payload, *delay = (fixture.steps.pop(0) if len(fixture.steps) > 1
                                           else fixture.steps[0])
                if delay:
                    time.sleep(delay[0])
                data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:
                    pass

            do_GET = do_POST = serve

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()

    def provider(self, name, **kwargs):
        path = "/api/chat" if kwargs.get("kind") == "ollama" else "/v1/chat/completions"
        return Provider(name, self.base + path, kwargs.pop("model", "fixture-model"), **kwargs)

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class Base(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = Path(directory.name)
        self.log = self.dir / "events.jsonl"

    def fixture(self, *steps):
        fixture = Fixture(*steps)
        self.addCleanup(fixture.close)
        return fixture

    def events(self):
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]

    def gateway(self, providers, **kwargs):
        kwargs.setdefault("backoff_s", 0.01)
        return Gateway(providers, self.log, **kwargs)


class RetryAndFailoverTests(Base):
    def test_retry_is_bounded_then_fails_over(self):
        bad, good = self.fixture((503, {})), self.fixture()
        g = self.gateway([bad.provider("a", max_retries=2), good.provider("b")], failure_threshold=10)
        code, result = g.chat("t", HELLO)
        self.assertEqual(code, 200)
        self.assertEqual(len(bad.requests), 3)
        self.assertEqual(result["gateway"]["attempt"], 4)
        rows = self.events()
        self.assertEqual([r["failover"] for r in rows], [False, False, False, True])
        self.assertEqual({r["request_id"] for r in rows}, {result["gateway"]["request_id"]})
        self.assertEqual(len({r["attempt_id"] for r in rows}), 4)

    def test_retry_recovers_on_same_provider(self):
        flaky = self.fixture((503, {}), (200, OK))
        code, result = self.gateway([flaky.provider("a", max_retries=1)]).chat("t", HELLO)
        self.assertEqual((code, result["gateway"]["attempt"], result["gateway"]["failover"]),
                         (200, 2, False))

    def test_timeout_fails_over_without_retry(self):
        slow, good = self.fixture((200, OK, 1.0)), self.fixture()
        g = self.gateway([slow.provider("a", timeout_s=0.2, max_retries=3), good.provider("b")])
        code, result = g.chat("t", HELLO)
        self.assertEqual((code, result["gateway"]["provider"]), (200, "b"))
        self.assertEqual(self.events()[0]["error_type"], "timeout")
        self.assertEqual(len(self.events()), 2)

    def test_overall_deadline(self):
        slow = self.fixture((200, OK, 1.0))
        g = self.gateway([slow.provider("a"), slow.provider("b")], deadline_s=0.3)
        self.assertEqual(g.chat("t", HELLO)[0], 504)

    def test_bad_request_is_not_retried_or_failed_over(self):
        bad, good = self.fixture((400, {})), self.fixture()
        g = self.gateway([bad.provider("a", max_retries=2), good.provider("b")])
        code, result = g.chat("t", HELLO)
        self.assertEqual((code, result["upstream_error"]), (502, "http_400"))
        self.assertEqual((len(bad.requests), len(good.requests)), (1, 0))
        self.assertEqual(g.health()["a"]["failures"], 0)

    def test_auth_error_fails_over_without_retry(self):
        bad, good = self.fixture((401, {})), self.fixture()
        g = self.gateway([bad.provider("a", max_retries=2), good.provider("b")])
        self.assertEqual(g.chat("t", HELLO)[1]["gateway"]["provider"], "b")
        self.assertEqual(len(bad.requests), 1)

    def test_invalid_upstream_body(self):
        bad, good = self.fixture((200, b"not json")), self.fixture()
        g = self.gateway([bad.provider("a"), good.provider("b")])
        self.assertEqual(g.chat("t", HELLO)[1]["gateway"]["provider"], "b")
        self.assertEqual(self.events()[0]["error_type"], "invalid_response")


class CircuitTests(Base):
    def test_open_circuit_skips_primary(self):
        bad, good = self.fixture((503, {})), self.fixture()
        g = self.gateway([bad.provider("a"), good.provider("b")], failure_threshold=2)
        for _ in range(3):
            code, result = g.chat("t", HELLO)
        self.assertEqual(len(bad.requests), 2)
        self.assertEqual((result["gateway"]["attempt"], result["gateway"]["failover"]), (1, True))

    def test_all_open_still_tries(self):
        only = self.fixture((503, {}), (200, OK))
        g = self.gateway([only.provider("a")], failure_threshold=1)
        self.assertEqual(g.chat("t", HELLO)[0], 503)
        self.assertEqual(g.chat("t", HELLO)[0], 200)
        self.assertEqual(g.health()["a"]["state"], "closed")

    def test_cooldown_half_open(self):
        now = [0.0]
        breaker = Breaker(["a"], threshold=2, cooldown_s=10, clock=lambda: now[0])
        breaker.failure("a", "x")
        breaker.failure("a", "x")
        self.assertFalse(breaker.allow("a"))
        now[0] = 11
        self.assertTrue(breaker.allow("a"))
        breaker.failure("a", "x")  # one failed trial reopens
        self.assertFalse(breaker.allow("a"))

    def test_passing_probe_does_not_erase_traffic_failures(self):
        breaker = Breaker(["a"], threshold=2)
        breaker.failure("a", "http_500")
        breaker.probe_result("a", True, "ok")
        breaker.failure("a", "http_500")
        self.assertTrue(breaker.is_open("a"))
        breaker.probe_result("a", True, "ok")
        self.assertEqual(breaker.snapshot()["a"]["state"], "half_open")

    def test_probes(self):
        up = self.fixture((200, {"models": [{"name": "fixture-model"}]}))
        missing = self.fixture((200, {"models": []}))
        down = Provider("down", "http://127.0.0.1:1/v1/chat/completions", "m", connect_timeout_s=0.3)
        g = self.gateway([up.provider("up", kind="ollama"), missing.provider("missing", kind="ollama"),
                          down], failure_threshold=1)
        health = g.probe_all(timeout=0.5)
        self.assertEqual(health["up"]["state"], "closed")
        self.assertEqual(health["missing"]["last_error"], "probe_model_not_installed")
        self.assertEqual(health["down"]["state"], "open")
        self.assertEqual(up.requests[0][0], "/api/tags")


class OllamaAdapterTests(Base):
    def reply(self, content, **extra):
        return {"message": {"content": content}, "prompt_eval_count": 7, "eval_count": 3, **extra}

    def test_request_and_response_mapping(self):
        ollama = self.fixture((200, self.reply('{"answer": "Paris"}')))
        g = self.gateway([ollama.provider("o", kind="ollama", input_price=1.0, output_price=2.0)])
        code, result = g.chat("t", HELLO, max_tokens=20, temperature=0)
        self.assertEqual(code, 200)
        self.assertEqual(result["choices"][0]["message"]["content"], "Paris")
        self.assertEqual(result["usage"]["total_tokens"], 10)
        self.assertAlmostEqual(result["gateway"]["cost_usd"], 13e-6)
        body = ollama.requests[0][2]
        self.assertEqual(body["options"], {"num_ctx": 4096, "num_predict": 20, "temperature": 0})
        self.assertFalse(body["think"])
        self.assertEqual(body["format"]["required"], ["answer"])

    def test_truncated_reply(self):
        ollama = self.fixture((200, self.reply('{"answer": "A long\\nans', done_reason="length")))
        result = self.gateway([ollama.provider("o", kind="ollama")]).chat("t", HELLO)[1]
        self.assertEqual(result["choices"][0]["finish_reason"], "length")
        self.assertEqual(result["choices"][0]["message"]["content"], "A long\nans")
        self.assertEqual(partial_answer("garbage"), "")

    def test_unparseable_reply_is_an_error(self):
        ollama = self.fixture((200, self.reply("thinking out loud")))
        self.assertEqual(self.gateway([ollama.provider("o", kind="ollama")]).chat("t", HELLO)[0], 503)


class CostAndTelemetryTests(Base):
    def test_cost_basis(self):
        reported = {**OK, "usage": {**OK["usage"], "cost": 0.25}}
        cases = [(reported, {}, 0.25, "reported", "measured"),
                 (OK, {"input_price": 1.0, "output_price": 1.0}, 0.00015, "configured_price", "measured"),
                 (OK, {}, None, "unavailable", "measured"),
                 ({"choices": OK["choices"]}, {"input_price": 1.0, "output_price": 1.0},
                  None, "unavailable", "unavailable")]
        for index, (payload, prices, cost, basis, token_basis) in enumerate(cases):
            fixture = self.fixture((200, payload))
            self.gateway([fixture.provider("a", **prices)]).chat("t", HELLO)
            row = self.events()[index]
            self.assertEqual((row["cost_usd"], row["cost_basis"], row["token_basis"]),
                             (cost, basis, token_basis))

    def test_schema_privacy_and_upstream_correlation(self):
        upstream = self.fixture()
        g = self.gateway([upstream.provider("a", key="upstream-secret")])
        result = g.chat("t", HELLO)[1]
        row = self.events()[0]
        self.assertLessEqual(SCHEMA, set(row))
        text = self.log.read_text(encoding="utf-8")
        for secret in ("private-prompt-text", "upstream-secret", "fixture reply"):
            self.assertNotIn(secret, text)
        headers = {k.lower(): v for k, v in upstream.requests[0][1].items()}
        self.assertEqual(headers["x-request-id"], result["gateway"]["request_id"])
        self.assertEqual(headers["x-attempt-id"], row["attempt_id"])
        self.assertNotIn("upstream-secret", repr(g.providers[0]))


class LimitTests(Base):
    def test_rate_limit_is_per_team(self):
        g = self.gateway([self.fixture().provider("a")], rpm=1)
        self.assertEqual(g.chat("one", HELLO)[0], 200)
        code, result = g.chat("one", HELLO)
        self.assertEqual(code, 429)
        self.assertGreater(result["retry_after_s"], 0)
        self.assertEqual(g.chat("two", HELLO)[0], 200)

    def test_cost_budget(self):
        g = self.gateway([self.fixture().provider("a", input_price=10.0, output_price=10.0)],
                         teams={"t": TeamPolicy(cost_budget_usd=0.001)})
        self.assertEqual(g.chat("t", HELLO)[0], 200)
        self.assertEqual(g.chat("t", HELLO)[1]["error"], "team cost budget exceeded")

    def test_parallel_requests_cannot_overrun_the_cost_budget(self):
        upstream = self.fixture((200, OK, 0.3))
        g = self.gateway([upstream.provider("a", input_price=1000.0, output_price=1000.0)],
                         teams={"t": TeamPolicy(token_budget=10**9, cost_budget_usd=0.02)})
        codes = []
        threads = [threading.Thread(target=lambda: codes.append(g.chat("t", HELLO, 10)[0]))
                   for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual((codes.count(200), codes.count(429)), (1, 7))

    def test_missing_usage_still_charges_the_cost_budget(self):
        silent = self.fixture((200, {"choices": OK["choices"]}))
        g = self.gateway([silent.provider("a", input_price=10.0, output_price=10.0)],
                         teams={"t": TeamPolicy(cost_budget_usd=0.001)})
        self.assertEqual(g.chat("t", HELLO)[0], 200)
        self.assertEqual(g.chat("t", HELLO)[1]["error"], "team cost budget exceeded")
        self.assertIsNone(self.events()[0]["cost_usd"])  # telemetry stays honest

    def test_zero_rpm_blocks_without_crashing(self):
        g = self.gateway([self.fixture().provider("a")], rpm=0)
        self.assertEqual(g.chat("t", HELLO)[0], 429)

    def test_measured_tokens_replace_reservation_and_window_resets(self):
        now = [0.0]
        ledger = Ledger(TeamPolicy(token_budget=100, budget_window_s=3600), clock=lambda: now[0])
        self.assertEqual(ledger.admit("t", 90), (None, None))
        ledger.settle("t", 90, 20, None)
        self.assertEqual(ledger.usage("t")["tokens_used"], 20)
        self.assertEqual(ledger.admit("t", 90)[0], "team token budget exceeded")
        now[0] = 3601
        self.assertIsNone(ledger.admit("t", 90)[0])

    def test_failed_requests_release_the_reservation(self):
        g = self.gateway([self.fixture((500, {})).provider("a")])
        g.chat("t", HELLO)
        self.assertEqual(g.ledger.usage("t")["tokens_used"], 0)


class HttpApiTests(Base):
    def setUp(self):
        super().setUp()
        self.upstream = self.fixture()
        self.g = self.gateway([self.upstream.provider("a"), self.upstream.provider("b")],
                              routes={"auto": ["a"], "other": ["b"]}, default_route="auto",
                              teams={"limited": TeamPolicy(rpm=1)})
        server = make_server(self.g, {"key-one": "team", "key-two": "limited"}, port=0)
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}"

    def request(self, path, body=None, key="key-one", raw=None):
        data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
        request = urllib.request.Request(self.url + path, data,
                                         {"Authorization": f"Bearer {key}"} if key else {})
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, json.load(response), response.headers
        except urllib.error.HTTPError as exc:
            return exc.code, json.load(exc), exc.headers

    def chat(self, **body):
        return self.request("/v1/chat/completions", {"messages": HELLO, **body})

    def test_authentication(self):
        for key in (None, "wrong"):
            self.assertEqual(self.request("/v1/chat/completions", {"messages": HELLO}, key)[0], 401)
            self.assertEqual(self.request("/v1/usage", key=key)[0], 401)
        self.assertEqual(self.request("/health", key=None)[1], {"status": "up"})
        self.assertEqual(self.upstream.requests, [])

    def test_routing_and_openai_shape(self):
        status, body, headers = self.chat()
        self.assertEqual((status, body["gateway"]["provider"]), (200, "a"))
        self.assertEqual(headers["X-Request-ID"], body["gateway"]["request_id"])
        self.assertEqual(self.chat(model="other")[1]["gateway"]["provider"], "b")
        self.assertEqual(self.chat(model="b")[1]["gateway"]["provider"], "b")
        self.assertEqual(self.chat(model="missing")[0], 404)
        self.assertIn("other", [m["id"] for m in self.request("/v1/models")[1]["data"]])
        self.assertEqual(self.request("/v1/providers/health")[1]["a"]["state"], "closed")
        self.assertEqual(self.request("/v1/usage")[1]["requests_last_minute"], 3)

    def test_invalid_requests(self):
        for body in ({"messages": []}, {"messages": [{"role": "tool", "content": "x"}]},
                     {"messages": HELLO, "max_tokens": 0}, {"messages": HELLO, "stream": True},
                     {"messages": HELLO, "tools": []}, {"messages": HELLO, "temperature": 3},
                     {"messages": HELLO, "model": 5}, []):
            self.assertEqual(self.request("/v1/chat/completions", body)[0], 400, body)
        self.assertEqual(self.request("/v1/chat/completions", raw=b"{")[0], 400)
        self.assertEqual(self.request("/v1/chat/completions", raw=b"x" * 70_000)[0], 413)
        self.assertEqual(self.request("/v1/chat/completions", raw=b"[" * 60_000)[0], 400)
        self.assertEqual(self.request("/nope", {})[0], 404)
        self.assertEqual(self.upstream.requests, [])

    def test_retry_after_header(self):
        self.assertEqual(self.request("/v1/chat/completions", {"messages": HELLO}, "key-two")[0], 200)
        status, _, headers = self.request("/v1/chat/completions", {"messages": HELLO}, "key-two")
        self.assertEqual(status, 429)
        self.assertGreater(int(headers["Retry-After"]), 0)


class ConfigTests(Base):
    CONFIG = {"providers": [{"name": "a", "url": "http://127.0.0.1:1/v1/chat/completions",
                             "model": "m"},
                            {"name": "remote", "optional": True, "url_env": "U", "model_env": "M",
                             "key_env": "K"}],
              "routes": {"auto": ["a", "remote"]},
              "teams": {"x": {"key_env": "KEY_X", "rpm": 5}, "y": {"key_env": "KEY_Y"}}}

    def load(self, env, config=None):
        path = self.dir / "config.json"
        path.write_text(json.dumps(config or self.CONFIG), encoding="utf-8")
        return load_config(path, env)

    def test_optional_provider_and_env_keys(self):
        g, keys, _ = self.load({"KEY_X": "one"})
        self.assertEqual((list(g.by_name), keys, g.routes["auto"]), (["a"], {"one": "x"}, ["a"]))
        self.assertEqual(g.log, self.dir / "runs" / "llm_events.jsonl")
        g, _, _ = self.load({"KEY_X": "one", "U": "https://api.example.test/v1/chat/completions",
                             "M": "remote-model", "K": "secret"})
        self.assertEqual(g.routes["auto"], ["a", "remote"])

    def test_rejections(self):
        for env in ({}, {"KEY_X": "same", "KEY_Y": "same"},
                    {"KEY_X": "one", "U": "http://api.example.test/v1", "M": "m", "K": "secret"}):
            with self.assertRaises(ValueError):
                self.load(env)
        bad = {**self.CONFIG, "routes": {"auto": ["typo"]}}
        with self.assertRaises(ValueError):
            self.load({"KEY_X": "one"}, bad)

    def test_shipped_config_loads(self):
        g, _, settings = load_config(Path(__file__).with_name("gateway.config.json"),
                                     {"GATEWAY_KEY_RESEARCH": "r"})
        self.assertEqual(list(g.by_name), ["ollama-qwen3", "hf-smollm2"])
        self.assertEqual(settings["port"], 8100)


if __name__ == "__main__":
    unittest.main()
