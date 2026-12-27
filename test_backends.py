"""Second-runtime HTTP contract (fake engine) plus opt-in tests against the real models."""
import json
import os
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from local_hf_server import TransformersEngine, make_server
from providers import Provider
from scripts.ollama_forwarder import make_server as make_forwarder

PROMPT = [{"role": "user", "content": "Reply with the single word: ready"}]
MODEL_PATH = Path(os.environ.get(
    "HF_MODEL_PATH", Path(__file__).resolve().parent.parent.parent / "models" / "SmolLM2-360M-Instruct"))
OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")


class FakeEngine:
    """Test fixture standing in for the transformers model."""

    def __init__(self):
        self.fail = None

    def generate(self, messages, max_tokens, temperature):
        if self.fail:
            raise self.fail
        return "fixture text", 11, min(max_tokens, 2), "stop"


def serve(test, server):
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    test.addCleanup(server.server_close)
    test.addCleanup(server.shutdown)
    return f"http://127.0.0.1:{server.server_port}"


def post(url, body):
    request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"X-Request-ID": "abc123", "X-Attempt-ID": "def\t456"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as exc:
        return exc.code, json.load(exc)


class ServerContractTests(unittest.TestCase):
    def setUp(self):
        self.engine, self.lines = FakeEngine(), []
        self.url = serve(self, make_server(self.engine, "fixture-model", port=0,
                                           log=self.lines.append))

    def test_openai_shape_and_correlation_log(self):
        status, body = post(self.url, {"messages": PROMPT, "max_tokens": 8})
        self.assertEqual(status, 200)
        self.assertEqual(body["choices"][0]["message"]["content"], "fixture text")
        self.assertEqual(body["usage"]["total_tokens"], 13)
        self.assertIn("X-Request-ID=abc123 X-Attempt-ID=def456", self.lines[0])
        self.assertNotIn("ready", self.lines[0])

    def test_errors(self):
        for body in ({}, {"messages": []}, {"messages": PROMPT, "stream": True},
                     {"messages": PROMPT, "max_tokens": "5"}):
            self.assertEqual(post(self.url, body)[0], 400, body)
        self.engine.fail = RuntimeError("boom")
        self.assertEqual(post(self.url, {"messages": PROMPT})[0], 500)

    def test_provider_adapter_and_probe(self):
        provider = Provider("p", self.url + "/v1/chat/completions", "fixture-model")
        self.assertEqual(provider.probe(), (True, "ok"))
        self.assertEqual(provider.call(PROMPT, 8)["usage"]["completion_tokens"], 2)

    def test_forwarder_is_transparent_and_limited(self):
        url = serve(self, make_forwarder(self.url, port=0))
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(url + "/v1/models", timeout=10)
        self.assertEqual(caught.exception.code, 404)


@unittest.skipUnless((MODEL_PATH / "model.safetensors").exists(), "SmolLM2 weights not present")
class RealSecondRuntimeTests(unittest.TestCase):
    def test_real_generation_reports_measured_tokens(self):
        engine = TransformersEngine(str(MODEL_PATH))
        url = serve(self, make_server(engine, "SmolLM2-360M-Instruct", port=0, log=lambda _: None))
        provider = Provider("hf", url + "/v1/chat/completions", "SmolLM2-360M-Instruct",
                            timeout_s=180)
        result = provider.call(PROMPT, 16, temperature=0)
        self.assertTrue(result["choices"][0]["message"]["content"])
        self.assertGreater(result["usage"]["prompt_tokens"], 0)
        self.assertLessEqual(result["usage"]["completion_tokens"], 16)


class RealOllamaTests(unittest.TestCase):
    def test_real_structured_reply(self):
        provider = Provider("ollama", OLLAMA + "/api/chat", "qwen3:4b", kind="ollama",
                            timeout_s=180, connect_timeout_s=1)
        ok, detail = provider.probe()
        if not ok:
            self.skipTest(f"Ollama with qwen3:4b not available ({detail})")
        result = provider.call(PROMPT, 32, temperature=0)
        self.assertIn("ready", result["choices"][0]["message"]["content"].lower())
        self.assertGreater(result["usage"]["completion_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
