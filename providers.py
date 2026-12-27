"""Upstream adapters: OpenAI-compatible chat completions and Ollama's native chat API.

Standard library only. Every failure is normalised into ``UpstreamError`` so the
gateway can decide between retry, failover and immediate rejection.
"""
from __future__ import annotations

import http.client
import json
import re
import urllib.parse
import uuid
import time
from dataclasses import dataclass, field

RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}
REQUEST_ERROR_STATUS = {400, 413, 422}  # the request is at fault; do not fail over
MAX_RESPONSE_BYTES = 2_000_000
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

# Ollama with thinking models leaks reasoning prose into plain-text replies, so
# free text is requested through a one-field JSON schema and unwrapped again.
ANSWER_SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}},
                 "required": ["answer"]}


class UpstreamError(Exception):
    def __init__(self, error_type: str, *, retryable: bool, failover: bool = True):
        super().__init__(error_type)
        self.error_type = error_type
        self.retryable = retryable
        self.failover = failover


def http_json(method: str, url: str, body: bytes | None, headers: dict,
              connect_timeout: float, read_timeout: float) -> dict:
    """One HTTP exchange with separate connect and read timeouts. No redirects."""
    parts = urllib.parse.urlsplit(url)
    cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    conn = cls(parts.hostname, parts.port, timeout=connect_timeout)
    try:
        try:
            conn.connect()
        except OSError:  # refused or unreachable within connect_timeout: safe to retry
            raise UpstreamError("connection_error", retryable=True) from None
        conn.sock.settimeout(read_timeout)
        path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        conn.request(method, path, body, headers)
        response = conn.getresponse()
        data = response.read(MAX_RESPONSE_BYTES + 1)
        status = response.status
    except TimeoutError:
        raise UpstreamError("timeout", retryable=False) from None
    except OSError:
        raise UpstreamError("connection_error", retryable=True) from None
    except http.client.HTTPException:
        raise UpstreamError("invalid_response", retryable=True) from None
    finally:
        conn.close()
    if status != 200:
        if status in REQUEST_ERROR_STATUS:
            raise UpstreamError(f"http_{status}", retryable=False, failover=False)
        raise UpstreamError(f"http_{status}", retryable=status in RETRYABLE_STATUS)
    if len(data) > MAX_RESPONSE_BYTES:
        raise UpstreamError("response_too_large", retryable=False)
    try:
        parsed = json.loads(data)
        if not isinstance(parsed, dict):
            raise ValueError
    except ValueError:
        raise UpstreamError("invalid_response", retryable=True) from None
    return parsed


def partial_answer(content: str) -> str:
    """Best-effort text from a ``{"answer": "..."}`` reply cut off by num_predict."""
    match = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)', content, re.S)
    if not match:
        return ""
    try:
        return json.loads(f'"{match.group(1)}"', strict=False)
    except ValueError:
        return match.group(1)


@dataclass
class Provider:
    name: str
    url: str
    model: str
    key: str = field(default="", repr=False)
    input_price: float | None = None   # USD per million tokens
    output_price: float | None = None
    kind: str = "openai"               # "openai" or "ollama"
    timeout_s: float = 60.0
    connect_timeout_s: float = 5.0
    max_retries: int = 0
    health_url: str | None = None
    price_note: str | None = None      # e.g. "illustrative" for local models
    options: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in ("openai", "ollama"):
            raise ValueError(f"provider {self.name}: unknown type {self.kind!r}")
        parts = urllib.parse.urlsplit(self.url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"provider {self.name}: url must be http(s)")
        if self.key and parts.scheme == "http" and parts.hostname not in LOOPBACK_HOSTS:
            raise ValueError(f"provider {self.name}: refusing to send an API key over plain http")

    def _headers(self, extra):
        headers = {"Content-Type": "application/json", **(extra or {})}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        return headers

    def call(self, messages, max_tokens, temperature=None, headers=None, timeout=None) -> dict:
        """Return an OpenAI-shaped ``chat.completion`` dict or raise UpstreamError."""
        read_timeout = min(self.timeout_s, timeout) if timeout else self.timeout_s
        if self.kind == "ollama":
            body = self._ollama_body(messages, max_tokens, temperature)
        else:
            body = {"model": self.model, "messages": messages,
                    "max_tokens": max_tokens, "stream": False}
            if temperature is not None:
                body["temperature"] = temperature
        result = http_json("POST", self.url, json.dumps(body).encode(), self._headers(headers),
                           min(self.connect_timeout_s, read_timeout), read_timeout)
        if self.kind == "ollama":
            return self._from_ollama(result)
        try:
            if not isinstance(result["choices"][0]["message"]["content"], str):
                raise TypeError
        except (KeyError, IndexError, TypeError):
            raise UpstreamError("invalid_response", retryable=True) from None
        return result

    def _ollama_body(self, messages, max_tokens, temperature):
        options = {"num_ctx": 4096, **self.options, "num_predict": max_tokens}
        if temperature is not None:
            options["temperature"] = temperature
        return {"model": self.model, "messages": messages, "stream": False,
                "think": False, "format": ANSWER_SCHEMA, "options": options}

    def _from_ollama(self, result):
        try:
            content = result["message"]["content"]
            truncated = result.get("done_reason") == "length"
            try:
                text = json.loads(content)["answer"]
            except (ValueError, KeyError, TypeError):
                text = partial_answer(content) if truncated else ""
                if not text:
                    raise ValueError("unparseable structured reply") from None
            if not isinstance(text, str):
                raise TypeError
        except (KeyError, TypeError, ValueError):
            raise UpstreamError("invalid_response", retryable=True) from None
        inp, out = result.get("prompt_eval_count"), result.get("eval_count")
        usage = None
        if isinstance(inp, int) and isinstance(out, int):
            usage = {"prompt_tokens": inp, "completion_tokens": out, "total_tokens": inp + out}
        return {"id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion",
                "created": int(time.time()), "model": self.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                             "finish_reason": "length" if truncated else "stop"}],
                "usage": usage}

    def probe(self, timeout: float = 2.0) -> tuple[bool, str]:
        """Cheap liveness check that does not run inference."""
        parts = urllib.parse.urlsplit(self.url)
        base = f"{parts.scheme}://{parts.netloc}"
        if self.health_url:
            url = self.health_url
        elif self.kind == "ollama":
            url = base + "/api/tags"
        else:
            url = self.url.removesuffix("/chat/completions") + "/models"
        try:
            result = http_json("GET", url, None, self._headers(None), timeout, timeout)
        except UpstreamError as exc:
            return False, exc.error_type
        if self.kind == "ollama" and not self.health_url:
            names = {m.get("name") for m in result.get("models", []) if isinstance(m, dict)}
            if self.model not in names and self.model + ":latest" not in names:
                return False, "model_not_installed"
        return True, "ok"
