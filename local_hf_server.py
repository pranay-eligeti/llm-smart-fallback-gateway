"""Second inference runtime: a minimal OpenAI-compatible server on Hugging Face transformers.

It runs SmolLM2-360M-Instruct in its own process, independent of Ollama. torch and
transformers are imported only when the real model is loaded, so the HTTP contract
is testable without them.

    python local_hf_server.py --model PATH_OR_HUB_ID --port 8102
"""
from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
MAX_BODY_BYTES = 65_536
MAX_NEW_TOKENS = 512
MAX_INPUT_TOKENS = 4096


class TransformersEngine:
    def __init__(self, model_path: str, dtype: str = "float32", threads: int = 4,
                 max_time_s: float = 110.0):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(threads)
        self.torch, self.max_time_s = torch, max_time_s
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=getattr(torch, dtype), low_cpu_mem_usage=True).eval()
        self.lock = threading.Lock()  # one generation at a time on CPU

    def generate(self, messages, max_tokens, temperature):
        ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt")
        input_tokens = ids.shape[1]
        if input_tokens > MAX_INPUT_TOKENS:
            raise ValueError("prompt is too long")
        sampling = ({"do_sample": True, "temperature": temperature} if temperature
                    else {"do_sample": False})
        with self.lock, self.torch.inference_mode():
            output = self.model.generate(
                ids, attention_mask=self.torch.ones_like(ids), max_new_tokens=max_tokens,
                max_time=self.max_time_s, pad_token_id=self.tokenizer.eos_token_id, **sampling)
        new = output[0, input_tokens:]
        stopped = len(new) > 0 and int(new[-1]) == self.tokenizer.eos_token_id
        return (self.tokenizer.decode(new, skip_special_tokens=True).strip(),
                input_tokens, len(new), "stop" if stopped else "length")


def make_server(engine, model_name, host="127.0.0.1", port=8102, log=print):
    class Handler(BaseHTTPRequestHandler):
        timeout = 30

        def reply(self, code, payload):
            data = json.dumps(payload).encode()
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except OSError:  # caller gave up (timeout) while we were generating
                log("client disconnected before the reply was sent")

        def do_GET(self):
            if self.path == "/health":
                return self.reply(200, {"status": "ok", "model": model_name, "device": "cpu"})
            if self.path == "/v1/models":
                return self.reply(200, {"object": "list", "data": [
                    {"id": model_name, "object": "model", "owned_by": "local-transformers"}]})
            self.reply(404, {"error": "not found"})

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if 0 < length <= MAX_BODY_BYTES else b""
                if self.path != "/v1/chat/completions":
                    return self.reply(404, {"error": "not found"})
                body = json.loads(raw)
                messages, cap = body["messages"], body.get("max_tokens", 128)
                temperature = body.get("temperature") or 0.0
                if (not isinstance(messages, list) or not messages or not all(
                        isinstance(m, dict) and m.get("role") in ("system", "user", "assistant")
                        and isinstance(m.get("content"), str) for m in messages)
                        or type(cap) is not int or cap < 1 or body.get("stream")
                        or type(temperature) not in (int, float) or not 0 <= temperature <= 2):
                    raise ValueError
                start = time.monotonic()
                text, inp, out, finish = engine.generate(
                    messages, min(cap, MAX_NEW_TOKENS), float(temperature))
            except (ValueError, KeyError, TypeError, AttributeError):
                return self.reply(400, {"error": "invalid request"})
            except Exception as exc:  # inference failure: report it as a server error
                log(f"generation failed: {type(exc).__name__}")
                return self.reply(500, {"error": "generation failed"})
            # Correlation IDs from the gateway, sanitised. Prompts are never logged.
            ids = " ".join(f"{h}={re.sub(r'[^0-9a-zA-Z-]', '', self.headers.get(h, ''))[:40] or '-'}"
                           for h in ("X-Request-ID", "X-Attempt-ID"))
            log(f"completion {ids} input_tokens={inp} output_tokens={out} "
                f"ms={(time.monotonic() - start) * 1000:.0f}")
            self.reply(200, {
                "id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion",
                "created": int(time.time()), "model": model_name,
                "choices": [{"index": 0, "finish_reason": finish,
                             "message": {"role": "assistant", "content": text}}],
                "usage": {"prompt_tokens": inp, "completion_tokens": out,
                          "total_tokens": inp + out}})

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer((host, port), Handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=os.environ.get("HF_MODEL_PATH", DEFAULT_MODEL))
    parser.add_argument("--name", default="SmolLM2-360M-Instruct")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8102)
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"],
                        help="float32 was several times faster than bfloat16 on the CPU used here")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    engine = TransformersEngine(args.model, args.dtype, args.threads)
    server = make_server(engine, args.name, args.host, args.port,
                         log=lambda line: print(line, flush=True))
    print(f"{args.name} on http://{args.host}:{args.port}/v1/chat/completions", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
