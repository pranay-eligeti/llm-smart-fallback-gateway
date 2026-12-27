# LLM gateway with smart fallbacks

One OpenAI-compatible endpoint in front of several model backends. If the primary is down, slow or
erroring, the request is retried within limits and then served by the next backend. Teams
authenticate with their own key and have request, token and cost limits. Every attempt is logged
with correlated IDs, tokens, latency and cost.

**Use case:** an application team wants to call "the LLM" at one URL without writing retry,
failover, quota and accounting code in every service.

The gateway is Python standard library only.

```mermaid
flowchart LR
  C[Client] -->|Bearer team key| G[Gateway /v1/chat/completions]
  G --> A[Auth, rate limit, token and cost budget]
  A --> R[Route: ordered backend chain]
  R --> B{Circuit breaker}
  B -->|primary| O[Ollama runtime: qwen3:4b]
  B -->|fallback| H[transformers server: SmolLM2-360M-Instruct]
  B -.->|optional| X[Any OpenAI-compatible HTTPS provider]
  P[Health probes] --> B
  G --> L[(runs/llm_events.jsonl)]
  L --> D[Cost and latency dashboard]
```

The two local backends are two independent inference runtimes, with different models, in separate
processes **on one machine**. They are not two independent vendors, and they share that machine as
a single point of failure.

## Setup

Python 3.11.

1. Primary: install [Ollama](https://ollama.com), then `ollama pull qwen3:4b`.
2. Secondary: `pip install -r requirements.txt` (CPU torch and transformers).
3. Keys: set `GATEWAY_KEY_RESEARCH` and/or `GATEWAY_KEY_INTERN` to long random strings (see
   `.env.example`). There are no default credentials.

## Run

```sh
python local_hf_server.py --model HuggingFaceTB/SmolLM2-360M-Instruct   # port 8102
python gateway.py --config gateway.config.json                          # port 8100
```

```sh
curl http://127.0.0.1:8100/v1/chat/completions \
  -H "Authorization: Bearer $GATEWAY_KEY_RESEARCH" \
  -d '{"model":"auto","messages":[{"role":"user","content":"What is a cache?"}],"max_tokens":48}'
```

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | Non-streaming chat; adds a `gateway` block (backend, attempt, failover, cost, IDs) |
| `GET /v1/models` | Routes and backends that can be named in `model` |
| `GET /v1/usage` | The calling team's consumption and limits |
| `GET /v1/providers/health` | Circuit state per backend |
| `GET /health` | Liveness, no key needed |

### Routing

`model` selects the chain: `auto` (or omitted) is the default route, a route name uses that route,
a backend name pins one backend. Routes, timeouts, retries, prices and team limits are all in
`gateway.config.json`. A remote OpenAI-compatible provider is enabled by setting
`REMOTE_CHAT_URL`, `REMOTE_MODEL` and `REMOTE_API_KEY`; without them it is skipped. No remote
provider was exercised in this repository.

### Failure handling

| Upstream result | Retry same backend | Try next backend |
|---|---|---|
| Connection error, 408, 429, 500, 502, 503, 504, unusable body | yes, up to `max_retries`, exponential back-off | yes |
| Read timeout | no | yes |
| 401, 403, 404, other statuses | no | yes |
| 400, 413, 422 | no | no, returns 502 |

After 3 consecutive failures a backend's circuit opens and it is skipped; after a cooldown or a
passing probe it is tried again, and one more failure reopens it (requests arriving at the same
time can all reach it before that). Traffic and probe failures are counted separately so a
healthy `/api/tags` cannot hide failing inference. If every circuit is open the chain is tried
anyway. An overall deadline bounds the whole request.

## Demo

```sh
python demo.py                                  # seconds, HTTP fixtures, no models
python demo_real.py --hf-model PATH_OR_HUB_ID   # real models and a real outage
```

`demo_real.py` starts the second runtime, an Ollama-compatible forwarder in front of Ollama, and
the gateway. It sends a request, **kills the forwarder process**, and sends more. The outage is
real at the network level (the primary endpoint stops accepting connections); the Ollama service
itself keeps running because other programs were using it. The recorded run is in
[`results/demo_run.json`](results/demo_run.json):

| Step | Served by | Attempts |
|---|---|---|
| Primary healthy | qwen3:4b | 1 ok |
| Primary endpoint killed | SmolLM2 | 2 connection errors, then ok |
| Circuit open | SmolLM2 | 1 ok, dead primary skipped |
| Endpoint restored | qwen3:4b | 1 ok (trial request) |
| Wrong key | none | 401 |
| 4th request from a 3-per-minute team | none | 429 with `Retry-After` |

The 429 row depends on timing: the limit is a sliding minute, so all four requests must arrive
within 60 s. On a later re-run on a more heavily loaded machine each SmolLM2 reply took 18-35 s,
the first request had left the window, and the fourth was admitted.

All 5 secondary attempt IDs in the gateway telemetry appear in the secondary server's own log.
The events are in `results/demo_llm_events.jsonl` and are the sample shipped with the
[dashboard](https://github.com/pranay-eligeti/llm-cost-latency-dashboard).

## Cost and accounting

Tokens come from the backend (`token_basis: measured`). Cost is provider-reported if the response
carries `usage.cost`, otherwise measured tokens x configured price (`configured_price`), otherwise
`unavailable`. Local models have no bill: their prices in the config are **illustrative** and are
tagged as such in telemetry. No prompt text or key is logged.

## Measured results

`python benchmark.py` writes [`results/benchmark.json`](results/benchmark.json). Windows 11
laptop, 16 CPU threads, which was also running other work; the shared inference lock was held.

**Gateway itself** (instant HTTP fixture upstream, 200 calls each):

| Path | P50 | P95 |
|---|---|---|
| Direct to fixture | 3.12 ms | 15.41 ms |
| Through gateway | 12.42 ms | 36.18 ms |

**Cost of a dead primary** (connect timeout 1 s, one retry, 5 trials):

| Circuit | P50 per request |
|---|---|
| Closed: two failed attempts, back-off, then fallback | 2,226 ms |
| Open: dead backend skipped | 4.7 ms |

**Real backends** (5 one-sentence prompts, `max_tokens` 48, after one warm-up):

| Backend | Succeeded | P50 | Max | Output tokens/s end to end |
|---|---|---|---|---|
| Ollama, qwen3:4b | 5/5 | 6.0 s | 6.5 s | 7.2 |
| transformers CPU, SmolLM2-360M | 5/5 | 6.5 s | 10.4 s | 4.4 |

Five samples on a busy machine are indicative only; answers were not scored for quality.

`results/dtype_comparison.json`: on this CPU, with other work running, SmolLM2 generated 0.05-0.18
output tokens/s in bfloat16 (the checkpoint's native type) and about 1.1-1.7 tokens/s in float32,
so float32 is the default.

## Tests

```sh
python -m unittest -v
```

40 tests. 38 use scripted HTTP fixtures or a fake engine and need no model, network or third-party
package; this is what CI runs. 2 call the real backends and skip when they are unavailable; the
output of a run with both present is in `results/real_backend_tests.txt`.

## Trade-offs

- **Standard library server.** Few moving parts and easy to read; no async, so each in-flight
  request holds a thread.
- **No retry on read timeout.** Repeating a slow generation doubles the wait and the compute.
- **Ollama native API** instead of its OpenAI-compatible one, to set `num_ctx` and to request
  structured output, which stops the thinking model leaking reasoning text into replies.
- **Conservative admission.** A request reserves prompt bytes + `max_tokens`, then settles to the
  measured count. It can reject a request that would have fitted.
- **Cost budget is checked before a request, not after.** A request is admitted while spend plus
  the estimated cost of requests still in flight is under the budget, so the last one admitted can
  cross it. A backend that returns no usage is charged that estimate.

## Limitations

- No streaming, tools, `response_format` or multimodal content; such requests are rejected.
- Rate limits, budgets and circuit state live in one process and reset on restart.
- No TLS; bind to localhost or put it behind a reverse proxy. Keys are plain environment variables.
- Failed or timed-out attempts may still consume compute or be billed upstream; they are logged
  with unknown tokens and cost and are not charged to the team.
- A backend without configured prices counts against the cost budget only through a cost it
  reports, which cannot be estimated in advance.
- Fallback changes the model, so answer quality can change. Quality was not evaluated here.
- The Ollama adapter counts the few tokens of its JSON wrapper as output tokens.
- The CI workflow has not yet run on GitHub.
