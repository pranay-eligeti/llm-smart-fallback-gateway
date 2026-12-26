# LLM Gateway with automatic fallback

One authenticated endpoint, sequential provider failover, team-scoped in-memory rate and token budget, and structured attempt-level telemetry. No paid services required for the fixture demo.

```mermaid
flowchart LR
 Client --> Gateway
 Gateway --> AuthBudget[Auth and budget]
 AuthBudget --> Primary
 Primary -- retryable failure --> Secondary
 Gateway --> JSONL[Attempt telemetry]
```

## Run

```sh
python -m unittest -v
python demo.py
```

The demo launches two independent HTTP fixture services, sends a request, shuts down primary, then sends a second request to the same gateway URL. The secondary receives traffic. Fixtures are not LLMs. Logs are written to `runs/events.jsonl`.

To use real models: set `GATEWAY_KEY`, `PRIMARY_URL`, `PRIMARY_MODEL`, `SECONDARY_URL`, `SECONDARY_MODEL`, and optional corresponding `*_KEY`, `*_INPUT_PRICE`, `*_OUTPUT_PRICE` (USD/million tokens), then run `python gateway.py`. Use two independent OpenAI-compatible endpoints such as separately hosted local runtimes. Send nonstreaming POST JSON with messages to `http://127.0.0.1:8000/v1/chat/completions` and bearer gateway key. Local models may require downloads and compute; hosted providers may bill. Prices default to unknown; explicitly set zero for free local endpoints and actual prices for paid ones.

## Interview

- Break: stop primary after successful traffic; inspect correlated failure and fallback events.
- Cost: $0 provider API charges in fixture mode; local CPU/electricity not measured. Actual upstream token counts are logged when returned, otherwise unknown.
- Limitations: process-local shared state; conservative admission estimate, not a distributed hard quota; failed attempts may incur unreported costs. No streaming, circuit breaker, TLS or production secret store. Localhost only.
- 30-second demo: run demo, show primary/secondary and the correlated error row, then open project 10's dashboard.
