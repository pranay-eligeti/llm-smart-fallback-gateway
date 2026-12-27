# 30-second demonstration

Before the audience arrives (needs Ollama with `qwen3:4b` and the SmolLM2 weights):

```sh
pip install -r requirements.txt
python demo_real.py --hf-model HuggingFaceTB/SmolLM2-360M-Instruct   # several minutes on CPU
```

Then, on screen:

```sh
# 0-10 s: the failover itself, with no models needed
python demo.py

# 10-20 s: the recorded real outage, attempt by attempt
python -c "import json; [print(s['step'], '->', [(a['provider'], a['status'], a['error_type']) for a in s.get('attempts', [])]) for s in json.load(open('results/demo_run.json'))['steps']]"

# 20-30 s: the same events in the dashboard (llm-cost-latency-dashboard repository)
streamlit run app.py -- --log PATH_TO_GATEWAY/results/demo_llm_events.jsonl
```

What to say: the primary endpoint process (a forwarder standing in front of Ollama, so the shared
Ollama service kept running) was killed, the gateway retried once, moved to a
different runtime and model, opened the circuit so later requests skipped the dead endpoint,
and returned to the primary after it came back. Every attempt carries the same request ID and
its own attempt ID, and the secondary server logs the same IDs.
