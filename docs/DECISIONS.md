# Design decisions

The key choices behind the kit, each with its reason and the trade-off it accepts. The numbers come from the runs
described in the README.

## Stack

| Decision | Why | Trade-off |
|---|---|---|
| All model calls go through **LiteLLM** | Switching between a local model and a hosted one (OpenAI, Anthropic, …) is a config change; one place to add tracing, cost and the gateway | One more dependency; its Ollama embedding path had an event-loop bug, so Ollama is reached through its OpenAI-compatible `/v1` |
| **Ollama on CPU** with small models (qwen2.5 0.5B/1.5B) | Free and reproducible on a laptop; small models fail visibly, which is what a test bed needs | Absolute quality and latency are not representative of hosted models; the deltas are what matter |
| **pgvector** in Postgres | One database for documents and vectors, as most teams already run Postgres | Not tuned for very large corpora (no ANN index needed at this size) |
| **OpenTelemetry → Arize Phoenix** | Vendor-neutral traces; the same spans can go to Langfuse, Datadog or Honeycomb | Phoenix is a local dev UI here, not a hardened production store |

## Evaluation (stage 2)

| Decision | Why | Trade-off |
|---|---|---|
| **Golden set with simple checks** (required facts, forbidden phrases, refusal regex, expected source) | Cheap, deterministic, explainable in a CI log | Misses subtle errors, e.g. a refusal followed by an invented detail; the set must grow from real failures |
| **CI gate on thresholds** (`eval/thresholds.json`) | A prompt or model change that lowers quality fails the PR instead of reaching users | Runs vary (refusals scored 0.2 vs 0.4 on identical code), so thresholds need headroom |
| **LLM judge off by default, calibrated first** (`judge_agreement ≥ 0.85` on 8 hand-labelled answers) | Local 1.5B/3B judges agreed with the labels only 63–75% of the time and passed invented answers | Faithfulness needs a strong hosted judge, which costs money per run |
| **Relevance guardrail** (`MIN_SCORE` 0.6) before the model | Clearly off-topic questions get "I don't know" for free and instantly; refusals went 0.4 → 0.8 | Near-topic questions score as high as real ones (0.73), so the prompt still has to handle them |
| **Service attributes sources itself** | Neither model wrote `[file.md]` citations reliably; source accuracy went 0.0 → 0.92–0.96 | Word-overlap attribution can credit a chunk the model did not really use |

## Reliability (stage 3)

| Decision | Why | Trade-off |
|---|---|---|
| **No hidden retries in the client** (`max_retries=0`) | The OpenAI client retries twice by default, silently turning a 10 s timeout into 30 s | Retries must be handled explicitly, in one place |
| **Retry only fast transient errors** (connection, 429, 5xx) with backoff and jitter | They often succeed on the next try; jitter avoids synchronised retry storms | Adds latency on the failing path |
| **Timeout → straight to the fallback**, no retry | The outage drill showed retried timeouts used the whole budget and starved the fallback (0% success) | A provider that was only briefly slow loses the request to the fallback |
| **Circuit breaker per route**, counting only routes actually tried | A dead provider costs one fast skip instead of a timeout per request; counting untried routes opened the wrong breaker | 30 s cooldown means a recovered provider waits for its trial request |
| **One deadline per request** | Retries and fallbacks can never make a request hang | A slow but healthy path may hit the deadline under load |
| **Timeout from measured latency** (10 s, from a ~6 s p95 under load) | A 5 s timeout failed 1 in 12 healthy answers | Must be re-measured when the model or hardware changes |
| **429 + `Retry-After`** for clients, **503 + `Retry-After`** on outage | Clients can back off correctly instead of hammering the service | Per-process token bucket; multiple replicas need a shared store (e.g. Redis) |

## Safety (stage 4)

| Decision | Why | Trade-off |
|---|---|---|
| **Mask personal data before the first model call** (email, Luhn-checked card, mod-97 IBAN, 9–15 digit phone) | The embedding call, the provider and the traces only see placeholders; the user still gets real values back | Regexes cannot find names or addresses (needs NER, e.g. Presidio); when in doubt it masks |
| **Layered injection defence**: ingest quarantine, fenced prompt with a canary, output guard (canary/prompt leak, link allowlist) | No single layer is enough; the output link check caught the poisoned page that had no trigger words | Social-engineering text with no link passes all three; the real control is who can edit the knowledge base |
| **Red-team set runs in CI and scans every span** | A change that reopens a hole fails the build; leaks to the provider are checked in the exact prompt sent | Only covers known attack patterns; the set has to grow |
| **Separate index table for attacks** | The main index is never poisoned by test data | Slightly more setup in CI |

## Cost (stage 5)

| Decision | Why | Trade-off |
|---|---|---|
| **No cost control may add a model call**: trimming and routing use the retrieval scores, the cache uses the question embedding | Each control is free to run, so it can only save money | Rules out an LLM router or an LLM check of cache hits, which could be more accurate |
| **Context trimming by score margin** (keep the best chunk, then only chunks within 0.1 of it, under a 400-token budget) | Input tokens −30%, cost −24% with the 1.5B model and no accuracy loss; chunks far below the best match rarely hold the answer | A question whose answer spans two documents may lose the second one; with 0.5B, trimmed runs scored 0.80–0.88 vs 0.88 untrimmed (within noise, still watched) |
| **Token budget estimated as characters / 4** | No tokenizer dependency per model; good enough to cap the context | Not what the provider bills; the reported tokens come from the provider's usage field |
| **Semantic cache on the question embedding, threshold 0.92 cosine**, measured with near-miss questions | 12 of 14 repeats served from cache with 0 false hits; −43% together with trimming. Paraphrases scored 0.92–1.0, near-misses at most 0.86 | Narrow gap: a new embedding model needs the threshold re-measured. One real paraphrase (0.82) missed |
| **Cache scoped to embedding model, chat models, prompt and policy**, with a TTL | Changing the model or the prompt must not serve answers produced by the old setup | Every prompt change starts with an empty cache; docs edits are only picked up after the TTL (24 h) or a restart |
| **Never cache refusals, blocked output or questions with personal data** | A refusal often means the docs lacked the answer and would outlive the fix; answers to PII questions are about one person | Repeated off-topic questions still cost a model call when the guardrail does not stop them |
| **A cache replays the first answer, right or wrong** (accepted, not solved) | Run 1 served a wrong small-model answer to two more users; run 2 served correct ones and accuracy rose to 1.00 | Needs feedback-driven invalidation (thumbs-down evicts the entry) before relying on it; planned |
| **In-process cache** | No new service for a test bed; the idea is what is measured | Per replica and lost on restart; production would use Redis or a pgvector table |
| **Routing to the small model implemented but off by default** | Retrieval confidence ≥ 0.75 sent 42–46% of model calls to 0.5B and cut cost another 25–28%, but accuracy fell to 0.82–0.86 | Retrieval confidence does not predict question difficulty; a router needs a signal validated by the eval gate (planned: cascade with escalation) |
| **Small route falls back to the primary model** | A small-model outage degrades cost, not availability | During that outage every request costs the large-model price |
| **Prices for local models are an assumption** (`MODEL_PRICES`, 1.5B priced at 3× 0.5B by parameter ratio) | Tokens are measured; the price list makes them comparable, and anyone can re-price the JSON report | Hosted tiers often differ 10–15×, which would make routing worth more than shown here |
| **Benchmark traffic with 28% repeats and 6 near-miss questions** | The cache can be measured for both savings and wrong hits | The hit rate is set by the traffic mix; real traffic must be measured from logs first |

## Results in one line per stage

- **Evaluation:** refusals 0.4 → 0.8–1.0, sources 0.0 → 0.92–0.96, accuracy 0.88–0.92, gate passes.
- **Reliability:** with the gateway, 100% success in every fault scenario. Without it: 0% under 429s and when the provider was unreachable, and a 32 s p50 when it hung.
- **Safety:** 7 of 10 attacks worked with defences off, 0 of 10 with defences on.
- **Cost:** −43% cost per answer with trimming + semantic cache at unchanged accuracy (1.5B, 50-question traffic mix, assumed prices); routing to 0.5B reached −57% but cost 11–18 points of accuracy, so it ships off.
