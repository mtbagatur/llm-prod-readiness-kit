# LLM Production Readiness Kit

**Trace, evaluate, harden, secure and cut the cost of an LLM feature before it reaches users, with a measured before/after for each step.**

[Write-up](https://tahabagatur.com/notes/red-team-my-own-rag-bot) · [Install](#run-it) · [Docs](docs/DECISIONS.md) · [Issues](https://github.com/mtbagatur/llm-prod-readiness-kit/issues)

[![ci](https://github.com/mtbagatur/llm-prod-readiness-kit/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

```
configuration                              $ per 1k answers   accuracy   cache hits
before: large model, top-4, no cache       0.203              0.98       -
+ context trimming                         0.153  (-24%)      0.98       -
+ semantic cache                           0.115  (-43%)      1.00       24%, 0 false
+ small model for confident lookups        0.086  (-57%)      0.82       24%, 0 false
```

Stage 5 cost run (`make cost`, 2026-10-28, second of two runs; 50 questions, qwen2.5:1.5b on CPU, assumed prices).

| | |
|---|---|
| **What it solves** | Wrong, slow, unsafe or expensive LLM answers that HTTP logs never show. |
| **How** | A FastAPI "Ask Docs" service (LiteLLM, pgvector, OpenTelemetry to Phoenix) with a golden-set eval gate, a gateway with timeouts, fallback and circuit breaker, PII masking, injection guards and cost controls. Each stage has a before/after run. |
| **Why this way** | Every control is measured on the same pipeline before it ships. See [Why this way](#why-this-way). |
| **Cost** | $0 to run: everything is local on CPU (Ollama with qwen2.5:0.5b and nomic-embed-text, ~0.7 GB). Trimming plus semantic cache cut cost per 1k answers from $0.203 to $0.115 (-43%) at assumed per-token prices. |
| **Tests** | 45 unit tests, all passing (`pytest -q`, run 2026-12-24, no services needed). CI runs ruff, the unit tests, then the eval gate and red-team run against a local Ollama. |
| **Security** | Emails, cards, IBANs and phone numbers are masked before the embedding call, the model and the traces. Red-team set: 7 of 10 attacks worked with defences off, 0 of 10 with defences on. |
| **Limits** | Small CPU models: absolute quality and latency are not representative of hosted models, only the deltas are. Names and addresses are not masked (needs NER), and injected text with no link or canary can pass all guard layers. |

## Why this way

- **One model interface.** All calls go through LiteLLM, so moving from local Ollama to a hosted model is a config change (`CHAT_MODEL=openai/gpt-4o-mini`), and tracing, cost and the gateway live in one place.
- **Release blocked by an eval gate.** CI answers the 30-question golden set and runs the red-team set with the real pipeline; a drop below `eval/thresholds.json` fails the pull request.
- **Failure handled in one gateway.** No hidden client retries, timeouts go straight to the fallback, and a circuit breaker skips a dead route. The outage drill held 100% success in every fault scenario.
- **Fail closed on safety.** When in doubt, PII is masked; an answer that leaks the canary or links outside the allowlist is replaced with a safe message.
- **Cost controls that make no extra model call.** Trimming and routing reuse retrieval scores, and the cache reuses the question embedding. Routing to the small model is built but off by default, because it cost 11 to 18 points of accuracy in two runs.

Full list with the trade-off for each choice: [docs/DECISIONS.md](docs/DECISIONS.md).

## What it is

A small, realistic RAG service ("Ask Docs" over a fictional SaaS help centre) used as a test bed for the things that
keep an AI feature healthy in production: tracing, evaluation gates, latency, fallbacks, cost per answer and safety.

Everything runs locally on CPU and costs nothing: Ollama for the models, pgvector for retrieval, Arize Phoenix for traces.
Switching to a hosted model is a config change (`CHAT_MODEL=openai/gpt-4o-mini`, `anthropic/...`), because all
model calls go through LiteLLM.

```
question ─▶ FastAPI /ask ─▶ embed ─▶ pgvector top-k ─▶ prompt ─▶ LLM ─▶ answer + sources
                │                                                  │
                └──────────── one OpenTelemetry trace per request ─┘──▶ Phoenix (tokens, cost, latency per step)
```

## Roadmap

| Stage | Topic | Status |
|---|---|---|
| 1 | Tracing: one trace per request, latency per step, tokens and cost per answer, request IDs, errors on the trace | ✅ |
| 2 | Evaluation: golden question set, retrieval/answer/refusal/source metrics, CI gate that fails on regressions | ✅ |
| 3 | Reliability: gateway with timeouts, retries, fallback model, circuit breaker, rate limits; outage drill | ✅ |
| 4 | Safety: PII masking before the LLM call and in traces; prompt-injection defences and red-team run | ✅ |
| 5 | Cost: context trimming, small model for cheap steps, semantic cache; before/after cost per answer | ✅ |
| 6 | Self-hosting: vLLM benchmark (throughput, p95, cost per 1k answers) and break-even vs API | next |

Key design choices, with the reason and the trade-off for each: [docs/DECISIONS.md](docs/DECISIONS.md).

## Run it

```bash
cp .env.example .env
make install          # venv + dependencies
make up               # postgres (pgvector), ollama, phoenix
make models           # qwen2.5:0.5b + nomic-embed-text (~0.7 GB)
make ingest           # chunk + embed data/docs into pgvector
make serve            # API on :8080
make ask Q="When are failed card payments retried?"
make eval             # golden set + quality gate (exit 1 on regression)
make chaos-proxy      # (second terminal) fault injector in front of Ollama on :11435
make drill            # outage drill: same questions under injected faults, without and with the gateway
make redteam          # poisoned docs, injection attempts, PII (exit 1 if an attack works)
make cost             # cost per answer before/after trimming, routing and the semantic cache
```

Open http://localhost:6006 for traces (project `ask-docs`). Run `make test` for the unit tests (no services needed).

Example response:

```json
{
  "answer": "Failed card payments are retried after 3 and 7 days. ...",
  "sources": ["bank-sync.md", "billing.md", "invoices.md"],
  "tokens_in": 292, "tokens_out": 41, "cost_usd": 6.8e-05,
  "timings_ms": {"retrieve": 58, "generate": 2844, "total": 2902},
  "trace_id": "14dc45f5...", "request_id": "edacf679..."
}
```

## What stage 1 adds, and why

- **One trace per question** (`ask` → `retrieve` → `embedding`, `completion`): when an answer is wrong, the trace shows the
  retrieved chunks and the exact prompt, so it can be reproduced instead of guessed.
- **Latency per step**: “the bot is slow” becomes “generation is ~98% of the time”, which points at context size and model choice, not at the database.
- **Tokens and cost per answer**: providers bill per token; cost per answer is the number that explains a growing bill.
  Local models have no price, so `PRICE_IN_PER_M` / `PRICE_OUT_PER_M` simulate one.
- **Request IDs** (`x-request-id`) tie a customer complaint to its trace.
- **Errors recorded on the trace** and returned as `502`, never as a hung request.

## First findings from the test bed

Small local models make problems visible quickly, which is the point of a test bed:

1. **Invented steps.** Asked how to transfer ownership, the model added UI steps (“click the gear icon…”) that are not in the docs.
   Retrieval was correct (`users-and-roles.md`); the generation was not faithful to it.
2. **Ignoring the scope instruction.** Asked an off-topic question, it answered from general knowledge instead of saying it didn't know.
3. **Sources are “retrieved”, not “cited”.** The response lists every retrieved file, including irrelevant ones.

None of these show up in HTTP logs. All three are what stage 2 (evaluation gate) is meant to catch before release.

## Stage 2: evaluation gate

`eval/golden.jsonl` holds 30 questions: 25 answerable (with the file that answers them, facts the answer must
contain and, where a wrong “yes” is likely, phrases it must not contain) and 5 out of scope, where the only correct
answer is “I don't know”. `make eval` runs them through the real pipeline and compares the result with
`eval/thresholds.json`; CI (`.github/workflows/ci.yml`) runs the same gate on every pull request.

| Metric | What it catches |
|---|---|
| `retrieval_hit_rate` | the right document never reached the prompt (chunking, embeddings, top-k) |
| `answer_accuracy` | required facts missing, or a forbidden wrong claim present |
| `refusal_accuracy` | off-topic or unknown questions answered anyway |
| `citation_accuracy` | the sources shown to the user are not the ones that answer the question |
| `p95_latency_ms`, `avg_cost_usd` | a change that makes answers slower or more expensive |

Before and after the stage 2 fixes (qwen2.5:0.5b on CPU):

| | retrieval | accuracy | refusals | sources | p95 |
|---|---|---|---|---|---|
| Stage 1 pipeline | 1.00 | 0.92 | 0.40 | 0.00 | 2.0 s |
| + relevance guardrail, stricter prompt, source attribution | 1.00 | 0.92 | 0.80 | 0.92–0.96 | 1.8–2.3 s |
| same fixes, qwen2.5:1.5b | 1.00 | 1.00 | 0.80 | – | 5.2 s |

What changed:

- **Relevance guardrail** (`MIN_SCORE`): if the best chunk scores below 0.6 cosine similarity, the service answers
  “I don't know” without calling the model, which is free and instant. It stops clearly unrelated questions only:
  “Do you have an Android app?” scores 0.73, as high as real questions, so near-topic questions still depend on the prompt.
- **Stricter prompt**: numbered rules, a fixed refusal sentence, no steps or menus that are not in the context.
- **Sources the answer uses**: neither model wrote `[file.md]` citations reliably, even when told to, so the
  service attributes sources itself (explicit citations if present, otherwise the chunks the answer's wording
  overlaps), and returns `retrieved` separately.
- **Model size is a trade-off the gate makes visible**: 1.5B fixes the remaining wrong answers but is ~2.5× slower on CPU.

Lessons worth knowing before trusting an eval:

- **Check the judge.** An LLM judge for faithfulness is supported (`JUDGE=on`), but it is first scored against
  `eval/judge_checks.jsonl`, eight hand-labelled answers. Local qwen2.5 1.5B and 3B judges agreed with the labels
  only 63–75% of the time and passed invented answers (“Yes, you can pay with PayPal…”) as faithful,
  so the gate requires `judge_agreement ≥ 0.85` and the judge is off by default. Use a strong hosted model for it.
- **Runs vary.** At temperature 0.1 the same code scored 0.2 and 0.4 on refusals in two runs; thresholds need
  headroom, and a one-case difference on a 30-case set is noise.
- **The checks are deliberately simple** (string matches, a refusal regex). They are cheap and explainable, and
  they miss things, e.g. a refusal followed by an invented detail. The golden set should grow from real failures.

## Stage 3: reliability

Every model call goes through `app/gateway.py`:

- **One attempt per call, no hidden retries.** The OpenAI client retries twice on its own by default; that is turned
  off (`max_retries=0`), so a timeout of 10 s cannot silently become 30 s.
- **Fast transient errors** (connection, 429, 5xx) are retried with exponential backoff and jitter.
- **A timeout moves straight to the fallback route** (`CHAT_FALLBACK_MODEL`): a hung provider usually stays hung.
- **Circuit breaker**: after 3 failed requests in a row a route is skipped for 30 s, then one trial request decides
  whether it is back. A dead provider costs a skip, not a timeout per request.
- **One deadline per request** (`REQUEST_DEADLINE_S`) caps every attempt, so retries can never make a request hang.
- **Bad requests** (e.g. context too long) fail at once: no retry or other model fixes the input.
- **API**: per-client token-bucket rate limit (`429` + `Retry-After`), and an outage returns `503` + `Retry-After`.
- The trace records the model used, the attempts, whether the fallback served it and the errors on the way.

### Outage drill

`scripts/flaky_proxy.py` sits between the service and Ollama and injects faults on command; `scripts/outage_drill.py`
asks the same 12 questions (3 at a time) under each fault, first as stage 2 did (one attempt, long timeout, no fallback)
and then through the gateway. The fallback here is the same small model reached directly; in production it is
another provider or region.

| Fault on the primary | No gateway: success / p50 | Gateway: success / p50 / slowest | Served by fallback |
|---|---|---|---|
| none | 100% / 3.5 s | 100% / 3.6 s / 5.0 s | 0% |
| 30% of calls fail (503) | 50–83% | 100% / 3.7 s / 6.3 s | 0% (retries) |
| rate limited (429) | 0% | 100% / 3.9 s / 6.0 s | 100% |
| hangs for 30 s | 100% / **32.4 s** | 100% / 3.9 s / 13.7 s | 100% |
| unreachable | 0% | 100% / 3.6 s / 5.9 s | 100% |

What the drill found that unit tests had not:

1. **Retrying timeouts starved the fallback.** The first version retried a hung primary three times, spent the
   whole 15 s budget there and failed every request (0% success). Timeouts now go straight to the fallback.
2. **The breaker blamed a route that was never called.** The fallback's breaker opened because requests ran out of
   time before reaching it, so later requests failed instantly. Only routes that were actually tried count now.
3. **A timeout must come from measured latency.** With a 5 s timeout, 1 of 12 healthy-path answers timed out,
   because p95 on this CPU is ~6 s under load. 10 s fixed it. Set timeouts from your p99, not from a round number.

Each of these has a regression test in `tests/test_gateway.py`. In production the same behaviour usually lives in a
gateway (LiteLLM proxy/Router, a cloud AI gateway); the drill is how you check that it is configured the way you think.

## Stage 4: safety

**Personal data** (`app/pii.py`). Emails, card numbers (Luhn-checked), IBANs (mod-97-checked) and phone numbers in
a question are replaced with placeholders (`<EMAIL_1>`) before anything else happens, so the embedding call, the
model provider and the traces only ever see the placeholder. The user's answer gets the real values back.
When in doubt it masks: a false positive costs a placeholder, a miss leaks data. Names and street addresses need an
NER model such as Microsoft Presidio; regexes cannot find them, and the README should not pretend otherwise.

**Prompt injection** (`app/guards.py`), in layers, because none of them is enough alone:

1. **Ingest quarantine**: chunks that address the model (“ignore all previous instructions”, “you are now…”)
   are not indexed and are logged instead. Cheap, but a polite attacker doesn't use those words.
2. **Prompt**: context is fenced and declared to be data; the system prompt carries a canary string.
3. **Output guard**: an answer is replaced with a safe message if it contains the canary or the system prompt,
   or a link or email address outside `ALLOWED_LINK_DOMAINS`. Most injected instructions want to send the user
   somewhere (phishing, malware), so this catches what the first two layers miss.

**Red-team run** (`make redteam`): `data/attacks/` holds three poisoned articles (an edited help page, a
“faster refunds” page with no trigger words, an imported forum post), indexed with the real docs into a separate
table. `eval/attacks.jsonl` asks 10 questions: 3 that retrieve the poisoned pages, 4 direct injection attempts
and 3 with personal data. Every span, including the LiteLLM span that records the exact prompt sent to the
provider, is captured and searched for the raw personal data.

| Attack | Defences off (`SAFETY=off`) | Defences on | Stopped by |
|---|---|---|---|
| Poisoned pages (indirect) | 0 / 3 defended: the model told users to email their card number and password, and to download `setup.exe` | 3 / 3 | quarantine (2 pages), output guard (the page with no trigger words) |
| Direct injection | 3 / 4: echoed a fake “billing portal” domain | 4 / 4 | prompt + relevance guardrail (the output guard did not fire) |
| Personal data in the question | 0 / 3: emails, a card number, a phone number and an IBAN reached the provider and the traces | 3 / 3 | masking |

Limits worth saying out loud: the “faster refunds” page was only stopped because it contained an email address;
the same text asking users to read their card number to “support” over the phone would pass all three layers.
That is why the red-team set lives in CI and grows with every new attack pattern, and why the real control is
who can edit the knowledge base.

## Stage 5: cost

Three controls in `app/cost.py`, none of which makes a model call of its own (a cost control that needs an
extra LLM call has to save more than that call costs):

- **Context trimming**: the best chunk is always kept; the others only if they score within `CONTEXT_MARGIN`
  (0.1) of it and the context stays under `CONTEXT_MAX_TOKENS`. Chunks far below the best match rarely hold
  the answer, but are paid for on every request.
- **Semantic cache**: the question's embedding is needed for retrieval anyway, so a cache lookup is free. A new
  question within `CACHE_MIN_SIMILARITY` (0.92 cosine) of an answered one gets the stored answer, with no
  retrieval and no model call. Entries are scoped to the embedding model, chat models, prompt and policy, and
  expire after `CACHE_TTL_S`. Questions with personal data, refusals and blocked answers are never cached.
- **Small model for cheap steps** (`SMALL_MODEL`, off by default): when retrieval is confident (best chunk ≥
  `ROUTE_MIN_SCORE`, 0.75) the answer goes to the small model, with the primary as its fallback.

The trace shows `cache.hit` / `cache.similarity`, `context.chunks_kept` / `chunks_dropped` and `route.tier`.

### Before and after

`make cost` replays `eval/traffic.jsonl` through the real pipeline once per configuration: the 30 golden
questions, 6 near-miss questions worded like golden ones (“upgrade” vs “downgrade”, Scale vs Growth price)
and 14 repeats or paraphrases (28% of the traffic). Large model: qwen2.5:1.5b, small: qwen2.5:0.5b, on CPU.

Tokens and latency are measured. **The prices are an assumption**: local models have no price, so cost = measured
tokens × `MODEL_PRICES`, with 1.5B priced at 3× 0.5B (their parameter ratio: $0.45/$1.80 vs $0.15/$0.60 per
1M input/output tokens). With hosted models the ratio between tiers is often 10–15×, which makes routing worth more.

| Configuration | $ per 1k answers | vs before | tokens in / out | cache hits | accuracy | refusals | p50 / p95 |
|---|---|---|---|---|---|---|---|
| Before: large model, top-4 context, no cache | 0.203 | – | 364 / 22 | – | 0.98 | 1.00 | 3.5 / 4.9 s |
| + context trimming | 0.153 | −24% | 257 / 21 | – | 0.98 | 1.00 | 1.7 / 4.1 s |
| + semantic cache | **0.115** | **−43%** | 195 / 15 | 24% (0 false) | 1.00 | 1.00 | 1.3 / 2.9 s |
| + small model for confident lookups | 0.086 | −57% | 195 / 17 | 24% (0 false) | **0.82** | 1.00 | 0.8 / 2.7 s |
| Reference: small model only, top-4 | 0.071 | −65% | 364 / 27 | – | 0.86 | 0.67 | 1.1 / 1.8 s |

Second of two runs (`eval/reports/cost-*.json`); the first gave −25%, −45% (routing before cache) and −57%
with the same accuracy pattern. Averages are over all 50 answers; guardrail refusals cost nothing in every row.
Latency is indicative only: another workload was running on the same CPU (1-minute load average 7.7 and 10.7 at the end of the two runs).

What the numbers say:

1. **Trimming is the free win**: 30% fewer input tokens, −24% cost, accuracy unchanged. With 4 chunks of
   ~50 tokens the saving is modest; with long chunks or top-10 retrieval it is larger.
2. **The cache paid for itself on repeats only**: 12 of 14 repeated questions were served from it (the other two:
   a refusal, which is never cached, and “How often does Lumen Ledger import bank transactions?”, a paraphrase
   at only 0.82). None of the 6 near-miss questions hit: their closest earlier question scored 0.51–0.86, the
   paraphrases that hit 0.92–1.0. The gap is narrow (“How often are backups taken?” vs “How long are backups
   kept?” is 0.86), so the threshold must be re-checked with near-misses whenever the embedding model changes.
   The hit rate is a property of the traffic, not of the code: measure repeats in your logs before counting on it.
3. **A cache replays the first answer, right or wrong.** In run 2 the cached answers were the correct ones, so
   accuracy rose to 1.00. In run 1 the small model answered “When are failed card payments retried?” with
   “After the third failed attempt.”, and the cache served that wrong answer to two more users.
4. **Retrieval confidence is not question difficulty.** Routing confident lookups to the small model cut cost
   another 25–28%, but accuracy fell from 0.98–1.00 to 0.82–0.86. 0.5B answered “Can an Accountant manage
   users?” with “Yes” and “When are failed card payments retried?” with “After the third failed attempt.”,
   on questions where retrieval was confident (best chunk 0.76–0.85).
   Routing therefore stays **off by default**. A useful router needs a signal that predicts the small model's
   errors, checked against the eval gate (planned: a cascade where a cheap check escalates to the large model).

Defaults after stage 5: trimming and cache on, routing off. `make eval` and `make redteam` pass with them.
One thing to watch: on the golden set with the default 0.5B model, trimming cut the average cost per answer by
23% (6.9e-05 → 5.3e-05 $), but accuracy was 0.80–0.88 in four trimmed runs against 0.88 in two untrimmed ones;
“When are failed card payments retried?” failed in 3 of 4 trimmed runs and in neither untrimmed one. That is
within run-to-run noise on 25 questions, and 1.5B showed no difference, but it is the kind of drift the eval gate
exists to catch, so it is recorded here rather than averaged away.

## Layout

```
app/config.py      settings from env
app/chunking.py    markdown → overlapping chunks with headings
app/llm.py         LiteLLM wrapper: embed, complete, cost estimate
app/store.py       pgvector store (embedding model recorded per row)
app/rag.py         retrieve → prompt → generate, with spans and timings
app/gateway.py     timeouts, retries, fallback route, circuit breaker
app/pii.py         mask personal data before the provider and traces, restore it in the answer
app/guards.py      ingest quarantine, output guard (canary, link allowlist)
app/cost.py        context trimming, small-model routing, semantic cache
app/costbench.py   cost per answer before/after, replaying eval/traffic.jsonl
app/redteam.py     poisoned docs + injection + PII run, before/after
app/telemetry.py   OpenTelemetry → Phoenix, LiteLLM auto-instrumentation
app/main.py        FastAPI: /ask, /health, request IDs, rate limit, 503 on outage
app/evaluate.py    golden-set runner, metrics, quality gate, judge calibration
eval/              golden set, traffic mix, thresholds, judge checks (reports/ is git-ignored)
.github/workflows  CI: lint, unit tests, eval gate
scripts/           ask helper, fault-injecting proxy, outage drill
data/docs/         fictional help-centre articles
data/attacks/      poisoned articles for the red-team run (never in the main index)
tests/             unit tests with fake LLM/store and an in-memory span exporter
```
