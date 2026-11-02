VENV := .venv/bin
-include .env
export

.PHONY: install up models ingest serve ask eval redteam cost chaos-proxy drill test lint down

install:
	python3 -m venv .venv && $(VENV)/pip install -q -r requirements-dev.txt

up:
	docker compose up -d

# Small CPU-friendly models (~1.7 GB in total)
models:
	docker compose exec ollama ollama pull qwen2.5:0.5b
	docker compose exec ollama ollama pull nomic-embed-text
	docker compose exec ollama ollama pull qwen2.5:1.5b  # comparison model / local judge

ingest:
	$(VENV)/python -m app.ingest

serve:
	$(VENV)/uvicorn app.main:app --port 8080

# Golden set + quality gate; exits 1 on regression (used by CI)
eval:
	PHOENIX_PROJECT=ask-docs-eval $(VENV)/python -m app.evaluate

# Poisoned docs, injection attempts, PII; exits 1 if an attack works. SAFETY=off shows the "before".
redteam:
	TRACING=off $(VENV)/python -m app.redteam

# Cost per answer before/after trimming, routing and the semantic cache (needs qwen2.5:1.5b and 0.5b)
cost:
	TRACING=off $(VENV)/python -m app.costbench

# Outage drill: run `make chaos-proxy` in one terminal, `make drill` in another
chaos-proxy:
	$(VENV)/python scripts/flaky_proxy.py

drill:
	TRACING=off $(VENV)/python -m scripts.outage_drill

ask:
	scripts/ask.sh "$(Q)"

test:
	$(VENV)/pytest -q

lint:
	$(VENV)/ruff check .

down:
	docker compose down
