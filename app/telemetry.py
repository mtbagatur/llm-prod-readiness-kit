"""OpenTelemetry tracing to Arize Phoenix, with OpenInference auto-instrumentation for LiteLLM calls."""
from openinference.instrumentation.litellm import LiteLLMInstrumentor
from opentelemetry import trace

from app.config import settings

_initialised = False


def init_tracing() -> None:
    global _initialised
    if _initialised:
        return
    from phoenix.otel import register

    provider = register(
        project_name=settings.phoenix_project,
        endpoint=settings.phoenix_endpoint,
        batch=True,
        set_global_tracer_provider=True,
    )
    LiteLLMInstrumentor().instrument(tracer_provider=provider)
    _initialised = True


tracer = trace.get_tracer("ask-docs")
