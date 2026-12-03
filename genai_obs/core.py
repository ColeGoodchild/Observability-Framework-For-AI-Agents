# genai_obs/core.py
from __future__ import annotations

import asyncio
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import AsyncIterable, AsyncIterator, Iterable, Iterator

from opentelemetry import trace
from opentelemetry.trace import SpanKind, Status, StatusCode

from . import instruments as m
from .pricing import estimate_cost_usd

tracer = trace.get_tracer("genai_obs")


@dataclass
class Chunk:
    """Provider-neutral streaming event. Adapters convert SDK events into this."""
    text: str = ""
    input_tokens: int | None = None        # TOTAL input tokens, including cached
    output_tokens: int | None = None
    cache_read_tokens: int | None = None   # subset of input_tokens
    cache_write_tokens: int | None = None  # subset of input_tokens


class LLMObservation:
    """Context manager that instruments exactly one LLM call."""

    def __init__(self, provider: str, model: str, operation: str = "chat"):
        self.provider, self.model, self.operation = provider, model, operation
        self._attrs = {
            "gen_ai.operation.name": operation,
            "gen_ai.provider.name": provider,
            "gen_ai.request.model": model,
        }
        self._start = 0.0
        self._first: float | None = None
        self._usage_seen = False
        self.input_tokens = self.output_tokens = 0
        self.cache_read_tokens = self.cache_write_tokens = 0
        self.span: trace.Span | None = None

    # ---- lifecycle ----
    def __enter__(self) -> "LLMObservation":
        self._start = time.perf_counter()
        self.span = tracer.start_span(
            f"{self.operation} {self.model}", kind=SpanKind.CLIENT, attributes=self._attrs
        )
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        assert self.span is not None
        duration = time.perf_counter() - self._start
        attrs = dict(self._attrs)

        cancelled = exc_type is not None and issubclass(
            exc_type, (GeneratorExit, asyncio.CancelledError)
        )
        if cancelled:
            self.span.set_attribute("app.llm.cancelled", True)
        elif exc_type is not None:
            error_type = exc_type.__qualname__
            attrs["error.type"] = error_type
            self.span.set_attribute("error.type", error_type)
            self.span.record_exception(exc)
            self.span.set_status(Status(StatusCode.ERROR, str(exc)))

        m.op_duration.record(duration, attrs)

        if self._usage_seen:
            m.token_usage.record(self.input_tokens, {**self._attrs, "gen_ai.token.type": "input"})
            m.token_usage.record(self.output_tokens, {**self._attrs, "gen_ai.token.type": "output"})
            self.span.set_attribute("gen_ai.usage.input_tokens", self.input_tokens)
            self.span.set_attribute("gen_ai.usage.output_tokens", self.output_tokens)
            if self.cache_read_tokens:
                self.span.set_attribute("gen_ai.usage.cache_read.input_tokens", self.cache_read_tokens)
            if self.cache_write_tokens:
                self.span.set_attribute("gen_ai.usage.cache_creation.input_tokens", self.cache_write_tokens)

            cost = estimate_cost_usd(
                self.model, self.input_tokens, self.output_tokens,
                self.cache_read_tokens, self.cache_write_tokens,
            )
            m.llm_cost.add(cost, self._attrs)
            self.span.set_attribute("llm.cost.usd", cost)

        self.span.end()
        return False  # never swallow exceptions

    # ---- recording helpers ----
    def mark_first_chunk(self) -> None:
        if self._first is None:
            self._first = time.perf_counter() - self._start
            m.time_to_first_chunk.record(self._first, self._attrs)
            self.span.set_attribute("gen_ai.response.time_to_first_chunk", self._first)

    def add_usage(
        self,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        cache_read_tokens: int | None = None,
        cache_write_tokens: int | None = None,
    ) -> None:
        if input_tokens is not None:
            self.input_tokens = input_tokens
            self._usage_seen = True
        if output_tokens is not None:
            self.output_tokens = output_tokens
            self._usage_seen = True
        if cache_read_tokens is not None:
            self.cache_read_tokens = cache_read_tokens
        if cache_write_tokens is not None:
            self.cache_write_tokens = cache_write_tokens

    def add_chunk(self, chunk: Chunk) -> None:
        if chunk.text:
            self.mark_first_chunk()
        self.add_usage(
            chunk.input_tokens, chunk.output_tokens,
            chunk.cache_read_tokens, chunk.cache_write_tokens,
        )


# ---------------------------------------------------------------------------
# Streaming wrappers: yield plain text while recording telemetry
# ---------------------------------------------------------------------------
def observed_stream(
    provider: str, model: str, source: Iterable[Chunk], operation: str = "chat"
) -> Iterator[str]:
    """Wrap a sync stream of Chunks. Consume promptly: the timer starts on first iteration."""
    with LLMObservation(provider, model, operation) as obs:
        for chunk in source:
            obs.add_chunk(chunk)
            if chunk.text:
                yield chunk.text


async def observed_astream(
    provider: str, model: str, source: AsyncIterable[Chunk], operation: str = "chat"
) -> AsyncIterator[str]:
    with LLMObservation(provider, model, operation) as obs:
        async for chunk in source:
            obs.add_chunk(chunk)
            if chunk.text:
                yield chunk.text

@contextmanager
def observe_agent(name: str):
    """Wrap one full agent run (all LLM calls + tools). Records end-to-end latency."""
    start = time.perf_counter()
    attrs = {"gen_ai.agent.name": name}
    error_type: str | None = None
    with tracer.start_as_current_span(
        f"invoke_agent {name}",
        attributes={"gen_ai.operation.name": "invoke_agent", **attrs},
    ) as span:
        try:
            yield span
        except Exception as e:
            error_type = type(e).__qualname__
            span.set_attribute("error.type", error_type)
            raise  # start_as_current_span records the exception and sets ERROR status
        finally:
            metric_attrs = dict(attrs)
            if error_type:
                metric_attrs["error.type"] = error_type
            m.workflow_duration.record(time.perf_counter() - start, metric_attrs)


@contextmanager
def observe_tool(name: str):
    """Wrap one tool/function execution."""
    start = time.perf_counter()
    attrs = {"gen_ai.tool.name": name}
    error_type: str | None = None
    with tracer.start_as_current_span(
        f"execute_tool {name}",
        attributes={"gen_ai.operation.name": "execute_tool", **attrs},
    ) as span:
        try:
            yield span
        except Exception as e:
            error_type = type(e).__qualname__
            span.set_attribute("error.type", error_type)
            raise
        finally:
            metric_attrs = dict(attrs)
            if error_type:
                metric_attrs["error.type"] = error_type
            m.tool_duration.record(time.perf_counter() - start, metric_attrs)
