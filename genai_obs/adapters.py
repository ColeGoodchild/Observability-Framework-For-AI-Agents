# genai_obs/adapters.py
from __future__ import annotations

from typing import Iterator

from .core import Chunk


def anthropic_chunks(client, **kwargs) -> Iterator[Chunk]:
    """Anthropic reports cached tokens *separately* from input_tokens, so we add them back."""
    with client.messages.stream(**kwargs) as stream:
        for text in stream.text_stream:
            yield Chunk(text=text)
        usage = stream.get_final_message().usage
        cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
        cache_write = getattr(usage, "cache_creation_input_tokens", 0) or 0
        yield Chunk(
            input_tokens=usage.input_tokens + cache_read + cache_write,
            output_tokens=usage.output_tokens,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
        )


def openai_chunks(client, **kwargs) -> Iterator[Chunk]:
    """OpenAI's prompt_tokens already INCLUDES cached tokens. stream_options requests usage."""
    stream = client.chat.completions.create(
        stream=True, stream_options={"include_usage": True}, **kwargs
    )
    for event in stream:
        if event.choices and event.choices[0].delta.content:
            yield Chunk(text=event.choices[0].delta.content)
        if getattr(event, "usage", None):
            details = getattr(event.usage, "prompt_tokens_details", None)
            cached = (getattr(details, "cached_tokens", 0) or 0) if details else 0
            yield Chunk(
                input_tokens=event.usage.prompt_tokens,
                output_tokens=event.usage.completion_tokens,
                cache_read_tokens=cached,
            )
