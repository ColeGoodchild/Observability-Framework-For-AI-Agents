from .core import (
    Chunk,
    LLMObservation,
    observe_agent,
    observe_tool,
    observed_astream,
    observed_stream,
)
from .telemetry import setup_telemetry, shutdown_telemetry

__all__ = [
    "Chunk", "LLMObservation", "observe_agent", "observe_tool",
    "observed_astream", "observed_stream", "setup_telemetry", "shutdown_telemetry",
]

import logging
log = logging.getLogger(__name__)

with observe_agent("support-agent"):
    log.info("retrieved documents", extra={"doc_count": len(docs)})
