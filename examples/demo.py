# examples/demo.py
import logging
import random
import time

from genai_obs import (
    Chunk, observe_agent, observe_tool, observed_stream, setup_telemetry, shutdown_telemetry,
)

MODEL = "demo-model-large"
log = logging.getLogger("demo")


def fake_provider_stream():
    """Stand-in for a real SDK stream. Must be a generator, like the real adapters."""
    if random.random() < 0.08:
        raise TimeoutError("simulated upstream timeout")
    time.sleep(random.uniform(0.2, 1.2))                      # queueing + prefill -> TTFT
    for word in "Here is a simulated streamed answer from the model.".split():
        time.sleep(random.uniform(0.01, 0.05))                # per-token decode time
        yield Chunk(text=word + " ")
    yield Chunk(
        input_tokens=random.randint(200, 3000),
        output_tokens=random.randint(50, 600),
        cache_read_tokens=random.choice([0, 0, 150]),
    )


def handle_request(i: int) -> None:
    with observe_agent("demo-agent"):
        log.info("agent run started", extra={"request_id": i})
        plan = "".join(observed_stream("demo", MODEL, fake_provider_stream()))
        with observe_tool("search"):
            time.sleep(random.uniform(0.05, 0.4))
            if random.random() < 0.03:
                raise RuntimeError("simulated tool failure")
        answer = "".join(observed_stream("demo", MODEL, fake_provider_stream()))
        log.info("agent run finished", extra={"chars": len(plan + answer)})


if __name__ == "__main__":
    setup_telemetry(service_name="demo-agent", environment="local")
    try:
        for i in range(300):
            try:
                handle_request(i)
            except Exception:
                log.exception("agent run failed")
            time.sleep(random.uniform(0.1, 0.5))
    finally:
        shutdown_telemetry()
