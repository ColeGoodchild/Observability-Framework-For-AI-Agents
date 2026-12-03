# examples/support_agent.py
import anthropic

from genai_obs import (
    observe_agent, observe_tool, observed_stream, setup_telemetry, shutdown_telemetry,
)
from genai_obs.adapters import anthropic_chunks

MODEL = "your-model-name"      # must match a key (or prefix) in genai_obs/pricing.py
client = anthropic.Anthropic() # reads ANTHROPIC_API_KEY from the environment


def search_orders(query: str) -> list[dict]:
    """Your real tool. Replace with a DB or API lookup."""
    return [{"order_id": "A123", "status": "shipped"}]


def handle_request(question: str) -> str:
    with observe_agent("support-agent"):
        # LLM call 1: draft
        draft = "".join(observed_stream(
            "anthropic", MODEL,
            anthropic_chunks(
                client, model=MODEL, max_tokens=1024,
                messages=[{"role": "user", "content": question}],
            ),
        ))

        # Tool call
        with observe_tool("search_orders"):
            rows = search_orders(draft)

        # LLM call 2: final answer
        return "".join(observed_stream(
            "anthropic", MODEL,
            anthropic_chunks(
                client, model=MODEL, max_tokens=1024,
                messages=[{
                    "role": "user",
                    "content": f"Question: {question}\nDraft: {draft}\nOrder data: {rows}\nWrite the final answer.",
                }],
            ),
        ))


if __name__ == "__main__":
    setup_telemetry(service_name="support-agent", environment="local")
    try:
        print(handle_request("Where is my order A123?"))
    finally:
        shutdown_telemetry()
