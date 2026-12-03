# genai_obs/instruments.py
from opentelemetry import metrics

# ---- Metric names (OTel GenAI semantic conventions, except cost) ----
TOKEN_USAGE = "gen_ai.client.token.usage"
OP_DURATION = "gen_ai.client.operation.duration"
TIME_TO_FIRST_CHUNK = "gen_ai.client.operation.time_to_first_chunk"
WORKFLOW_DURATION = "gen_ai.workflow.duration"
TOOL_DURATION = "gen_ai.execute_tool.duration"
COST_USD = "llm.cost.usd"  # custom: no semconv equivalent

# ---- Histogram buckets, tuned for LLM workloads ----
VIEW_BUCKETS: dict[str, list[float]] = {
    OP_DURATION: [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128],
    TIME_TO_FIRST_CHUNK: [0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8],
    TOKEN_USAGE: [1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144],
    WORKFLOW_DURATION: [0.5, 1, 2, 5, 10, 20, 40, 80, 160, 320],
    TOOL_DURATION: [0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30],
}

_meter = metrics.get_meter("genai_obs")

token_usage = _meter.create_histogram(
    TOKEN_USAGE, unit="{token}", description="Input and output tokens used per LLM call"
)
op_duration = _meter.create_histogram(
    OP_DURATION, unit="s", description="LLM call duration (error.type set on failure)"
)
time_to_first_chunk = _meter.create_histogram(
    TIME_TO_FIRST_CHUNK, unit="s", description="Time to first streamed chunk"
)
workflow_duration = _meter.create_histogram(
    WORKFLOW_DURATION, unit="s", description="End-to-end agent run duration"
)
tool_duration = _meter.create_histogram(
    TOOL_DURATION, unit="s", description="Tool execution duration"
)
llm_cost = _meter.create_counter(
    COST_USD, unit="1", description="Estimated LLM spend in USD"
)
