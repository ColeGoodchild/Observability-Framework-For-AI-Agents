def handle_request(question: str) -> str:
    with observe_agent("support-agent"):
        draft = "".join(observed_stream("anthropic", MODEL, anthropic_chunks(client, ...)))
        with observe_tool("search_orders"):
            rows = search_orders(draft)
        return "".join(observed_stream("anthropic", MODEL, anthropic_chunks(client, ...)))
