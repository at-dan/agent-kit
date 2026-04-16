"""
Agent with custom tools.

The @tool decorator introspects the function's type hints and docstring to
build a schema the model can call. The agent runs a tool-use loop until the
model produces a final response.

Run:
    export ANTHROPIC_API_KEY=sk-ant-...
    python examples/02_custom_tools.py
"""

from agent_kit import Agent, tool


# A fake database of orders for demo purposes.
_ORDERS = {
    "A123": {"status": "shipped", "carrier": "UPS", "eta": "2026-04-18"},
    "B456": {"status": "processing", "eta": None},
    "C789": {"status": "delivered", "delivered_at": "2026-04-14"},
}


@tool
def lookup_order(order_id: str) -> dict:
    """Look up an order by its ID and return status, carrier, and ETA if shipped."""
    return _ORDERS.get(order_id, {"error": f"order {order_id!r} not found"})


@tool
def cancel_order(order_id: str, reason: str = "customer request") -> str:
    """Cancel an order. Only works on orders still in 'processing' state."""
    order = _ORDERS.get(order_id)
    if not order:
        return f"Cannot cancel — {order_id!r} not found."
    if order["status"] != "processing":
        return f"Cannot cancel — order is already {order['status']!r}."
    order["status"] = "cancelled"
    order["cancel_reason"] = reason
    return f"Cancelled {order_id} — reason: {reason}"


def main() -> None:
    agent = Agent(
        model="claude-opus-4-7",
        system=(
            "You are a customer support agent. Use the tools to look up order "
            "status and cancel orders when the customer asks. Be concise."
        ),
        tools=[lookup_order, cancel_order],
        # Trace tool activity to the console.
        on_tool_call=lambda name, args: print(f"  → {name}({args})"),
        on_tool_result=lambda name, result: print(f"  ← {name}: {result[:80]}"),
    )

    print("Q1:")
    print(agent.run("What's the status of order A123?"))
    print()

    print("Q2:")
    print(agent.run("Can you cancel B456? I ordered the wrong size."))


if __name__ == "__main__":
    main()
