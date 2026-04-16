"""
Core Agent — runs the tool-use loop against any Provider.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Iterable

from agent_kit.providers import Provider, Response, default_provider
from agent_kit.tools import Tool, tool as _tool_decorator


class Agent:
    """
    A minimal agent that runs a tool-use loop until the model produces a final
    response or `max_iterations` is reached.

    Example:

        from agent_kit import Agent, tool

        @tool
        def add(a: int, b: int) -> int:
            '''Add two integers.'''
            return a + b

        agent = Agent(
            model="claude-opus-4-7",
            system="You do math.",
            tools=[add],
        )

        print(agent.run("What is 17 + 25?"))
    """

    def __init__(
        self,
        model: str,
        *,
        system: str | None = None,
        tools: Iterable[Tool | Callable[..., Any]] | None = None,
        provider: Provider | None = None,
        max_iterations: int = 10,
        max_tokens: int = 4096,
        temperature: float = 1.0,
        on_tool_call: Callable[[str, dict[str, Any]], None] | None = None,
        on_tool_result: Callable[[str, str], None] | None = None,
        **provider_kwargs: Any,
    ):
        self.provider = provider or default_provider(model, **provider_kwargs)
        self.system = system
        self.tools: dict[str, Tool] = {}
        for t in tools or []:
            # Accept either decorated Tool objects or raw callables (auto-decorate).
            tool_obj = t if isinstance(t, Tool) else _tool_decorator(t)
            self.tools[tool_obj.name] = tool_obj

        self.max_iterations = max_iterations
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.on_tool_call = on_tool_call
        self.on_tool_result = on_tool_result

        # Conversation history in normalized (Anthropic-style) format.
        self.messages: list[dict[str, Any]] = []

    # ---- Public API ----

    def run(self, user_message: str) -> str:
        """
        Send a user message and return the model's final text response.
        Preserves conversation history across calls (multi-turn).
        """
        self.messages.append({"role": "user", "content": user_message})

        for _ in range(self.max_iterations):
            response = self._complete()
            self._append_assistant_turn(response)

            if not response.tool_calls:
                return response.text

            # Execute tools and append results.
            result_blocks: list[dict[str, Any]] = []
            for call in response.tool_calls:
                if self.on_tool_call:
                    self.on_tool_call(call.name, call.arguments)
                result = self._execute_tool(call.name, call.arguments)
                if self.on_tool_result:
                    self.on_tool_result(call.name, result)
                result_blocks.append(
                    self.provider.format_tool_result(call.id, result)
                )

            self.messages.append({"role": "user", "content": result_blocks})

        raise RuntimeError(
            f"Agent exceeded max_iterations ({self.max_iterations}) "
            "without producing a final response."
        )

    def reset(self) -> None:
        """Clear conversation history."""
        self.messages = []

    # ---- Internal ----

    def _complete(self) -> Response:
        tools_payload = [
            {"name": t.name, "description": t.description, "schema": t.schema}
            for t in self.tools.values()
        ] or None

        return self.provider.complete(
            messages=self.messages,
            system=self.system,
            tools=tools_payload,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )

    def _append_assistant_turn(self, response: Response) -> None:
        """Record the assistant's response (text + any tool_use blocks)."""
        blocks: list[dict[str, Any]] = []
        if response.text:
            blocks.append({"type": "text", "text": response.text})
        for call in response.tool_calls:
            blocks.append(
                {
                    "type": "tool_use",
                    "id": call.id,
                    "name": call.name,
                    "input": call.arguments,
                }
            )
        self.messages.append({"role": "assistant", "content": blocks})

    def _execute_tool(self, name: str, arguments: dict[str, Any]) -> str:
        tool = self.tools.get(name)
        if tool is None:
            return f"Error: tool {name!r} not found. Available: {list(self.tools)}"
        try:
            result = tool.call(**arguments)
        except Exception as e:
            # Return the error to the model so it can self-correct.
            return f"Error calling {name}: {type(e).__name__}: {e}"
        if isinstance(result, str):
            return result
        try:
            return json.dumps(result)
        except (TypeError, ValueError):
            return str(result)
