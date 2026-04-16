"""
Provider abstraction.

Each provider translates between the SDK's normalized message format and
the provider's native API, and returns a normalized `Response`.

Supported:
  - AnthropicProvider — Claude models via the Anthropic API.
  - OpenAIProvider    — any OpenAI-compatible API (OpenAI, Cerebras, Groq,
                         Together, Fireworks, Ollama, vLLM, etc.). Pass
                         `base_url` to point at a different endpoint.
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    """A single tool invocation requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Response:
    """Normalized response from any provider."""

    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    # Raw provider response, preserved for tracing/debugging.
    raw: Any = None


class Provider(ABC):
    """Interface every provider implements."""

    @abstractmethod
    def complete(
        self,
        messages: list[dict[str, Any]],
        system: str | None,
        tools: list[dict[str, Any]] | None,
        max_tokens: int,
        temperature: float,
    ) -> Response:
        """Run one round-trip against the model."""

    @abstractmethod
    def format_tool_result(self, call_id: str, result: str) -> dict[str, Any]:
        """Build a tool-result message block in the provider's native format."""


# ---------- Anthropic ----------


class AnthropicProvider(Provider):
    """Claude models via the Anthropic Python SDK."""

    def __init__(self, model: str, api_key: str | None = None):
        try:
            from anthropic import Anthropic
        except ImportError as e:
            raise ImportError(
                "AnthropicProvider requires the `anthropic` package. "
                "Install with: pip install anthropic"
            ) from e

        self.model = model
        self.client = Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))

    def complete(
        self,
        messages: list[dict[str, Any]],
        system: str | None,
        tools: list[dict[str, Any]] | None,
        max_tokens: int,
        temperature: float,
    ) -> Response:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": messages,
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = [
                {
                    "name": t["name"],
                    "description": t["description"],
                    "input_schema": t["schema"],
                }
                for t in tools
            ]

        response = self.client.messages.create(**kwargs)

        # Collect text + tool calls from content blocks.
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(
                    ToolCall(id=block.id, name=block.name, arguments=dict(block.input))
                )

        return Response(
            text="".join(text_parts),
            tool_calls=tool_calls,
            raw=response,
        )

    def format_tool_result(self, call_id: str, result: str) -> dict[str, Any]:
        return {
            "type": "tool_result",
            "tool_use_id": call_id,
            "content": result,
        }


# ---------- OpenAI (and compatible) ----------


class OpenAIProvider(Provider):
    """
    OpenAI and any OpenAI-compatible endpoint.

    Examples:
        OpenAIProvider("gpt-4o")
        OpenAIProvider("llama-3.3-70b", base_url="https://api.cerebras.ai/v1",
                       api_key=os.environ["CEREBRAS_API_KEY"])
        OpenAIProvider("llama-3.3-70b-versatile", base_url="https://api.groq.com/openai/v1",
                       api_key=os.environ["GROQ_API_KEY"])
    """

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError(
                "OpenAIProvider requires the `openai` package. "
                "Install with: pip install openai"
            ) from e

        self.model = model
        self.client = OpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY"),
            base_url=base_url,
        )

    def complete(
        self,
        messages: list[dict[str, Any]],
        system: str | None,
        tools: list[dict[str, Any]] | None,
        max_tokens: int,
        temperature: float,
    ) -> Response:
        # OpenAI expects system prompt as first message; normalized messages
        # use Anthropic-style content blocks, so translate here.
        openai_messages: list[dict[str, Any]] = []
        if system:
            openai_messages.append({"role": "system", "content": system})

        for msg in messages:
            openai_messages.extend(_to_openai_messages(msg))

        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": openai_messages,
        }
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["schema"],
                    },
                }
                for t in tools
            ]

        response = self.client.chat.completions.create(**kwargs)
        choice = response.choices[0].message

        tool_calls: list[ToolCall] = []
        for tc in choice.tool_calls or []:
            tool_calls.append(
                ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=json.loads(tc.function.arguments or "{}"),
                )
            )

        return Response(
            text=choice.content or "",
            tool_calls=tool_calls,
            raw=response,
        )

    def format_tool_result(self, call_id: str, result: str) -> dict[str, Any]:
        # Agent keeps messages in Anthropic-style; the translator handles this.
        return {
            "type": "tool_result",
            "tool_use_id": call_id,
            "content": result,
        }


def _to_openai_messages(msg: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Translate a normalized (Anthropic-style) message into one or more
    OpenAI-format messages.
    """
    role = msg["role"]
    content = msg["content"]

    # Simple string content → pass through.
    if isinstance(content, str):
        return [{"role": role, "content": content}]

    # Assistant message with tool_use blocks → OpenAI assistant + tool_calls.
    if role == "assistant":
        text_parts: list[str] = []
        tool_calls_out: list[dict[str, Any]] = []
        for block in content:
            if block.get("type") == "text":
                text_parts.append(block["text"])
            elif block.get("type") == "tool_use":
                tool_calls_out.append(
                    {
                        "id": block["id"],
                        "type": "function",
                        "function": {
                            "name": block["name"],
                            "arguments": json.dumps(block.get("input", {})),
                        },
                    }
                )
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(text_parts) or None,
        }
        if tool_calls_out:
            assistant_msg["tool_calls"] = tool_calls_out
        return [assistant_msg]

    # User message carrying tool_result blocks → OpenAI tool messages (one per result).
    if role == "user" and isinstance(content, list):
        out: list[dict[str, Any]] = []
        plain_text: list[str] = []
        for block in content:
            if block.get("type") == "tool_result":
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": block["tool_use_id"],
                        "content": block["content"],
                    }
                )
            elif block.get("type") == "text":
                plain_text.append(block["text"])
        if plain_text:
            out.insert(0, {"role": "user", "content": "".join(plain_text)})
        return out

    # Fallback.
    return [{"role": role, "content": str(content)}]


# ---------- Auto-detection helper ----------


def default_provider(model: str, **kwargs: Any) -> Provider:
    """Infer provider from model name. Falls back to OpenAIProvider."""
    if model.startswith("claude-"):
        return AnthropicProvider(model=model, **kwargs)
    return OpenAIProvider(model=model, **kwargs)
