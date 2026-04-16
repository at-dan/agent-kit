"""
Tool definition and introspection.

The @tool decorator turns any Python function into an LLM-callable tool.
Schema is inferred from type hints and docstring.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable, get_type_hints


# Map Python types to JSON Schema types.
_TYPE_MAP: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


@dataclass
class Tool:
    """A callable tool exposed to the LLM."""

    name: str
    description: str
    schema: dict[str, Any]
    fn: Callable[..., Any]

    def call(self, **kwargs: Any) -> Any:
        """Execute the tool. Exceptions are caught by the Agent loop."""
        return self.fn(**kwargs)


def tool(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
) -> Any:
    """
    Decorator to turn a function into a Tool.

    Usage:

        @tool
        def search(query: str) -> str:
            '''Search the web.'''
            ...

        @tool(name="web_search", description="Search the web.")
        def search(query: str) -> str:
            ...
    """

    def wrap(f: Callable[..., Any]) -> Tool:
        tool_name = name or f.__name__
        tool_desc = description or (inspect.getdoc(f) or "").split("\n")[0]
        if not tool_desc:
            raise ValueError(
                f"Tool {tool_name!r} has no description. "
                "Add a docstring or pass description=..."
            )
        schema = _build_schema(f)
        return Tool(
            name=tool_name,
            description=tool_desc,
            schema=schema,
            fn=f,
        )

    if fn is None:
        return wrap
    return wrap(fn)


def _build_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    """Build a JSON Schema object describing the function's parameters."""
    sig = inspect.signature(fn)
    hints = get_type_hints(fn)

    properties: dict[str, Any] = {}
    required: list[str] = []

    for param_name, param in sig.parameters.items():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue

        hint = hints.get(param_name, str)
        properties[param_name] = {"type": _TYPE_MAP.get(hint, "string")}

        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    if required:
        schema["required"] = required
    return schema
