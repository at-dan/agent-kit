# Agent Kit

A minimal, versatile Python SDK for building LLM agents. Multi-provider, tool-calling, multi-turn — ~400 lines of dependency-light code you can read in one sitting.

```python
from agent_kit import Agent, tool

@tool
def get_weather(city: str) -> str:
    """Get current weather for a city."""
    return f"{city}: sunny, 72F"

agent = Agent(
    model="claude-opus-4-7",
    system="You are a helpful weather assistant.",
    tools=[get_weather],
)

print(agent.run("What's the weather in San Francisco?"))
```

## Why

Most agent frameworks are either too opinionated (full orchestration stacks, state graphs, vendor lock-in) or too bare (a single `client.messages.create` call). Agent Kit sits in between:

- **One `Agent` class** that runs the tool-use loop until the model produces a final answer.
- **Pluggable providers** — Anthropic Claude, OpenAI, and any OpenAI-compatible endpoint (Cerebras, Groq, Together, Fireworks, Ollama, vLLM…). Switch by changing a model name.
- **Tool definition via decorator** — `@tool` introspects type hints and docstrings to build the JSON schema. No manual schema writing.
- **Multi-turn conversations out of the box** — the `Agent` retains history across `run()` calls.
- **No hidden magic.** All state is a list of messages on `agent.messages`. Readable, debuggable, forkable.

## Install

```bash
# Minimum (you pick your provider package)
pip install agent-kit

# With Anthropic
pip install 'agent-kit[anthropic]'

# With OpenAI (also works for Cerebras, Groq, etc.)
pip install 'agent-kit[openai]'

# With built-in tools (fetch_url, file ops)
pip install 'agent-kit[tools]'

# Everything
pip install 'agent-kit[all]'
```

Or from source:

```bash
git clone https://github.com/at-dan/agent-kit.git
cd agent-kit
pip install -e '.[all]'
```

## Quickstart

```python
from agent_kit import Agent

agent = Agent(
    model="claude-opus-4-7",
    system="You are concise.",
)

print(agent.run("Why is the sky blue?"))
```

Set `ANTHROPIC_API_KEY` (or `OPENAI_API_KEY`, etc.) in your environment.

## Tools

Any Python function can become a tool. The decorator builds a JSON schema from type hints and uses the first line of the docstring as the description.

```python
from agent_kit import Agent, tool

@tool
def lookup_order(order_id: str) -> dict:
    """Look up order status and shipping details."""
    return db.get_order(order_id)

@tool
def cancel_order(order_id: str, reason: str = "customer request") -> str:
    """Cancel an order and record the reason."""
    return db.cancel(order_id, reason)

agent = Agent(
    model="claude-opus-4-7",
    system="You are a customer support agent.",
    tools=[lookup_order, cancel_order],
)

print(agent.run("Cancel order A123 — I ordered the wrong size."))
```

### Built-in tools

Opt-in utility tools for common agent patterns:

```python
from agent_kit import Agent
from agent_kit.builtin_tools import fetch_url, read_file, write_file, run_shell

agent = Agent(
    model="claude-opus-4-7",
    system="You are a research agent.",
    tools=[fetch_url, read_file, write_file],
)

print(agent.run("Fetch https://example.com and save a 2-sentence summary to out.md"))
```

### Tool tracing

Pass `on_tool_call` / `on_tool_result` callbacks to observe the loop:

```python
Agent(
    ...,
    on_tool_call=lambda name, args: print(f"→ {name}({args})"),
    on_tool_result=lambda name, result: print(f"← {name}: {result[:80]}"),
)
```

## Providers

The model name auto-detects Anthropic (`claude-*`) and OpenAI (`gpt-*`). For anything else, pass an explicit provider.

```python
from agent_kit import Agent
from agent_kit.providers import OpenAIProvider

# Cerebras (Llama 3.3 70B at >2000 tokens/sec)
agent = Agent(
    model="llama-3.3-70b",
    provider=OpenAIProvider(
        model="llama-3.3-70b",
        api_key=os.environ["CEREBRAS_API_KEY"],
        base_url="https://api.cerebras.ai/v1",
    ),
)

# Groq
agent = Agent(
    model="llama-3.3-70b-versatile",
    provider=OpenAIProvider(
        model="llama-3.3-70b-versatile",
        api_key=os.environ["GROQ_API_KEY"],
        base_url="https://api.groq.com/openai/v1",
    ),
)

# Ollama (local)
agent = Agent(
    model="llama3.2",
    provider=OpenAIProvider(
        model="llama3.2",
        api_key="ollama",
        base_url="http://localhost:11434/v1",
    ),
)
```

Tool use support varies by provider — Claude and GPT-4o/GPT-4.1 handle it natively; smaller/older open-weight models may not.

## Multi-turn conversations

`Agent` preserves history across `run()` calls. Call `reset()` to clear.

```python
agent = Agent(model="claude-opus-4-7")
agent.run("My name is Dan.")
print(agent.run("What's my name?"))  # → "Your name is Dan."

agent.reset()
print(agent.run("What's my name?"))  # → "I don't know your name."
```

## API reference

### `Agent(model, *, system=None, tools=None, provider=None, max_iterations=10, max_tokens=4096, temperature=1.0, on_tool_call=None, on_tool_result=None, **provider_kwargs)`

| arg | purpose |
|---|---|
| `model` | Model name (e.g. `"claude-opus-4-7"`, `"gpt-4o"`). |
| `system` | System prompt. |
| `tools` | Iterable of `@tool`-decorated functions or raw callables. |
| `provider` | Explicit `Provider` instance. Overrides auto-detection. |
| `max_iterations` | Safety cap on tool-use loop iterations. Default 10. |
| `max_tokens` | Per-response token cap. Default 4096. |
| `temperature` | Sampling temperature. Default 1.0. |
| `on_tool_call`, `on_tool_result` | Optional tracing callbacks. |

**Methods:** `run(user_message: str) -> str`, `reset() -> None`.

**State:** `.messages` — the full conversation in Anthropic-style format.

### `@tool`

Decorates a function and returns a `Tool` object with auto-generated schema.

```python
@tool
def fn(arg: str) -> str:
    """Description (first line of docstring becomes the tool description)."""
    ...

# Or override name/description explicitly:
@tool(name="my_tool", description="Override description.")
def fn(arg: str) -> str:
    ...
```

### Providers

- `AnthropicProvider(model, api_key=None)`
- `OpenAIProvider(model, api_key=None, base_url=None)`

Both implement the `Provider` interface — subclass it to add Gemini, Cohere, etc.

## Examples

See [`examples/`](./examples):

- [`01_hello.py`](./examples/01_hello.py) — simplest agent, no tools
- [`02_custom_tools.py`](./examples/02_custom_tools.py) — customer support bot with tool-use loop
- [`03_research_agent.py`](./examples/03_research_agent.py) — research agent using `fetch_url`
- [`04_multi_provider.py`](./examples/04_multi_provider.py) — same agent across Claude, GPT-4o, and Cerebras

## License

MIT — see [LICENSE](./LICENSE).
