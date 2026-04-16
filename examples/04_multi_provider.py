"""
The same agent logic, swapped across three providers.

Anthropic (Claude):  built-in, auto-detected from model name
OpenAI:              auto-detected from model name
Cerebras:            OpenAI-compatible endpoint, specified explicitly

Run (set whichever keys you have):
    export ANTHROPIC_API_KEY=...
    export OPENAI_API_KEY=...
    export CEREBRAS_API_KEY=...
    python examples/04_multi_provider.py
"""

import os

from agent_kit import Agent, tool
from agent_kit.providers import AnthropicProvider, OpenAIProvider


@tool
def word_count(text: str) -> int:
    """Count the number of words in a string."""
    return len(text.split())


def run(label: str, agent: Agent) -> None:
    print(f"\n=== {label} ===")
    try:
        print(agent.run("How many words in this sentence? Return just the number."))
    except Exception as e:
        print(f"skipped: {type(e).__name__}: {e}")


def main() -> None:
    if os.environ.get("ANTHROPIC_API_KEY"):
        run("Claude (Anthropic)", Agent(
            model="claude-opus-4-7",
            tools=[word_count],
        ))

    if os.environ.get("OPENAI_API_KEY"):
        run("GPT-4o (OpenAI)", Agent(
            model="gpt-4o",
            tools=[word_count],
        ))

    if os.environ.get("CEREBRAS_API_KEY"):
        run("Llama 3.3 70B (Cerebras)", Agent(
            model="llama-3.3-70b",
            tools=[word_count],
            provider=OpenAIProvider(
                model="llama-3.3-70b",
                api_key=os.environ["CEREBRAS_API_KEY"],
                base_url="https://api.cerebras.ai/v1",
            ),
        ))


if __name__ == "__main__":
    main()
