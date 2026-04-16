"""
Simplest possible agent — no tools, just a system prompt and a question.

Run:
    export ANTHROPIC_API_KEY=sk-ant-...
    python examples/01_hello.py
"""

from agent_kit import Agent


def main() -> None:
    agent = Agent(
        model="claude-opus-4-7",
        system="You are a concise assistant. Answer in one sentence.",
    )

    print(agent.run("Why is the sky blue?"))


if __name__ == "__main__":
    main()
