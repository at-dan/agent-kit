"""
A research agent that uses the built-in fetch_url tool to pull live pages
and synthesize an answer.

Install:
    pip install 'agent-kit[all]'

Run:
    export ANTHROPIC_API_KEY=sk-ant-...
    python examples/03_research_agent.py
"""

from agent_kit import Agent
from agent_kit.builtin_tools import fetch_url


def main() -> None:
    agent = Agent(
        model="claude-opus-4-7",
        system=(
            "You are a research assistant. When the user asks a question, "
            "fetch relevant URLs, read them, and synthesize a concise answer. "
            "Cite the sources you used at the bottom."
        ),
        tools=[fetch_url],
        max_iterations=8,
    )

    question = (
        "Summarize the Model Context Protocol in 3 sentences. "
        "Start by fetching https://modelcontextprotocol.io"
    )
    print(agent.run(question))


if __name__ == "__main__":
    main()
