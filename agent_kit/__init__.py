"""
Agent Kit — a minimal, versatile SDK for building LLM agents.

Quick start:

    from agent_kit import Agent, tool

    @tool
    def get_weather(city: str) -> str:
        '''Get current weather for a city.'''
        return f"{city}: sunny, 72F"

    agent = Agent(
        model="claude-opus-4-7",
        system="You are a helpful weather assistant.",
        tools=[get_weather],
    )

    print(agent.run("What's the weather in San Francisco?"))
"""

from agent_kit.agent import Agent
from agent_kit.tools import tool, Tool
from agent_kit.providers import Provider, AnthropicProvider, OpenAIProvider

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "tool",
    "Tool",
    "Provider",
    "AnthropicProvider",
    "OpenAIProvider",
]
