"""
Built-in tools that are commonly useful across agents.

Import and pass to Agent(tools=[...]). Nothing here is imported by default —
you opt in per-tool.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from urllib.parse import urlparse

from agent_kit.tools import tool


@tool
def fetch_url(url: str) -> str:
    """Fetch the text content of a URL. Returns the response body as text."""
    try:
        import httpx
    except ImportError:
        return "Error: httpx is required for fetch_url. pip install httpx"

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return f"Error: only http(s) URLs are supported, got {parsed.scheme!r}"

    try:
        with httpx.Client(follow_redirects=True, timeout=30.0) as client:
            response = client.get(url, headers={"User-Agent": "agent-kit/0.1"})
            response.raise_for_status()
            # Cap response to avoid blowing context.
            text = response.text
            if len(text) > 50_000:
                text = text[:50_000] + f"\n\n[truncated — {len(response.text)} total chars]"
            return text
    except Exception as e:
        return f"Error fetching {url}: {type(e).__name__}: {e}"


@tool
def read_file(path: str) -> str:
    """Read a text file from the local filesystem and return its contents."""
    try:
        p = Path(path).expanduser().resolve()
        if not p.exists():
            return f"Error: {path} does not exist"
        if not p.is_file():
            return f"Error: {path} is not a regular file"
        return p.read_text()
    except Exception as e:
        return f"Error reading {path}: {type(e).__name__}: {e}"


@tool
def write_file(path: str, content: str) -> str:
    """Write content to a file. Creates parent directories as needed. Overwrites existing files."""
    try:
        p = Path(path).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return f"Wrote {len(content)} chars to {p}"
    except Exception as e:
        return f"Error writing {path}: {type(e).__name__}: {e}"


@tool
def list_directory(path: str = ".") -> str:
    """List files and directories at a path. Defaults to current directory."""
    try:
        p = Path(path).expanduser().resolve()
        if not p.is_dir():
            return f"Error: {path} is not a directory"
        entries = sorted(p.iterdir())
        lines = [
            f"{'d' if e.is_dir() else 'f'}  {e.name}"
            for e in entries
            if not e.name.startswith(".")
        ]
        return "\n".join(lines) if lines else "(empty)"
    except Exception as e:
        return f"Error listing {path}: {type(e).__name__}: {e}"


@tool
def run_shell(command: str) -> str:
    """
    Run a shell command and return combined stdout+stderr.
    Use with care — the agent gets full shell access.
    """
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        output = result.stdout + result.stderr
        if len(output) > 20_000:
            output = output[:20_000] + f"\n[truncated — {len(output)} total chars]"
        return f"exit={result.returncode}\n{output}"
    except subprocess.TimeoutExpired:
        return "Error: command timed out after 60s"
    except Exception as e:
        return f"Error running command: {type(e).__name__}: {e}"
