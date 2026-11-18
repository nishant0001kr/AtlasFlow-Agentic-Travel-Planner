import sys
from typing import Any

from langchain_mcp_adapters.client import MultiServerMCPClient

from atlasflow.config import get_settings


def _servers() -> dict[str, dict[str, Any]]:
    settings = get_settings()
    servers: dict[str, dict[str, Any]] = {
        "weather": {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["-m", "atlasflow.mcp.weather_server"],
        }
    }

    if settings.tavily_api_key:
        servers["search"] = {
            "transport": "streamable_http",
            "url": (
                "https://mcp.tavily.com/mcp/"
                f"?tavilyApiKey={settings.tavily_api_key}"
            ),
        }
    return servers


async def call_tool(
    server_name: str,
    tool_name: str,
    arguments: dict[str, Any],
) -> Any:
    client = MultiServerMCPClient(_servers())
    if server_name not in _servers():
        raise RuntimeError(f"MCP server is not configured: {server_name}")

    tools = await client.get_tools(server_name=server_name)
    tool = next((candidate for candidate in tools if candidate.name == tool_name), None)
    if tool is None:
        names = ", ".join(sorted(candidate.name for candidate in tools)) or "none"
        raise RuntimeError(
            f"MCP tool '{tool_name}' is unavailable on '{server_name}'. Found: {names}"
        )
    return await tool.ainvoke(arguments)

