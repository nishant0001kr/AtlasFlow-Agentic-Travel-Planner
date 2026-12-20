import asyncio
from threading import Lock
from time import monotonic

from atlasflow.telemetry import span, log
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
            "url": "https://mcp.tavily.com/mcp/",
            "headers": {"Authorization": "Bearer " + settings.tavily_api_key},
        }
    return servers


async def _invoke(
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



_ALLOWED = {("weather", "weather_snapshot"): "destination", ("search", "tavily_search"): "query"}
_weather = {}
_lock = Lock()
TIMEOUT_SECONDS = 15


async def call_tool(server_name: str, tool_name: str, arguments: dict[str, Any]) -> Any:
    field = _ALLOWED.get((server_name, tool_name))
    if not field or set(arguments) != {field}:
        log("MCP", status="denied")
        raise ValueError("Unsupported MCP operation")
    value = arguments[field]
    if not isinstance(value, str) or not value.strip() or len(value) > 512:
        log("MCP", status="invalid input")
        raise ValueError("Invalid MCP input")

    with span("MCP / " + server_name) as event:
        key = value.strip().casefold()
        if server_name == "weather":
            with _lock:
                entry = _weather.get(key)
                if entry and entry[0] > monotonic():
                    event["status"] = "cached"
                    return entry[1]
        log("MCP dispatch", tool=tool_name, cache="miss" if server_name == "weather" else "off")
        result = await asyncio.wait_for(
            _invoke(server_name, tool_name, arguments), timeout=TIMEOUT_SECONDS
        )
        if not result:
            raise ValueError("Empty tool response")
        if server_name == "weather":
            with _lock:
                _weather.pop(key, None)
                if len(_weather) >= 128:
                    _weather.pop(next(iter(_weather)))
                _weather[key] = (monotonic() + 600, result)
        return result
