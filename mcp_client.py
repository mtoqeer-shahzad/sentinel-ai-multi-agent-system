
import os
import sys
import shutil
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import certifi

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_groq import ChatGroq


# =====================================================
# ENVIRONMENT CONFIGURATION
# =====================================================

load_dotenv()

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
AVIATION_STACK_API_KEY = os.getenv("AVIATION_API_KEY")
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# =====================================================
# ENVIRONMENT VALIDATION
# =====================================================

def _require_env(name: str, value: str | None) -> None:
    """Validate required environment variables."""

    if not value or not value.strip():
        raise EnvironmentError(
            f"Missing required environment variable: {name}"
        )


# =====================================================
# LLM CONFIGURATION
# =====================================================

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=GROQ_API_KEY,
    temperature=0.2,
     max_tokens=300,
)


# =====================================================
# WEATHER SERVER PATH
# =====================================================

WEATHER_SERVER_PATH = Path(
    r"D:\NewProject\sentinel-ai-multi-agent-system\custom_weather_mcp_server.py"
)


# =====================================================
# ENVIRONMENT VARIABLES FOR LOCAL SERVERS
# =====================================================

AVIATION_ENV = os.environ.copy()
AVIATION_ENV["AVIATION_STACK_API_KEY"] = (
    AVIATION_STACK_API_KEY or ""
)

WEATHER_ENV = os.environ.copy()
WEATHER_ENV["OPENWEATHER_API_KEY"] = (
    OPENWEATHER_API_KEY or ""
)


# =====================================================
# MULTI SERVER MCP CLIENT
# =====================================================

client = MultiServerMCPClient(
    {
        "tavily": {
            "transport": "streamable_http",
            "url": (
                "https://mcp.tavily.com/mcp/"
                f"?tavilyApiKey={TAVILY_API_KEY or ''}"
            ),
        },

        "aviationstack": {
            "transport": "stdio",
            "command": "uvx",
            "args": [
                "aviationstack-mcp",
            ],
            "env": AVIATION_ENV,
        },

        "weather": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [
                str(WEATHER_SERVER_PATH),
            ],
            "env": WEATHER_ENV,
        },
    }
)


# =====================================================
# MCP TOOL LOADER
# =====================================================

async def _get_server_tool(
    server_name: str,
    tool_name: str,
):
    """
    Load a specific tool from an individual MCP server.

    Each server is loaded independently to prevent an
    unavailable server from affecting other MCP servers.
    """

    if server_name == "tavily":

        _require_env(
            "TAVILY_API_KEY",
            TAVILY_API_KEY,
        )

    elif server_name == "aviationstack":

        _require_env(
            "AVIATION_API_KEY",
            AVIATION_STACK_API_KEY,
        )

        if shutil.which("uvx") is None:
            raise RuntimeError(
                "uvx was not found in PATH. "
                "Install uv and verify using `uvx --version`."
            )

    elif server_name == "weather":

        _require_env(
            "OPENWEATHER_API_KEY",
            OPENWEATHER_API_KEY,
        )

        if not WEATHER_SERVER_PATH.is_file():
            raise FileNotFoundError(
                f"Weather MCP server not found: "
                f"{WEATHER_SERVER_PATH}"
            )

    else:
        raise ValueError(
            f"Unknown MCP server: {server_name}"
        )

    # Load only the requested MCP server.
    tools = await client.get_tools(
        server_name=server_name,
    )

    tool = next(
        (
            item
            for item in tools
            if item.name == tool_name
        ),
        None,
    )

    if tool is None:

        available_tools = (
            ", ".join(
                sorted(item.name for item in tools)
            )
            or "none"
        )

        raise RuntimeError(
            f"MCP tool '{tool_name}' was not found "
            f"on server '{server_name}'. "
            f"Available tools: {available_tools}"
        )

    return tool


# =====================================================
# MCP CONNECTION DIAGNOSTICS
# =====================================================

async def get_all_tools() -> None:
    """
    Test all MCP servers independently.

    Failure of one server will not stop other tests.
    """

    for server_name in (
        "tavily",
        "aviationstack",
        "weather",
    ):

        try:

            # Validate configuration independently.
            if server_name == "tavily":
                _require_env(
                    "TAVILY_API_KEY",
                    TAVILY_API_KEY,
                )

            elif server_name == "aviationstack":
                _require_env(
                    "AVIATION_API_KEY",
                    AVIATION_STACK_API_KEY,
                )

                if shutil.which("uvx") is None:
                    raise RuntimeError(
                        "uvx was not found in PATH."
                    )

            elif server_name == "weather":
                _require_env(
                    "OPENWEATHER_API_KEY",
                    OPENWEATHER_API_KEY,
                )

                if not WEATHER_SERVER_PATH.is_file():
                    raise FileNotFoundError(
                        f"Weather server not found: "
                        f"{WEATHER_SERVER_PATH}"
                    )

            tools = await client.get_tools(
                server_name=server_name,
            )

            tool_names = (
                ", ".join(
                    tool.name for tool in tools
                )
                or "no tools"
            )

            print(
                f"{server_name}: OK -> {tool_names}"
            )

        except Exception as exc:

            print(
                f"{server_name}: FAILED -> "
                f"{type(exc).__name__}: {exc}"
            )


# =====================================================
# TAVILY MCP
# =====================================================

async def tavily_mcp_search(query: str):

    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    search_tool = await _get_server_tool(
        "tavily",
        "tavily_search",
    )

    return await search_tool.ainvoke(
        {
            "query": query,
        }
    )


# =====================================================
# AVIATIONSTACK MCP
# =====================================================

async def aviation_mcp_call(
    tool_name: str,
    tool_args: dict[str, Any] | None = None,
):

    aviation_tool = await _get_server_tool(
        "aviationstack",
        tool_name,
    )

    return await aviation_tool.ainvoke(
        tool_args or {}
    )


# =====================================================
# WEATHER MCP
# =====================================================

async def weather_mcp_search(city: str):

    if not city.strip():
        raise ValueError("City cannot be empty.")

    weather_tool = await _get_server_tool(
        "weather",
        "get_current_weather",
    )

    return await weather_tool.ainvoke(
        {
            "city": city,
        }
    )


# =====================================================
# WEATHER FORECAST MCP
# =====================================================

async def forecast_mcp_search(city: str):

    if not city.strip():
        raise ValueError("City cannot be empty.")

    forecast_tool = await _get_server_tool(
        "weather",
        "get_forecast",
    )

    return await forecast_tool.ainvoke(
        {
            "city": city,
        }
    )


# =====================================================
# DESTINATION EXTRACTOR
# =====================================================

def extract_destination(query: str) -> str:
    """
    Extract destination city or country from a travel query.
    """

    _require_env(
        "GROQ_API_KEY",
        GROQ_API_KEY,
    )

    if not query.strip():
        raise ValueError(
            "Travel query cannot be empty."
        )

    prompt = f"""
You are a travel destination extraction assistant.

Extract only the destination city or country
from the following travel request.

Travel request:
{query}

Rules:
- Return only the destination name.
- Do not include explanations.
- Do not include additional text.
- If no destination is identified, return UNKNOWN.
"""

    response = llm.invoke(prompt)

    destination = str(
        response.content
    ).strip().strip("\"'")

    if not destination or destination.upper() == "UNKNOWN":
        raise ValueError(
            "The destination could not be extracted."
        )

    return destination
