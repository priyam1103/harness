import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=".*langchain.mcp.*beta")
from langchain.mcp import MCPAdapter  # noqa: E402


async def load_mcp_tools(path: str = "mcp.json"):
    """Load tools from the MCP servers listed in mcp.json ({"mcpServers": {...}})."""
    p = Path(path)
    if not p.exists():
        return []
    async with MCPAdapter(json.loads(p.read_text())) as adapter:
        return await adapter.list_tools()
