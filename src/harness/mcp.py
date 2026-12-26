import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=".*langchain.mcp.*beta")
from langchain.mcp import MCPAdapter  # noqa: E402

from harness.registry import REGISTRY  # noqa: E402


async def load_mcp_tools(path: str = "mcp.json"):
    """Load tools from the MCP servers listed in mcp.json ({"mcpServers": {...}}).
    Each server connects on its own: one that fails is skipped with a warning, the rest still load."""
    p = Path(path)
    if not p.exists():
        return []
    servers = json.loads(p.read_text()).get("mcpServers", {})
    tools = []
    for name, config in servers.items():
        try:
            async with MCPAdapter({"mcpServers": {name: config}}) as adapter:
                server_tools = await adapter.list_tools()
        except Exception as e:
            print(f"⚠ MCP server '{name}' unavailable ({type(e).__name__}: {e}); continuing without it")
            continue
        if len(servers) > 1:  # keep names unique across servers, as a multi-server config would
            for t in server_tools:
                t.name = f"{name}_{t.name}"
        for t in server_tools:  # rules from the server's hints, safe defaults for the rest
            REGISTRY.register_mcp(t)
        tools.extend(server_tools)
    return tools
