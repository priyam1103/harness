"""The tool registry: every tool's definition and the rules for running it, in one place.

The definition (name, description, arguments) is what the model sees; LangChain builds it from the tool.
The spec is what the harness uses: approval, retries, timeout, rate limits, which agents get the tool."""

from dataclasses import dataclass, field, replace

ROLES = frozenset({"main", "lead", "worker"})  # single-mode agent, lead agent, workers/subagents
DEFAULT_TIMEOUT = 60  # seconds, for tools that don't say (MCP and others)

# Your changes to specific tools, by name, e.g. {"crm_search": {"read_only": True}}.
TOOL_OVERRIDES: dict[str, dict] = {}


@dataclass(frozen=True)
class ToolSpec:
    name: str
    tool: object = None                # the tool itself; None for tools built per request (task, delegate, revise)
    source: str = "builtin"            # "builtin", "skill", "mcp:<server>"
    read_only: bool = False            # safe to repeat automatically
    needs_approval: bool = True        # ask "Allow? [y/N]" before running
    timeout: float | None = DEFAULT_TIMEOUT  # None: waits on you or on other agents
    waits: bool = False                # the watchdog must not count its running time as stuck
    rate_group: str | None = None      # the service whose rate limit it shares
    roles: frozenset = field(default=ROLES)


class ToolRegistry:
    def __init__(self):
        self.specs: dict[str, ToolSpec] = {}

    def register(self, name_or_tool, *, replace_existing=False, **rules) -> ToolSpec:
        """Register a tool (or, for tools built per request, just its name) with its rules."""
        tool = None if isinstance(name_or_tool, str) else name_or_tool
        name = name_or_tool if tool is None else tool.name
        old = self.specs.get(name)
        if old and not replace_existing and old.tool is not tool:
            raise ValueError(f"Two tools named {name!r} ({old.source} and {rules.get('source', 'builtin')})")
        if old and old.source == "builtin" and rules.get("source", "builtin") != "builtin":
            raise ValueError(f"{rules['source']} tool {name!r} would replace the built-in tool with that name")
        spec = ToolSpec(name=name, tool=tool, **{**rules, **TOOL_OVERRIDES.get(name, {})})
        self.specs[name] = spec
        return spec

    def register_mcp(self, tool) -> ToolSpec:
        """An MCP tool: rules come from its server's hints, with safe defaults for the rest."""
        meta = tool.metadata or {}
        hints = meta.get("mcp", {}).get("tool", {}).get("annotations", {}) or {}
        server = meta.get("mcp", {}).get("server", {}).get("name", "unknown")
        return self.register(
            tool, replace_existing=True, source=f"mcp:{server}", rate_group=server,
            read_only=bool(hints.get("read_only_hint") or hints.get("idempotent_hint")),
        )

    def spec(self, name: str) -> ToolSpec:
        """The rules for a tool; an unknown tool gets the safe defaults (approval, no retries)."""
        return self.specs.get(name) or ToolSpec(name=name, source="unknown")

    def for_role(self, role: str, **per_request) -> list:
        """The tools an agent in this role gets. per_request supplies tools built for this request."""
        tools = []
        for spec in self.specs.values():
            if role in spec.roles:
                tool = spec.tool or per_request.get(spec.name)
                if tool is not None:
                    tools.append(tool)
        return tools

    def with_rules(self, name: str, **rules) -> None:
        """Change some rules of a registered tool (used for overrides and in tests)."""
        self.specs[name] = replace(self.spec(name), **rules)


REGISTRY = ToolRegistry()
