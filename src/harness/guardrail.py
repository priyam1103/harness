from harness import interaction
from harness.interaction import flush_input  # noqa: F401  (kept for imports elsewhere)
from harness.registry import REGISTRY

# Most model calls the agent loop may make for one prompt.
MAX_TURNS = 15

# Most model calls one subagent may make for its job.
SUBAGENT_MAX_TURNS = 8

# Most workers the lead may run in parallel in one delegate call.
MAX_WORKERS = 4

# Most rounds of delegate/revise the lead may use for one request.
MAX_REVIEW_ROUNDS = 3

# Per-tool rules (approval, timeout, safe to retry, rate group, roles) live in registry.py.
# Retries for tools that are safe to repeat (read-only), on temporary errors and timeouts.
TOOL_MAX_ATTEMPTS = 3

# Rate limits are per service ("group"): web_search -> "bing", MCP tools -> their server's name.
GROUP_CONCURRENCY = {"bing": 2}  # most simultaneous calls per group
DEFAULT_GROUP_CONCURRENCY = 4
MAX_RATE_WAIT = 120  # longest an agent without a time limit waits out a rate-limit pause


def ask_permission(call) -> bool:
    """Approve a tool call: automatic if the registry says it needs no approval, otherwise ask the user
    (in the terminal, or as a prompt in the UI; see interaction.py)."""
    if not REGISTRY.spec(call["name"]).needs_approval:
        return True
    return interaction.BACKEND.approve(call, interaction.CURRENT_AGENT.get())


def ask_loop(call) -> str:
    """The main agent is stuck repeating a call: let the user decide (continue / change / stop)."""
    return interaction.BACKEND.loop(call, interaction.CURRENT_AGENT.get())
