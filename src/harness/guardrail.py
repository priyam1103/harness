import sys
import termios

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


def flush_input() -> None:
    """Drop keys typed while the model was thinking."""
    if sys.stdin.isatty():
        termios.tcflush(sys.stdin, termios.TCIFLUSH)


def ask_permission(call) -> bool:
    if not REGISTRY.spec(call["name"]).needs_approval:
        return True
    flush_input()
    try:
        answer = input("  Allow? [y/N] ").strip().lower()
    except EOFError:
        return False
    return answer in ("y", "yes")


def ask_loop(call) -> str:
    """The main agent is stuck repeating a call: let the user decide."""
    args = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())
    print(f"\n? I keep calling {call['name']}({args}) and getting the same result. What should I do?")
    print("  1. Continue anyway\n  2. Try a different approach\n  3. Stop and give me what you have")
    flush_input()
    try:
        answer = input("  > ").strip()
    except EOFError:
        return "stop"
    return {"1": "continue", "2": "change", "3": "stop"}.get(answer, "stop")
