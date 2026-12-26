import sys
import termios

# Most model calls the agent loop may make for one prompt.
MAX_TURNS = 15

# Most model calls one subagent may make for its job.
SUBAGENT_MAX_TURNS = 8

# Most workers the orchestrator may run in parallel for one prompt.
MAX_WORKERS = 4

# Tools that need the user's approval before they run (True = ask, False = auto-approve).
INTERRUPT_ON = {
    "web_search": False,
    "read_file": True,
    "write_file": True,
    "create_file": True,
    "delete_file": True,
    "list_files": True,
    "task": False,  # starting a subagent; its own tool calls still ask
    "ask_user": False,  # asking you a question
    "load_skill": False,  # reading a skill's instructions
}


def flush_input() -> None:
    """Drop keys typed while the model was thinking."""
    if sys.stdin.isatty():
        termios.tcflush(sys.stdin, termios.TCIFLUSH)


def ask_permission(call) -> bool:
    if not INTERRUPT_ON.get(call["name"], True):
        return True
    flush_input()
    try:
        answer = input("  Allow? [y/N] ").strip().lower()
    except EOFError:
        return False
    return answer in ("y", "yes")
