import sys
import termios

# Most model calls the agent loop may make for one prompt.
MAX_TURNS = 15

# Most model calls one subagent may make for its job.
SUBAGENT_MAX_TURNS = 8

# Most workers the lead may run in parallel in one delegate call.
MAX_WORKERS = 4

# Most rounds of delegate/revise the lead may use for one request.
MAX_REVIEW_ROUNDS = 3

# Tools that need the user's approval before they run (True = ask, False = auto-approve).
INTERRUPT_ON = {
    "web_search": False,
    "read_file": False,
    "write_file": True,
    "create_file": True,
    "delete_file": True,
    "list_files": False,
    "task": False,  # starting a subagent; its own tool calls still ask
    "delegate": False,  # handing jobs to workers; their own tool calls still ask
    "revise": False,  # sending a worker back with feedback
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
