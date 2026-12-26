# Most model calls the agent loop may make for one prompt.
MAX_TURNS = 3

# Tools that need the user's approval before they run (True = ask, False = auto-approve).
INTERRUPT_ON = {
    "read_file": True,
    "write_file": True,
    "create_file": True,
    "delete_file": True,
    "list_files": True,
}


def ask_permission(call) -> bool:
    if not INTERRUPT_ON.get(call["name"], True):
        return True
    try:
        answer = input("  Allow? [y/N] ").strip().lower()
    except EOFError:
        return False
    return answer in ("y", "yes")
