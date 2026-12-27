"""The thread store: one JSON file per chat (thread) and one per subagent, linked by ids.

    .harness/threads/<thread-id>.json        the chat: every message of the main agent / lead, plus its status
    .harness/threads/<thread-id>/w1.json     a subagent: parent, request, round, task, status, its own messages

Every file has one writer (the supervisor, on behalf of that agent), so parallel workers never collide.
The list of a thread's subagents is read from its folder: there's no separate index to fall out of date."""

import contextvars
import json
from datetime import datetime
from pathlib import Path

from langchain.messages import AIMessage, ToolMessage
from langchain_core.messages import messages_from_dict, messages_to_dict

THREADS_ROOT = Path(".harness/threads")
_current = None  # the terminal session's thread
# The thread a running request belongs to; lets several chats run at once (the UI) without mixing up.
_CURRENT_THREAD: contextvars.ContextVar = contextvars.ContextVar("current_thread", default=None)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")  # write then rename, so a crash never leaves half a file
    tmp.write_text(json.dumps(data, default=str))
    tmp.replace(path)


def _read(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception as e:  # corrupt file: treat as missing rather than crash
        print(f"\n⚠ {path.name} is unreadable ({type(e).__name__}); starting over", flush=True)
        return None


class Record:
    """A JSON file holding an agent's facts and its messages (which double as its checkpoint)."""

    def __init__(self, path: Path):
        self.path = path

    def data(self) -> dict:
        return _read(self.path) or {}

    def set(self, **fields) -> None:
        _write(self.path, {**self.data(), **fields, "updated": _now()})

    def save(self, messages) -> None:
        """Called after every step of the agent."""
        steps = sum(1 for m in messages if isinstance(m, AIMessage))
        self.set(messages=messages_to_dict(messages), steps=steps)

    def load(self):
        data = _read(self.path)
        if not data or not data.get("messages"):
            return None
        try:
            return messages_from_dict(data["messages"])
        except Exception as e:
            print(f"\n⚠ {self.path.name} has unreadable messages ({type(e).__name__}); starting over", flush=True)
            return None


class AgentRecord(Record):
    @property
    def id(self) -> str:
        return self.path.stem


class Thread(Record):
    """One chat. Its own file holds the main agent's (or lead's) whole conversation."""

    def __init__(self, thread_id: str | None = None, **facts):
        if thread_id is None:  # a new chat: a timestamp id, made unique if two start in the same second
            thread_id = base = datetime.now().strftime("%Y%m%d-%H%M%S")
            n = 1
            while (THREADS_ROOT / f"{thread_id}.json").exists():
                n += 1
                thread_id = f"{base}-{n}"
        self.id = thread_id
        super().__init__(THREADS_ROOT / f"{self.id}.json")
        self.folder = THREADS_ROOT / self.id
        if not self.path.exists():
            _write(self.path, {"id": self.id, "created": _now(), "updated": _now(),
                               "status": "new", "requests": 0, "messages": [], **facts})

    def new_request(self) -> int:
        n = self.data().get("requests", 0) + 1
        self.set(requests=n, status="running")
        return n

    def agents(self) -> list[AgentRecord]:
        files = sorted(self.folder.glob("*.json"), key=lambda p: (len(p.stem), p.stem)) if self.folder.exists() else []
        return [AgentRecord(p) for p in files]

    def agent(self, agent_id: str) -> AgentRecord | None:
        path = self.folder / f"{agent_id}.json"
        return AgentRecord(path) if path.exists() else None

    def new_agent(self, parent: str, title: str, task: str, time_limit=None, round=None) -> AgentRecord:
        record = AgentRecord(self.folder / f"w{len(self.agents()) + 1}.json")  # ids stay unique in the thread
        _write(record.path, {
            "id": record.id, "thread_id": self.id, "parent": parent, "request": self.data().get("requests", 0),
            "round": round, "title": title, "task": task, "time_limit": time_limit, "status": "running",
            "steps": 0, "waiting_on": None, "started": _now(), "updated": _now(), "messages": [],
        })
        return record


def start_thread(**facts) -> Thread:
    global _current
    _current = Thread(**facts)
    return _current


def use_thread(thread: Thread):
    """Make `thread` the current one for this task and everything it starts (agents, tools)."""
    return _CURRENT_THREAD.set(thread)


def current() -> Thread:
    """The thread of the running request (or this session's thread; created on first use, e.g. in tests)."""
    return _CURRENT_THREAD.get() or _current or start_thread()


def list_threads() -> list[Thread]:
    """Every saved chat, most recently updated first."""
    if not THREADS_ROOT.exists():
        return []
    threads = [Thread(p.stem) for p in THREADS_ROOT.glob("*.json")]
    return sorted(threads, key=lambda t: t.data().get("updated", ""), reverse=True)


def title(thread: Thread, limit: int = 40) -> str:
    """A chat's title: its first message, shortened."""
    for m in thread.data().get("messages", []):
        if m.get("type") == "human":
            text = " ".join(str(m["data"].get("content", "")).split())
            return text if len(text) <= limit else text[: limit - 1] + "…"
    return "New chat"


# ---- summaries, built from the records in code (no model call) ---------------------------------

UNFINISHED = {"running", "interrupted"}


def _calls_and_results(messages):
    results = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    for m in messages:
        if isinstance(m, AIMessage):
            for call in m.tool_calls:
                yield call, results.get(call["id"])


def files_written(messages) -> list[str]:
    return [call["args"].get("path", "?") for call, result in _calls_and_results(messages)
            if call["name"] in ("create_file", "write_file") and result is not None and result.status != "error"]


def tool_counts(messages) -> dict[str, int]:
    counts: dict[str, int] = {}
    for call, _ in _calls_and_results(messages):
        counts[call["name"]] = counts.get(call["name"], 0) + 1
    return counts


def pending_calls(messages) -> list[str]:
    """Tool calls the agent asked for that never got a result: what it was in the middle of."""
    return [f"{c['name']}({', '.join(f'{k}={v!r}' for k, v in c['args'].items())})"
            for c, result in _calls_and_results(messages) if result is None]


def _last_text(messages) -> str:
    last = next((m for m in reversed(messages) if isinstance(m, AIMessage) and m.text.strip()), None)
    return last.text.strip() if last else ""


def _one_line(text: str, limit: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def summary_line(record: AgentRecord) -> str:
    d = record.data()
    messages = record.load() or []
    tools = ", ".join(f"{k}×{v}" for k, v in tool_counts(messages).items()) or "no tools"
    files = ", ".join(files_written(messages)) or "none"
    head = (f"{d.get('id')} · request {d.get('request')}" + (f" round {d['round']}" if d.get("round") else "")
            + f" · {d.get('status')} · {d.get('steps', 0)} steps · {tools} · files: {files} · \"{d.get('title')}\"")
    if d.get("status") in UNFINISHED:
        doing = d.get("waiting_on") or ", ".join(pending_calls(messages)) or _one_line(_last_text(messages))
        return f"{head}\n    was doing: {doing or 'just started'}"
    return f"{head}\n    {_one_line(_last_text(messages)) or '(no report)'}"


def summary_full(record: AgentRecord) -> str:
    d = record.data()
    messages = record.load() or []
    lines = [
        f"{d.get('id')}: \"{d.get('title')}\" (parent {d.get('parent')}, request {d.get('request')}"
        + (f", round {d['round']}" if d.get("round") else "") + ")",
        f"status: {d.get('status')} · steps: {d.get('steps', 0)} · time limit: {d.get('time_limit')}s",
        f"task: {d.get('task')}",
        f"tools used: {tool_counts(messages) or 'none'} · files written: {files_written(messages) or 'none'}",
    ]
    if d.get("status") in UNFINISHED:
        lines.append(f"was doing: {d.get('waiting_on') or ', '.join(pending_calls(messages)) or 'between steps'}")
    lines.append("last message:\n" + (_last_text(messages) or "(none)"))
    return "\n".join(lines)


def steps_view(record: AgentRecord, preview: int = 200) -> str:
    """Every tool call with its arguments and a short preview of its result."""
    messages = record.load() or []
    lines = []
    for i, (call, result) in enumerate(_calls_and_results(messages), 1):
        args = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())
        outcome = "(no result: interrupted)" if result is None else _one_line(result.text, preview)
        lines.append(f"{i}. {call['name']}({args})\n   → {outcome}")
    lines.append("last message: " + (_one_line(_last_text(messages), 400) or "(none)"))
    return "\n".join(lines) or "(no steps yet)"


def full_view(record: AgentRecord, page: int = 1, page_chars: int = 6000) -> str:
    """The raw conversation, a page at a time."""
    messages = record.load() or []
    text = "\n\n".join(m.pretty_repr() for m in messages)
    pages = max(1, -(-len(text) // page_chars))
    page = max(1, min(page, pages))
    chunk = text[(page - 1) * page_chars: page * page_chars]
    return f"[page {page} of {pages}]\n{chunk}" + (f"\n[call again with page={page + 1} for more]" if page < pages else "")
