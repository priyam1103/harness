"""Where questions to the user go: approvals, the loop question, ask_user.

The terminal backend asks with input() (the default). The UI backend turns each question into a pending
prompt that a front end (the Streamlit app) shows and answers; the agent's thread waits until it does."""

import contextvars
import sys
import termios
import threading
import uuid
from dataclasses import dataclass, field

from harness import store

# Which agent is running in this task ("main", "lead", "w2", ...); set by the supervisor.
CURRENT_AGENT: contextvars.ContextVar[str] = contextvars.ContextVar("current_agent", default="main")

LOOP_CHOICES = {"Continue anyway": "continue", "Try a different approach": "change", "Stop and give me what you have": "stop"}


def describe(call) -> str:
    return f"{call['name']}({', '.join(f'{k}={v!r}' for k, v in call['args'].items())})"


def flush_input() -> None:
    """Drop keys typed while the model was thinking."""
    if sys.stdin.isatty():
        termios.tcflush(sys.stdin, termios.TCIFLUSH)


def _input(prompt: str) -> str | None:
    flush_input()
    try:
        return input(prompt).strip()
    except EOFError:
        return None


class TerminalBackend:
    def approve(self, call, agent: str) -> bool:
        return (_input("  Allow? [y/N] ") or "").lower() in ("y", "yes")

    def loop(self, call, agent: str) -> str:
        print(f"\n? I keep calling {describe(call)} and getting the same result. What should I do?")
        for i, label in enumerate(LOOP_CHOICES, 1):
            print(f"  {i}. {label}")
        answer = _input("  > ")
        return {"1": "continue", "2": "change", "3": "stop"}.get(answer or "", "stop")

    def ask(self, question: str, options: list[str], agent: str) -> str | None:
        print(f"\n? {question}")
        for i, option in enumerate(options, 1):
            print(f"  {i}. {option}")
        return _input("  > ")


@dataclass
class Prompt:
    """A question waiting for an answer in the UI."""
    thread_id: str
    agent: str
    kind: str          # "approval" | "loop" | "question"
    title: str
    detail: str
    options: list[str]
    free_text: bool = False
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    answer: str | None = None
    done: threading.Event = field(default_factory=threading.Event)


class UIBackend:
    def __init__(self):
        self.pending: dict[str, Prompt] = {}
        self.lock = threading.Lock()

    def _wait(self, prompt: Prompt) -> str | None:
        with self.lock:
            self.pending[prompt.id] = prompt
        prompt.done.wait()  # the agent waits here (in a worker thread) until the UI answers
        with self.lock:
            self.pending.pop(prompt.id, None)
        return prompt.answer

    def _thread_id(self) -> str:
        return store.current().id

    def approve(self, call, agent: str) -> bool:
        p = Prompt(self._thread_id(), agent, "approval", f"Allow {call['name']}?", describe(call), ["Allow", "Deny"])
        return self._wait(p) == "Allow"

    def loop(self, call, agent: str) -> str:
        p = Prompt(self._thread_id(), agent, "loop", "This agent keeps repeating itself",
                   f"{describe(call)} keeps returning the same result.", list(LOOP_CHOICES))
        return LOOP_CHOICES.get(self._wait(p) or "", "stop")

    def ask(self, question: str, options: list[str], agent: str) -> str | None:
        return self._wait(Prompt(self._thread_id(), agent, "question", question, "", options, free_text=True))

    def answer(self, prompt_id: str, value: str | None) -> None:
        with self.lock:
            prompt = self.pending.get(prompt_id)
        if prompt and not prompt.done.is_set():
            prompt.answer = value
            prompt.done.set()

    def for_thread(self, thread_id: str, agent: str | None = None) -> list[Prompt]:
        with self.lock:
            prompts = list(self.pending.values())
        return [p for p in prompts if p.thread_id == thread_id and (agent is None or p.agent == agent)]

    def cancel_thread(self, thread_id: str) -> None:
        """A request was stopped: release everything still waiting (approvals become denials)."""
        for p in self.for_thread(thread_id):
            self.answer(p.id, None)


BACKEND = TerminalBackend()


def set_backend(backend) -> None:
    global BACKEND
    BACKEND = backend
