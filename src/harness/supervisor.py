"""Keeps agents alive: saving after every step (to the thread store), recovery, time limits, a watchdog."""

import asyncio
import time
from dataclasses import dataclass, field

from langchain.messages import AIMessage, ToolMessage

from harness import interaction, store
from harness.agent import run_agent
from harness.registry import REGISTRY

MAX_RECOVERIES = 2       # restarts from the last checkpoint before a worker counts as failed
DEFAULT_TIME_LIMIT = 120  # seconds, when the planner or main agent doesn't say
MIN_TIME_LIMIT, MAX_TIME_LIMIT = 30, 600
HARD_LIMIT_GRACE = 60    # seconds past the time limit before a stuck step is cancelled
WATCH_EVERY = 30         # seconds between watchdog checks
STALL_AFTER = 90         # seconds without a new step (and not waiting on you) counts as stuck


def clamp_time_limit(seconds) -> int:
    try:
        return max(MIN_TIME_LIMIT, min(MAX_TIME_LIMIT, int(seconds)))
    except (TypeError, ValueError):
        return DEFAULT_TIME_LIMIT


def answer_interrupted_calls(messages):
    """Tool calls that never got a result (the agent failed mid-step) get an explanation instead."""
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    last = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    for call in (last.tool_calls if last else []):
        if call["id"] not in answered:
            spec = REGISTRY.spec(call["name"])
            if spec.waits and call["name"] != "ask_user":  # delegate / revise / task / resume_agent
                text = ("Interrupted: the workers were stopped before reporting. Use list_agents and read_agent "
                        "to see what they did, and resume_agent to continue them.")
            elif spec.read_only:
                text = "This call was interrupted before it finished. Call it again if you still need it."
            else:
                text = "This call was interrupted: it may or may not have happened. Check before retrying it."
            messages.append(ToolMessage(text, tool_call_id=call["id"], status="error"))
    return messages


@dataclass
class Status:
    """What the watchdog sees about one running agent."""
    label: str
    time_limit: int | None
    max_turns: int
    started: float = field(default_factory=time.monotonic)
    last_progress: float = field(default_factory=time.monotonic)
    step: int = 0
    waiting: bool = False   # waiting for your answer (or on its workers): never counts as stuck
    waiting_on: str | None = None  # what it's waiting for, shown by the watchdog and saved if interrupted
    stalled: bool = False   # set by the watchdog when it cancels the agent
    task: asyncio.Task | None = None
    tool: str | None = None  # the tool running right now, if any
    tool_started: float = 0.0
    agent: str = ""          # "main", "lead", "w2", ... (for the UI)
    thread_id: str = ""


ACTIVE: dict[int, Status] = {}  # every supervised agent currently running


def live_status(thread_id: str, agent: str) -> Status | None:
    """What a running agent is doing right now (for the UI), or None if it isn't running."""
    return next((s for s in list(ACTIVE.values()) if s.thread_id == thread_id and s.agent == agent), None)


def final_status(message) -> str:
    """How an agent's run ended, from the tag its last message carries."""
    text = message.text if isinstance(message, AIMessage) else ""
    for tag, status in (("[time limit reached]", "time limit"), ("[turn limit reached]", "turn limit"),
                        ("[loop detected]", "loop stopped"), ("[worker failed]", "failed"), ("[agent failed]", "failed")):
        if text.startswith(tag):
            return status
    return "done"


async def run_supervised(model, first_messages, tools, system_prompt, approve, max_turns, label, time_limit,
                         on_loop=None, show_label=True, record=None):
    """Run an agent, saving it to its record after every step, with up to MAX_RECOVERIES restarts.
    Returns its full transcript. record: where it's saved (the thread for the main agent, a subagent file
    for workers; a new subagent file if not given). time_limit=None means no limit (the main agent)."""
    time_limit = clamp_time_limit(time_limit) if time_limit is not None else None
    if record is None:
        task = first_messages[-1].text if first_messages else ""
        record = store.current().new_agent(parent="main", title=label, task=task, time_limit=time_limit)
    record.set(status="running", waiting_on=None, **({"time_limit": time_limit} if time_limit else {}))
    checkpoint = record
    finished = False
    status = Status(label, time_limit, max_turns)
    # so prompts know which agent is asking (inherited by the agent's task and its worker threads)
    status.agent = record.id if isinstance(record, store.AgentRecord) else label
    status.thread_id = store.current().id
    agent_token = interaction.CURRENT_AGENT.set(status.agent)
    ACTIVE[id(status)] = status
    deadline = status.started + time_limit if time_limit else None
    pad = f"  ↳ [{label}] " if show_label else ""
    try:
        for attempt in range(MAX_RECOVERIES + 1):
            saved = checkpoint.load() if attempt else None  # recoveries continue from what was saved
            messages = answer_interrupted_calls(saved) if saved else list(first_messages)
            status.stalled, status.last_progress = False, time.monotonic()
            status.task = asyncio.create_task(run_agent(
                model, messages, tools, system_prompt, approve, max_turns, label=label if show_label else "",
                on_loop=on_loop, deadline=deadline, checkpoint=checkpoint, status=status,
            ))
            # hard limit: the time limit plus grace, for a step stuck where the soft check can't run
            hard = max(deadline - time.monotonic(), 0) + HARD_LIMIT_GRACE if deadline else None
            try:
                new = await asyncio.wait_for(status.task, hard)
                finished = True
                record.set(status=final_status(new[-1] if new else None), waiting_on=None)
                return [*messages, *new]
            except asyncio.CancelledError:
                if not status.stalled:
                    raise  # cancelled from outside (e.g. Ctrl+C): not ours to recover
                reason = f"no progress for {STALL_AFTER}s"
            except TimeoutError:
                reason = f"still running {HARD_LIMIT_GRACE}s past its {time_limit}s time limit"
            except Exception as e:  # e.g. both the model and its fallback failed
                reason = f"{type(e).__name__}: {e}"
            if attempt < MAX_RECOVERIES:
                step = len(checkpoint.load() or [])
                print(f"\n{pad}⚠ failed ({reason}); recovering from its checkpoint "
                      f"({step} messages saved), attempt {attempt + 1}/{MAX_RECOVERIES}", flush=True)
            else:
                print(f"\n{pad}✗ failed ({reason}) after {MAX_RECOVERIES} recoveries", flush=True)
        transcript = checkpoint.load() or list(first_messages)
        who = "worker" if show_label else "agent"
        finished = True
        record.set(status="failed", waiting_on=None)
        return [*answer_interrupted_calls(transcript), AIMessage(f"[{who} failed] {reason}. Its partial work is above.")]
    finally:
        if not finished:  # cancelled from outside (e.g. Ctrl+C): remember where it stopped
            record.set(status="interrupted", waiting_on=status.waiting_on)
        ACTIVE.pop(id(status), None)
        interaction.CURRENT_AGENT.reset(agent_token)


def check_stalls(now: float | None = None) -> list[Status]:
    """Cancel every agent with no progress for STALL_AFTER seconds that isn't waiting on you."""
    now = now or time.monotonic()
    stuck = [s for s in ACTIVE.values()
             if not s.waiting and s.task and not s.task.done() and now - s.last_progress > STALL_AFTER]
    for s in stuck:
        s.stalled = True
        s.task.cancel()
    return stuck


def status_line(now: float | None = None) -> str:
    now = now or time.monotonic()
    parts = []
    for s in ACTIVE.values():
        limit = f"/{s.time_limit}s" if s.time_limit else ""
        part = f"{s.label}: step {s.step}/{s.max_turns} · {now - s.started:.0f}s{limit}"
        if s.tool:
            part += f" · running {s.tool} {now - s.tool_started:.0f}s"
        if s.waiting and s.waiting_on == "workers":
            part += " (waiting on workers)"
        elif s.waiting:
            part += f" ⚠ waiting for your answer: {s.waiting_on or 'a prompt above'}"
        elif now - s.last_progress > WATCH_EVERY:
            part += f" (no progress for {now - s.last_progress:.0f}s)"
        parts.append(part)
    return " · ".join(parts)


async def watchdog() -> None:
    """Every WATCH_EVERY seconds: print what each agent is doing and recover stuck ones."""
    started = time.monotonic()
    while True:
        await asyncio.sleep(WATCH_EVERY)
        if ACTIVE:
            print(f"\n⏱ {time.monotonic() - started:.0f}s · {status_line()}", flush=True)
            for s in check_stalls():
                print(f"⏱ {s.label}: stuck, cancelling so it can recover", flush=True)
