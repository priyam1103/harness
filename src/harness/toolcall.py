"""Running one tool call safely: rate limits, timeouts, retries, and clear errors for the model."""

import asyncio
import random
import re
import time

from langchain.messages import ToolMessage

from harness import guardrail
from harness.registry import REGISTRY

BACKOFF_BASE = 1.0  # seconds before the 1st retry; doubles each time, plus a little randomness


def safe_to_retry(name: str) -> bool:
    """Is repeating this tool harmless? From its registry entry; an unknown tool is not."""
    return REGISTRY.spec(name).read_only


class RateLimiter:
    """One for all agents: per-group pauses (after a 429) and a cap on simultaneous calls."""

    def __init__(self):
        self.paused_until: dict[str, float] = {}
        self.slots: dict[str, asyncio.Semaphore] = {}

    def wait_time(self, group) -> float:
        return max(0.0, self.paused_until.get(group, 0) - time.monotonic()) if group else 0.0

    def pause(self, group, seconds: float) -> None:
        if group:
            until = time.monotonic() + seconds
            self.paused_until[group] = max(self.paused_until.get(group, 0), until)

    def slot(self, group):
        if not group:
            return _NoLimit()
        if group not in self.slots:
            cap = guardrail.GROUP_CONCURRENCY.get(group, guardrail.DEFAULT_GROUP_CONCURRENCY)
            self.slots[group] = asyncio.Semaphore(cap)
        return self.slots[group]


class _NoLimit:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


LIMITER = RateLimiter()


def classify(error: BaseException) -> tuple[str, float | None]:
    """'rate_limit', 'temporary' or 'permanent', plus a wait time if the error mentions one."""
    text = f"{type(error).__name__} {error}".lower()
    wait = re.search(r"(?:retry[- ]?after|try again in|retry in)\D{0,12}(\d+(?:\.\d+)?)", text)
    retry_after = float(wait.group(1)) if wait else None
    if "429" in text or "rate limit" in text or "ratelimit" in text or "too many requests" in text:
        return "rate_limit", retry_after
    if isinstance(error, (ConnectionError, TimeoutError)) or any(
        w in text for w in ("timeout", "timed out", "connection", "temporarily", " 500", " 502", " 503", " 504")
    ):
        return "temporary", retry_after
    return "permanent", None


def tool_timeout(name: str, deadline: float | None) -> float | None:
    limit = REGISTRY.spec(name).timeout
    if limit is None:  # waits on you or on other agents, which have their own limits
        return None
    if deadline:  # never longer than the agent has left
        limit = min(limit, max(deadline - time.monotonic(), 1.0))
    return limit


def describe(call) -> str:
    args = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())
    return f"{call['name']}({args})"


async def call_tool(tool, call, deadline: float | None = None, pad: str = "") -> ToolMessage:
    """Run a tool call with rate limits, a timeout and safe retries. Always returns a ToolMessage."""
    spec = REGISTRY.spec(call["name"])
    name, safe, group = call["name"], spec.read_only, spec.rate_group
    failures: list[str] = []

    def error(text: str) -> ToolMessage:
        return ToolMessage(f"Error: {text}", tool_call_id=call["id"], status="error")

    for attempt in range(1, guardrail.TOOL_MAX_ATTEMPTS + 1):
        wait = LIMITER.wait_time(group)
        if wait:
            room = (deadline - time.monotonic()) if deadline else guardrail.MAX_RATE_WAIT
            if wait > room:
                return error(f"{name} is rate-limited for about {wait:.0f}s more (service: {group}). "
                             "Continue with other work, or finish with what you have.")
            print(f"{pad}  ⏳ {name} waiting {wait:.0f}s (rate limit: {group})", flush=True)
            await asyncio.sleep(wait * random.uniform(1.0, 1.1))  # spread out when a pause ends

        timeout = tool_timeout(name, deadline)
        async with LIMITER.slot(group):
            try:
                run = tool.ainvoke({**call, "type": "tool_call"})
                msg = await (asyncio.wait_for(run, timeout) if timeout else run)
                if failures:
                    note = f"\n\n[succeeded on attempt {attempt}, after: {', '.join(failures)}]"
                    msg.content = msg.content + note if isinstance(msg.content, str) else [*msg.content, {"type": "text", "text": note}]
                return msg
            except TimeoutError as e:
                kind, retry_after = ("temporary", None) if not str(e) else classify(e)
                problem = f"timed out after {timeout:.0f}s" if not str(e) else f"{type(e).__name__}: {e}"
                timed_out = not str(e)
            except Exception as e:  # wrong arguments, missing file, network trouble, ...
                kind, retry_after = classify(e)
                problem, timed_out = f"{type(e).__name__}: {e}", False

        if kind == "rate_limit":
            LIMITER.pause(group, retry_after or BACKOFF_BASE * 2 ** attempt)
        if kind == "permanent":  # retrying won't help: tell the model now
            return error(f"{describe(call)} failed: {problem}")
        if not safe:  # may change things: never repeat it automatically
            if timed_out:
                return error(f"{describe(call)} {problem}. It may or may not have happened. Check first "
                             "(for example with read_file or list_files); ask the user if you can't check.")
            return error(f"{describe(call)} failed with a temporary problem ({problem}). It wasn't retried "
                         "automatically because it may change things; check whether it happened before retrying.")
        failures.append(problem)
        if attempt == guardrail.TOOL_MAX_ATTEMPTS:
            break
        if kind == "rate_limit":
            continue  # the pause just set is waited out at the top of the next attempt
        delay = BACKOFF_BASE * 2 ** (attempt - 1) * random.uniform(1.0, 1.25)  # jitter: workers don't retry in sync
        if deadline and time.monotonic() + delay > deadline:
            break
        print(f"{pad}  ⚠ {name} {problem}; retrying in {delay:.1f}s (attempt {attempt + 1}/{guardrail.TOOL_MAX_ATTEMPTS})", flush=True)
        await asyncio.sleep(delay)

    return error(f"{describe(call)} failed after {len(failures)} attempt(s) ({'; '.join(failures)}). "
                 "Try a different approach or continue without it.")
