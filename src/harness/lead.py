"""Lead mode: one lead agent that works itself or delegates to parallel workers, reviews, and answers."""

import asyncio

from langchain.messages import HumanMessage
from langchain.tools import tool
from pydantic import BaseModel, Field

from harness.guardrail import MAX_REVIEW_ROUNDS, MAX_WORKERS, SUBAGENT_MAX_TURNS
from harness import store
from harness.registry import REGISTRY
from harness.subagent import SUBAGENT_PROMPT
from harness.supervisor import DEFAULT_TIME_LIMIT, answer_interrupted_calls, clamp_time_limit, run_supervised

LEAD_PROMPT = (
    "You are the lead of Harness, running in a terminal. Be concise. "
    "You can do work yourself with your tools, or hand jobs to workers who run in parallel. "
    "Do small or single-step jobs yourself. Delegate when a request has independent parts or is big "
    "(for example researching several topics): put all the parts in one delegate call so they run together. "
    "Each worker sees only the prompt you write, so make it complete, and say exactly what you want back. "
    "When reports come back, review them: if one failed or is weak, use revise with specific feedback, "
    "or delegate it again differently. You have at most "
    f"{MAX_REVIEW_ROUNDS} rounds of delegate/revise per request. Then write the final answer yourself, "
    "combining the reports; don't mention the workers. "
    "Before every tool call, write one short sentence saying what you will do and why. "
    "When the request is ambiguous, use ask_user instead of guessing."
)


class WorkerTask(BaseModel):
    title: str = Field(description="3-5 word label")
    prompt: str = Field(description="complete instructions; the worker sees nothing else")
    time_limit_s: int = Field(default=DEFAULT_TIME_LIMIT, description="seconds for this job, 30-600")


def make_lead_tools(model, worker_tools, approve):
    """delegate and revise, for one request: they share its round count. Workers live in the thread store."""
    rounds = 0

    def use_round() -> str | None:
        nonlocal rounds
        if rounds >= MAX_REVIEW_ROUNDS:
            return (f"Review limit reached ({MAX_REVIEW_ROUNDS} rounds). Don't delegate or revise again: "
                    "finish the job yourself or write your final answer from what you have.")
        rounds += 1
        return None

    async def run_worker(record, messages, time_limit):
        title = record.data().get("title", "")
        transcript = await run_supervised(
            model, messages, worker_tools, SUBAGENT_PROMPT, approve, SUBAGENT_MAX_TURNS,
            f"{record.id} {title}", time_limit, record=record,
        )
        new = transcript[len(messages) - 1:]  # the instruction that started this run, plus its work
        marker = HumanMessage(f"--- worker {record.id}: {title} ---")  # labels the session log
        return f"### [{record.id}] {title}\n{transcript[-1].text}", [marker, *new]

    @tool(response_format="content_and_artifact")
    async def delegate(tasks: list[WorkerTask]):
        """Hand jobs to workers who all run at the same time, then get every report back.
        Use one call with all the independent parts. Each report is labelled with its worker id."""
        if refusal := use_round():
            return refusal, []
        tasks = tasks[:MAX_WORKERS]
        thread = store.current()
        records = [thread.new_agent(parent="lead", title=t.title, task=t.prompt,
                                    time_limit=clamp_time_limit(t.time_limit_s), round=rounds) for t in tasks]
        print(f"\n● round {rounds}: {len(tasks)} worker(s)"
              + "".join(f"\n  - {r.id} {t.title} ({clamp_time_limit(t.time_limit_s)}s)" for r, t in zip(records, tasks)), flush=True)
        results = await asyncio.gather(*[
            run_worker(r, [HumanMessage(t.prompt)], t.time_limit_s) for r, t in zip(records, tasks)
        ])
        return "\n\n".join(r[0] for r in results), [m for r in results for m in r[1]]

    @tool(response_format="content_and_artifact")
    async def revise(worker_id: str, feedback: str, time_limit_s: int = DEFAULT_TIME_LIMIT):
        """Send one worker back with feedback. It continues its own work (keeping what it already found)
        and returns an updated report. worker_id is the label from its report, like w2."""
        record = store.current().agent(worker_id)
        if record is None:
            ids = ", ".join(r.id for r in store.current().agents()) or "none"
            return f"No worker {worker_id!r}. Workers in this chat: {ids}.", []
        if refusal := use_round():
            return refusal, []
        print(f"\n● round {rounds}: revise {worker_id} {record.data().get('title', '')}", flush=True)
        history = answer_interrupted_calls(record.load() or [])
        return await run_worker(record, [*history, HumanMessage(feedback)], time_limit_s)

    return {"delegate": delegate, "revise": revise}


# Built per request (they share that request's round count), so only their rules are registered here.
for _name in ("delegate", "revise"):
    REGISTRY.register(_name, needs_approval=False, timeout=None, waits=True, roles=frozenset({"lead"}))
