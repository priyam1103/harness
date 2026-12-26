import uuid

from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, END, MessagesState, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from harness.supervisor import DEFAULT_TIME_LIMIT, clamp_time_limit, run_supervised
from harness.guardrail import MAX_WORKERS, SUBAGENT_MAX_TURNS
from harness.subagent import SUBAGENT_PROMPT

PLANNER_PROMPT = (
    "You are the orchestrator of Harness. Read the conversation and plan how to handle the user's "
    f"latest message with up to {MAX_WORKERS} workers that run in parallel. Each worker has tools "
    "(files, web search, skills) but sees only the prompt you write, so make each prompt complete. "
    "Only split into several workers when the parts are truly independent; never add a worker that "
    "combines the others' results, that happens after. For a simple job use one worker. For plain "
    "chat that needs no tools (greetings, quick questions), return no subtasks. "
    "Keep each worker's prompt as narrow as the user's request: don't add topics, examples or angles "
    "the user didn't ask for. Say exactly what output you want back (for example, '3 bullets'), and "
    "tell the worker to use at most 2 web searches."
)
SYNTH_PROMPT = (
    "You are Harness, a helpful assistant running in a terminal. Be concise. Answer the user's latest "
    "message. If worker reports are given, combine them into one answer; don't mention the workers."
)


class Subtask(BaseModel):
    title: str = Field(description="3-5 word label")
    prompt: str = Field(description="complete instructions for the worker")
    time_limit_s: int = Field(
        default=DEFAULT_TIME_LIMIT,
        description="seconds this job should take, 30-600: about 60 for a quick lookup, 240 for multi-step research",
    )


class Plan(BaseModel):
    subtasks: list[Subtask] = Field(description=f"0 to {MAX_WORKERS} independent subtasks")


def plain_history(messages):
    """The conversation without tool traffic: user messages and final answers only."""
    return [m for m in messages if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and not m.tool_calls)]


class Orchestrator:
    """Plan → workers in parallel → synthesize. The model decides the plan; the code runs it."""

    def __init__(self, model, tools, approve, max_workers=MAX_WORKERS):
        self.model, self.tools, self.approve, self.max_workers = model, tools, approve, max_workers

    async def plan(self, state: MessagesState):
        history = plain_history(state["messages"])
        result = await self.model.with_structured_output(Plan, include_raw=True).ainvoke(
            [SystemMessage(PLANNER_PROMPT), *history]
        )
        raw, plan = result["raw"], result["parsed"]
        if plan is None:  # model returned something unparseable: one worker gets the whole request
            plan = Plan(subtasks=[Subtask(title="whole request", prompt=history[-1].text)])
        subtasks = plan.subtasks[: self.max_workers]
        print(f"\n● plan: {len(subtasks)} worker(s)"
              + "".join(f"\n  - {s.title} ({clamp_time_limit(s.time_limit_s)}s)" for s in subtasks), flush=True)
        # Recorded as task calls, so history, logs, tokens and cost treat workers like subagents.
        calls = [
            {"name": "task", "args": {"description": s.title, "prompt": s.prompt,
                                      "time_limit_s": clamp_time_limit(s.time_limit_s)}, "id": f"w-{uuid.uuid4().hex[:8]}"}
            for s in subtasks
        ]
        msg = AIMessage(
            f"Plan: {len(subtasks)} worker(s).",
            tool_calls=calls,
            usage_metadata=raw.usage_metadata,
            response_metadata=raw.response_metadata,
        )
        return {"messages": [msg] if calls else []}

    def fan_out(self, state: MessagesState):
        last = state["messages"][-1]
        if not (isinstance(last, AIMessage) and last.tool_calls):
            return "synthesize"
        return [Send("worker", {"call": c}) for c in last.tool_calls]

    async def worker(self, state: dict):
        call = state["call"]
        first = HumanMessage(call["args"]["prompt"])
        transcript = await run_supervised(
            self.model, [first], self.tools, SUBAGENT_PROMPT, self.approve, SUBAGENT_MAX_TURNS,
            call["args"]["description"], call["args"].get("time_limit_s", DEFAULT_TIME_LIMIT),
        )
        report = ToolMessage(transcript[-1].text, tool_call_id=call["id"], name="task", artifact=transcript)
        return {"messages": [report]}

    async def synthesize(self, state: MessagesState):
        messages = state["messages"]
        reports = []
        for m in reversed(messages):  # this turn's worker reports
            if isinstance(m, HumanMessage):
                break
            if isinstance(m, ToolMessage):
                reports.insert(0, m.text)
        extra = [HumanMessage("Worker reports:\n\n" + "\n\n---\n\n".join(reports))] if reports else []
        answer = await self.model.ainvoke([SystemMessage(SYNTH_PROMPT), *plain_history(messages), *extra])
        return {"messages": [answer]}

    def build_graph(self):
        builder = StateGraph(MessagesState)
        builder.add_node("plan", self.plan)
        builder.add_node("worker", self.worker)
        builder.add_node("synthesize", self.synthesize)
        builder.add_edge(START, "plan")
        builder.add_conditional_edges("plan", self.fan_out, ["worker", "synthesize"])
        builder.add_edge("worker", "synthesize")
        builder.add_edge("synthesize", END)
        return builder.compile(checkpointer=InMemorySaver())
