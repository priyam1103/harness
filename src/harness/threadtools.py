"""Tools for the main agent / lead to look into this chat's subagents, and continue unfinished ones.

They're only given to the agent once the chat has at least one subagent (see graph.py)."""

from langchain.messages import HumanMessage
from langchain.tools import tool

from harness import store
from harness.guardrail import SUBAGENT_MAX_TURNS
from harness.registry import REGISTRY
from harness.subagent import SUBAGENT_PROMPT
from harness.supervisor import DEFAULT_TIME_LIMIT, answer_interrupted_calls, run_supervised


def make_thread_tools(model, worker_tools, approve):
    @tool
    def list_agents() -> str:
        """List this chat's subagents: id, request, status, steps, tools used, files written, and a one-line
        summary (or what an unfinished one was doing). Cheap: check this first."""
        agents = store.current().agents()
        return "\n".join(store.summary_line(a) for a in agents) or "This chat has no subagents."

    @tool
    def read_agent(agent_id: str, detail: str = "summary", page: int = 1) -> str:
        """Look at one subagent. detail: "summary" (task, status, files, its last message),
        "steps" (every tool call it made with a short preview of each result), or
        "full" (its whole conversation, one page at a time; use page=2, 3, ... for more)."""
        record = store.current().agent(agent_id)
        if record is None:
            ids = ", ".join(r.id for r in store.current().agents()) or "none"
            return f"No subagent {agent_id!r}. Subagents in this chat: {ids}."
        if detail == "steps":
            return store.steps_view(record)
        if detail == "full":
            return store.full_view(record, page)
        return store.summary_full(record)

    @tool(response_format="content_and_artifact")
    async def resume_agent(agent_id: str, note: str = "Continue where you left off and finish your task.",
                           time_limit_s: int = DEFAULT_TIME_LIMIT):
        """Continue a subagent from where it stopped (it keeps everything it already did), with an optional
        note for it, and get its updated report. Use for unfinished (interrupted) subagents."""
        record = store.current().agent(agent_id)
        if record is None:
            ids = ", ".join(r.id for r in store.current().agents()) or "none"
            return f"No subagent {agent_id!r}. Subagents in this chat: {ids}.", []
        title = record.data().get("title", "")
        print(f"\n● resume {agent_id} {title}", flush=True)
        messages = [*answer_interrupted_calls(record.load() or []), HumanMessage(note)]
        transcript = await run_supervised(
            model, messages, worker_tools, SUBAGENT_PROMPT, approve, SUBAGENT_MAX_TURNS,
            f"{agent_id} {title}", time_limit_s, record=record,
        )
        new = transcript[len(messages) - 1:]
        return f"### [{agent_id}] {title}\n{transcript[-1].text}", [HumanMessage(f"--- resumed {agent_id}: {title} ---"), *new]

    return {"list_agents": list_agents, "read_agent": read_agent, "resume_agent": resume_agent}


# Built per request, only when the chat has subagents, so only their rules are registered here.
_MANAGERS = frozenset({"main", "lead"})
REGISTRY.register("list_agents", read_only=True, needs_approval=False, timeout=10, roles=_MANAGERS)
REGISTRY.register("read_agent", read_only=True, needs_approval=False, timeout=10, roles=_MANAGERS)
REGISTRY.register("resume_agent", needs_approval=False, timeout=None, waits=True, roles=_MANAGERS)
