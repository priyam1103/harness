from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, END, MessagesState, StateGraph

from harness.guardrail import MAX_TURNS
from harness.lead import LEAD_PROMPT, make_lead_tools
from harness.subagent import make_task_tool
from harness.supervisor import run_supervised
from harness.registry import REGISTRY
import harness.tools  # noqa: F401  (registers the built-in tools)

SYSTEM_PROMPT = (
    "You are Harness, a helpful assistant running in a terminal. Be concise. "
    "Before every tool call, write one short sentence saying what you will do and why. "
    "For a large job with separate parts, use the task tool to hand each part to a subagent. "
    "When the request is ambiguous, use ask_user instead of guessing."
)


def build_graph(model: BaseChatModel, approve=lambda call: True, max_turns=MAX_TURNS, extra_tools=(), mode="single", on_loop=None):
    """single: one agent, with subagents run one at a time via the task tool.
    orchestrate: a lead agent that works itself or delegates to parallel workers, reviews, and answers."""
    for t in extra_tools:  # tools handed in directly (MCP and skill tools register themselves when loaded)
        if REGISTRY.spec(t.name).tool is not t:
            REGISTRY.register_mcp(t) if (t.metadata or {}).get("mcp") else REGISTRY.register(t, replace_existing=True, source="extra")

    def tools_and_prompt():
        """Each agent gets the tools its role allows, from the registry."""
        worker_tools = REGISTRY.for_role("worker")
        if mode == "orchestrate":  # fresh lead tools per request, so its workers and rounds start over
            return REGISTRY.for_role("lead", **make_lead_tools(model, worker_tools, approve)), LEAD_PROMPT
        return REGISTRY.for_role("main", task=make_task_tool(model, worker_tools, approve)), SYSTEM_PROMPT

    async def agent(state: MessagesState):
        # Supervised like workers: checkpoints and recovery, so a failure doesn't drop the whole turn.
        history = state["messages"]
        agent_tools, prompt = tools_and_prompt()
        transcript = await run_supervised(
            model, history, agent_tools, prompt, approve, max_turns, "lead" if mode == "orchestrate" else "main",
            None, on_loop=on_loop, show_label=False,
        )
        return {"messages": transcript[len(history):]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent)
    builder.add_edge(START, "agent")
    builder.add_edge("agent", END)
    return builder.compile(checkpointer=InMemorySaver())
