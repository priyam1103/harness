from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, END, MessagesState, StateGraph

from harness.agent import run_agent
from harness.guardrail import MAX_TURNS
from harness.orchestrator import Orchestrator
from harness.subagent import make_task_tool
from harness.tools import TOOLS, ask_user

SYSTEM_PROMPT = (
    "You are Harness, a helpful assistant running in a terminal. Be concise. "
    "Before every tool call, write one short sentence saying what you will do and why. "
    "For a large job with separate parts, use the task tool to hand each part to a subagent. "
    "When the request is ambiguous, use ask_user instead of guessing."
)


def build_graph(model: BaseChatModel, approve=lambda call: True, max_turns=MAX_TURNS, extra_tools=(), mode="single", on_loop=None):
    tools = [*TOOLS, *extra_tools]
    if mode == "orchestrate":
        return Orchestrator(model, tools, approve).build_graph()
    main_tools = [*tools, make_task_tool(model, tools, approve), ask_user]

    async def agent(state: MessagesState):
        new = await run_agent(model, state["messages"], main_tools, SYSTEM_PROMPT, approve, max_turns, on_loop=on_loop)
        return {"messages": new}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent)
    builder.add_edge(START, "agent")
    builder.add_edge("agent", END)
    return builder.compile(checkpointer=InMemorySaver())
