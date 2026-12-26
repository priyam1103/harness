from langchain.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, END, MessagesState, StateGraph

from harness.guardrail import MAX_TURNS
from harness.tools import TOOLS

SYSTEM_PROMPT = (
    "You are Harness, a helpful assistant running in a terminal. Be concise. "
    "Before every tool call, write one short sentence saying what you will do and why."
)


def build_graph(model: BaseChatModel, approve=lambda call: True, max_turns=MAX_TURNS):
    model = model.bind_tools(TOOLS)
    tools = {t.name: t for t in TOOLS}

    def agent(state: MessagesState):
        messages = list(state["messages"])
        start = len(messages)
        turns = 0

        while True:
            turns += 1
            if turns > max_turns:
                messages.append(AIMessage(f"Stopped: reached the {max_turns}-turn limit."))
                break

            response = model.invoke([SystemMessage(SYSTEM_PROMPT), *messages])
            messages.append(response)

            if response.tool_calls:
                if response.text:
                    print(f"\nai> {response.text}", flush=True)
                for call in response.tool_calls:
                    args = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())
                    print(f"\n● {call['name']}({args})", flush=True)
                    if not approve(call):
                        result = "User denied permission for this action."
                    else:
                        try:
                            result = tools[call["name"]].invoke(call["args"])
                        except Exception as e:
                            result = f"Error: {e}"
                    lines = str(result).splitlines() or [""]
                    more = f" (+{len(lines) - 1} lines)" if len(lines) > 1 else ""
                    print(f"  ⎿ {lines[0][:100]}{more}", flush=True)
                    messages.append(ToolMessage(result, tool_call_id=call["id"]))
                continue

            break

        return {"messages": messages[start:]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent)
    builder.add_edge(START, "agent")
    builder.add_edge("agent", END)
    return builder.compile(checkpointer=InMemorySaver())
