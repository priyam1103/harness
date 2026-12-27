from langchain.messages import HumanMessage
from langchain.tools import tool

from harness import store
from harness.supervisor import DEFAULT_TIME_LIMIT, clamp_time_limit, run_supervised
from harness.guardrail import SUBAGENT_MAX_TURNS
from harness.registry import REGISTRY

SUBAGENT_PROMPT = (
    "You are a Harness subagent. Do only the job you are given, using your tools. "
    "Before every tool call, write one short sentence saying what you will do and why. "
    "Be efficient: when you need several searches or file reads, request them together in one reply, "
    "and use at most 2 rounds of tool calls. "
    "When finished, reply with a short report of what you did and found."
)


def make_task_tool(model, tools, approve):
    @tool(response_format="content_and_artifact")
    async def task(description: str, prompt: str, time_limit_s: int = DEFAULT_TIME_LIMIT):
        """Hand a self-contained job to a subagent with its own fresh context.
        Use for large jobs with separate parts. description: 3-5 word label.
        prompt: complete instructions; the subagent sees nothing else.
        time_limit_s: seconds the job should take (30-600), e.g. 60 for a quick lookup, 240 for research."""
        first = HumanMessage(prompt)
        record = store.current().new_agent(parent="main", title=description, task=prompt,
                                           time_limit=clamp_time_limit(time_limit_s))
        transcript = await run_supervised(
            model, [first], tools, SUBAGENT_PROMPT, approve, SUBAGENT_MAX_TURNS,
            f"{record.id} {description}", time_limit_s, record=record,
        )
        return transcript[-1].text, transcript

    return task


# Built per request (it needs the model), so only its rules are registered here.
REGISTRY.register("task", needs_approval=False, timeout=None, waits=True, roles=frozenset({"main"}))
