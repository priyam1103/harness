import asyncio

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage

from harness.agent import run_agent
from harness.graph import build_graph
from harness.tools import TOOLS


def invoke(graph, *args):
    return asyncio.run(graph.ainvoke(*args))


class FakeModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def test_history_is_kept_in_state():
    graph = build_graph(FakeModel(responses=[AIMessage("hi"), AIMessage("again")]))
    config = {"configurable": {"thread_id": "t"}}

    invoke(graph, {"messages": [HumanMessage("hello")]}, config)
    result = invoke(graph, {"messages": [HumanMessage("second")]}, config)

    assert [m.content for m in result["messages"]] == ["hello", "hi", "second", "again"]


def test_threads_are_separate():
    graph = build_graph(FakeModel(responses=[AIMessage("a"), AIMessage("b")]))

    invoke(graph, {"messages": [HumanMessage("one")]}, {"configurable": {"thread_id": "x"}})
    result = invoke(graph, {"messages": [HumanMessage("two")]}, {"configurable": {"thread_id": "y"}})

    assert [m.content for m in result["messages"]] == ["two", "b"]


def test_tool_loop(tmp_path):
    f = tmp_path / "a.txt"
    call = {"name": "create_file", "args": {"path": str(f), "content": "hey"}, "id": "1"}
    graph = build_graph(FakeModel(responses=[AIMessage("", tool_calls=[call]), AIMessage("done")]))

    result = invoke(graph, {"messages": [HumanMessage("make it")]}, {"configurable": {"thread_id": "t"}})

    assert f.read_text() == "hey"
    assert result["messages"][-1].content == "done"


def test_denied_tool_is_not_run(tmp_path):
    f = tmp_path / "a.txt"
    call = {"name": "create_file", "args": {"path": str(f)}, "id": "1"}
    model = FakeModel(responses=[AIMessage("", tool_calls=[call]), AIMessage("ok")])
    graph = build_graph(model, approve=lambda call: False)

    result = invoke(graph, {"messages": [HumanMessage("make it")]}, {"configurable": {"thread_id": "t"}})

    assert not f.exists()
    assert "denied" in result["messages"][2].content


def test_max_turns_stops_loop(tmp_path):
    call = {"name": "list_files", "args": {"path": str(tmp_path)}, "id": "1"}
    model = FakeModel(responses=[AIMessage("", tool_calls=[call])])  # always asks for a tool
    graph = build_graph(model, max_turns=3)

    result = invoke(graph, {"messages": [HumanMessage("go")]}, {"configurable": {"thread_id": "t"}})

    assert result["messages"][-1].content == "Stopped: reached the 3-turn limit."


def test_subagent_reports_back(tmp_path):
    task = {"name": "task", "args": {"description": "sub job", "prompt": "do it"}, "id": "t1"}
    model = FakeModel(responses=[AIMessage("", tool_calls=[task]), AIMessage("sub done"), AIMessage("all done")])
    graph = build_graph(model)

    result = invoke(graph, {"messages": [HumanMessage("big job")]}, {"configurable": {"thread_id": "t"}})

    assert [m.content for m in result["messages"]] == ["big job", "", "sub done", "all done"]
    tool_msg = result["messages"][2]
    assert [m.content for m in tool_msg.artifact] == ["do it", "sub done"]


def test_subagent_turn_limit(tmp_path, monkeypatch):
    monkeypatch.setattr("harness.subagent.SUBAGENT_MAX_TURNS", 2)
    task = {"name": "task", "args": {"description": "loop", "prompt": "go"}, "id": "t1"}
    ls = {"name": "list_files", "args": {"path": str(tmp_path)}, "id": "l1"}
    model = FakeModel(responses=[
        AIMessage("", tool_calls=[task]),
        AIMessage("", tool_calls=[ls]),
        AIMessage("", tool_calls=[ls]),
        AIMessage("found two files"),       # the final report forced at the limit
        AIMessage("done"),
    ])
    graph = build_graph(model)

    result = invoke(graph, {"messages": [HumanMessage("go")]}, {"configurable": {"thread_id": "t"}})

    assert result["messages"][2].content == "[turn limit reached] found two files"
    assert result["messages"][-1].content == "done"


def test_ask_user_returns_picked_option(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda prompt="": "2")
    ask = {"name": "ask_user", "args": {"question": "Which?", "options": ["Italian", "Indian"]}, "id": "a1"}
    graph = build_graph(FakeModel(responses=[AIMessage("", tool_calls=[ask]), AIMessage("Indian it is")]))

    result = invoke(graph, {"messages": [HumanMessage("food")]}, {"configurable": {"thread_id": "t"}})

    assert result["messages"][2].content == "Indian"
    assert result["messages"][-1].content == "Indian it is"


def test_ask_user_accepts_numbered_dict(monkeypatch):
    from harness.tools import ask_user
    monkeypatch.setattr("builtins.input", lambda prompt="": "1")
    assert ask_user.invoke({"question": "Which?", "options": {"1": "Thai", "2": "Greek"}}) == "Thai"


def test_skills_index_and_load(tmp_path):
    from harness.skills import make_skill_tool
    (tmp_path / "greet").mkdir()
    (tmp_path / "greet" / "SKILL.md").write_text("---\nname: greet\ndescription: Say hello nicely.\n---\nAlways wave.")

    load_skill = make_skill_tool(str(tmp_path))

    assert "- greet: Say hello nicely." in load_skill.description
    assert "Always wave." not in load_skill.description  # body only sent on load
    assert load_skill.invoke({"name": "greet"}).startswith("Always wave.")
    assert "No skill named" in load_skill.invoke({"name": "nope"})


def test_no_skills_dir_means_no_tool(tmp_path):
    from harness.skills import make_skill_tool
    assert make_skill_tool(str(tmp_path / "missing")) is None


def test_load_model_picks_provider(monkeypatch):
    from harness import models
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    monkeypatch.setattr(models, "openrouter_context", lambda name: 1234)

    m, _, _ = models.load_model("gemma4:12b")                   # no prefix -> Ollama
    assert type(m).__name__ == "ChatOllama" and m.model == "gemma4:12b"
    m, _, _ = models.load_model("ollama:llama3.2:1b")
    assert type(m).__name__ == "ChatOllama" and m.model == "llama3.2:1b"
    m, window, _ = models.load_model("openrouter:qwen/qwen3-coder:free")
    assert type(m.primary).__name__ == "ChatOpenRouter" and window == 1234
    assert type(m.fallback).__name__ == "ChatOllama"


def test_openrouter_falls_back_to_ollama(monkeypatch):
    from harness import models
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)    # no key -> can't start
    monkeypatch.setattr(models, "openrouter_context", lambda name: 1234)

    m, window, name = models.load_model("openrouter:qwen/qwen3-coder:free")

    assert type(m).__name__ == "ChatOllama" and name == models.FALLBACK


def test_fallback_model_used_when_primary_call_fails():
    from harness.models import FallbackModel

    class Broken(FakeModel):
        async def ainvoke(self, *a, **k):
            raise RuntimeError("rate limited")

    m = FallbackModel(Broken(responses=[AIMessage("x")]), FakeModel(responses=[AIMessage("local")]))
    assert asyncio.run(m.bind_tools([]).ainvoke([HumanMessage("hi")])).content == "local"


def test_session_cost_includes_subagents():
    from langchain_core.messages import ToolMessage
    from harness.main import session_cost
    sub = AIMessage("sub", response_metadata={"cost": 0.002})
    msgs = [
        AIMessage("a", response_metadata={"cost": 0.001}),
        ToolMessage("r", tool_call_id="1", artifact=[HumanMessage("p"), sub]),
        AIMessage("local"),                                   # Ollama: no cost
    ]
    assert abs(session_cost(msgs) - 0.003) < 1e-9


class OrchModel:
    """Fake model for the orchestrator: fixed plan, every other call takes 0.2s."""

    def __init__(self, plan):
        self.plan = plan

    def with_structured_output(self, schema, **kwargs):
        plan = self.plan

        class Structured:
            async def ainvoke(self, messages):
                return {"raw": AIMessage(""), "parsed": plan, "parsing_error": None}

        return Structured()

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        await asyncio.sleep(0.2)
        return AIMessage(f"done: {messages[-1].text[:30]}")


def test_orchestrator_runs_workers_in_parallel_and_synthesizes():
    import time
    from harness.orchestrator import Plan, Subtask
    plan = Plan(subtasks=[Subtask(title="part a", prompt="do a"), Subtask(title="part b", prompt="do b")])
    graph = build_graph(OrchModel(plan), mode="orchestrate")

    started = time.perf_counter()
    result = invoke(graph, {"messages": [HumanMessage("big job")]}, {"configurable": {"thread_id": "t"}})
    elapsed = time.perf_counter() - started

    msgs = result["messages"]
    assert [m.type for m in msgs] == ["human", "ai", "tool", "tool", "ai"]
    assert sorted(m.text for m in msgs[2:4]) == ["done: do a", "done: do b"]
    assert msgs[2].artifact[0].text in ("do a", "do b")          # worker transcript kept for the log
    assert msgs[-1].text.startswith("done: Worker reports")
    assert elapsed < 0.55  # 2 workers (0.2s each) + synthesis (0.2s): ~0.4s in parallel, ~0.6s in a row


def test_orchestrator_answers_directly_without_subtasks():
    from harness.orchestrator import Plan
    graph = build_graph(OrchModel(Plan(subtasks=[])), mode="orchestrate")

    result = invoke(graph, {"messages": [HumanMessage("hi")]}, {"configurable": {"thread_id": "t"}})

    assert [m.type for m in result["messages"]] == ["human", "ai"]



def test_turn_limit_keeps_work_as_final_report(tmp_path):
    call = {"name": "list_files", "args": {"path": str(tmp_path)}, "id": "1"}
    model = FakeModel(responses=[AIMessage("", tool_calls=[call]), AIMessage("", tool_calls=[call]), AIMessage("summary so far")])
    graph = build_graph(model, max_turns=2)

    result = invoke(graph, {"messages": [HumanMessage("go")]}, {"configurable": {"thread_id": "t"}})

    assert result["messages"][-1].content == "[turn limit reached] summary so far"


def test_loopguard_notes_escalates_and_resets():
    from harness.loopguard import LoopGuard
    g, call = LoopGuard(), {"name": "web_search", "args": {"query": "x"}}
    assert g.record(call, "same") is None                     # 1st: no note
    assert "2nd time" in g.record(call, "same")               # 2nd repeat
    assert "you will be stopped" in g.record(call, "same")    # 3rd: final warning
    assert g.should_escalate(call)                            # 4th would escalate
    assert g.record(call, "new result") is None               # a new result resets the count
    assert not g.should_escalate(call)


def test_worker_loop_is_stopped_with_a_report(tmp_path):
    call = {"name": "list_files", "args": {"path": str(tmp_path)}, "id": "1"}
    model = FakeModel(responses=[AIMessage("", tool_calls=[call])] * 4 + [AIMessage("what I found")])
    new = asyncio.run(run_agent(model, [HumanMessage("go")], TOOLS, "", lambda c: True, 10))

    tool_msgs = [m for m in new if m.type == "tool"]
    assert "Note from Harness" not in tool_msgs[0].text
    assert "2nd time" in tool_msgs[1].text and "3rd time" in tool_msgs[2].text
    assert tool_msgs[3].text == "Not run: stopped because of a loop."
    assert new[-1].content == "[loop detected] what I found"


def test_main_agent_loop_asks_user_and_changes_approach(tmp_path):
    call = {"name": "list_files", "args": {"path": str(tmp_path)}, "id": "1"}
    model = FakeModel(responses=[AIMessage("", tool_calls=[call])] * 4 + [AIMessage("ok, done differently")])
    asked = []
    new = asyncio.run(run_agent(model, [HumanMessage("go")], TOOLS, "", lambda c: True, 10,
                                on_loop=lambda c: asked.append(c["name"]) or "change"))

    assert asked == ["list_files"]
    assert "try a different approach" in [m for m in new if m.type == "tool"][3].text
    assert new[-1].content == "ok, done differently"


def test_invalid_json_tool_call_gets_an_error_and_a_retry():
    from langchain_core.messages.tool import invalid_tool_call
    bad = AIMessage("", invalid_tool_calls=[invalid_tool_call(name="read_file", args='{"path": "a.txt"', id=None, error="bad")])
    new = asyncio.run(run_agent(FakeModel(responses=[bad, AIMessage("fixed")]), [HumanMessage("go")], TOOLS, "", lambda c: True, 5))

    tool = new[1]
    assert tool.type == "tool" and tool.status == "error"
    assert "aren't valid JSON" in tool.text
    assert tool.tool_call_id == new[0].tool_calls[0]["id"]           # stored as a normal call, so the pair matches
    assert new[-1].content == "fixed"                                # the turn didn't silently end


def test_unknown_tool_lists_available_tools():
    call = {"name": "delete_everything", "args": {}, "id": "1"}
    new = asyncio.run(run_agent(FakeModel(responses=[AIMessage("", tool_calls=[call]), AIMessage("ok")]),
                                [HumanMessage("go")], TOOLS, "", lambda c: True, 5))

    assert new[1].status == "error"
    assert "no tool named 'delete_everything'" in new[1].text and "read_file" in new[1].text


def test_wrong_arguments_are_marked_as_error():
    call = {"name": "read_file", "args": {"file": "a.txt"}, "id": "1"}
    new = asyncio.run(run_agent(FakeModel(responses=[AIMessage("", tool_calls=[call]), AIMessage("ok")]),
                                [HumanMessage("go")], TOOLS, "", lambda c: True, 5))

    assert new[1].status == "error" and "Field required" in new[1].text


class FlakyModel(FakeModel):
    """Fails on chosen call numbers, otherwise behaves like FakeModel."""
    fail_on: set = set()
    calls: int = 0

    async def ainvoke(self, *a, **k):
        self.calls += 1
        if self.calls in self.fail_on:
            raise RuntimeError("provider down")
        return await super().ainvoke(*a, **k)


def test_failed_worker_recovers_from_its_checkpoint(tmp_path):
    from harness.supervisor import run_supervised
    call = {"name": "list_files", "args": {"path": str(tmp_path)}, "id": "1"}
    model = FlakyModel(responses=[AIMessage("", tool_calls=[call]), AIMessage("done")], fail_on={2})

    transcript = asyncio.run(run_supervised(model, [HumanMessage("go")], TOOLS, "", lambda c: True, 8, "w", 60))

    types = [m.type for m in transcript]
    assert types == ["human", "ai", "tool", "ai"]       # the list_files result from before the failure was kept
    assert transcript[-1].content == "done"
    assert model.calls == 3                             # 1 ok, 1 failed, 1 after recovery (not restarted from scratch)


def test_worker_fails_cleanly_after_max_recoveries():
    from harness.supervisor import MAX_RECOVERIES, run_supervised
    model = FlakyModel(responses=[AIMessage("x")], fail_on=set(range(1, 10)))

    transcript = asyncio.run(run_supervised(model, [HumanMessage("go")], TOOLS, "", lambda c: True, 8, "w", 60))

    assert transcript[-1].content.startswith("[worker failed] RuntimeError: provider down")
    assert model.calls == MAX_RECOVERIES + 1


def test_time_limit_asks_for_final_report():
    import time
    model = FakeModel(responses=[AIMessage("report of what I found")])
    new = asyncio.run(run_agent(model, [HumanMessage("go")], TOOLS, "", lambda c: True, 8, deadline=time.monotonic() - 1))

    assert new[-1].content == "[time limit reached] report of what I found"


def test_interrupted_tool_calls_get_answered_on_recovery():
    from harness.supervisor import answer_interrupted_calls
    ai = AIMessage("", tool_calls=[{"name": "web_search", "args": {"query": "x"}, "id": "a"},
                                   {"name": "write_file", "args": {"path": "p", "content": "c"}, "id": "b"}])
    fixed = answer_interrupted_calls([HumanMessage("go"), ai])

    assert "Call it again" in fixed[2].text and fixed[2].tool_call_id == "a"            # read-only: safe to redo
    assert "may or may not have happened" in fixed[3].text and fixed[3].tool_call_id == "b"


def test_watchdog_cancels_stuck_agents_but_not_ones_waiting_for_you():
    from harness import supervisor

    async def scenario():
        stuck = supervisor.Status("stuck", 60, 8)
        waiting = supervisor.Status("waiting", 60, 8, waiting=True)
        for s in (stuck, waiting):
            s.task = asyncio.create_task(asyncio.sleep(10))
            s.last_progress -= supervisor.STALL_AFTER + 1
            supervisor.ACTIVE[id(s)] = s
        try:
            cancelled = supervisor.check_stalls()
            await asyncio.sleep(0)
            return cancelled, stuck, waiting
        finally:
            for s in (stuck, waiting):
                s.task.cancel()
                supervisor.ACTIVE.pop(id(s), None)

    cancelled, stuck, waiting = asyncio.run(scenario())
    assert cancelled == [stuck] and stuck.stalled and not waiting.stalled


def test_time_limit_is_clamped():
    from harness.supervisor import clamp_time_limit
    assert (clamp_time_limit(5), clamp_time_limit(9999), clamp_time_limit("abc"), clamp_time_limit(90)) == (30, 600, 120, 90)
