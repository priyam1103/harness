from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage

from harness.graph import build_graph


class FakeModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def test_history_is_kept_in_state():
    graph = build_graph(FakeModel(responses=[AIMessage("hi"), AIMessage("again")]))
    config = {"configurable": {"thread_id": "t"}}

    graph.invoke({"messages": [HumanMessage("hello")]}, config)
    result = graph.invoke({"messages": [HumanMessage("second")]}, config)

    assert [m.content for m in result["messages"]] == ["hello", "hi", "second", "again"]


def test_threads_are_separate():
    graph = build_graph(FakeModel(responses=[AIMessage("a"), AIMessage("b")]))

    graph.invoke({"messages": [HumanMessage("one")]}, {"configurable": {"thread_id": "x"}})
    result = graph.invoke({"messages": [HumanMessage("two")]}, {"configurable": {"thread_id": "y"}})

    assert [m.content for m in result["messages"]] == ["two", "b"]


def test_tool_loop(tmp_path):
    f = tmp_path / "a.txt"
    call = {"name": "create_file", "args": {"path": str(f), "content": "hey"}, "id": "1"}
    graph = build_graph(FakeModel(responses=[AIMessage("", tool_calls=[call]), AIMessage("done")]))

    result = graph.invoke({"messages": [HumanMessage("make it")]}, {"configurable": {"thread_id": "t"}})

    assert f.read_text() == "hey"
    assert result["messages"][-1].content == "done"


def test_denied_tool_is_not_run(tmp_path):
    f = tmp_path / "a.txt"
    call = {"name": "create_file", "args": {"path": str(f)}, "id": "1"}
    model = FakeModel(responses=[AIMessage("", tool_calls=[call]), AIMessage("ok")])
    graph = build_graph(model, approve=lambda call: False)

    result = graph.invoke({"messages": [HumanMessage("make it")]}, {"configurable": {"thread_id": "t"}})

    assert not f.exists()
    assert "denied" in result["messages"][2].content


def test_max_turns_stops_loop(tmp_path):
    call = {"name": "list_files", "args": {"path": str(tmp_path)}, "id": "1"}
    model = FakeModel(responses=[AIMessage("", tool_calls=[call])])  # always asks for a tool
    graph = build_graph(model, max_turns=3)

    result = graph.invoke({"messages": [HumanMessage("go")]}, {"configurable": {"thread_id": "t"}})

    assert result["messages"][-1].content == "Stopped: reached the 3-turn limit."
