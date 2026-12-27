"""Runs Harness chats in the background for a UI.

A UI script (Streamlit) reruns on every click, but a request can run for minutes. So requests run on one
background asyncio loop; the UI starts them, stops them, answers prompts, and reads state from the
thread store (saved after every step) and the supervisor's live statuses."""

import asyncio
import threading
from dataclasses import dataclass

from langchain.messages import HumanMessage

from harness import interaction, store
from harness.graph import build_graph
from harness.guardrail import ask_loop, ask_permission
from harness.main import keep_interrupted_work
from harness.mcp import load_mcp_tools
from harness.models import load_model
from harness.skills import make_skill_tool
from harness.supervisor import watchdog


@dataclass
class Chat:
    thread: store.Thread
    graph: object
    model_name: str
    mode: str
    context_window: int
    task: asyncio.Task | None = None

    @property
    def config(self):
        return {"configurable": {"thread_id": self.thread.id}}

    @property
    def running(self) -> bool:
        return self.task is not None and not self.task.done()


class Engine:
    def __init__(self):
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True, name="harness-loop").start()
        self.ui = interaction.UIBackend()
        interaction.set_backend(self.ui)  # approvals, loop questions and ask_user become UI prompts
        self.chats: dict[str, Chat] = {}
        mcp_tools = self._call(load_mcp_tools())
        skill_tool = make_skill_tool()
        self.extra_tools = [*mcp_tools, *([skill_tool] if skill_tool else [])]

    def _call(self, coro):
        """Run a coroutine on the background loop and wait for its result."""
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result()

    def _graph(self, model, mode):
        return build_graph(model, approve=ask_permission, extra_tools=self.extra_tools, mode=mode, on_loop=ask_loop)

    def new_chat(self, model_spec: str, mode: str) -> str:
        model, window, name = load_model(model_spec)
        thread = store.Thread(model=name, mode=mode, context_window=window)
        self.chats[thread.id] = Chat(thread, self._graph(model, mode), name, mode, window)
        return thread.id

    def chat(self, thread_id: str) -> Chat:
        """An open chat; reopening a saved one restores its conversation into chat memory."""
        if thread_id not in self.chats:
            thread = store.Thread(thread_id)
            facts = thread.data()
            model, window, name = load_model(facts.get("model") or "ollama:gemma4:12b")
            chat = Chat(thread, self._graph(model, facts.get("mode", "single")), name, facts.get("mode", "single"),
                        facts.get("context_window") or window)
            if messages := thread.load():
                self._call(chat.graph.aupdate_state(chat.config, {"messages": messages}, as_node="agent"))
            self.chats[thread_id] = chat
        return self.chats[thread_id]

    def send(self, thread_id: str, text: str) -> None:
        chat = self.chat(thread_id)
        if chat.running:
            return

        async def start():
            chat.task = asyncio.create_task(self._run(chat, text))

        self._call(start())

    async def _run(self, chat: Chat, text: str) -> None:
        store.use_thread(chat.thread)  # everything this request starts belongs to this chat
        chat.thread.new_request()
        chat.thread.save([*(chat.thread.load() or []), HumanMessage(text)])  # show the message right away
        watch = asyncio.create_task(watchdog())  # recovers stuck workers
        try:
            await chat.graph.ainvoke({"messages": [HumanMessage(text)]}, chat.config)
            chat.thread.set(status="done")
        except asyncio.CancelledError:
            await keep_interrupted_work(chat.graph, chat.config, chat.thread, "Cancelled by the user", "cancelled")
        except Exception as e:
            await keep_interrupted_work(chat.graph, chat.config, chat.thread, f"Failed ({type(e).__name__}: {e})", "failed")
        finally:
            watch.cancel()

    def stop(self, thread_id: str) -> None:
        chat = self.chats.get(thread_id)
        if chat and chat.running:
            self.loop.call_soon_threadsafe(chat.task.cancel)
            self.ui.cancel_thread(thread_id)  # release prompts it was waiting on

    def running(self, thread_id: str) -> bool:
        chat = self.chats.get(thread_id)
        return bool(chat and chat.running)
