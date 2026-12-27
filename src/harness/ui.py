"""Harness in the browser: a chat app with every chat's agents in a tree.

Run it with:  harness-ui   (or: streamlit run src/harness/ui.py)

- Sidebar: New chat, then every chat as a tree with its agents listed underneath, each with a live status.
- Click a chat to open the main thread; click an agent to open that agent's own window.
- Approvals and questions appear as cards in the agent's window and in the chat's window: answer in either.
- A collapsible usage panel: context, tokens, cost, cache hits, tokens per request.
"""

import os
import subprocess
import sys
from pathlib import Path

# Streamlit puts this script's folder (src/harness) first on the import path, so libraries doing
# `import mcp` would find Harness's own mcp.py. Take it off the path before importing anything else.
_HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if p and Path(p).resolve() != _HERE]

import httpx  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from langchain.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402

from harness import store  # noqa: E402
from harness.engine import Engine  # noqa: E402
from harness.supervisor import live_status  # noqa: E402

st.set_page_config(page_title="Harness", page_icon=":material/hub:", layout="wide")

STATUS_ICON = {
    "running": ":material/progress_activity:", "done": ":material/check_circle:",
    "interrupted": ":material/pause_circle:", "failed": ":material/error:", "cancelled": ":material/pause_circle:",
    "time limit": ":material/timer_off:", "turn limit": ":material/timer_off:",
    "loop stopped": ":material/sync_problem:", "new": ":material/chat_bubble:",
}
NEEDS_YOU = ":material/front_hand:"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, [class*="css"], .stMarkdown, .stButton button, input, textarea { font-family: 'Inter', system-ui, sans-serif; }
code, pre, .mono { font-family: 'JetBrains Mono', ui-monospace, monospace !important; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent; height: 0; }
.block-container { padding-top: 1.6rem; padding-bottom: 6rem; max-width: 980px; }
section[data-testid="stSidebar"] { width: 300px !important; border-right: 1px solid rgba(49,51,63,0.08); }
section[data-testid="stSidebar"] .block-container { padding-top: 1rem; }
section[data-testid="stSidebar"] .stButton button { justify-content: flex-start; text-align: left; width: 100%;
  border-radius: 8px; padding: 0.28rem 0.6rem; min-height: 0; font-size: 0.86rem; }
section[data-testid="stSidebar"] .stButton button p { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.hx-brand { display: flex; align-items: center; gap: 10px; margin: 0 0 14px; }
.hx-logo { width: 30px; height: 30px; border-radius: 9px; background: linear-gradient(135deg,#6E56CF,#2F80ED);
  display: flex; align-items: center; justify-content: center; color: white; font-weight: 600; font-size: 15px; }
.hx-brand-name { font-weight: 600; font-size: 1.05rem; letter-spacing: -0.01em; }
.hx-brand-sub { font-size: 0.75rem; opacity: 0.6; margin-top: -2px; }
.hx-section { font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.06em; opacity: 0.55; margin: 14px 0 4px 4px; }
.hx-title { font-size: 1.45rem; font-weight: 600; letter-spacing: -0.02em; margin: 0; }
.hx-meta { font-size: 0.82rem; opacity: 0.65; margin: 2px 0 12px; }
.hx-crumb { font-size: 0.82rem; opacity: 0.6; margin-bottom: 2px; }
.hx-task { border-left: 3px solid #6E56CF; padding: 8px 12px; background: rgba(110,86,207,0.06); border-radius: 0 8px 8px 0;
  font-size: 0.9rem; margin: 6px 0 14px; }
.hx-task b { display: block; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; opacity: 0.6; margin-bottom: 2px; font-weight: 500; }
.hx-live { font-size: 0.82rem; opacity: 0.75; }
.hx-empty { text-align: center; margin-top: 16vh; }
.hx-empty h2 { font-weight: 600; letter-spacing: -0.02em; }
.hx-empty p { opacity: 0.65; }
div[data-testid="stExpander"] details { border-radius: 10px; }
div[data-testid="stExpander"] summary p { font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; }
div[data-testid="stChatMessage"] { padding: 0.6rem 0.2rem; }
</style>
"""


# ---- engine, models ------------------------------------------------------------------------------

@st.cache_resource
def get_engine() -> Engine:
    load_dotenv()
    return Engine()


@st.cache_data(ttl=60)
def ollama_models() -> list[str]:
    try:
        out = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=5).stdout.splitlines()[1:]
        return [f"ollama:{line.split()[0]}" for line in out if line.strip()]
    except Exception:
        return []


@st.cache_data(ttl=3600)
def openrouter_models() -> dict[str, str]:
    """Every OpenRouter model that supports tool calling (Harness needs it), newest first: spec -> label."""
    try:
        data = httpx.get("https://openrouter.ai/api/v1/models", timeout=15).json()["data"]
    except Exception:
        return {}
    models = [m for m in data if "tools" in (m.get("supported_parameters") or [])]
    models.sort(key=lambda m: m.get("created", 0), reverse=True)
    labels = {}
    for m in models:
        price = float((m.get("pricing") or {}).get("prompt") or 0) * 1_000_000
        cost = "free" if price == 0 else f"${price:.2f}/M in"
        ctx = m.get("context_length") or 0
        labels[f"openrouter:{m['id']}"] = f"{m.get('name', m['id'])}  ·  {cost}  ·  {ctx // 1000:,}k context"
    return labels


# ---- usage ---------------------------------------------------------------------------------------

def _ai(messages):
    return [m for m in messages if isinstance(m, AIMessage) and m.usage_metadata]


def usage(thread: store.Thread) -> dict:
    """Context, tokens, cost, cache hits and tokens per request, from the thread and its subagents."""
    main = thread.load() or []
    agents = [(a.data().get("request", 0), a.load() or []) for a in thread.agents()]
    every = _ai(main) + [m for _, msgs in agents for m in _ai(msgs)]
    tokens = sum(m.usage_metadata["total_tokens"] for m in every)
    inputs = sum(m.usage_metadata["input_tokens"] for m in every)
    cached = sum((m.usage_metadata.get("input_token_details") or {}).get("cache_read", 0) for m in every)
    cost = sum(m.response_metadata.get("cost", 0.0) for m in every)
    window = thread.data().get("context_window") or 0
    last = _ai(main)[-1].usage_metadata["total_tokens"] if _ai(main) else 0
    per_request, request = {}, 0
    for m in main:
        if isinstance(m, HumanMessage):
            request += 1
        elif isinstance(m, AIMessage) and m.usage_metadata:
            per_request[request] = per_request.get(request, 0) + m.usage_metadata["total_tokens"]
    for req, msgs in agents:
        per_request[req] = per_request.get(req, 0) + sum(m.usage_metadata["total_tokens"] for m in _ai(msgs))
    return {"context": last / window if window else 0, "context_tokens": last, "window": window,
            "tokens": tokens, "cost": cost, "cache": cached / inputs if inputs else 0, "per_request": per_request}


def usage_panel(thread: store.Thread) -> None:
    u = usage(thread)
    with st.expander("Usage", icon=":material/monitoring:"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Context", f"{u['context']:.0%}", help=f"{u['context_tokens']:,} of {u['window']:,} tokens")
        c2.metric("Tokens", f"{u['tokens']:,}")
        c3.metric("Cost", f"${u['cost']:.4f}")
        c4.metric("Cache hit", f"{u['cache']:.0%}")
        if u["per_request"]:
            df = pd.DataFrame({"request": [f"#{k}" for k in u["per_request"]], "tokens": list(u["per_request"].values())})
            st.bar_chart(df, x="request", y="tokens", height=180, color="#6E56CF")


# ---- prompts (approvals and questions) -----------------------------------------------------------

def prompt_cards(engine: Engine, thread_id: str, agent: str | None = None) -> None:
    for p in engine.ui.for_thread(thread_id, agent):
        with st.container(border=True):
            who = "the lead" if p.agent == "lead" else ("the main agent" if p.agent == "main" else p.agent)
            st.markdown(f"**{p.title}** &nbsp; :gray[asked by {who}]")
            if p.detail:
                st.code(p.detail, language=None, wrap_lines=True)
            cols = st.columns(len(p.options) + (1 if p.kind == "approval" else 0) or 1)
            for i, option in enumerate(p.options):
                primary = option in ("Allow", "Continue anyway")
                if cols[i].button(option, key=f"{p.id}-{agent}-{i}", type="primary" if primary else "secondary",
                                  use_container_width=True):
                    engine.ui.answer(p.id, option)
                    st.rerun()
            if p.free_text:
                with st.form(f"form-{p.id}-{agent}", clear_on_submit=True, border=False):
                    text = st.text_input("Your answer", placeholder="Type your own answer", label_visibility="collapsed")
                    if st.form_submit_button("Send answer") and text.strip():
                        engine.ui.answer(p.id, text.strip())
                        st.rerun()


# ---- messages ------------------------------------------------------------------------------------

def short_args(args: dict, limit: int = 70) -> str:
    text = ", ".join(f"{k}={v!r}" for k, v in args.items() if k != "tasks") or ""
    if "tasks" in args:
        text = f"{len(args['tasks'])} worker(s)" + (f", {text}" if text else "")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def render_tool(call, result, thread_id: str) -> None:
    icon = ":material/hourglass_top:" if result is None else (
        ":material/error:" if result.status == "error" else ":material/check:")
    with st.expander(f"{call['name']}({short_args(call['args'])})", icon=icon):
        if call["name"] == "delegate":
            for task in call["args"].get("tasks", []):
                st.markdown(f"- **{task.get('title')}** — {task.get('prompt', '')[:160]}")
        elif call["args"]:
            st.json(call["args"], expanded=False)
        if result is None:
            st.caption("Running…")
        else:
            text = result.text
            if call["name"] in ("delegate", "revise", "resume_agent", "task", "read_agent", "list_agents"):
                st.markdown(text[:6000] + ("\n\n…" if len(text) > 6000 else ""))
            else:
                st.code(text[:4000] + ("\n…" if len(text) > 4000 else ""), language=None, wrap_lines=True)


def render_messages(messages, thread_id: str, skip_first_human: bool = False, parent_label: str = "you") -> None:
    results = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    turn = []  # the assistant's messages since the last human message, shown as one bubble

    def flush():
        if not turn:
            return
        with st.chat_message("assistant", avatar=":material/smart_toy:"):
            for m in turn:
                text = m.text.strip()
                if text.startswith("[") and ("Cancelled" in text[:40] or "Failed" in text[:40]
                                             or "limit reached" in text[:30] or "loop detected" in text[:20]):
                    st.warning(text, icon=":material/info:")
                elif text:
                    st.markdown(text)
                for call in m.tool_calls:
                    render_tool(call, results.get(call["id"]), thread_id)
        turn.clear()

    first = True
    for m in messages:
        if isinstance(m, HumanMessage):
            flush()
            if skip_first_human and first:
                first = False
                continue
            first = False
            role, avatar = ("user", ":material/person:") if parent_label == "you" else ("user", ":material/supervisor_account:")
            with st.chat_message(role, avatar=avatar):
                if parent_label != "you":
                    st.caption(f"From {parent_label}")
                st.markdown(m.text)
        elif isinstance(m, AIMessage):
            turn.append(m)
    flush()


def live_line(thread_id: str, agent: str) -> None:
    s = live_status(thread_id, agent)
    if not s:
        return
    import time
    now = time.monotonic()
    bits = [f"step {s.step}/{s.max_turns}", f"{now - s.started:.0f}s" + (f" of {s.time_limit}s" if s.time_limit else "")]
    if s.tool:
        bits.append(f"running `{s.tool}` for {now - s.tool_started:.0f}s")
    if s.waiting and s.waiting_on == "workers":
        bits.append("waiting on its workers")
    elif s.waiting:
        bits.append(f"waiting for you: {s.waiting_on}")
    st.markdown(f"<div class='hx-live'>● {' · '.join(bits)}</div>", unsafe_allow_html=True)


# ---- windows -------------------------------------------------------------------------------------

def chat_window(engine: Engine, thread: store.Thread) -> None:
    d = thread.data()
    running = engine.running(thread.id)
    title_col, stop_col = st.columns([0.82, 0.18])
    with title_col:
        st.markdown(f"<p class='hx-title'>{store.title(thread, 70)}</p>", unsafe_allow_html=True)
        mode = "lead mode" if d.get("mode") == "orchestrate" else "single mode"
        st.markdown(f"<p class='hx-meta'>{d.get('model', '')} · {mode} · {len(thread.agents())} agent(s)</p>",
                    unsafe_allow_html=True)
    with stop_col:
        if running and st.button("Stop", icon=":material/stop_circle:", use_container_width=True):
            engine.stop(thread.id)
            st.rerun()
    usage_panel(thread)
    render_messages(thread.load() or [], thread.id)
    if running:
        with st.chat_message("assistant", avatar=":material/smart_toy:"):
            st.markdown(":gray[Working…]")
            live_line(thread.id, "lead" if d.get("mode") == "orchestrate" else "main")
    prompt_cards(engine, thread.id)


def agent_window(engine: Engine, thread: store.Thread, agent_id: str) -> None:
    record = thread.agent(agent_id)
    if record is None:
        st.info("This agent no longer exists.")
        return
    d = record.data()
    st.markdown(f"<div class='hx-crumb'>{store.title(thread, 50)} ›</div>", unsafe_allow_html=True)
    head, back = st.columns([0.8, 0.2])
    head.markdown(f"<p class='hx-title'>{agent_id} · {d.get('title', '')}</p>", unsafe_allow_html=True)
    if back.button("Open chat", icon=":material/arrow_back:", use_container_width=True):
        st.session_state.sel = {"thread": thread.id, "agent": None}
        st.rerun()
    status = shown_status(d.get("status"), live_status(thread.id, agent_id) is not None)
    meta = [f"status: {status}", f"parent: {d.get('parent')}", f"request {d.get('request')}"]
    if d.get("round"):
        meta.append(f"round {d['round']}")
    meta.append(f"{d.get('steps', 0)} steps")
    if d.get("time_limit"):
        meta.append(f"time limit {d['time_limit']}s")
    st.markdown(f"<p class='hx-meta'>{' · '.join(meta)}</p>", unsafe_allow_html=True)
    live_line(thread.id, agent_id)
    messages = record.load() or []
    tokens = sum(m.usage_metadata["total_tokens"] for m in _ai(messages))
    cost = sum(m.response_metadata.get("cost", 0.0) for m in _ai(messages))
    c1, c2, c3 = st.columns(3)
    c1.metric("Steps", d.get("steps", 0))
    c2.metric("Tokens", f"{tokens:,}")
    c3.metric("Cost", f"${cost:.4f}")
    st.markdown(f"<div class='hx-task'><b>Task from {d.get('parent')}</b>{d.get('task', '')}</div>", unsafe_allow_html=True)
    render_messages(messages, thread.id, skip_first_human=True, parent_label=d.get("parent", "lead"))
    prompt_cards(engine, thread.id, agent_id)


def empty_state() -> None:
    st.markdown("""<div class='hx-empty'><h2>What should Harness work on?</h2>
    <p>Start a new chat from the sidebar. Its agents appear underneath it as they work.</p></div>""",
                unsafe_allow_html=True)


def shown_status(saved: str | None, live: bool) -> str:
    """A saved "running" that nothing is running anymore (Harness was restarted) is really interrupted."""
    if live:
        return "running"
    return "interrupted" if saved == "running" else (saved or "new")


# ---- sidebar -------------------------------------------------------------------------------------

@st.dialog("New chat")
def new_chat_dialog(engine: Engine) -> None:
    default = os.environ.get("HARNESS_MODEL", "ollama:gemma4:12b")
    hosted = openrouter_models()
    local = {spec: f"{spec.split(':', 1)[1]}  ·  local (Ollama)" for spec in ollama_models()}
    labels = {**local, **hosted}
    options = list(dict.fromkeys([default, *local, *hosted, "Custom…"]))
    choice = st.selectbox("Model", options, format_func=lambda spec: labels.get(spec, spec),
                          help=f"{len(hosted)} OpenRouter models with tool calling, newest first; type to search.")
    if choice == "Custom…":
        choice = st.text_input("Model id", placeholder="openrouter:deepseek/deepseek-v4.1-flash-1214")
    mode = st.segmented_control("Mode", ["Single agent", "Lead with workers"], default="Single agent")
    st.caption("Lead mode can hand parts of a job to workers that run in parallel.")
    if st.button("Start chat", type="primary", use_container_width=True, disabled=not choice):
        with st.spinner("Loading the model…"):
            thread_id = engine.new_chat(choice, "orchestrate" if mode == "Lead with workers" else "single")
        st.session_state.sel = {"thread": thread_id, "agent": None}
        st.rerun()


def sidebar(engine: Engine) -> None:
    with st.sidebar:
        st.markdown("""<div class='hx-brand'><div class='hx-logo'>H</div><div>
            <div class='hx-brand-name'>Harness</div><div class='hx-brand-sub'>agent harness</div></div></div>""",
                    unsafe_allow_html=True)
        if st.button("New chat", icon=":material/add:", type="primary", use_container_width=True):
            new_chat_dialog(engine)
        st.markdown("<div class='hx-section'>Chats</div>", unsafe_allow_html=True)
        sel = st.session_state.sel
        threads = store.list_threads()
        if not threads:
            st.caption("No chats yet.")
        for thread in threads:
            asking = {p.agent for p in engine.ui.for_thread(thread.id)}
            status = shown_status(thread.data().get("status"), engine.running(thread.id))
            icon = NEEDS_YOU if asking else STATUS_ICON.get(status, ":material/chat_bubble:")
            selected = sel.get("thread") == thread.id and not sel.get("agent")
            if st.button(store.title(thread, 34), key=f"t-{thread.id}", icon=icon,
                         type="secondary" if selected else "tertiary", use_container_width=True):
                st.session_state.sel = {"thread": thread.id, "agent": None}
                st.rerun()
            for agent in thread.agents():
                a = agent.data()
                status = shown_status(a.get("status"), live_status(thread.id, agent.id) is not None)
                icon = NEEDS_YOU if agent.id in asking else STATUS_ICON.get(status, ":material/smart_toy:")
                pad, col = st.columns([0.09, 0.91])
                selected = sel.get("thread") == thread.id and sel.get("agent") == agent.id
                if col.button(f"{agent.id} · {a.get('title', '')}", key=f"a-{thread.id}-{agent.id}", icon=icon,
                              type="secondary" if selected else "tertiary", use_container_width=True):
                    st.session_state.sel = {"thread": thread.id, "agent": agent.id}
                    st.rerun()


# ---- page ----------------------------------------------------------------------------------------

def signature(engine: Engine) -> tuple:
    """What the sidebar shows; when it changes, the whole page reruns so the tree updates."""
    return tuple((t.id, t.data().get("status"), engine.running(t.id), len(engine.ui.for_thread(t.id)),
                  tuple((a.id, a.data().get("status")) for a in t.agents())) for t in store.list_threads())


@st.fragment(run_every=1.5)
def main_view(engine: Engine) -> None:
    sel = st.session_state.sel
    if not sel.get("thread"):
        empty_state()
        return
    thread = store.Thread(sel["thread"])
    engine.chat(thread.id)  # reopen a saved chat if needed
    if sel.get("agent"):
        agent_window(engine, thread, sel["agent"])
    else:
        chat_window(engine, thread)
    sig = signature(engine)  # the sidebar changed since the last full run: rerun the page to update it
    if st.session_state.get("sig") != sig:
        st.session_state.sig = sig
        st.rerun(scope="app")


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    engine = get_engine()
    st.session_state.setdefault("sel", {"thread": None, "agent": None})
    st.session_state.sig = signature(engine)  # full runs record it, so only timed refreshes trigger reruns
    sidebar(engine)
    main_view(engine)
    sel = st.session_state.sel
    if sel.get("thread"):
        busy = engine.running(sel["thread"])
        placeholder = "Harness is working… (Stop to interrupt)" if busy else (
            "Message the chat" if sel.get("agent") else "Ask Harness anything")
        if text := st.chat_input(placeholder, disabled=busy):
            engine.send(sel["thread"], text)
            st.session_state.sel = {"thread": sel["thread"], "agent": None}
            st.rerun()


main()
