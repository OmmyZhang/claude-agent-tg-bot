import asyncio
import json
import logging
import os
from collections import defaultdict
from dataclasses import dataclass, field

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Request

from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient, ResultMessage, SystemMessage
from claude_agent_sdk.types import AssistantMessage, SandboxSettings, ToolUseBlock

load_dotenv()
logging.basicConfig(level=logging.INFO)

TELEGRAM_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
TELEGRAM_API = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}"
ALLOWED_CHAT_ID = int(os.environ["ALLOWED_CHAT_ID"])
BASE_DIR = os.path.dirname(__file__)
AGENTS_DIR = os.path.join(BASE_DIR, "agents")
STATE_FILE = os.path.join(BASE_DIR, "state.json")
TOOLS = ["Read", "Glob", "Grep", "Bash", "Write", "Edit"]

os.makedirs(AGENTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Workspace helpers
# ---------------------------------------------------------------------------

def agent_dir(name: str) -> str:
    if name == "main":
        return BASE_DIR
    return os.path.join(AGENTS_DIR, name)


def init_subagent_workspace(name: str, description: str):
    path = agent_dir(name)
    os.makedirs(path, exist_ok=True)
    claude_md = os.path.join(path, "CLAUDE.md")
    if not os.path.exists(claude_md):
        with open(claude_md, "w") as f:
            f.write(f"# {name}\n\n{description}\n")


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

MODELS = ["sonnet", "opus", "haiku", "local"]
MODEL_LABELS = {"sonnet": "⚡ sonnet", "opus": "🧠 opus", "haiku": "🪶 haiku", "local": "🏠 local"}

LOCAL_MODEL_ENV = {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:8080",
    "ANTHROPIC_AUTH_TOKEN": "apikey",
    "ANTHROPIC_MODEL": "Qwen3.5",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "CLAUDE_CODE_USE_BEDROCK": "0",
}


@dataclass
class Subagent:
    name: str
    description: str
    model: str = "sonnet"


@dataclass
class ChatState:
    current: str = "main"
    sessions: dict[str, str] = field(default_factory=dict)  # agent -> session_id (for restart recovery)
    subagents: list[Subagent] = field(default_factory=list)
    pending: dict = field(default_factory=dict)
    context_tokens: dict[str, int] = field(default_factory=dict)  # agent -> last input_tokens (current context)
    total_tokens: dict[str, int] = field(default_factory=dict)  # agent -> cumulative total tokens
    total_cost: dict[str, float] = field(default_factory=dict)  # agent -> cumulative cost USD


chat_states: defaultdict[int, ChatState] = defaultdict(ChatState)

# Persistent SDK clients: (chat_id, agent) -> ClaudeSDKClient
# Kept alive so the subprocess is reused across messages
active_clients: dict[tuple[int, str], ClaudeSDKClient] = {}


async def save_state():
    data = {}
    for chat_id, state in chat_states.items():
        data[str(chat_id)] = {
            "current": state.current,
            "sessions": state.sessions,
            "subagents": [{"name": s.name, "description": s.description, "model": s.model} for s in state.subagents],
            "context_tokens": state.context_tokens,
            "total_tokens": state.total_tokens,
            "total_cost": state.total_cost,
        }
    await asyncio.to_thread(
        lambda: open(STATE_FILE, "w").write(json.dumps(data, indent=2))
    )


def load_state():
    if not os.path.exists(STATE_FILE):
        return
    with open(STATE_FILE) as f:
        data = json.load(f)
    for chat_id_str, s in data.items():
        chat_states[int(chat_id_str)] = ChatState(
            current=s.get("current", "main"),
            sessions=s.get("sessions", {}),
            subagents=[Subagent(**sa) for sa in s.get("subagents", [])],
            context_tokens=s.get("context_tokens", {}),
            total_tokens=s.get("total_tokens", {}),
            total_cost=s.get("total_cost", {}),
        )


load_state()


# ---------------------------------------------------------------------------
# Telegram helpers
# ---------------------------------------------------------------------------

app = FastAPI()
http = httpx.AsyncClient()


async def tg(method: str, **kwargs):
    resp = await http.post(f"{TELEGRAM_API}/{method}", json=kwargs)
    return resp.json()


async def send(chat_id: int, text: str, reply_markup=None) -> int | None:
    """Send a message and return the message_id of the first chunk."""
    msg_id = None
    for i in range(0, len(text), 4096):
        kwargs: dict = {"chat_id": chat_id, "text": text[i : i + 4096]}
        if reply_markup and i == 0:
            kwargs["reply_markup"] = reply_markup
        resp = await tg("sendMessage", **kwargs)
        if msg_id is None and resp.get("result"):
            msg_id = resp["result"]["message_id"]
    return msg_id


async def edit_msg(chat_id: int, message_id: int, text: str):
    await tg("editMessageText", chat_id=chat_id, message_id=message_id, text=text[:4096])


async def typing(chat_id: int):
    await tg("sendChatAction", chat_id=chat_id, action="typing")


async def typing_loop(chat_id: int, stop: asyncio.Event):
    """Keep sending typing indicator every 4s until stop is set."""
    while not stop.is_set():
        await typing(chat_id)
        try:
            await asyncio.wait_for(asyncio.shield(stop.wait()), timeout=4)
        except asyncio.TimeoutError:
            pass


async def answer_cb(callback_id: str, text: str = ""):
    await tg("answerCallbackQuery", callback_query_id=callback_id, text=text)


def fmt_tool(block: ToolUseBlock) -> str:
    name = block.name
    inp = block.input
    if name == "Read":
        return f"📖 Read {inp.get('file_path', '')}"
    if name == "Write":
        return f"✏️ Write {inp.get('file_path', '')}"
    if name == "Edit":
        return f"✏️ Edit {inp.get('file_path', '')}"
    if name == "Bash":
        cmd = inp.get("command", "")
        if len(cmd) > 60:
            cmd = cmd[:57] + "..."
        return f"💻 $ {cmd}"
    if name == "Glob":
        return f"🔍 Glob {inp.get('pattern', '')}"
    if name == "Grep":
        return f"🔍 Grep {inp.get('pattern', '')}"
    return f"🔧 {name}"


def fmt_tokens(n: int) -> str:
    return f"{n/1000:.1f}k" if n >= 1000 else str(n)


def subagents_keyboard(state: ChatState) -> dict:
    rows = []
    for sa in state.subagents[::-1]:
        label = f"{'▶ ' if sa.name == state.current else ''}{sa.name} [{sa.model}]"
        parts = []
        if sa.name in state.context_tokens:
            parts.append(fmt_tokens(state.context_tokens[sa.name]))
        if sa.name in state.total_tokens:
            parts.append(f"Σ{fmt_tokens(state.total_tokens[sa.name])}")
        if sa.name in state.total_cost:
            parts.append(f"${state.total_cost[sa.name]:.2f}")
        if parts:
            label += f" ({' | '.join(parts)})"
        rows.append([{"text": label, "callback_data": f"sub:{sa.name}"}])
        rows.append([
            *[{"text": m, "callback_data": f"model:{sa.name}:{m}"} for m in MODELS],
            {"text": "🗑", "callback_data": f"del:{sa.name}"},
        ])
    rows.append([{"text": "➕ New subagent", "callback_data": "sub:__new__"}])
    return {"inline_keyboard": rows}


# ---------------------------------------------------------------------------
# Persistent client management
# ---------------------------------------------------------------------------

SUBAGENT_SANDBOX: SandboxSettings = {
    "enabled": True,
    "autoAllowBashIfSandboxed": True,
    "allowUnsandboxedCommands": False,
    "excludedCommands": ["git", "docker", "uv", "npm", "python", "python3", "node"],
}


def make_options(agent: str, state: ChatState) -> ClaudeAgentOptions:
    kwargs: dict = dict(
        cwd=agent_dir(agent),
        allowed_tools=TOOLS,
        permission_mode="bypassPermissions",
        setting_sources=["project"],
    )
    if agent != "main":
        kwargs["sandbox"] = SUBAGENT_SANDBOX
        sa = next((s for s in state.subagents if s.name == agent), None)
        if sa:
            if sa.model == "local":
                kwargs["model"] = "Qwen3.5"
                kwargs["env"] = LOCAL_MODEL_ENV
            else:
                kwargs["model"] = sa.model
    # Resume previous session on restart
    if agent in state.sessions:
        kwargs["resume"] = state.sessions[agent]
    return ClaudeAgentOptions(**kwargs)


async def get_client(chat_id: int, state: ChatState) -> ClaudeSDKClient:
    agent = state.current
    key = (chat_id, agent)
    if key not in active_clients:
        client = ClaudeSDKClient(options=make_options(agent, state))
        await client.__aenter__()
        active_clients[key] = client
    return active_clients[key]


async def close_client(chat_id: int, agent: str):
    key = (chat_id, agent)
    client = active_clients.pop(key, None)
    if client:
        try:
            await client.__aexit__(None, None, None)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Agent runner
# ---------------------------------------------------------------------------

async def run_agent(chat_id: int, text: str, state: ChatState):
    agent = state.current

    if agent != "main" and not any(s.name == agent for s in state.subagents):
        await send(chat_id, "⚠️ Subagent not found. Use /exit to return to main.")
        return

    status_id: int | None = None
    tools_log: list[str] = []

    async def update_status(line: str | None = None):
        nonlocal status_id
        if line:
            tools_log.append(line)
        status = "⏳ Thinking..."
        if tools_log:
            status = "\n".join(tools_log[-10:])  # show last 10 tools
        if status_id is None:
            status_id = await send(chat_id, status)
        else:
            try:
                await edit_msg(chat_id, status_id, status)
            except Exception:
                pass

    async def _query(client: ClaudeSDKClient) -> str:
        await client.query(text)
        result = ""
        async for msg in client.receive_response():
            if isinstance(msg, SystemMessage) and msg.subtype == "init":
                session_id = msg.data.get("session_id")
                if session_id and agent not in state.sessions:
                    state.sessions[agent] = session_id
                    await save_state()
            elif isinstance(msg, AssistantMessage):
                for block in msg.content:
                    if isinstance(block, ToolUseBlock):
                        await update_status(fmt_tool(block))
            elif isinstance(msg, ResultMessage):
                result = msg.result
                if msg.usage:
                    ctx = (
                        msg.usage.get("input_tokens", 0)
                        + msg.usage.get("cache_read_input_tokens", 0)
                        + msg.usage.get("cache_creation_input_tokens", 0)
                    )
                    out = msg.usage.get("output_tokens", 0)
                    state.context_tokens[agent] = ctx
                    state.total_tokens[agent] = state.total_tokens.get(agent, 0) + ctx + out
                if msg.total_cost_usd is not None:
                    state.total_cost[agent] = state.total_cost.get(agent, 0) + msg.total_cost_usd
        return result

    # Keep typing indicator alive alongside status updates
    stop = asyncio.Event()
    asyncio.create_task(typing_loop(chat_id, stop))
    try:
        await update_status()
        try:
            client = await get_client(chat_id, state)
            result = await _query(client)
        except Exception:
            logging.exception("Client failed, retrying with fresh session")
            await close_client(chat_id, agent)
            state.sessions.pop(agent, None)
            client = await get_client(chat_id, state)
            result = await _query(client)
    finally:
        stop.set()

    await save_state()
    await send(chat_id, result or "(no response)")


# ---------------------------------------------------------------------------
# Webhook
# ---------------------------------------------------------------------------

@app.post("/webhook")
async def webhook(request: Request):
    data = await request.json()

    # Auth check
    if "callback_query" in data:
        chat_id_check = data["callback_query"]["message"]["chat"]["id"]
    elif msg := (data.get("message") or data.get("edited_message")):
        chat_id_check = msg["chat"]["id"]
    else:
        return {"ok": True}
    if chat_id_check != ALLOWED_CHAT_ID:
        return {"ok": True}

    # Inline button callbacks
    if "callback_query" in data:
        cq = data["callback_query"]
        chat_id: int = cq["message"]["chat"]["id"]
        cb_id: str = cq["id"]
        cb_data: str = cq.get("data", "")
        state = chat_states[chat_id]

        if cb_data.startswith("newmodel:"):
            model = cb_data[9:]
            name = state.pending.get("name", "")
            description = state.pending.get("desc", "")
            init_subagent_workspace(name, description)
            state.subagents.append(Subagent(name=name, description=description, model=model))
            state.pending = {}
            state.current = name
            await answer_cb(cb_id)
            await send(chat_id, f"Subagent '{name}' created ({model}) at agents/{name}/\n\nUse /exit to return to main agent.")

        elif cb_data == "sub:__new__":
            state.pending = {"step": "name"}
            await answer_cb(cb_id)
            await send(chat_id, "Enter a name for the new subagent:")

        elif cb_data.startswith("del:"):
            name = cb_data[4:]
            state.subagents = [s for s in state.subagents if s.name != name]
            state.sessions.pop(name, None)
            state.context_tokens.pop(name, None)
            state.total_tokens.pop(name, None)
            state.total_cost.pop(name, None)
            await close_client(chat_id, name)
            was_current = state.current == name
            if was_current:
                state.current = "main"
            await answer_cb(cb_id, f"Deleted {name}")
            if was_current:
                await send(chat_id, f"Subagent '{name}' deleted. Back to main agent.")
            else:
                await send(chat_id, f"Subagent '{name}' deleted.", reply_markup=subagents_keyboard(state))

        elif cb_data.startswith("model:"):
            _, name, model = cb_data.split(":", 2)
            sa = next((s for s in state.subagents if s.name == name), None)
            if sa and sa.model != model:
                sa.model = model
                await close_client(chat_id, name)
                state.sessions.pop(name, None)
                state.context_tokens.pop(name, None)
            state.current = name
            await answer_cb(cb_id, f"{name} ({model})")
            await send(chat_id, f"Now talking to: {name} ({model})\n\nUse /exit to return to main agent.")

        elif cb_data.startswith("sub:"):
            name = cb_data[4:]
            state.current = name
            await answer_cb(cb_id, f"Switched to {name}")
            sa = next((s for s in state.subagents if s.name == name), None)
            model_label = sa.model if sa else "default"
            await send(chat_id, f"Now talking to: {name} ({model_label})\n\nUse /exit to return to main agent.")

        await save_state()
        return {"ok": True}

    # Regular messages
    message = data.get("message") or data.get("edited_message")
    if not message or "text" not in message:
        return {"ok": True}

    chat_id = message["chat"]["id"]
    text: str = message["text"]
    state = chat_states[chat_id]

    # Multi-step subagent creation
    if state.pending:
        step = state.pending.get("step")
        if step == "name":
            state.pending["name"] = text.strip()
            state.pending["step"] = "desc"
            await send(chat_id, "Enter a short description for this subagent:")
            return {"ok": True}
        elif step == "desc":
            state.pending["desc"] = text.strip()
            state.pending["step"] = "model"
            kb = {"inline_keyboard": [[
                {"text": MODEL_LABELS[m], "callback_data": f"newmodel:{m}"}
                for m in MODELS
            ]]}
            await send(chat_id, "Pick a model:", reply_markup=kb)
            return {"ok": True}

    # Commands
    if text == "/start":
        await send(chat_id, "Hi! I'm Claude Code.\n\n/sub — list & switch subagents\n/exit — return to main agent\n/stop — interrupt current command")
        return {"ok": True}

    if text == "/stop":
        key = (chat_id, state.current)
        client = active_clients.get(key)
        if client:
            await client.interrupt()
            await send(chat_id, "Interrupted.")
        else:
            await send(chat_id, "Nothing running.")
        return {"ok": True}

    if text == "/exit":
        state.current = "main"
        await send(chat_id, "Back to main agent.")
        return {"ok": True}

    if text == "/sub":
        await send(chat_id, f"Current agent: {state.current}\n\nSelect a subagent:", reply_markup=subagents_keyboard(state))
        return {"ok": True}

    # Forward to current agent — run in background, return immediately
    async def handle():
        try:
            await run_agent(chat_id, text, state)
        except Exception as e:
            logging.exception("Agent query failed")
            await send(chat_id, f"⚠️ Error: {e}")

    asyncio.create_task(handle())
    return {"ok": True}


@app.get("/health")
async def health():
    return {"status": "ok"}
