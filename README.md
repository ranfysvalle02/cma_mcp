# cma_mcp

# Hello, Claude Managed Agents: a single-file "hello world" that reaches into the real world

Every AI quickstart you've ever read opens the same way: import the SDK, call `messages.create`, print
the string, close the laptop. One question in, one answer out. It's a vending machine.

Claude Managed Agents (CMA) are not a vending machine. They're closer to *hiring someone*: you write
down who they are once, and then they show up — again and again — to do work, sometimes reaching into
tools and systems you never pasted into a prompt.

That distinction stays abstract until you feel it in code. So let's feel it. We'll walk through one
small, dependency-light script — [`hello_cma.py`](./hello_cma.py) — that makes two tiny round trips:

1. **Hello world** — a plain conversational agent says hi.
2. **A real MCP connection** — an agent reaches out to a live, public server (DeepWiki), *discovers*
   the tools waiting there, and uses one.

One file. Two small dependencies (the official `anthropic` SDK and `python-dotenv`). A `.env` for
config. That's the whole budget.

By the last line, you'll be able to answer three questions without pausing — the same three that trip
up almost everyone the first time:

- **Where do the secrets live?**
- **When an agent uses a tool, who is actually *speaking* to that tool — your code, or the model?**
- **Why is it a *good* thing when a connection quietly fails?**

Hold onto those. We'll come back and collect each one.

---

## What you'll need

- Python 3.10+
- `pip install anthropic python-dotenv`
- An API key, and an **environment** to run sessions in.

CMA runs on both the standard Anthropic API and **Claude Platform on AWS**. The script speaks both; you
just point it with environment variables. Drop a `.env` next to the script:

```bash
# Required
CLAUDE_MANAGED_AGENTS_API_KEY=sk-...   # your CMA API key (or ANTHROPIC_API_KEY)
CMA_ENVIRONMENT_ID=env_...             # the environment that runs sessions

# Only for Claude Platform on AWS (leave unset for the standard api.anthropic.com)
ANTHROPIC_WORKSPACE_ID=wrkspc_...      # sent as the anthropic-workspace-id header
ANTHROPIC_AWS_REGION=us-east-1         # used to build the base URL when a workspace id is set
# ANTHROPIC_BASE_URL=https://...       # or override the base URL explicitly

# Optional MCP knobs
# HELLO_MCP_URL=https://mcp.deepwiki.com/mcp
# HELLO_MCP_BEARER_TOKEN=...           # only if your MCP server needs a static bearer
```

> The Managed Agents API sits behind a beta header (`managed-agents-2026-04-01`). Good news: the SDK
> stamps it automatically the moment you touch `client.beta.agents.*` / `client.beta.sessions.*`, so you
> never type it by hand.

---

## The one idea everything hangs on

Before a single line of code, internalize this — because once it clicks, the rest of the API stops
surprising you. Remember the "hiring someone" framing? It maps cleanly:

- An **agent** is the *job description* — a reusable definition: a name, a model, a system prompt, its
  tools, and which MCP servers it's allowed to talk to. It carries **no secrets**.
- A **session** is one *shift*: a single conversation against that agent, running inside an
  **environment** — the sandbox (the office) that executes tools and reaches the network. Credentials,
  like MCP tokens, are handed over at the door, per **session** — like a badge for that shift.

Here's the whole flow on one screen:

```
  define the AGENT   →   open a SESSION           →   model calls tools via MCP
  (once; no secrets)     (one conversation,                 │
                          in an ENVIRONMENT sandbox)         ▼
                                                         an external MCP SERVER

  Secrets never touch the AGENT — they ride in a VAULT, attached to the SESSION.
```

Write that last line on a sticky note: **the agent carries no secrets.** We're going to lean on it
twice more before we're done, and both times it'll quietly do the heavy lifting.

And the *why* behind it: because the definition is clean and the credentials are per-session, you can
define one agent and let a thousand different people each open a session as *themselves* — same job
description, a thousand different badges. We'll only brush against that power here, but it's the reason
the split exists, so notice it in passing.

---

## The shape of the whole script

Before we zoom in, here's the arc from ten thousand feet. Don't worry about the pieces yet — just the
shape:

```python
async def main() -> None:
    load_dotenv()
    config = Config.from_env()
    client = build_client(config)
    try:
        await demo_hello_world(client, config)   # Step 1: a plain agent says hi
        await demo_mcp(client, config)            # Step 2: an agent reaches a live MCP server
    finally:
        await client.close()
```

Both demos are the **same four moves**: *ensure* an agent exists, *open* a session against it, *ask* it
something, *read* the reply off the event stream. Everything below is just zooming into those four
moves — so if you ever feel lost, come back to this skeleton.

---

## Talking to the API: resolve config once, then build a client

Small confession about how demos rot: they read `os.environ` in ten different places, and by the tenth
you've forgotten which variable was required and which was a typo. So we don't. We read the environment
**exactly once**, into a frozen `Config`, and fail loudly and early if something required is missing.

One tiny helper does the reading. A value can have more than one accepted name (the API key answers to
both `CLAUDE_MANAGED_AGENTS_API_KEY` and `ANTHROPIC_API_KEY`) — `_env` returns the first that's set:

```python
def _env(*names: str, default: str = "") -> str:
    """Return the first non-empty environment variable among `names` (checked in order)."""
    for name in names:
        value = os.environ.get(name, "")
        if value:
            return value
    return default
```

Everything funnels through it:

```python
@dataclass(frozen=True)
class Config:
    api_key: str
    environment_id: str
    model: str
    base_url: str | None
    workspace_id: str
    mcp_url: str
    mcp_bearer: str

    @classmethod
    def from_env(cls) -> "Config":
        api_key = _env("CLAUDE_MANAGED_AGENTS_API_KEY", "ANTHROPIC_API_KEY")
        environment_id = _env("CMA_ENVIRONMENT_ID")
        required = {"CLAUDE_MANAGED_AGENTS_API_KEY": api_key,
                    "CMA_ENVIRONMENT_ID": environment_id}
        missing = [name for name, value in required.items() if not value]
        if missing:
            raise SystemExit(f"Set {', '.join(missing)} in .env")
        workspace_id = _env("ANTHROPIC_WORKSPACE_ID")
        base_url = _env("ANTHROPIC_BASE_URL") or _aws_base_url(workspace_id)
        return cls(
            api_key=api_key,
            environment_id=environment_id,
            model=_env("CMA_MODEL", default="claude-sonnet-5"),
            base_url=base_url or None,          # None -> the SDK default (api.anthropic.com)
            workspace_id=workspace_id,
            mcp_url=_env("HELLO_MCP_URL") or DEEPWIKI_MCP_URL,
            mcp_bearer=_env("HELLO_MCP_BEARER_TOKEN"),
        )
```

Pay `Config` once and the client factory has nothing left to decide — the only endpoint-specific bit is
a workspace header on AWS:

```python
def build_client(config: Config) -> anthropic.AsyncAnthropic:
    headers = {"anthropic-workspace-id": config.workspace_id} if config.workspace_id else None
    return anthropic.AsyncAnthropic(
        api_key=config.api_key,
        base_url=config.base_url,
        default_headers=headers,
        max_retries=0,
        timeout=120,
    )
```

Leave `ANTHROPIC_WORKSPACE_ID` unset and you're on the standard `api.anthropic.com`. Set it, and
`_aws_base_url()` derives the Claude Platform on AWS endpoint for you. One knob, two worlds.

---

## Step 1: hello world

### First, describe the agent you *want*

Here's a trap worth naming out loud. The obvious way to "make an agent" is to call `agents.create()`.
Do that on every run and you'll litter your workspace with a graveyard of near-identical agents. So we
won't reach for the verb ("create") first. We'll reach for the noun.

An `AgentSpec` is the agent you *want to exist* — the desired state. It knows how to render its own API
payload and how to tell whether a live agent already matches it. And notice the `demo` marker we tuck
into `metadata`: that's the breadcrumb a *later* run follows to find the agent an *earlier* run made.

```python
@dataclass(frozen=True)
class AgentSpec:
    name: str
    marker: str            # metadata tag, so re-runs adopt instead of duplicate
    model: str
    system: str
    mcp: McpServer | None = None

    def payload(self) -> dict[str, Any]:
        metadata = {"demo": self.marker} | ({"url": self.mcp.url} if self.mcp else {})
        body = {"name": self.name, "model": self.model, "system": self.system, "metadata": metadata}
        if self.mcp is not None:                 # two-sided MCP wiring (see Step 2)
            body["mcp_servers"] = [{"type": "url", "name": self.mcp.name, "url": self.mcp.url}]
            body["tools"] = [_mcp_toolset(self.mcp.name)]
        return body

    def matches(self, agent) -> bool:            # drift detection, made explicit
        live = {(s.name, s.url) for s in agent.mcp_servers}
        want = {(self.mcp.name, self.mcp.url)} if self.mcp else set()
        return agent.model.id == self.model and agent.system == self.system and live == want
```

One field is doing nothing right now: `mcp`, sitting there as `None`. Don't skim past it — *notice* it.
It's a seam. In Step 2, the entire MCP feature clicks into that seam without disturbing a single line
around it. (That's foreshadowing; I'll make good on it shortly.)

With "what I want" and "does it match?" both expressed as data, the reconciler almost writes itself.
Three lines, and it's idempotent — **adopt, update, or create**:

```python
async def ensure_agent(client, spec: AgentSpec):
    existing = await _find_by_marker(client, spec.marker, spec.name)
    if existing is None:
        return await client.beta.agents.create(**spec.payload())   # first run
    if spec.matches(existing):
        return existing                                            # nothing changed
    return await client.beta.agents.update(existing.id, version=existing.version, **spec.payload())
```

So the plain agent is a single sentence of intent — no ceremony:

```python
AgentSpec("Hello CMA", "hello-cma", config.model,
          "You are a friendly demo agent. Answer in a single short, warm sentence.")
```

### Now, how do you "chat" with an event stream?

The agent exists. We want to say something and hear back. Simple — except a CMA session doesn't hand
you a reply; it hands you a **durable log of events** that grows as the agent thinks, calls tools, and
speaks.

Your instinct might be to open a websocket and wait. You don't have to. A session's event log has two
properties that make a boring loop the *right* answer: it's ordered, and events carry stable ids. So we
send one `user.message`, then page the log, skip anything we've already seen, and stop the moment a
`session.status_idle` event reports `end_turn`. All of that "poll, dedupe, reduce" bookkeeping is
exactly the kind of thing an object should hide — so callers only ever write `reply = await convo.ask(…)`:

```python
class Conversation:
    def __init__(self, client, session_id):
        self._client, self.id, self._seen = client, session_id, set()

    @classmethod
    async def open(cls, client, agent, environment_id, *, title, vault_ids=None):
        session = await client.beta.sessions.create(
            agent={"type": "agent", "id": agent.id, "version": agent.version},
            environment_id=environment_id, title=title, vault_ids=vault_ids or [],
        )
        return cls(client, session.id)

    async def ask(self, prompt: str) -> str:
        await self._client.beta.sessions.events.send(self.id, events=[_user_message(prompt)])
        deadline = asyncio.get_running_loop().time() + TURN_TIMEOUT_SECONDS
        reply: list[str] = []
        while asyncio.get_running_loop().time() < deadline:
            if await self._drain_new_events(reply):
                return "\n".join(line for line in reply if line)
            await asyncio.sleep(POLL_INTERVAL_SECONDS)
        raise SystemExit(f"Turn did not finish within {TURN_TIMEOUT_SECONDS}s")

    async def _drain_new_events(self, reply) -> bool:
        page = await self._client.beta.sessions.events.list(self.id, order="asc")
        ended = False
        async for event in page:
            data = event.model_dump(mode="json")
            if data["id"] in self._seen:
                continue
            self._seen.add(data["id"])
            ended = _handle_event(data, reply) or ended
        return ended
```

Only one function is allowed to know the wire protocol — `_handle_event`. And rather than sprinkle
string literals like `"agent.mcp_tool_use"` across the code (a typo waiting to happen), we name the
handful of event types we care about. The names *are* the documentation:

```python
class EventType:
    AGENT_MESSAGE = "agent.message"
    TOOL_USE      = "agent.mcp_tool_use"
    TOOL_RESULT   = "agent.mcp_tool_result"
    ERROR         = "session.error"
    IDLE          = "session.status_idle"

def _handle_event(event, reply) -> bool:
    kind = event.get("type")
    if kind == EventType.TOOL_USE:
        print(f"  tool -> {event.get('name')}({json.dumps(event.get('input', {}))})")
    elif kind == EventType.TOOL_RESULT:
        outcome = "error" if event.get("is_error") else "ok"
        print(f"  tool <- [{outcome}] {_content_text(event) or '(no text content)'}")
    elif kind == EventType.AGENT_MESSAGE:
        reply.append(_content_text(event))
    elif kind == EventType.ERROR:                # MCP fails open — surface it, don't crash
        err = event.get("error") or {}
        print(f"  mcp error: {err.get('type', 'error')}: {err.get('message', 'unknown')}")
    elif kind == EventType.IDLE:
        return (event.get("stop_reason") or {}).get("type") == "end_turn"
    return False
```

That's the whole machine. Step 1 is now just `await Conversation.open(...)` followed by
`await convo.ask(HELLO_PROMPT)`, and it prints:

```
=== Hello world ===
agent   agt_… v1 (Hello CMA)
session ses_…
> Say hello to the world.
< Hello, world — so glad you're here!
```

A warm sentence. Underwhelming on purpose — because we built every part we need for the interesting
half, and *none* of it changes for what comes next.

---

## Step 2: give the agent a hand that reaches outside

Remember that `mcp` field we left as `None`? Time to collect on the promise.

MCP — the Model Context Protocol — lets an agent use tools and data from an external server through one
standard interface. Which brings us to the second of our three questions:

> **When your agent uses a GitHub tool, who is actually speaking MCP to GitHub — your script, or the
> model's runtime?**

It's tempting to assume your code is the client, brokering calls. It isn't. **The agent is the MCP
client.** The platform performs discovery, decides which tools to call, and calls them. Your job is
smaller and cleaner than you'd guess: *declare* the server and *authorize* it. Two places, no plumbing.

### 1) Declare the server on the agent

This is where the seam pays off — it's exactly the `mcp` field, filled in. Declaring an MCP server is
inherently two-sided: an entry in `mcp_servers` (identified by `name` + `url`, and crucially **no
tokens**), *plus* a matching `mcp_toolset` in `tools` whose `mcp_server_name` points back at the
server's `name`. We model the server as a tiny value type and keep the toolset in one helper:

```python
@dataclass(frozen=True)
class McpServer:
    name: str
    url: str

def _mcp_toolset(server_name: str) -> dict:
    # MCP tools default to per-call human approval (always_ask). always_allow waives that for a
    # hands-off demo — in production keep a human, or your app, in the approval loop.
    return {
        "type": "mcp_toolset",
        "mcp_server_name": server_name,
        "default_config": {"enabled": True, "permission_policy": {"type": "always_allow"}},
    }

# The MCP agent is the same AgentSpec, now carrying a server:
server = McpServer("deepwiki", config.mcp_url)
spec = AgentSpec("Hello CMA MCP", "hello-cma-mcp", config.model, MCP_SYSTEM, mcp=server)
```

Read that last line again and feel how little changed: it's the *same* `AgentSpec`, the *same*
`ensure_agent`, the *same* `Conversation`. We just handed the spec a server. The seam did its job.

We default to **DeepWiki** (`https://mcp.deepwiki.com/mcp`): a free, public, **no-authentication**
remote MCP server (hosted by Cognition) that answers questions about public GitHub repos. It exposes
three tools — `read_wiki_structure`, `read_wiki_contents`, and `ask_question` — so the demo runs out of
the box with zero credentials. (One subtlety worth banking: the connector `name` is just a local label.
Credentials, next, match by **URL** — never by that name.)

### 2) Authorize at session time — and watch the sticky note pay off

Here's your sticky note again: **the agent carries no secrets.** So where does a token go, when a server
needs one? Not into the agent — into a **vault**, referenced by `vault_ids` at *session* creation, and
matched to its server **by URL**:

```python
async def ensure_bearer_vault(client, server: McpServer, bearer: str) -> list[str]:
    if not bearer:
        return []                                    # public server: nothing to attach
    vault = await client.beta.vaults.create(
        display_name=f"Hello CMA {server.name}", metadata={"demo": f"hello-cma-{server.name}"},
    )
    await client.beta.vaults.credentials.create(
        vault.id,
        auth={"type": "static_bearer", "token": bearer, "mcp_server_url": server.url},
    )
    return [vault.id]

# vault_ids is [] for DeepWiki; a vault id when a bearer is configured.
convo = await Conversation.open(client, agent, config.environment_id,
                                title="Hello CMA MCP", vault_ids=vault_ids)
```

There it is — the agent/session split in one breath: the **agent** declares *which* server it may
reach; the **session** decides *as whom*. DeepWiki is public, so `vault_ids` is empty and nothing is
attached. Point the script at a private server and the only thing that changes is which credential rides
along in the session. The definition stays pristine. (That's answer #1, banked: **secrets live in the
vault, per session — never in the agent.**)

### The quiet failure that's actually a feature

Last question. Quick — what happens if the server is down, or the credential is wrong?

If you guessed "the session refuses to start," that's the reasonable answer, and it's wrong. Session
creation does **not** validate MCP connectivity. The session starts anyway; it just loses that server's
tools and emits a `session.error` — `mcp_connection_failed_error` or `mcp_authentication_failed_error`.

That's **fail-open**, and it's deliberate. A flaky tool degrades a turn instead of nuking the whole
conversation. Our `_handle_event` catches that error and *prints* it, so a misconfigured token surfaces
as a legible one-line diagnostic instead of a stack trace. (Answer #3, banked: a quiet failure is good
*because* it keeps the agent alive and hands you a breadcrumb instead of a crash.)

Ask the agent to list — and use — its tools, and Step 2 prints:

```
=== MCP example ===
agent   agt_… v1 (Hello CMA MCP)
server  deepwiki -> https://mcp.deepwiki.com/mcp
cred    none (connects unauthenticated)
session ses_…
> List the tools you can use from the MCP server, one per line. If one of them can look up a GitHub repository, use it to summarize 'modelcontextprotocol/python-sdk' in one sentence; otherwise just list the tools.
  tool -> read_wiki_structure({"repoName": "modelcontextprotocol/python-sdk"})
  tool <- [ok] # Python SDK … pages: Overview, Server, Client, Transports …
< read_wiki_structure, read_wiki_contents, ask_question
  The python-sdk repo is the official Python implementation of MCP, with server, client, and transport layers.
```

Look at the middle two lines. That `tool ->` / `tool <-` pair is the model reaching across the network,
on its own initiative, into a server it discovered seconds ago. You declared a URL. It did the rest.

---

## Run it

```bash
pip install anthropic python-dotenv
python hello_cma.py
```

Run it as many times as you like — the `demo` marker means each run *reconciles* the same two agents
instead of breeding new ones. That's the graveyard problem, solved.

> **One gotcha on AWS / self-hosted environments:** the session's environment must allow egress to the
> MCP host (`mcp.deepwiki.com`). If it isn't allowlisted, you'll see a printed
> `mcp error: mcp_connection_failed_error …` — fail-open, doing its job in public. On the standard API
> the default environment can already reach public hosts.

---

## What you can now answer without pausing

We opened with three questions. Collect them:

1. **Where do secrets live?** In a vault, attached per session — never in the agent definition. That's
   why one clean agent can serve many callers, each as themselves.
2. **Who speaks MCP to the tool?** The platform. The agent *is* the client; you only declare the server
   and authorize it.
3. **Why is a quiet failure good?** Fail-open turns a broken tool into a degraded turn plus a printed
   breadcrumb, instead of a dead session.

And a few habits worth stealing from the script itself:

- **Model desired state, not steps.** An `AgentSpec` that renders its own `payload()` and owns its own
  `matches()` collapses "make it so" into three honest lines.
- **Hide protocol state behind an object.** `Conversation` owns the poll–dedupe–reduce loop and the
  `_seen` set, so the demos read like prose.
- **Name your event types.** `EventType.TOOL_USE` beats a bare `"agent.mcp_tool_use"` every time a typo
  is possible — which is always.

From here, the road forward is short and obvious: narrow which MCP tools you expose (`default_config` /
`configs`), trade `always_allow` for real approval handling, and give each end user their own vault so
they act as themselves. But that's a longer story. For today, you have an agent that says hello and,
in the same breath, reaches into a live server it just met — in one small, well-factored file.

Not bad for a vending machine that decided to grow a spine.

*The full script lives in [`hello_cma.py`](./hello_cma.py).*

---------

# OUTPUT

```
=== Hello world ===
agent   agent_01Jo4wWZqjFXYddqu9hDt1sp v1 (Hello CMA)
session sesn_01X9H3gAgDcJJz2geEZbcqyG
> Say hello to the world.
< Hello, world! 🌍 Wishing you a wonderful day wherever you are!

=== MCP example ===
agent   agent_01XPbrC3Z9piBLSbgxrPt2rS v2 (Hello CMA MCP)
server  deepwiki -> https://mcp.deepwiki.com/mcp
cred    none (connects unauthenticated)
session sesn_01N1HNKXEdDu9cb7efqbQU4Y
> Summarize the GitHub repository 'modelcontextprotocol/python-sdk' in one sentence, using your tools to look it up.
  tool -> ask_question({"question": "What is this repository and what does it do? Give a summary.", "repoName": "modelcontextprotocol/python-sdk"})
  tool <- [ok] {"result":"This repository, `modelcontextprotocol/python-sdk`, is the official Python SDK for the Model Context Protocol (MCP) . It provides components for building both servers and clients that inte…
< The `modelcontextprotocol/python-sdk` is the official Python SDK for the Model Context Protocol (MCP), providing a layered architecture (server, transport, client, and protocol foundation) that lets developers build MCP servers exposing tools, resources, and prompts to LLM applications, as well as clients to connect to those servers via transports like stdio, SSE, and Streamable HTTP.
```
