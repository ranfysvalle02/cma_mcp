"""Two tiny Claude Managed Agents (CMA) round trips: a plain "hello world", then an MCP example.

A standalone, dependency-light teaching script: it needs the `anthropic` SDK and `python-dotenv`. It
loads a `.env` file, builds an async client, and drives the Managed Agents API.

The shape to internalize:

    Agent   = a reusable *definition* (name, model, system prompt, tools, MCP servers). No secrets.
    Session = one *conversation* against an agent, run inside an *environment* (the sandbox that
              executes tools and reaches the network). Credentials are supplied per session.

Step 1 — a plain conversational agent (no tools) says hello.
Step 2 — an MCP-connected agent declares a remote MCP server, opens a session, and is asked to list
the tools it can reach (and use one). The agent is the MCP *client*: the platform performs discovery
and calls the tools. The default server is DeepWiki (`https://mcp.deepwiki.com/mcp`) — a free,
public, no-auth MCP server (Cognition) for public GitHub repos — so it runs with no credentials.

Each agent is reconciled *idempotently* via a `demo` metadata marker: adopt what a previous run
made, update it only when the definition drifted, create it when missing — so re-runs never
duplicate.

Setup:

    pip install anthropic python-dotenv
    python hello_cma.py

Environment (put in a `.env`):
    CLAUDE_MANAGED_AGENTS_API_KEY  required — CMA API key (or ANTHROPIC_API_KEY).
    CMA_ENVIRONMENT_ID  required — the environment that runs sessions.
    ANTHROPIC_WORKSPACE_ID  optional — Claude Platform on AWS workspace id.
    ANTHROPIC_AWS_REGION  optional — AWS region for the derived base URL (default us-east-1).
    ANTHROPIC_BASE_URL  optional — explicit API base URL override.
    CMA_MODEL  optional — model id (default claude-sonnet-5).
    HELLO_MCP_URL  optional — a different MCP server (defaults to DeepWiki).
    HELLO_MCP_BEARER_TOKEN  optional — a static bearer, attached via a vault when needed.
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import anthropic
from dotenv import load_dotenv

if TYPE_CHECKING:
    from anthropic.types.beta import BetaManagedAgentsAgent

# DeepWiki is a free, public, no-auth remote MCP server (Streamable HTTP) for public GitHub repos.
DEEPWIKI_MCP_URL = "https://mcp.deepwiki.com/mcp"
MCP_CONNECTOR_NAME = "deepwiki"  # a local identifier; credentials match by URL, not by this name.

POLL_INTERVAL_SECONDS = 1.0
TURN_TIMEOUT_SECONDS = 120

FRIENDLY_SYSTEM = "You are a friendly demo agent. Answer in a single short, warm sentence."
MCP_SYSTEM = (
    "You are a demo agent connected to an MCP server. Be concise and factual about the tools "
    "available to you, and use them when asked."
)
HELLO_PROMPT = "Say hello to the world."
LIST_TOOLS_PROMPT = (
    "List the tools you can use from the MCP server, one per line. If one of them can look up a "
    "GitHub repository, use it to summarize 'modelcontextprotocol/python-sdk' in one sentence; "
    "otherwise just list the tools."
)


# --- Configuration ------------------------------------------------------------------------------


def _env(*names: str, default: str = "") -> str:
    """Return the first non-empty environment variable among `names` (checked in order)."""
    for name in names:
        value = os.environ.get(name, "")
        if value:
            return value
    return default


@dataclass(frozen=True)
class Config:
    """Everything the script needs, resolved from the environment in exactly one place."""

    api_key: str
    environment_id: str
    model: str
    base_url: str | None
    workspace_id: str
    mcp_url: str
    mcp_bearer: str

    @classmethod
    def from_env(cls) -> Config:
        """Read and validate configuration, failing early with a friendly message if required.

        The API key accepts either CLAUDE_MANAGED_AGENTS_API_KEY or ANTHROPIC_API_KEY — `_env`
        returns the first one that's set.
        """
        api_key = _env("CLAUDE_MANAGED_AGENTS_API_KEY", "ANTHROPIC_API_KEY")
        environment_id = _env("CMA_ENVIRONMENT_ID")
        required = {
            "CLAUDE_MANAGED_AGENTS_API_KEY": api_key,
            "CMA_ENVIRONMENT_ID": environment_id,
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            raise SystemExit(f"Set {', '.join(missing)} in .env")
        workspace_id = _env("ANTHROPIC_WORKSPACE_ID")
        base_url = _env("ANTHROPIC_BASE_URL") or _aws_base_url(workspace_id)
        return cls(
            api_key=api_key,
            environment_id=environment_id,
            model=_env("CMA_MODEL", default="claude-sonnet-5"),
            base_url=base_url or None,
            workspace_id=workspace_id,
            mcp_url=_env("HELLO_MCP_URL") or DEEPWIKI_MCP_URL,
            mcp_bearer=_env("HELLO_MCP_BEARER_TOKEN"),
        )


def _aws_base_url(workspace_id: str) -> str:
    """The Claude Platform on AWS endpoint — derived only when a workspace id is configured."""
    if not workspace_id:
        return ""
    region = _env("ANTHROPIC_AWS_REGION", default="us-east-1")
    return f"https://aws-external-anthropic.{region}.api.aws"


def build_client(config: Config) -> anthropic.AsyncAnthropic:
    """Construct the async client. A workspace id (AWS) is forwarded as the required header."""
    headers = {"anthropic-workspace-id": config.workspace_id} if config.workspace_id else None
    return anthropic.AsyncAnthropic(
        api_key=config.api_key,
        base_url=config.base_url,
        default_headers=headers,
        max_retries=0,
        timeout=120,
    )


# --- Agents: declarative desired state, reconciled idempotently ---------------------------------


@dataclass(frozen=True)
class McpServer:
    """A remote MCP server an agent may connect to, identified by a name and URL."""

    name: str
    url: str


@dataclass(frozen=True)
class AgentSpec:
    """The agent we *want* to exist.

    Separating the desired definition from the reconcile keeps `ensure_agent` trivial and makes
    drift explicit: `payload()` renders the API create/update body, `matches()` reports whether a
    live agent already satisfies the spec. `marker` is the metadata tag that lets re-runs adopt the
    same agent instead of creating a new one each time.
    """

    name: str
    marker: str
    model: str
    system: str
    mcp: McpServer | None = None

    def payload(self) -> dict[str, Any]:
        metadata = {"demo": self.marker} | ({"url": self.mcp.url} if self.mcp else {})
        body: dict[str, Any] = {
            "name": self.name,
            "description": "Hello-world demo agent",
            "model": self.model,
            "system": self.system,
            "metadata": metadata,
        }
        if self.mcp is not None:
            # Two-sided MCP config: declare the server, and enable its tools via a matching toolset.
            body["mcp_servers"] = [{"type": "url", "name": self.mcp.name, "url": self.mcp.url}]
            body["tools"] = [_mcp_toolset(self.mcp.name)]
        return body

    def matches(self, agent: BetaManagedAgentsAgent) -> bool:
        live_servers = {(server.name, server.url) for server in agent.mcp_servers}
        want_servers = {(self.mcp.name, self.mcp.url)} if self.mcp else set()
        return (
            agent.name == self.name
            and agent.model.id == self.model
            and agent.system == self.system
            and live_servers == want_servers
        )


def _mcp_toolset(server_name: str) -> dict[str, Any]:
    """Enable an MCP server's tools for the agent.

    `always_allow` waives the per-call human approval that MCP tools default to (`always_ask`) —
    fine for a hands-off demo, but in production keep a human or your app in the approval loop.
    """
    return {
        "type": "mcp_toolset",
        "mcp_server_name": server_name,
        "default_config": {"enabled": True, "permission_policy": {"type": "always_allow"}},
    }


async def ensure_agent(client: anthropic.AsyncAnthropic, spec: AgentSpec) -> BetaManagedAgentsAgent:
    """Make the workspace hold exactly `spec`: adopt it, update it on drift, or create it."""
    existing = await _find_by_marker(client, spec.marker, spec.name)
    if existing is None:
        return await client.beta.agents.create(**spec.payload())
    if spec.matches(existing):
        return existing
    return await client.beta.agents.update(existing.id, version=existing.version, **spec.payload())


async def _find_by_marker(
    client: anthropic.AsyncAnthropic, marker: str, name: str
) -> BetaManagedAgentsAgent | None:
    page = await client.beta.agents.list()
    async for agent in page:
        if agent.metadata.get("demo") == marker and agent.name == name:
            return agent
    return None


async def ensure_bearer_vault(
    client: anthropic.AsyncAnthropic, server: McpServer, bearer: str
) -> list[str]:
    """Return the `vault_ids` that authenticate `server`, creating the vault once if needed.

    Public servers (DeepWiki) need nothing, so this returns `[]`. When a bearer is supplied it is
    stored *keyed by the server URL*: at session time the platform matches the credential to the
    declared server and authenticates on the agent's behalf — the secret never enters the agent
    definition. This is the agent/session split in miniature.
    """
    if not bearer:
        return []
    marker = f"hello-cma-{server.name}"
    page = await client.beta.vaults.list()
    async for vault in page:
        if vault.metadata.get("demo") == marker:
            return [vault.id]
    vault = await client.beta.vaults.create(
        display_name=f"Hello CMA {server.name}", metadata={"demo": marker}
    )
    await client.beta.vaults.credentials.create(
        vault.id,
        auth={"type": "static_bearer", "token": bearer, "mcp_server_url": server.url},
        display_name=f"{server.name} bearer",
    )
    return [vault.id]


# --- Conversation: one session, driven by its event stream --------------------------------------


class EventType:
    """Session event types this demo reacts to (the stream carries more; see the events docs)."""

    AGENT_MESSAGE = "agent.message"
    TOOL_USE = "agent.mcp_tool_use"
    TOOL_RESULT = "agent.mcp_tool_result"
    ERROR = "session.error"
    IDLE = "session.status_idle"


class Conversation:
    """One session against an agent.

    A session is a durable *event log*; a turn is complete when a `session.status_idle` event
    reports `end_turn`. `ask()` sends a message, then polls the log, deduping by event id and
    streaming tool activity to stdout, and returns the assistant's text.
    """

    def __init__(self, client: anthropic.AsyncAnthropic, session_id: str) -> None:
        self._client = client
        self.id = session_id
        self._seen: set[str] = set()

    @classmethod
    async def open(
        cls,
        client: anthropic.AsyncAnthropic,
        agent: BetaManagedAgentsAgent,
        environment_id: str,
        *,
        title: str,
        vault_ids: list[str] | None = None,
    ) -> Conversation:
        session = await client.beta.sessions.create(
            agent={"type": "agent", "id": agent.id, "version": agent.version},
            environment_id=environment_id,
            title=title,
            vault_ids=vault_ids or [],
        )
        return cls(client, session.id)

    async def ask(self, prompt: str) -> str:
        """Send one user message and return the agent's reply once the turn ends."""
        await self._client.beta.sessions.events.send(self.id, events=[_user_message(prompt)])
        loop = asyncio.get_running_loop()
        deadline = loop.time() + TURN_TIMEOUT_SECONDS
        reply: list[str] = []
        while loop.time() < deadline:
            if await self._drain_new_events(reply):
                return "\n".join(line for line in reply if line)
            await asyncio.sleep(POLL_INTERVAL_SECONDS)
        raise SystemExit(f"Turn did not finish within {TURN_TIMEOUT_SECONDS}s")

    async def _drain_new_events(self, reply: list[str]) -> bool:
        """Consume events not seen before; return True once the turn has ended."""
        page = await self._client.beta.sessions.events.list(self.id, order="asc")
        ended = False
        async for event in page:
            data: dict[str, Any] = event.model_dump(mode="json")
            if data["id"] in self._seen:
                continue
            self._seen.add(data["id"])
            ended = _handle_event(data, reply) or ended
        return ended


def _user_message(text: str) -> dict[str, Any]:
    return {"type": "user.message", "content": [{"type": "text", "text": text}]}


def _handle_event(event: dict[str, Any], reply: list[str]) -> bool:
    """React to one event: stream tool/error activity, collect reply text, detect the turn's end."""
    kind = event.get("type")
    if kind == EventType.TOOL_USE:
        print(f"  tool -> {event.get('name')}({json.dumps(event.get('input', {}))})")
    elif kind == EventType.TOOL_RESULT:
        outcome = "error" if event.get("is_error") else "ok"
        print(f"  tool <- [{outcome}] {_content_text(event) or '(no text content)'}")
    elif kind == EventType.AGENT_MESSAGE:
        reply.append(_content_text(event))
    elif kind == EventType.ERROR:
        error = event.get("error") or {}
        # MCP connections fail open: a missing/rejected server degrades the turn, not the session.
        print(f"  mcp error: {error.get('type', 'error')}: {error.get('message', 'unknown')}")
    elif kind == EventType.IDLE:
        return (event.get("stop_reason") or {}).get("type") == "end_turn"
    return False


def _content_text(event: dict[str, Any]) -> str:
    """Concatenate the text blocks of an event's content, ignoring non-text blocks."""
    blocks: list[dict[str, Any]] = event.get("content") or []
    return "".join(block.get("text", "") for block in blocks if block.get("type") == "text")


# --- The two demos ------------------------------------------------------------------------------


async def demo_hello_world(client: anthropic.AsyncAnthropic, config: Config) -> None:
    """Step 1 — a plain agent (no tools) says hello."""
    print("=== Hello world ===")
    spec = AgentSpec("Hello CMA", "hello-cma", config.model, FRIENDLY_SYSTEM)
    agent = await ensure_agent(client, spec)
    _print_agent(agent)
    convo = await Conversation.open(client, agent, config.environment_id, title="Hello CMA")
    await _converse(convo, HELLO_PROMPT)


async def demo_mcp(client: anthropic.AsyncAnthropic, config: Config) -> None:
    """Step 2 — an MCP-connected agent lists (and uses) the tools it discovers.

    Defaults to the public no-auth DeepWiki server, so it runs with no credentials; point
    HELLO_MCP_URL elsewhere (and set HELLO_MCP_BEARER_TOKEN) to try another server.
    """
    print("\n=== MCP example ===")
    server = McpServer(MCP_CONNECTOR_NAME, config.mcp_url)
    vault_ids = await ensure_bearer_vault(client, server, config.mcp_bearer)
    spec = AgentSpec("Hello CMA MCP", "hello-cma-mcp", config.model, MCP_SYSTEM, mcp=server)
    agent = await ensure_agent(client, spec)
    _print_agent(agent)
    print(f"server  {server.name} -> {server.url}")
    print(f"cred    {'vault ' + vault_ids[0] if vault_ids else 'none (connects unauthenticated)'}")
    convo = await Conversation.open(
        client, agent, config.environment_id, title="Hello CMA MCP", vault_ids=vault_ids
    )
    await _converse(convo, LIST_TOOLS_PROMPT)


def _print_agent(agent: BetaManagedAgentsAgent) -> None:
    print(f"agent   {agent.id} v{agent.version} ({agent.name})")


async def _converse(convo: Conversation, prompt: str) -> None:
    print(f"session {convo.id}")
    print(f"> {prompt}")
    print(f"< {await convo.ask(prompt)}")


async def main() -> None:
    load_dotenv()
    config = Config.from_env()
    client = build_client(config)
    try:
        await demo_hello_world(client, config)
        await demo_mcp(client, config)
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())


"""
=== Hello world ===
agent   agent_01Jo4wWZqjFXYddqu9hDt1sp v1 (Hello CMA)
session sesn_0193GFrSABuh1MUuNXP6KCcJ
> Say hello to the world.
< Hello, world — hope your day is off to a wonderful start! 🌍

=== MCP example ===
agent   agent_01XPbrC3Z9piBLSbgxrPt2rS v1 (Hello CMA MCP)
server  deepwiki -> https://mcp.deepwiki.com/mcp
cred    none (connects unauthenticated)
session sesn_016wWSQXggbSoEqNbgwHjLi7
> List the tools you can use from the MCP server, one per line. If one of them can look up a GitHub repository, use it to summarize 'modelcontextprotocol/python-sdk' in one sentence; otherwise just list the tools.
  tool -> ask_question({"question": "What is this repository and what does it do? Summarize in one sentence.", "repoName": "modelcontextprotocol/python-sdk"})
  tool <- [ok] {"result":"This repository contains the Model Context Protocol (MCP) Python SDK, which provides both server and client components for building applications that integrate with Large Language Models (LLMs) in a standardized way.   It allows you to create MCP servers that expose tools, resources, and prompts to LLM hosts, and MCP clients that connect to these servers. \n\nWiki pages you might want to explore:\n- [Overview (modelcontextprotocol/python-sdk)](/wiki/modelcontextprotocol/python-sdk#1)\n- [Installation & Dependencies (modelcontextprotocol/python-sdk)](/wiki/modelcontextprotocol/python-sdk#1.1)\n\nView this search on DeepWiki: https://deepwiki.com/search/what-is-this-repository-and-wh_f8255c1e-ff3f-4863-89d3-0998eab802af\n"}
< Tools available from the MCP server:
1. mcp__deepwiki__ask_question
2. mcp__deepwiki__read_wiki_contents
3. mcp__deepwiki__read_wiki_structure

Since these can look up GitHub repositories, I'll use one to summarize the requested repo.
**Summary:** `modelcontextprotocol/python-sdk` is the official Python SDK for the Model Context Protocol (MCP), providing both server and client components that let developers build standardized integrations between applications and Large Language Models by exposing/consuming tools, resources, and prompts.
"""
