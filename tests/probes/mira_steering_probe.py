"""Standalone MIRA steering probe. Run from your MIRA workspace.

    python tests/probes/mira_steering_probe.py
    python tests/probes/mira_steering_probe.py --manual --delay 30

No changes to MIRA, no network server, no external tools, no session writes.
The configured MIRA model is used; its provider may be remote.
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
import sys
import threading
import time
from typing import Any
from uuid import uuid4

# Also support running a downloaded script from outside the repository.
for candidate in (Path.cwd(), *Path(__file__).resolve().parents):
    if (candidate / "agent" / "llm.py").is_file() and (candidate / "config" / "loader.py").is_file():
        sys.path.insert(0, str(candidate))
        break

from agent.llm import get_llm, get_model_name
from config.loader import load_config
from deepagents import create_deep_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

START = time.monotonic()
TOKEN = "PROBE_TOOL_RESULT_8173"
FIRST = "STEERING_ALPHA_42"
SECOND = "STEERING_BETA_97"
BASE = "ORIGINAL_BLUE"


def log(kind: str, detail: str = "") -> None:
    print(f"\n[{time.monotonic() - START:8.3f}s] {kind} {detail}", flush=True)


def msg_text(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b if isinstance(b, str) else str(b.get("text", ""))
                       for b in content if isinstance(b, (str, dict)))
    return str(content)


@dataclass
class SteeringInbox:
    queue: asyncio.Queue[HumanMessage] = field(default_factory=asyncio.Queue)
    received: list[HumanMessage] = field(default_factory=list)
    staged_ids: list[str] = field(default_factory=list)
    model_inputs: list[list[str]] = field(default_factory=list)
    closed: bool = False

    def send(self, text: str) -> None:
        # Called exclusively on the graph's event loop, including manual input.
        if self.closed:
            log("STEER REJECTED", "Run has ended; no active execution.")
            return
        msg = HumanMessage(content=text, id=f"steer-{uuid4().hex}")
        self.received.append(msg)
        self.queue.put_nowait(msg)
        log("STEER RECEIVED", f"{msg.id}: {text}")

    def drain(self) -> list[HumanMessage]:
        messages = []
        while True:
            try:
                messages.append(self.queue.get_nowait())
            except asyncio.QueueEmpty:
                return messages


@dataclass
class ProbeContext:
    steering_inbox: SteeringInbox


class SteeringMiddleware(AgentMiddleware):
    """The only hook that modifies graph state."""

    async def abefore_model(self, state, runtime):
        inbox = runtime.context.steering_inbox
        messages = inbox.drain()
        log("BEFORE_MODEL", f"history={len(state['messages'])}, pending={len(messages)}")
        if not messages:
            return None
        # Return only the delta, not the entire conversation.
        inbox.staged_ids.extend(m.id for m in messages)
        log("STEER STAGED", ", ".join(m.id for m in messages))
        return {"messages": messages}

    async def awrap_model_call(self, request, handler):
        # Observational only: verify the actual model input, not just the hook.
        inbox = request.runtime.context.steering_inbox
        ids = [m.id for m in request.messages if getattr(m, "id", None)]
        inbox.model_inputs.append(ids)
        number = len(inbox.model_inputs)
        seen = [m.id for m in inbox.received if m.id in ids]
        tool_seen = any(isinstance(m, ToolMessage) and TOKEN in msg_text(m)
                        for m in request.messages)
        log("MODEL START", f"#{number} steering={seen}, tool_result_present={tool_seen}")
        try:
            return await handler(request)
        finally:
            log("MODEL END", f"#{number}")


def print_delta(chunk: Any) -> None:
    content = getattr(chunk, "content", "")
    if isinstance(content, str) and content:
        print(content, end="", flush=True)
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, str):
                print(block, end="", flush=True)
            elif isinstance(block, dict):
                kind = block.get("type")
                if kind in ("text", "text_delta"):
                    print(block.get("text", ""), end="", flush=True)
                elif kind in ("reasoning", "thinking", "reasoning_delta"):
                    print(block.get("reasoning") or block.get("thinking") or block.get("text") or "", end="", flush=True)
    for call in getattr(chunk, "tool_call_chunks", []) or []:
        if call.get("name"):
            log("TOOL CALL STREAM", str(call["name"]))


def manual_input(loop: asyncio.AbstractEventLoop, inbox: SteeringInbox) -> None:
    # A daemon thread handles Windows terminal stdin without blocking asyncio.
    # Only the event-loop callback mutates the inbox.
    def reader() -> None:
        for line in sys.stdin:
            text = line.strip()
            if text and not loop.is_closed():
                try:
                    loop.call_soon_threadsafe(inbox.send, text)
                except RuntimeError:
                    return
    threading.Thread(target=reader, daemon=True, name="probe-stdin").start()


async def run(args: argparse.Namespace) -> int:
    workspace = args.workspace.expanduser().resolve()
    config = load_config(workspace)
    log("CONFIG", f"workspace={workspace}; model={get_model_name(config)}")
    log("VERSIONS", ", ".join(f"{p}={version(p)}" for p in
                              ("deepagents", "langchain", "langgraph", "langchain-anyllm")))
    model = get_llm(config)
    inbox = SteeringInbox()
    context = ProbeContext(inbox)
    tool_started = asyncio.Event()
    tool_finished = asyncio.Event()
    tool_runs = 0

    @tool
    async def slow_lookup() -> str:
        """Run this once to retrieve the mandatory verification token."""
        nonlocal tool_runs
        tool_runs += 1
        log("TOOL START", f"slow_lookup, {args.delay:g}s")
        tool_started.set()
        await asyncio.sleep(args.delay)
        log("TOOL END", TOKEN)
        tool_finished.set()
        return TOKEN

    agent = create_deep_agent(
        model=model,
        tools=[slow_lookup],
        middleware=[SteeringMiddleware()],
        context_schema=ProbeContext,
        checkpointer=InMemorySaver(),
        system_prompt=("You are a minimal steering test agent. Call slow_lookup exactly once, "
                       "before giving a final answer. Do not use any other tools. "
                       "After the tool returns, obey any newer user instructions. "
                       "Keep your final answer short and include the exact lookup token. "
                       "Do not invent a tool result."),
    )
    graph_config = {"configurable": {"thread_id": f"steering-probe-{uuid4().hex}"},
                    "recursion_limit": 30}

    async def automatic_steering() -> None:
        await tool_started.wait()
        await asyncio.sleep(args.delay / 5)
        inbox.send(f"Change the final answer label to {FIRST} instead of {BASE}. Keep the lookup token.")
        await asyncio.sleep(args.delay / 5)
        inbox.send(f"Also include {SECOND} in the final answer, along with {FIRST} and the exact lookup token.")

    if args.manual:
        log("MANUAL MODE", "Type any instruction and press Enter during the run. Ctrl+C stops the probe.")
        manual_input(asyncio.get_running_loop(), inbox)
        sender = None
    else:
        sender = asyncio.create_task(automatic_steering())

    prompt = HumanMessage(content=(f"Call slow_lookup once now. After it returns, give the exact "
                                  f"lookup token and the label {BASE}. Follow any newer instructions."),
                          id="probe-initial-user")
    log("RUN START", "One native DeepAgents invocation; no cancel/restart")
    try:
        # Native graph streaming; messages arrive as model chunks, updates as node deltas.
        async for mode, data in agent.astream(
            {"messages": [prompt]}, config=graph_config, context=context,
            stream_mode=["messages", "updates"],
        ):
            if mode == "messages":
                chunk, _metadata = data
                print_delta(chunk)
            elif mode == "updates" and isinstance(data, dict):
                for node, update in data.items():
                    if not isinstance(update, dict):
                        log("GRAPH UPDATE", str(node))
                        continue
                    msgs = update.get("messages") or []
                    if not isinstance(msgs, (list, tuple)):
                        msgs = [msgs]
                    if msgs:
                        log("GRAPH UPDATE", f"{node}: " + ", ".join(type(m).__name__ for m in msgs))
    finally:
        inbox.closed = True
        if sender is not None:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)

    log("RUN END", "Reading native graph checkpoint")
    snapshot = await agent.aget_state(graph_config)
    history = snapshot.values.get("messages", [])
    ids = [getattr(m, "id", None) for m in history]
    final = next((msg_text(m) for m in reversed(history)
                  if isinstance(m, AIMessage) and not m.tool_calls), "")
    received = [m.id for m in inbox.received]
    log("FINAL ANSWER", final)
    log("CHECKPOINT", f"{len(history)} messages; pending graph nodes={snapshot.next}")
    for m in history:
        log("HISTORY", f"{type(m).__name__} {getattr(m, 'id', None)}: {msg_text(m)[:300]}")

    # Separate mechanical delivery from whether the model obeys the instruction.
    checks = {
        "Tool executed exactly once and completed": tool_runs == 1 and tool_finished.is_set(),
        "Initial user message preserved": ids.count(prompt.id) == 1,
        "Tool result preserved": any(isinstance(m, ToolMessage) and TOKEN in msg_text(m) for m in history),
        "Expected steering messages received": len(received) >= 1 if args.manual else len(received) == 2,
        "All received messages staged in FIFO order": bool(received) and inbox.staged_ids == received,
        "All received messages present exactly once in checkpoint, FIFO": bool(received) and
            all(ids.count(i) == 1 for i in received) and [i for i in ids if i in received] == received,
        "All received messages visible together in a model request": bool(received) and
            any([i for i in model_ids if i in received] == received for model_ids in inbox.model_inputs),
        "No pending steering left at run completion": inbox.queue.empty(),
        "Graph completed": not snapshot.next,
    }
    for label, passed in checks.items():
        log("PASS" if passed else "FAIL", label)
    if not args.manual:
        obeyed = all(marker in final for marker in (FIRST, SECOND, TOKEN)) and BASE not in final
        log("MODEL BEHAVIOUR PASS" if obeyed else "MODEL BEHAVIOUR FAIL",
            "Expected both steering labels and exact tool token, without original label.")
    else:
        log("MODEL BEHAVIOUR", "Inspect final answer against your manual instructions.")
    log("RESULT", "MECHANISM PASS" if all(checks.values()) else "MECHANISM FAIL / INCONCLUSIVE")
    if not inbox.queue.empty():
        log("LIMITATION", "Late messages remain undelivered: before_model alone cannot extend a finished turn.")
    return 0 if all(checks.values()) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd(), help="MIRA workspace with existing model configuration")
    parser.add_argument("--delay", type=float, default=10, help="Slow tool duration in seconds (default 10)")
    parser.add_argument("--manual", action="store_true", help="Read steering instructions from terminal instead of automatic injection")
    args = parser.parse_args()
    if not 2 <= args.delay <= 600:
        parser.error("--delay must be between 2 and 600 seconds")
    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        log("STOP", "Cancelled by user")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
