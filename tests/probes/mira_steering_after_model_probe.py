"""MIRA steering probe 2: native after_model routing. Run from your MIRA workspace.

    python tests/probes/mira_steering_after_model_probe.py
    python tests/probes/mira_steering_after_model_probe.py --manual --delay 5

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
from langchain.agents.middleware import AgentMiddleware, hook_config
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
    final_model_started: asyncio.Event = field(default_factory=asyncio.Event)
    active_model: int | None = None
    target_model: int | None = None
    receipt_models: dict[str, int | None] = field(default_factory=dict)
    jumps: list[list[str]] = field(default_factory=list)
    tool_call_boundaries: int = 0

    def send(self, text: str) -> None:
        # Called exclusively on the graph's event loop, including manual input.
        if self.closed:
            log("STEER REJECTED", "Run has ended; no active execution.")
            return
        msg = HumanMessage(content=text, id=f"steer-{uuid4().hex}")
        self.received.append(msg)
        self.receipt_models[msg.id] = self.active_model
        self.queue.put_nowait(msg)
        log("STEER RECEIVED", f"{msg.id} during model #{self.active_model}: {text}")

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
    """Deliver in before_model; extend only a terminal model response."""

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

    @hook_config(can_jump_to=["model"])
    async def aafter_model(self, state, runtime):
        inbox = runtime.context.steering_inbox
        last = state["messages"][-1]
        pending = [m.id for m in inbox.received if m.id not in inbox.staged_ids]
        has_tools = isinstance(last, AIMessage) and bool(last.tool_calls)
        log("AFTER_MODEL", f"pending={len(pending)}, tool_calls={has_tools}")
        if has_tools:
            inbox.tool_call_boundaries += 1
            log("ROUTE", "Normal tool execution; no jump")
            return None
        if isinstance(last, AIMessage) and pending:
            inbox.jumps.append(pending)
            log("ROUTE", "jump_to=model; next before_model will drain inbox")
            return {"jump_to": "model"}
        return None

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
        inbox.active_model = number
        if tool_seen and inbox.target_model is None:
            inbox.target_model = number
            inbox.final_model_started.set()
        try:
            return await handler(request)
        finally:
            inbox.active_model = None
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
        # Trigger on the first actual model request AFTER the tool result,
        # not on elapsed wall time or tool start. This is the expected final call.
        await inbox.final_model_started.wait()
        await asyncio.sleep(args.steer_delay)
        if inbox.active_model != inbox.target_model or inbox.active_model is None:
            log("AUTO STEER MISSED", "Target model already finished. Rerun with --steer-delay 0 or use a slower model.")
            return
        inbox.send(f"Change the final answer label to {FIRST} instead of {BASE}. Keep the lookup token.")
        inbox.send(f"Also include {SECOND} in the final answer, along with {FIRST} and the exact lookup token.")

    if args.manual:
        log("MANUAL MODE", "Wait for MODEL START #2, then type an instruction and press Enter. Ctrl+C stops the probe.")
        manual_input(asyncio.get_running_loop(), inbox)
        sender = None
    else:
        sender = asyncio.create_task(automatic_steering())

    prompt = HumanMessage(content=(f"Call slow_lookup once now. After it returns, give the exact "
                                  f"lookup token and the label {BASE}. Follow any newer instructions."),
                          id="probe-initial-user")
    log("RUN START", "One native DeepAgents invocation; test after_model -> before_model; no cancel/restart")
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

    # A genuine test must receive steering inside the target model call and
    # show that it did not enter that already-dispatched model request.
    target = inbox.target_model
    target_ids = inbox.model_inputs[target - 1] if target is not None else []
    during_target = [i for i in received if inbox.receipt_models.get(i) == target and target is not None]
    ai_final_indices = [n for n, m in enumerate(history) if isinstance(m, AIMessage) and not m.tool_calls]
    steer_indices = [n for n, m in enumerate(history) if getattr(m, "id", None) in during_target]
    log("ROUTING SUMMARY", f"target_model={target}; received_during_target={during_target}; jumps={inbox.jumps}; model_calls={len(inbox.model_inputs)}")
    # Separate mechanical delivery from whether the model obeys the instruction.
    checks = {
        "Initial tool call followed normal route": inbox.tool_call_boundaries == 1,
        "Steering received during target model call": bool(during_target) and (args.manual or during_target == received),
        "Steering absent from already-dispatched model request": bool(during_target) and all(i not in target_ids for i in during_target),
        "Native after_model requested another model iteration": bool(during_target) and any(all(i in jump for i in during_target) for jump in inbox.jumps),
        "Provisional answer preserved before steering and revised answer after": bool(steer_indices) and any(n < min(steer_indices) for n in ai_final_indices) and any(n > max(steer_indices) for n in ai_final_indices),
        "Additional model call occurred": target is not None and len(inbox.model_inputs) > target,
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
        log("LIMITATION", "Late messages remain undelivered: after_model cannot catch messages arriving after its final routing decision.")
    return 0 if all(checks.values()) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd(), help="MIRA workspace with existing model configuration")
    parser.add_argument("--delay", type=float, default=3, help="Slow tool duration in seconds (default 3)")
    parser.add_argument("--steer-delay", type=float, default=0.25, help="Seconds after target model request begins (default 0.25)")
    parser.add_argument("--manual", action="store_true", help="Read steering instructions from terminal instead of automatic injection")
    args = parser.parse_args()
    if not 2 <= args.delay <= 600:
        parser.error("--delay must be between 2 and 600 seconds")
    if args.steer_delay < 0:
        parser.error("--steer-delay must be non-negative")
    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        log("STOP", "Cancelled by user")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
