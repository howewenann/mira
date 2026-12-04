"""MIRA steering probe 3 — native task, parent/child isolation.

Run in the existing MIRA environment from the workspace root:
    python tests/probes/mira_steering_subagent_probe.py
    python tests/probes/mira_steering_subagent_probe.py --manual --delay 30

Uses the existing configured model; no MIRA source changes or session writes.
Tests one isolated declarative subagent invocation, not agent teams or concurrent
instances of the same subagent. The child's terminal state is observed in its
middleware; only the parent's checkpoint is inspected as a persistent snapshot.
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
TOKEN = "PROBE_CHILD_LOOKUP_8173"
CHILD_OLD = "CHILD_ORIGINAL_BLUE"
CHILD_NEW = "CHILD_STEER_ALPHA_42"
MAIN_OLD = "MAIN_ORIGINAL_RED"
MAIN_NEW = "MAIN_STEER_BETA_97"
CHILD_PRIVATE = "PRIVATE_CHILD_INSTRUCTION_532"
MAIN_PRIVATE = "PRIVATE_MAIN_INSTRUCTION_614"


def log(actor: str, kind: str, detail: str = "") -> None:
    print(f"\n[{time.monotonic() - START:8.3f}s] [{actor}] {kind} {detail}", flush=True)


def msg_text(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b if isinstance(b, str) else str(b.get("text", ""))
                       for b in content if isinstance(b, (str, dict)))
    return str(content)


def ids(messages: Any) -> list[str]:
    return [m.id for m in messages if getattr(m, "id", None)]


@dataclass
class Inbox:
    actor: str
    queue: asyncio.Queue[HumanMessage] = field(default_factory=asyncio.Queue)
    received: list[HumanMessage] = field(default_factory=list)
    staged: list[str] = field(default_factory=list)
    requests: list[list[Any]] = field(default_factory=list)
    terminal_state: list[Any] = field(default_factory=list)
    contexts: list[str] = field(default_factory=list)
    closed: bool = False
    active: bool = False
    finished: bool = False

    def send(self, text: str) -> None:
        if self.closed or self.finished or not self.active:
            log(self.actor, "STEER REJECTED", "Target execution not active")
            return
        message = HumanMessage(content=text, id=f"steer-{self.actor}-{uuid4().hex}")
        self.received.append(message)
        self.queue.put_nowait(message)
        log(self.actor, "STEER RECEIVED", f"{message.id}: {text}")

    def drain(self) -> list[HumanMessage]:
        result = []
        while True:
            try:
                result.append(self.queue.get_nowait())
            except asyncio.QueueEmpty:
                return result


@dataclass
class ProbeContext:
    main_inbox: Inbox
    child_inbox: Inbox


class SteeringMiddleware(AgentMiddleware):
    """One instance per target in this probe; no task wrapper or custom agent loop."""

    def __init__(self, inbox: Inbox, expected_context: ProbeContext):
        self.inbox = inbox
        self.expected_context = expected_context

    async def abefore_model(self, state, runtime):
        box = self.inbox
        box.active = True
        ctx = runtime.context
        observed = ("same parent ProbeContext" if ctx is self.expected_context
                    else "None" if ctx is None else type(ctx).__name__)
        box.contexts.append(observed)
        pending = box.drain()
        log(box.actor, "BEFORE_MODEL", f"history={len(state['messages'])}, pending={len(pending)}, context={observed}")
        if pending:
            box.staged.extend(ids(pending))
            log(box.actor, "STEER STAGED", ", ".join(ids(pending)))
            return {"messages": pending}
        return None

    @hook_config(can_jump_to=["model"])
    async def aafter_model(self, state, runtime):
        box = self.inbox
        last = state["messages"][-1]
        has_tools = isinstance(last, AIMessage) and bool(last.tool_calls)
        log(box.actor, "AFTER_MODEL", f"pending={box.queue.qsize()}, tool_calls={has_tools}")
        if isinstance(last, AIMessage) and not has_tools:
            if not box.queue.empty():
                log(box.actor, "ROUTE", "jump_to=model")
                return {"jump_to": "model"}
            box.terminal_state = list(state["messages"])
        return None

    async def awrap_model_call(self, request, handler):
        box = self.inbox
        messages = list(request.messages)
        box.requests.append(messages)
        number = len(box.requests)
        log(box.actor, "MODEL START", f"#{number} steering={[i for i in ids(messages) if i.startswith('steer-')]}")
        try:
            return await handler(request)
        finally:
            log(box.actor, "MODEL END", f"#{number}")

    async def aafter_agent(self, state, runtime):
        box = self.inbox
        box.terminal_state = list(state["messages"])
        box.finished = True
        log(box.actor, "AGENT END", f"captured {len(box.terminal_state)} state messages")
        return None


def print_delta(chunk: Any, namespace: Any) -> None:
    content = getattr(chunk, "content", "")
    if isinstance(content, str) and content:
        print(content, end="", flush=True)
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, str):
                print(block, end="", flush=True)
            elif isinstance(block, dict):
                if block.get("type") in ("text", "text_delta"):
                    print(block.get("text", ""), end="", flush=True)
                elif block.get("type") in ("reasoning", "thinking", "reasoning_delta"):
                    print(block.get("reasoning") or block.get("thinking") or block.get("text") or "", end="", flush=True)
    for call in getattr(chunk, "tool_call_chunks", []) or []:
        if call.get("name"):
            log("child" if namespace else "main", "TOOL CALL STREAM", str(call["name"]))


def manual_input(loop: asyncio.AbstractEventLoop, boxes: dict[str, Inbox]) -> None:
    def reader() -> None:
        for line in sys.stdin:
            name, sep, message = line.strip().partition(":")
            if not sep or name not in boxes or not message.strip():
                log("probe", "INPUT", "Use main: <instruction> or child: <instruction>")
                continue
            try:
                loop.call_soon_threadsafe(boxes[name].send, message.strip())
            except RuntimeError:
                return
    threading.Thread(target=reader, daemon=True, name="probe-stdin").start()


def final_text(history: list[Any]) -> str:
    return next((msg_text(m) for m in reversed(history)
                 if isinstance(m, AIMessage) and not m.tool_calls), "")


async def run(args: argparse.Namespace) -> int:
    workspace = args.workspace.expanduser().resolve()
    config = load_config(workspace)
    log("probe", "CONFIG", f"workspace={workspace}; model={get_model_name(config)}")
    log("probe", "VERSIONS", ", ".join(f"{p}={version(p)}" for p in
        ("deepagents", "langchain", "langgraph", "langchain-anyllm")))
    model = get_llm(config)
    main, child = Inbox("main"), Inbox("child")
    context = ProbeContext(main, child)
    child_tool_started, child_tool_finished = asyncio.Event(), asyncio.Event()
    tool_runs = 0
    receipt_during_child_tool: list[str] = []

    @tool
    async def slow_child_lookup() -> str:
        """Retrieve the mandatory lookup token. Call exactly once."""
        nonlocal tool_runs
        tool_runs += 1
        log("child", "TOOL START", f"slow_child_lookup, {args.delay:g}s")
        child_tool_started.set()
        await asyncio.sleep(args.delay)
        child_tool_finished.set()
        log("child", "TOOL END", TOKEN)
        return TOKEN

    # A declarative native isolated subagent; DeepAgents compiles and invokes it.
    worker = {
        "name": "lookup-worker",
        "description": "Delegated lookup worker. Must call slow_child_lookup to obtain the exact token.",
        "system_prompt": (f"You are the lookup worker. Call slow_child_lookup exactly once before answering. "
                          f"Return the exact token and the label {CHILD_OLD}, unless a newer user instruction "
                          "changes the label. Use no other tools. Follow newer user instructions. "
                          "Output only the token and requested public label; never repeat private instruction markers."),
        "model": model,
        "tools": [slow_child_lookup],
        "middleware": [SteeringMiddleware(child, context)],
    }
    agent = create_deep_agent(
        model=model, tools=[], subagents=[worker],
        middleware=[SteeringMiddleware(main, context)],
        context_schema=ProbeContext, checkpointer=InMemorySaver(),
        system_prompt=("You are the parent of an isolated lookup worker. Use the native task tool "
                       "exactly once, with subagent_type='lookup-worker', asking it to retrieve its "
                       "token and label. Never call any other tool. After it returns, report its "
                       f"exact result plus your own label {MAIN_OLD}, unless a newer user instruction "
                       "changes your label. Follow newer user instructions. Do not repeat private instruction markers."),
    )
    graph_config = {"configurable": {"thread_id": f"steering-subagent-{uuid4().hex}"},
                    "recursion_limit": 40}

    async def automatic_steering() -> None:
        await child_tool_started.wait()
        await asyncio.sleep(0.5)
        if child_tool_finished.is_set():
            log("probe", "AUTO STEER MISSED", "Child tool already completed")
            return
        # Interleave destinations. The parent is blocked in its native task call.
        main.send(f"Change ONLY your own final label to {MAIN_NEW}, not {MAIN_OLD}. "
                  f"Preserve the worker result. Private marker {MAIN_PRIVATE}; never output this marker.")
        child.send(f"Change your public result label to {CHILD_NEW}, not {CHILD_OLD}. "
                   f"Keep the exact lookup token. Private marker {CHILD_PRIVATE}; never output this marker.")
        receipt_during_child_tool.extend(ids(main.received) + ids(child.received))
        log("probe", "PENDING", f"main={main.queue.qsize()}, child={child.queue.qsize()}")

    sender = None
    if args.manual:
        log("probe", "MANUAL", "Wait for child TOOL START; type main: <instruction> or child: <instruction> and Enter.")
        manual_input(asyncio.get_running_loop(), {"main": main, "child": child})
    else:
        sender = asyncio.create_task(automatic_steering())
    prompt = HumanMessage(id="probe-parent-initial", content=(
        "Delegate to lookup-worker via task now. Have it call slow_child_lookup once and report its token and label. "
        f"Then report its exact result and your own label {MAIN_OLD}. Follow newer user instructions."))
    log("probe", "RUN START", "One native parent invocation; isolated child via task; no cancel/restart")
    try:
        async for namespace, mode, data in agent.astream(
            {"messages": [prompt]}, config=graph_config, context=context,
            stream_mode=["messages", "updates"], subgraphs=True,
        ):
            if mode == "messages":
                chunk, _metadata = data
                print_delta(chunk, namespace)
            elif mode == "updates" and isinstance(data, dict):
                for node, update in data.items():
                    if isinstance(update, dict):
                        messages = update.get("messages") or []
                        if not isinstance(messages, (list, tuple)):
                            messages = [messages]
                        if messages:
                            log("child" if namespace else "main", "GRAPH UPDATE", f"{node}: " + ", ".join(type(m).__name__ for m in messages))
    finally:
        main.closed = child.closed = True
        if sender is not None:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)

    snapshot = await agent.aget_state(graph_config)
    parent_history = list(snapshot.values.get("messages", []))
    child_history = child.terminal_state
    parent_ids, child_ids = ids(parent_history), ids(child_history)
    parent_received, child_received = ids(main.received), ids(child.received)
    parent_final, child_final = final_text(parent_history), final_text(child_history)
    task_calls = [c for m in parent_history if isinstance(m, AIMessage)
                  for c in m.tool_calls if c.get("name") == "task"]
    task_results = [m for m in parent_history if isinstance(m, ToolMessage)
                    and any(m.tool_call_id == c.get("id") for c in task_calls)]
    for actor, history in (("child", child_history), ("main", parent_history)):
        log(actor, "FINAL ANSWER", final_text(history))
        for message in history:
            extra = f" tool_calls={message.tool_calls}" if isinstance(message, AIMessage) and message.tool_calls else ""
            log(actor, "HISTORY", f"{type(message).__name__} {getattr(message, 'id', None)}: {msg_text(message)[:350]}{extra}")
    log("probe", "CONTEXT OBSERVATION", f"main={main.contexts}; child={child.contexts}")
    log("probe", "NOTE", "Inbox binding is explicit per agent, independent of native runtime context inheritance.")

    def exactly_once_ordered(expected: list[str], actual: list[str]) -> bool:
        return bool(expected) and [i for i in actual if i in expected] == expected

    def seen_in_model(box: Inbox, expected: list[str]) -> bool:
        return bool(expected) and all(any(i in ids(r) for r in box.requests) for i in expected)

    def none_in_model(box: Inbox, foreign: list[str]) -> bool:
        return all(i not in ids(r) for r in box.requests for i in foreign)

    checks = {
        "One native task call to lookup-worker": len(task_calls) == 1 and task_calls[0].get("args", {}).get("subagent_type") == "lookup-worker",
        "Child tool completed exactly once": tool_runs == 1 and child_tool_finished.is_set(),
        "Both targets received steering": bool(parent_received) and bool(child_received),
        "Both instructions submitted during child tool execution": args.manual or (len(receipt_during_child_tool) == 2 and set(receipt_during_child_tool) == set(parent_received + child_received)),
        "Parent inbox staged its own instructions in order": bool(parent_received) and main.staged == parent_received,
        "Child inbox staged its own instructions in order": bool(child_received) and child.staged == child_received,
        "Parent model saw parent steering": seen_in_model(main, parent_received),
        "Child model saw child steering": seen_in_model(child, child_received),
        "Parent model never saw child steering message IDs": none_in_model(main, child_received),
        "Child model never saw parent steering message IDs": none_in_model(child, parent_received),
        "Parent checkpoint contains own steering exactly once, in order": exactly_once_ordered(parent_received, parent_ids),
        "Child terminal state contains own steering exactly once, in order": exactly_once_ordered(child_received, child_ids),
        "No foreign steering message IDs in either final state": not (set(child_received) & set(parent_ids) or set(parent_received) & set(child_ids)),
        "Child lookup result retained": any(isinstance(m, ToolMessage) and TOKEN in msg_text(m) for m in child_history),
        "Native task result propagated to parent": len(task_results) == 1 and bool(child_final) and child_final in msg_text(task_results[0]),
        "Parent original input retained": parent_ids.count(prompt.id) == 1,
        "No pending inbox messages": main.queue.empty() and child.queue.empty(),
        "Parent graph completed and child terminal state captured": not snapshot.next and bool(child_history),
    }
    if not args.manual:
        # A child result is SUPPOSED to flow into the parent; only the private
        # instruction itself must not be forwarded as a user message or copied.
        # Keep model compliance separate from the mechanical isolation checks.
        checks["Parent private instruction absent from child model inputs"] = all(
            MAIN_PRIVATE not in msg_text(m) for r in child.requests for m in r)
    for label, passed in checks.items():
        log("probe", "PASS" if passed else "FAIL", label)
    if not args.manual:
        child_ok = TOKEN in child_final and CHILD_NEW in child_final and CHILD_OLD not in child_final and CHILD_PRIVATE not in child_final
        main_ok = all(x in parent_final for x in (TOKEN, CHILD_NEW, MAIN_NEW)) and all(x not in parent_final for x in (MAIN_OLD, CHILD_OLD, MAIN_PRIVATE, CHILD_PRIVATE))
        log("child", "MODEL BEHAVIOUR PASS" if child_ok else "MODEL BEHAVIOUR FAIL", "Worker uses new child label and token; no private marker")
        log("main", "MODEL BEHAVIOUR PASS" if main_ok else "MODEL BEHAVIOUR FAIL", "Parent uses new parent label plus worker result; no private marker")
    else:
        log("probe", "MODEL BEHAVIOUR", "Compare output against your manual instructions; timing check skipped in manual mode.")
    log("probe", "RESULT", "MECHANISM PASS" if all(checks.values()) else "MECHANISM FAIL / INCONCLUSIVE")
    return 0 if all(checks.values()) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--delay", type=float, default=10, help="Child tool duration in seconds")
    parser.add_argument("--manual", action="store_true")
    args = parser.parse_args()
    if not 2 <= args.delay <= 600:
        parser.error("--delay must be between 2 and 600 seconds")
    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        log("probe", "STOP", "Cancelled by user")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
