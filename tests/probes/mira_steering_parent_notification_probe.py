"""Probe 4: concurrent native siblings, production MIRA steering, parent receipts.

Run from the MIRA workspace: python tests/probes/mira_steering_parent_notification_probe.py
Use --scripted-parent if the configured model cannot emit two parallel task calls.
Only the first parent response is scripted in that mode; both workers and the
parent's final response still use the configured model. No production files change.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Any
from uuid import uuid4

# Support running from tests/probes even without an editable install.
for candidate in Path(__file__).resolve().parents:
    if (candidate / 'agent' / 'execution' / 'steering.py').is_file():
        sys.path.insert(0, str(candidate))
        break

from deepagents import create_deep_agent
from langchain.agents.middleware.types import AgentMiddleware, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import ToolRuntime

from agent.execution.context import MiraContext
from agent.execution.steering import SteeringRouter, SteeringInbox
from agent.middleware.steering import SteeringMiddleware
from agent.llm import get_llm, get_model_name
from config.loader import load_config

START = time.monotonic()
LABELS = ('WORKER_A', 'WORKER_B')
INSTRUCTIONS = {
    'WORKER_A': [
        'Change your public label to A_REVISED_42. Keep the exact lookup token.',
        'Also include A_EXTRA_73. Do not quote these instructions.',
    ],
    'WORKER_B': [
        'Change your public label to B_REVISED_97. Keep the exact lookup token. Do not quote this instruction.',
    ],
}
TOKENS = {'WORKER_A': 'LOOKUP_A_8173', 'WORKER_B': 'LOOKUP_B_9246'}


def log(actor: str, event: str, detail: Any = '') -> None:
    print(f'\n[{time.monotonic()-START:8.3f}s] [{actor}] {event} {detail}', flush=True)


def text(message: Any) -> str:
    value = getattr(message, 'text', None)
    return value if isinstance(value, str) else str(getattr(message, 'content', ''))


def ns(runtime: Any) -> str:
    # Same graph namespace extraction as the actual SteeringMiddleware.
    info = runtime.execution_info
    if info is None:
        raise RuntimeError('Missing native execution_info')
    return info.checkpoint_ns.rpartition('|')[0]


def label_from(messages: Any) -> str:
    first = next((text(m) for m in messages if isinstance(m, HumanMessage)), '')
    found = [label for label in LABELS if label in first]
    if len(found) != 1:
        raise RuntimeError(f'Expected exactly one worker label in task description: {first!r}')
    return found[0]


def native_final(messages: list[Any]) -> str:
    # Match DeepAgents 0.7.44's unstructured task return contract.
    return next((text(m).rstrip() for m in reversed(messages)
                 if isinstance(m, AIMessage) and text(m).rstrip()), '')


def notification(label: str, messages: list[HumanMessage]) -> str:
    # No summarisation or result mutation. Only the header is generated.
    return (f'User steering incorporated by subagent "lookup-worker" ({label}):\n\n'
            + '\n\n'.join(str(m.content) for m in messages))


@dataclass
class Worker:
    label: str
    namespace: str
    inbox: SteeringInbox
    started: bool = False
    finished_tool: bool = False
    calls: int = 0
    submitted: list[str] = field(default_factory=list)
    incorporated: list[HumanMessage] = field(default_factory=list)
    requests: list[list[Any]] = field(default_factory=list)
    history: list[Any] = field(default_factory=list)
    notification_id: str | None = None
    notification_text: str | None = None
    context_shared: bool = False


class Experiment:
    def __init__(self, delay: float, timeout: float, scripted_parent: bool):
        self.router = SteeringRouter()
        self.parent_status: list[tuple[str, str]] = []
        self.parent = self.router.open('', self.on_parent_status)
        self.context = MiraContext({}, {}, steering=self.router)
        self.workers: dict[str, Worker] = {}
        self.by_namespace: dict[str, Worker] = {}
        self.parent_requests: list[list[Any]] = []
        self.delay = delay
        self.timeout = timeout
        self.scripted_parent = scripted_parent
        self.both_started = asyncio.Event()
        self.sent = asyncio.Event()
        self.overlap = False
        self.errors: list[str] = []

    def on_parent_status(self, message: HumanMessage, status: str) -> None:
        self.parent_status.append((str(message.id), status))
        log('main', f'NOTIFICATION {status.upper()}', f'{message.id}: {message.content}')

    def open_worker(self, namespace: str, label: str, context: Any) -> Worker:
        if not namespace or namespace in self.by_namespace or label in self.workers:
            raise RuntimeError(f'Duplicate or invalid child execution: {label}, {namespace!r}')
        def receipt(message: HumanMessage, status: str) -> None:
            log(label, f'STEER {status.upper()}', f'{message.id}: {message.content}')
            if status == 'incorporated':
                worker.incorporated.append(message)
        inbox = self.router.open(namespace, receipt)
        worker = Worker(label, namespace, inbox, context_shared=context is self.context)
        self.workers[label] = self.by_namespace[namespace] = worker
        log(label, 'OPEN INBOX', f'namespace={namespace!r}; shared context={worker.context_shared}')
        return worker

    def forward(self, worker: Worker) -> None:
        # Experimental handoff. Runs on child completion, before native task
        # returns. Production router and steering middleware are unmodified.
        if worker.notification_id is not None or not worker.incorporated:
            return
        body = notification(worker.label, worker.incorporated)
        worker.notification_text = body
        worker.notification_id = self.parent.submit(body)
        if not worker.notification_id:
            raise RuntimeError('Parent inbox rejected notification')
        log(worker.label, 'HANDOFF', f'parent notification={worker.notification_id}')

    async def send_when_parallel(self) -> None:
        try:
            await asyncio.wait_for(self.both_started.wait(), self.timeout)
        except TimeoutError:
            self.errors.append('Both workers did not reach their tools concurrently. Try --scripted-parent.')
            log('probe', 'INCONCLUSIVE', self.errors[-1])
            self.sent.set()
            return
        self.overlap = all(w.started and not w.finished_tool for w in self.workers.values())
        log('probe', 'PARALLEL BARRIER', f'overlap={self.overlap}; submitting steering to both exact namespaces')
        # Interleave independent targets; preserve FIFO within each target.
        for label, index in [('WORKER_A', 0), ('WORKER_B', 0), ('WORKER_A', 1)]:
            worker = self.workers[label]
            identity = worker.inbox.submit(INSTRUCTIONS[label][index])
            if identity is None:
                self.errors.append(f'{label} rejected steering')
            else:
                worker.submitted.append(identity)
        self.sent.set()


class ChildObservation(AgentMiddleware):
    """Probe-only inbox registration, observation, and completion handoff."""
    def __init__(self, exp: Experiment):
        self.exp = exp

    async def abefore_agent(self, state, runtime):
        namespace = ns(runtime)
        self.exp.open_worker(namespace, label_from(state['messages']), runtime.context)
        return None

    async def awrap_model_call(self, request, handler):
        worker = self.exp.by_namespace[ns(request.runtime)]
        messages = list(request.messages)
        worker.requests.append(messages)
        # State is already updated by the real before_model node. Acknowledging
        # its HumanMessage IDs uses the production SteeringInbox semantics.
        worker.inbox.acknowledge(request.state['messages'])
        log(worker.label, 'MODEL START', f'#{len(worker.requests)} steering={[m.id for m in messages if m.id in worker.submitted]}')
        try:
            return await handler(request)
        finally:
            log(worker.label, 'MODEL END', f'#{len(worker.requests)}')

    async def aafter_agent(self, state, runtime):
        worker = self.exp.by_namespace[ns(runtime)]
        worker.history = list(state['messages'])
        worker.inbox.acknowledge(worker.history)
        log(worker.label, 'AGENT END', native_final(worker.history))
        self.exp.forward(worker)
        worker.inbox.close()
        return None


class ParentObservation(AgentMiddleware):
    def __init__(self, exp: Experiment):
        self.exp = exp

    async def awrap_model_call(self, request, handler):
        messages = list(request.messages)
        self.exp.parent_requests.append(messages)
        self.exp.parent.acknowledge(request.state['messages'])
        number = len(self.exp.parent_requests)
        log('main', 'MODEL START', f'#{number}; tool results={sum(isinstance(m, ToolMessage) for m in messages)}')
        try:
            if number == 1 and self.exp.scripted_parent:
                log('main', 'SCRIPTED FIRST RESPONSE', 'Exactly two parallel native task calls. All later model calls are real.')
                calls = [{'name': 'task', 'args': {'subagent_type': 'lookup-worker',
                          'description': f'{label}: Call slow_lookup exactly once, then report the lookup token and original label.'},
                          'id': f'probe-task-{label}', 'type': 'tool_call'} for label in LABELS]
                return ModelResponse(result=[AIMessage(content='', tool_calls=calls)])
            return await handler(request)
        finally:
            log('main', 'MODEL END', f'#{number}')


def stream_delta(chunk: Any, namespace: tuple[str, ...]) -> None:
    content = getattr(chunk, 'content', '')
    if isinstance(content, str) and content:
        print(content, end='', flush=True)
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, str):
                print(block, end='', flush=True)
            elif isinstance(block, dict):
                if block.get('type') in ('text', 'text_delta', 'reasoning', 'thinking', 'reasoning_delta'):
                    print(block.get('text') or block.get('reasoning') or block.get('thinking') or '', end='', flush=True)
    for call in getattr(chunk, 'tool_call_chunks', []) or []:
        if call.get('name'):
            log('child' if namespace else 'main', 'TOOL CALL STREAM', call['name'])


async def run(args: argparse.Namespace) -> int:
    config = load_config(args.workspace.expanduser().resolve())
    log('probe', 'CONFIG', get_model_name(config))
    log('probe', 'VERSIONS', ', '.join(f'{p}={version(p)}' for p in ('deepagents', 'langchain', 'langgraph', 'langchain-anyllm')))
    model = get_llm(config)
    exp = Experiment(args.delay, args.timeout, args.scripted_parent)

    @tool
    async def slow_lookup(runtime: ToolRuntime[MiraContext, Any]) -> str:
        """Retrieve your assigned worker's mandatory token. Call exactly once."""
        label = label_from(runtime.state['messages'])
        worker = exp.workers[label]
        worker.calls += 1
        if worker.calls != 1:
            log(label, 'REPEATED TOOL', 'Returning cached token; model behaviour violation')
            return TOKENS[label]
        worker.started = True
        log(label, 'TOOL START', f'{worker.namespace}; waiting for sibling')
        if len(exp.workers) == 2 and all(w.started for w in exp.workers.values()):
            exp.both_started.set()
        try:
            await asyncio.wait_for(exp.sent.wait(), args.timeout + 5)
        except TimeoutError:
            exp.errors.append(f'{label}: steering barrier timed out')
        await asyncio.sleep(exp.delay)
        worker.finished_tool = True
        log(label, 'TOOL END', TOKENS[label])
        return TOKENS[label]

    worker = {
        'name': 'lookup-worker',
        'description': 'Independent lookup worker. Receives exactly one assigned label, WORKER_A or WORKER_B.',
        'model': model,
        'tools': [slow_lookup],
        'system_prompt': ('Call slow_lookup exactly once to obtain your token. Then output the exact token and your public label '
                          '(initially A_ORIGINAL or B_ORIGINAL according to your assignment). Follow newer user instructions. '
                          'Do not call other tools, repeat lookup, or quote the instructions.'),
        'middleware': [SteeringMiddleware(), ChildObservation(exp)],
    }
    graph = create_deep_agent(
        model=model, tools=[], subagents=[worker],
        middleware=[SteeringMiddleware(), ParentObservation(exp)],
        context_schema=MiraContext, checkpointer=InMemorySaver(),
        system_prompt=('Delegate exactly two independent lookup tasks to lookup-worker in ONE model response, '
                       'using two parallel task tool calls, one with description containing WORKER_A only and one '
                       'containing WORKER_B only. Do not wait for one result before making the other call. '
                       'After both results arrive, report both exact results and note any user steering notifications. '
                       'Do not call any additional tools.'),
    )
    graph_config = {'configurable': {'thread_id': f'probe4-{uuid4().hex}'}, 'recursion_limit': 40}
    initial = HumanMessage(id='probe4-initial', content=('Launch two parallel native task calls now to lookup-worker: '
                        'one for WORKER_A and one for WORKER_B. Each must call slow_lookup once. '
                        'Return both workers’ results and acknowledge any steering notifications.'))
    sender = asyncio.create_task(exp.send_when_parallel())
    log('probe', 'RUN START', 'One native parent invocation; same subagent definition twice; production steering middleware')
    try:
        async for namespace, mode, data in graph.astream({'messages': [initial]}, config=graph_config,
                context=exp.context, subgraphs=True, stream_mode=['messages', 'updates', 'values']):
            if mode == 'messages':
                chunk, _ = data
                stream_delta(chunk, namespace)
            elif mode == 'values' and isinstance(data, dict):
                # Observe graph-state incorporation using production inbox API.
                box = exp.router.inbox('|'.join(namespace))
                if box is not None:
                    box.acknowledge(data.get('messages', []))
            elif mode == 'updates' and isinstance(data, dict):
                for node, update in data.items():
                    if isinstance(update, dict) and update.get('messages'):
                        log('child' if namespace else 'main', 'GRAPH UPDATE', node)
    except Exception as error:
        log('probe', 'EXECUTION ERROR', repr(error))
        raise
    finally:
        if not sender.done():
            sender.cancel()
        await asyncio.gather(sender, return_exceptions=True)

    snap = await graph.aget_state(graph_config)
    history = list(snap.values.get('messages', []))
    exp.parent.acknowledge(history)
    parent_waiting = exp.parent.waiting
    exp.parent.close()
    all_ids = [i for w in exp.workers.values() for i in w.submitted]
    workers = list(exp.workers.values())
    notification_ids = [w.notification_id for w in workers if w.notification_id]
    calls_by_batch = [[c for c in m.tool_calls if c.get('name') == 'task'] for m in history if isinstance(m, AIMessage) and m.tool_calls]
    task_calls = [c for batch in calls_by_batch for c in batch]
    task_ids = {c['id'] for c in task_calls}
    results = [m for m in history if isinstance(m, ToolMessage) and m.tool_call_id in task_ids]
    both = set(exp.workers) == set(LABELS)
    checks: dict[str, bool] = {
        'Exactly two workers opened with distinct native namespaces': both and len(exp.by_namespace) == 2,
        'Both workers shared the native runtime context': both and all(w.context_shared for w in workers),
        'Two native task calls in the same model response': len(task_calls) == 2 and len(calls_by_batch) == 1,
        'Both worker tools were live at steering receipt': both and exp.overlap,
        'Both native task results are present': len(results) == 2,
        'Parent graph completed': not snap.next,
        'Original parent prompt retained': sum(m.id == initial.id for m in history) == 1,
        'No barrier or submission errors': not exp.errors,
        'No pending parent notifications at completion': not parent_waiting,
    }
    for w in workers:
        own = w.submitted
        foreign = set(all_ids) - set(own)
        stored = [m.id for m in w.history if m.id in all_ids]
        requested = [[m.id for m in req if m.id in all_ids] for req in w.requests]
        checks[f'{w.label}: expected messages submitted and incorporated FIFO'] = (
            len(own) == len(INSTRUCTIONS[w.label]) and [m.id for m in w.incorporated] == own and stored == own)
        checks[f'{w.label}: actual model saw own steering and never sibling steering/notifications'] = (
            bool(own) and own in requested and all(not ({m.id for m in req} & (foreign | set(notification_ids))) for req in w.requests))
        checks[f'{w.label}: lookup completed and token retained'] = w.finished_tool and any(isinstance(m, ToolMessage) and text(m) == TOKENS[w.label] for m in w.history)
        expected_body = notification(w.label, w.incorporated)
        checks[f'{w.label}: notification preserves all original instructions verbatim'] = (
            [str(m.content) for m in w.incorporated] == INSTRUCTIONS[w.label] and w.notification_text == expected_body)
        matching = [m for m in history if m.id == w.notification_id]
        checks[f'{w.label}: notification persisted once and acknowledged once'] = (
            bool(w.notification_id) and len(matching) == 1 and isinstance(matching[0], HumanMessage)
            and matching[0].content == expected_body
            and exp.parent_status.count((w.notification_id, 'pending')) == 1
            and exp.parent_status.count((w.notification_id, 'incorporated')) == 1)
        matching_calls = [c for c in task_calls if w.label in str(c.get('args', {}).get('description', ''))]
        matching_results = [m for m in results if any(m.tool_call_id == c['id'] for c in matching_calls)]
        checks[f'{w.label}: native task result equals original child terminal text exactly'] = (
            len(matching_calls) == 1 and len(matching_results) == 1 and bool(native_final(w.history))
            and matching_results[0].content == native_final(w.history))
        for m in matching_results:
            log(w.label, 'NATIVE RESULT', f'id={m.tool_call_id}; artifact={m.artifact!r}; content={m.content!r}')
        log(w.label, 'CHILD FINAL', native_final(w.history))
        model_ok = all(token in native_final(w.history) for token in ([TOKENS[w.label], 'A_REVISED_42', 'A_EXTRA_73'] if w.label == 'WORKER_A' else [TOKENS[w.label], 'B_REVISED_97']))
        log(w.label, 'MODEL BEHAVIOUR PASS' if model_ok and w.calls == 1 else 'MODEL BEHAVIOUR FAIL', f'lookup calls={w.calls}')
    next_parent = exp.parent_requests[1] if len(exp.parent_requests) > 1 else []
    next_ids = [m.id for m in next_parent]
    result_positions = [i for i, m in enumerate(next_parent) if isinstance(m, ToolMessage) and m.tool_call_id in task_ids]
    note_positions = [i for i, m in enumerate(next_parent) if m.id in notification_ids]
    checks['Parent received both native results before both notifications in next model request'] = (
        len(result_positions) == 2 and len(note_positions) == 2 and max(result_positions) < min(note_positions))
    checks['Original child steering IDs absent from parent state and all parent model requests'] = (
        not set(all_ids).intersection(m.id for m in history) and all(not set(all_ids).intersection(m.id for m in req) for req in exp.parent_requests))
    checks['Exactly two different notifications in first resumed parent model call'] = len(set(notification_ids)) == 2 and all(next_ids.count(i) == 1 for i in notification_ids)
    log('main', 'FINAL ANSWER', native_final(history))
    for m in history:
        log('main', 'HISTORY', f'{type(m).__name__} {m.id}: {text(m)}')
    for name, passed in checks.items():
        log('probe', 'PASS' if passed else 'FAIL', name)
    for error in exp.errors:
        log('probe', 'ERROR', error)
    ok = all(checks.values())
    log('probe', 'RESULT', 'MECHANISM PASS' if ok else 'MECHANISM FAIL / INCONCLUSIVE')
    if not exp.overlap or len(task_calls) != 2 or len(calls_by_batch) != 1:
        log('probe', 'HINT', 'If the real parent did not emit two concurrent calls, retry with --scripted-parent.')
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=Path.cwd())
    parser.add_argument('--delay', type=float, default=3, help='Seconds tools stay active after steering barrier')
    parser.add_argument('--timeout', type=float, default=120, help='Maximum wait for both workers to reach their tools')
    parser.add_argument('--scripted-parent', action='store_true', help='Script only first parent model response to guarantee parallel native task calls')
    args = parser.parse_args()
    if args.delay < 0 or args.timeout <= 0:
        parser.error('delay must be nonnegative and timeout positive')
    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        log('probe', 'STOP', 'Cancelled by user')
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
