"""Deterministic MIRA steering completion probe (v2.15.0 baseline).

Run in the MIRA environment, from the repository root:
    python tests/probes/mira_steering_completion_probe.py
After a fix:
    python tests/probes/mira_steering_completion_probe.py --require-complete

Uses native DeepAgents, a scripted LangChain model, real MIRA SteeringMiddleware,
SteeringRouter, SteeringInbox and SteeringTurn.finish. No provider calls, sleeps
for race timing, user configuration, production edits or persistent sessions.
The instrumented middleware delegates to production hooks, injecting messages
at precise boundaries. This is an isolated graph probe, not a full UI/Plan test.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from importlib.metadata import version
from pathlib import Path
import sys
import time
import traceback
from uuid import uuid4

for root in (Path.cwd(), *Path(__file__).resolve().parents):
    if (root / 'agent' / 'middleware' / 'steering.py').is_file():
        sys.path.insert(0, str(root))
        break

from deepagents import create_deep_agent
from langchain.agents.middleware import hook_config
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from agent.execution.context import MiraContext
from agent.execution.steering import SteeringRouter, STEERING_NOTICE
from agent.middleware.steering import SteeringMiddleware
from core.execution.steering import SteeringTurn

START = time.monotonic()
TOKEN = 'LOOKUP_TOKEN_8721'


class ScriptedModel(FakeMessagesListChatModel):
    """Fake model with tool binding accepted; tool calls are scripted explicitly."""
    def bind_tools(self, tools, **kwargs):
        return self


def model_with_first_call(name, args):
    return ScriptedModel(responses=[
        AIMessage(content='', tool_calls=[dict(name=name, args=args,
                                               id='call-' + uuid4().hex, type='tool_call')]),
        *[AIMessage(content=f'Scripted final answer {i}') for i in range(1, 12)],
    ])


class Trial:
    def __init__(self, scope, boundary):
        self.scope = scope
        self.boundary = boundary
        self.name = f'{scope}/{boundary}'
        self.events = []
        self.statuses = {}
        self.ids = []
        self.inputs = []
        self.final_states = []
        self.target_ns = None
        self.tool_runs = 0
        self.tool_entered = asyncio.Event()
        self.router = SteeringRouter(on_child_status=self.status)
        self.router.open('', lambda msg, status: self.status('', msg, status))

    def log(self, event, **data):
        row = dict(t=round(time.monotonic()-START, 6), event=event, **data)
        self.events.append(row)
        print(f'[{row["t"]:8.3f}s] {self.name:30} {event:22} '
              + json.dumps(data, default=str, ensure_ascii=True), flush=True)

    def status(self, ns, msg, status):
        self.statuses.setdefault(str(msg.id), []).append(status)
        self.log('STATUS', namespace=ns, id=msg.id, status=status,
                 notice=STEERING_NOTICE in msg.additional_kwargs)

    def target(self, ns):
        return bool(ns) == (self.scope == 'child')

    def inject(self, ns, at):
        if self.ids or self.boundary != at or not self.target(ns):
            return
        self.target_ns = ns
        inbox = self.router.inbox(ns)
        if inbox is None:
            raise AssertionError(f'No real steering inbox at {at}: {ns!r}')
        # Two messages test ordered delivery and accounting, not model obedience.
        for i in range(2):
            msg_id = inbox.submit(f'Probe instruction {i+1} at {at}')
            if msg_id is None:
                raise AssertionError(f'Steering was not accepted at {at}')
            self.ids.append(msg_id)
        self.log('INJECTED', boundary=at, namespace=ns, ids=self.ids[:])


class InstrumentedSteering(SteeringMiddleware):
    """Only instrument existing production hooks; do not implement a fix."""
    def __init__(self, trial):
        self.trial = trial

    @staticmethod
    def ns(runtime):
        info = runtime.execution_info
        if info is None:
            raise AssertionError('Missing native execution info')
        return info.checkpoint_ns.rpartition('|')[0]

    async def awrap_model_call(self, request, handler):
        t = self.trial
        ns = self.ns(request.runtime)
        ids = [str(m.id) for m in request.messages if m.id is not None]
        # This is the real model-facing request, not merely staged state.
        t.inputs.append(dict(namespace=ns, ids=ids,
                             tool_result=any(isinstance(m, ToolMessage) and TOKEN in str(m.content)
                                             for m in request.messages)))
        t.log('MODEL INPUT', namespace=ns, ids=ids)
        if t.target(ns) and t.inputs[-1]['tool_result']:
            t.inject(ns, 'model_inflight')
        return await handler(request)

    @hook_config(can_jump_to=['model'])
    async def aafter_model(self, state, runtime):
        t = self.trial
        ns = self.ns(runtime)
        last = state['messages'][-1]
        terminal = isinstance(last, AIMessage) and not last.tool_calls
        if terminal:
            t.inject(ns, 'before_final_check')
        result = await super().aafter_model(state, runtime)
        t.log('AFTER_MODEL', namespace=ns, terminal=terminal, decision=result)
        if terminal and not (result or {}).get('jump_to'):
            t.inject(ns, 'after_final_check')
        return result

    # Declare a legal jump target so this observer does not suppress a future
    # production after_agent fix when the probe is rerun after implementation.
    @hook_config(can_jump_to=['model'])
    async def aafter_agent(self, state, runtime):
        t = self.trial
        ns = self.ns(runtime)
        t.inject(ns, 'after_agent_entry')
        result = await super().aafter_agent(state, runtime)
        t.final_states.append(dict(namespace=ns, ids=[str(m.id) for m in state['messages']]))
        t.log('AFTER_AGENT', namespace=ns, decision=result)
        return result


async def run_trial(scope, boundary, timeout):
    t = Trial(scope, boundary)
    context = MiraContext({}, {}, steering=t.router)
    steering_turn = SteeringTurn()
    # Use real completion/checkpoint reconciliation without creating a session
    # recorder. The router's real status callbacks above are the observation.
    steering_turn.router = t.router
    cfg = {'configurable': {'thread_id': 'completion-probe-' + uuid4().hex},
           'recursion_limit': 50}

    @tool
    async def lookup() -> str:
        """Return the deterministic verification token exactly once."""
        t.tool_runs += 1
        ns = t.target_ns
        if ns is None:
            candidates = [n for n in t.router.scopes() if t.target(n)]
            if len(candidates) != 1:
                raise AssertionError(f'Expected one target inbox, found {candidates}')
            ns = candidates[0]
        t.inject(ns, 'during_tool')
        if boundary == 'cancel':
            t.inject(ns, 'cancel')
            t.tool_entered.set()
            await asyncio.Event().wait()  # released by actual task cancellation
        return TOKEN

    worker_model = model_with_first_call('lookup', {})
    if scope == 'child':
        root_model = model_with_first_call('task', {
            'subagent_type': 'probe-worker', 'description': 'Run lookup and finish.'})
        subagents = [{'name': 'probe-worker', 'description': 'Deterministic test child',
                      'system_prompt': 'Run the scripted lookup.', 'model': worker_model,
                      'tools': [lookup], 'middleware': [InstrumentedSteering(t)]}]
        root_tools = []
    else:
        root_model = worker_model
        root_tools = [lookup]
        subagents = []

    agent = create_deep_agent(model=root_model, tools=root_tools, subagents=subagents,
                              middleware=[InstrumentedSteering(t)], context_schema=MiraContext,
                              checkpointer=InMemorySaver(), system_prompt='Deterministic steering probe.')
    invocation = asyncio.create_task(agent.ainvoke(
        {'messages': [HumanMessage(content='Perform the scripted lookup.', id='original-user')]},
        config=cfg, context=context))
    cancelled = False
    try:
        if boundary == 'cancel':
            # Wait for the real tool boundary, not a guessed duration.
            await asyncio.wait_for(t.tool_entered.wait(), timeout=timeout)
            invocation.cancel()
            try:
                await invocation
            except asyncio.CancelledError:
                cancelled = True
        else:
            await asyncio.wait_for(invocation, timeout=timeout)
    finally:
        if not invocation.done():
            invocation.cancel()
            await asyncio.gather(invocation, return_exceptions=True)
        await steering_turn.finish(agent, cfg['configurable']['thread_id'], cancelled=cancelled)

    snapshot = await agent.aget_state(cfg)
    root_history = snapshot.values.get('messages', [])
    ns = t.target_ns if t.target_ns is not None else ''
    inbox = t.router.inbox(ns)
    late_id = inbox.submit('Do not accept after close') if inbox is not None else None
    expected = t.ids[:]
    target_inputs = [x for x in t.inputs if x['namespace'] == ns]
    delivered_in_order = any([i for i in x['ids'] if i in expected] == expected
                             for x in target_inputs) if expected else False
    final_status = {i: t.statuses.get(i, ['missing'])[-1] for i in expected}
    once = all(x['ids'].count(i) <= 1 for x in target_inputs for i in expected)
    status_once = all(t.statuses.get(i, []).count('incorporated') <= 1 for i in expected)
    incorporated = bool(expected) and all(s == 'incorporated' for s in final_status.values())
    undelivered = bool(expected) and all(s == 'undelivered' for s in final_status.values())
    absent = all(i not in x['ids'] for x in target_inputs for i in expected)
    checks = {
        'two instructions accepted': len(expected) == 2,
        'lookup executed exactly once': t.tool_runs == 1,
        'no duplicated input IDs or incorporation receipts': once and status_once,
        'closed inbox rejects new steering': inbox is not None and late_id is None and not inbox.active,
        'original root prompt retained': sum(m.id == 'original-user' for m in root_history) == 1,
    }
    if cancelled:
        checks['cancellation accounted for without claiming delivery'] = (
            absent and all(s in {'cancelled', 'unconfirmed'} for s in final_status.values()))
        outcome = 'CANCELLED'
    else:
        checks['native graph completed'] = not snapshot.next
        if incorporated:
            checks['actual model saw both instructions in order with prior tool result'] = (
                delivered_in_order and any(x['tool_result'] and all(i in x['ids'] for i in expected)
                                           for x in target_inputs))
            # Root uses checkpoint confirmation; native child confirms against
            # its actual final state before completion in production middleware.
            checks['committed or final child state contains each ID once'] = (
                all(sum(m.id == i for m in root_history) == 1 for i in expected)
                if scope == 'main' else any(s['namespace'] == ns and all(s['ids'].count(i) == 1 for i in expected)
                                            for s in t.final_states))
            outcome = 'DELIVERED'
        elif undelivered and absent and boundary in {'after_final_check', 'after_agent_entry'}:
            outcome = 'GAP_REPRODUCED'
        else:
            checks['expected delivery or explicitly reproduced late gap'] = False
            outcome = 'UNEXPECTED'
    if boundary == 'cancel' and not cancelled:
        checks['actual cancellation occurred'] = False
    if not all(checks.values()):
        outcome = 'FAIL'
    t.log('RESULT', outcome=outcome, status=final_status, checks=checks)
    return dict(case=t.name, outcome=outcome, checks=checks, statuses=final_status,
                model_inputs=t.inputs, final_states=t.final_states, events=t.events)


async def main(args):
    versions = {p: version(p) for p in ('mira', 'deepagents', 'langchain', 'langgraph', 'langchain-core')}
    print('VERSIONS:', versions, flush=True)
    results = []
    for scope in ('main', 'child'):
        for boundary in ('during_tool', 'model_inflight', 'before_final_check',
                         'after_final_check', 'after_agent_entry', 'cancel'):
            if args.scope != 'all' and args.scope != scope:
                continue
            try:
                results.append(await run_trial(scope, boundary, args.timeout))
            except Exception:
                error = traceback.format_exc()
                print(error, flush=True)
                results.append(dict(case=f'{scope}/{boundary}', outcome='ERROR', error=error))
    print('\n=== COMPLETION BOUNDARY SUMMARY ===', flush=True)
    for r in results:
        print(f'{r["case"]:35} {r["outcome"]}', flush=True)
    gaps = [r['case'] for r in results if r['outcome'] == 'GAP_REPRODUCED']
    failures = [r['case'] for r in results if r['outcome'] in {'FAIL', 'ERROR', 'UNEXPECTED'}]
    print(f'Gaps: {len(gaps)} | Unexpected failures: {len(failures)}', flush=True)
    print('A reproduced gap is evidence, not a baseline probe failure.', flush=True)
    report = dict(versions=versions, require_complete=args.require_complete,
                  gaps=gaps, failures=failures, results=results)
    args.json.write_text(json.dumps(report, indent=2, default=str), encoding='utf-8')
    print(f'Trace: {args.json.resolve()}', flush=True)
    return 1 if failures or (args.require_complete and gaps) else 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', choices=['all', 'main', 'child'], default='all')
    parser.add_argument('--require-complete', action='store_true', help='Treat reproduced gaps as failures after a fix')
    parser.add_argument('--timeout', type=float, default=30)
    parser.add_argument('--json', type=Path, default=Path('steering_completion_trace.json'))
    raise SystemExit(asyncio.run(main(parser.parse_args())))
