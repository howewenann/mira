"""Validate a candidate atomic final steering boundary, without production edits.
Run from MIRA repo: python tests/probes/mira_steering_boundary_solution_probe.py
No provider calls. Real production steering before/after_model, router, inbox,
child completion, checkpoint reconciliation and CorrectionMiddleware; ONLY the
candidate after_agent hook and deterministic correction rule are probe-local.
Tests both registration orders; reverse order is a diagnostic negative control.
This is not a full Plan/Goal/Rubric/HITL integration test.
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
from agent.middleware.correction import CorrectionMiddleware, CorrectionDecision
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
        self.rejected_after_boundary = None
        self.correction_checks = 0
        self.continuation_accepting = None
        self.close_count = 0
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
    """Production hooks plus a probe-local candidate final boundary."""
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
            if t.boundary.startswith('correction_') and sum(x['namespace']==ns and x['tool_result'] for x in t.inputs)==2:
                t.target_ns = ns
                t.continuation_accepting = t.router.inbox(ns).active
                t.log('CORRECTION CONTINUATION', active=t.continuation_accepting)
                if t.continuation_accepting:
                    t.inject(ns, t.boundary)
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

    @hook_config(can_jump_to=['model'])
    async def aafter_agent(self, state, runtime):
        t = self.trial
        ns = self.ns(runtime)
        t.inject(ns, 'after_agent_entry')
        inbox = self._inbox(runtime)
        last = state['messages'][-1]
        # Candidate: continuation or acceptance closure in one synchronous
        # event-loop operation. Never await between checking and closing.
        if inbox is not None and inbox.active:
            pending = inbox.pending(state['messages'])
            if (pending and not state.get('jump_to')
                    and isinstance(last, AIMessage) and not last.tool_calls
                    and state.get('structured_response') is None):
                result = {'jump_to': 'model'}
                t.log('FINAL CHECK CONTINUE', namespace=ns, ids=[m.id for m in pending])
                return result
            if state.get('jump_to') == 'model':
                t.log('OTHER CONTINUATION', namespace=ns)
                return None
            if ns:
                # Existing child completion is synchronous, including notice.
                super().after_agent(state, runtime)
            else:
                inbox.acknowledge(state['messages'])
                inbox.close()
            if t.target(ns):
                t.target_ns = ns
                t.close_count += 1
                t.rejected_after_boundary = inbox.submit('Must reject after final acceptance boundary') is None
                t.log('FINAL CHECK CLOSED', namespace=ns, rejected=t.rejected_after_boundary)
        t.final_states.append(dict(namespace=ns, ids=[str(m.id) for m in state['messages']]))
        t.log('AFTER_AGENT', namespace=ns, decision=None)
        return None


class RetryOnceRule:
    """Probe policy; production CorrectionMiddleware executes the real routing."""
    protocol_id = 'probe_retry_once'
    check_name = 'probe_retry_once'
    workflow_label = 'Probe'
    failure_text = 'Probe correction exhausted'

    def __init__(self, trial):
        self.trial = trial

    def applies(self, state):
        return True

    def reminder(self, state):
        return ''

    def inspect(self, message, state):
        self.trial.correction_checks += 1
        retry = self.trial.correction_checks == 1
        self.trial.log('CORRECTION RULE', retry=retry)
        return CorrectionDecision(accepted=not retry, failed_check='first stop', retry_prompt='Continue once.')


def middleware_for(t, target):
    steer = InstrumentedSteering(t)
    if not target or not t.boundary.startswith('correction_'):
        return [steer]
    correction = CorrectionMiddleware(rules=(RetryOnceRule(t),), max_retries=2)
    # MIRA builder registers steering before correction; after hooks reverse.
    return [correction, steer] if t.boundary == 'correction_reverse_order' else [steer, correction]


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
                      'tools': [lookup], 'middleware': middleware_for(t, True)}]
        root_tools = []
    else:
        root_model = worker_model
        root_tools = [lookup]
        subagents = []

    agent = create_deep_agent(model=root_model, tools=root_tools, subagents=subagents,
                              middleware=middleware_for(t, scope == 'main'), context_schema=MiraContext,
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
        'expected acceptance count': len(expected) == (0 if boundary == 'no_steering' else 2),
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
        checks['closed at final hook exactly once'] = t.close_count == 1
        checks['immediate post-boundary submission rejected'] = t.rejected_after_boundary is True
        if boundary.startswith('correction_'):
            checks['correction performed another model iteration'] = t.correction_checks >= 2
            checks['inbox open during correction continuation'] = t.continuation_accepting is True
        if boundary == 'no_steering':
            checks['no unnecessary model iteration'] = len(target_inputs) == 2
            outcome = 'NO_STEERING_PASS'
        elif incorporated:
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
    if scope == 'child' and not cancelled:
        notices = [e for e in t.events if e['event'] == 'STATUS' and e.get('notice') and e['status']=='pending']
        checks['parent notified exactly once iff instructions incorporated'] = len(notices) == (1 if incorporated else 0)
        if notices:
            last_model = max(i for i,e in enumerate(t.events) if e['event']=='MODEL INPUT' and e.get('namespace')==ns)
            checks['notice after final child model call'] = t.events.index(notices[0]) > last_model
    if not all(checks.values()):
        expected_order_failures = {'expected acceptance count', 'inbox open during correction continuation',
                                   'expected delivery or explicitly reproduced late gap'}
        failed = {k for k,v in checks.items() if not v}
        outcome = ('ORDER_DEPENDENCE_OBSERVED' if boundary == 'correction_reverse_order'
                   and t.continuation_accepting is False and failed <= expected_order_failures else 'FAIL')
    elif boundary == 'correction_reverse_order':
        outcome = 'REVERSE_ORDER_PASS'
    t.log('RESULT', outcome=outcome, status=final_status, checks=checks)
    return dict(case=t.name, outcome=outcome, checks=checks, statuses=final_status,
                model_inputs=t.inputs, final_states=t.final_states, events=t.events)


async def main(args):
    versions = {p: version(p) for p in ('mira', 'deepagents', 'langchain', 'langgraph', 'langchain-core')}
    print('VERSIONS:', versions, flush=True)
    results = []
    for scope in ('main', 'child'):
        for boundary in ('during_tool', 'model_inflight', 'before_final_check',
                         'after_final_check', 'after_agent_entry', 'cancel', 'no_steering',
                         'correction_production_order', 'correction_reverse_order'):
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
    print('Reverse-order failure is diagnostic; it is not evidence of production-order safety.', flush=True)
    report = dict(versions=versions, require_complete=args.require_complete,
                  gaps=gaps, failures=failures, results=results)
    args.json.write_text(json.dumps(report, indent=2, default=str), encoding='utf-8')
    print(f'Trace: {args.json.resolve()}', flush=True)
    return 1 if failures or gaps else 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', choices=['all', 'main', 'child'], default='all')
    parser.set_defaults(require_complete=True)
    parser.add_argument('--timeout', type=float, default=30)
    parser.add_argument('--json', type=Path, default=Path('steering_boundary_solution_trace.json'))
    raise SystemExit(asyncio.run(main(parser.parse_args())))
