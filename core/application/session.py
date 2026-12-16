"""Headless behavior for one MIRA session."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from copy import deepcopy
from contextlib import suppress
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from agent.planning.policy import PLANNING_STAGE_GOAL_RESEARCH, PLANNING_STAGE_PLAN_RESEARCH
from agent.teams.mail import EVERYONE, addressed_prompt
from agent.teams.registry import LEAD
from core.execution.handoff import synchronize_conversation
from core.execution.inspection.live import InspectionUpdate, LiveInspection, LiveInspectionStore
from core.execution.inspection.persistence import inspection_from_run
from core.execution.recovery import (
    RecoveryError, abandon_checkpoint, interrupted_tool_warning, needs_tool_repair, pending_interrupts, protected_history,
)
from core.execution.steering import SteeringTurn, restore_steering_status
from core.execution.turns import plan_thread_id, run_user_turn
from core.interface import Frontend, FrontendEmitter, SessionSnapshot
from core.interface.events import RuntimeEvent
from session.dashboard import ensure_dashboard, normalize_dashboard, update_duration
from session.goals import clear_current_goal, current_goal, pause_current_goal, start_goal_attempt
from session.plans import clear_current_plan, current_plan, pause_current_plan, start_plan_attempt
from session.subagent_runs import clear_runs

if TYPE_CHECKING:
    from agent.teams.registry import Teammate
    from core.application.app import MiraApplication
    from core.application.team_delivery import TeamDelivery
    from core.application.teams import TeammateInspection, TeammateRequest
    from session.store import SessionStore


class MiraSession:
    """One MIRA application session over native agents and graph threads."""

    GRAPH_MODE_KEYS = (
        "planning", "executing_plan", "executing_goal", "plan_revision",
        "goal_staging", "goal_revision", "plan_counter",
        "plan_runs", "plan_thread_id", "rubric_enabled", "rubric_max_iterations",
        "pending_artifact",
        "goal_context_thread_id",
        "mode_transition",
        "turn_id",
        "checkpoint_abandonment",
    )

    def __init__(
        self, application: MiraApplication, record: dict[str, Any],
        *, agent: Any = None, plan_agent: Any = None, checkpointer: Any = None,
        semantic_graph: Any = None,
        teammate_store: SessionStore | None = None, frontend: Frontend | None = None,
        team_delivery: TeamDelivery | None = None, team_member: Teammate | None = None,
        retired_team_threads: frozenset[str] = frozenset(),
    ) -> None:
        from core.application.app import initial_mode

        self.application = application
        self.record = record
        self.agent = agent if agent is not None else application.agent
        self.plan_agent = plan_agent if plan_agent is not None else application.plan_agent
        self.checkpointer = checkpointer
        self.semantic_graph = semantic_graph
        self._team = team_delivery.transport if team_delivery is not None and team_member is None else None
        self._team_delivery = team_delivery
        self._team_member = team_member
        self._retired_team_threads = retired_team_threads
        self._suppressed_team_inputs: frozenset[str] = frozenset()
        self._teammate_store = teammate_store
        self._frontend = frontend
        self.mode = initial_mode(
            self.agent,
            self.plan_agent,
            (application.config or {}).get("settings"),
            record,
        )
        metadata = getattr(application, "resource_metadata", None)
        if isinstance(metadata, dict) and metadata:
            self.mode["resources"] = deepcopy(metadata)
        self.runtime_state = "ready"
        self._active_task: asyncio.Task[Any] | None = None
        self._steering = SteeringTurn()
        self._transitioning = False
        self._close_lock = asyncio.Lock()
        self.recovery: dict[str, Any] | None = None
        self.team_background_turn = ""
        self._inspections = LiveInspectionStore(self._inspection_updated)
        application._sessions[self.id] = self

    @property
    def store(self) -> SessionStore:
        return self.application.store if self._teammate_store is None else self._teammate_store

    @property
    def frontend(self) -> Frontend:
        return self.application.frontend if self._frontend is None else self._frontend

    def inspection(self, inspection_id: str) -> LiveInspection | None:
        """Retrieve a detached live or historical transcript by inspection or run ID."""
        if self.runtime_state == "closed":
            return None
        live = self._inspections.get(inspection_id)
        if live is not None:
            snapshot = deepcopy(live)
            snapshot.steerable = self.can_steer(inspection_id)
            return snapshot
        try:
            saved = self.store.read(self.store.path(self.id))
        except FileNotFoundError:
            return None
        runs = saved.get("runs", ())
        run = next((run for run in runs
                    if run.get("inspection_id") == inspection_id or run.get("id") == inspection_id), None)
        return deepcopy(inspection_from_run(run)) if run is not None else None

    def inspections(self, *, origin_event_id: int | None = None) -> list[dict[str, Any]]:
        """List detached durable runs, optionally for one parent transcript entry."""
        if self.runtime_state == "closed":
            return []
        return deepcopy([
            {key: value for key, value in run.items() if key != "events"}
            for run in self.record.get("runs", ())
            if origin_event_id is None or run.get("origin_event_id") == origin_event_id
        ])

    def _inspection_updated(self, inspection_id: str, update: InspectionUpdate) -> None:
        # Only the changed item crosses the event boundary, never the transcript.
        self.frontend.emit(RuntimeEvent(
            kind="inspection", state=update.operation, session_id=self.id,
            turn_id=str(self.mode.get("turn_id") or "") if self._active_task else "",
            detail={"inspection_id": inspection_id, "update": deepcopy(update)},
        ))

    def _clear_inspections(self) -> None:
        """Keep inspection cleanup coupled while transcript clearing migrates."""
        clear_runs(self.record)
        self._inspections.clear()

    async def restore_graph_state(self, *, verified_thread: str = "") -> None:
        """Restore application semantics and discover saved graph work without running it."""
        await restore_steering_status(self)
        if self.semantic_graph is None:
            return
        snapshot = await self.semantic_graph.aget_state(
            {"configurable": {"thread_id": f"{self.id}:session"}}
        )
        saved = snapshot.values.get("mira_session") if isinstance(snapshot.values, dict) else None
        self.mode["checkpoint_abandonment"] = None
        if isinstance(saved, dict):
            self.record["current_plan"] = deepcopy(saved.get("current_plan"))
            self.record["current_goal"] = deepcopy(saved.get("current_goal"))
            for key in self.GRAPH_MODE_KEYS:
                if key in saved:
                    self.mode[key] = deepcopy(saved[key])
            self.mode["current_plan"] = current_plan(self.record)
            self.mode["current_goal"] = current_goal(self.record)
        else:
            # Without a semantic checkpoint there is no retained formal artifact.
            self.record["current_plan"] = None
            self.record["current_goal"] = None
            self.mode["current_plan"] = None
            self.mode["current_goal"] = None
        abandonment = self.mode.get("checkpoint_abandonment") or {}
        threads = (
            (self.agent, self.id),
            (self.plan_agent, str(self.mode.get("plan_thread_id") or plan_thread_id(self.record))),
            (self.plan_agent, str((self.mode.get("goal_staging") or {}).get("thread_id") or "")),
        )
        recovery = None
        for agent, thread_id in sorted(threads, key=lambda pair: pair[1] != abandonment.get("thread_id")):
            if not thread_id:
                continue
            state = (await agent.aget_state({"configurable": {"thread_id": thread_id}})
                     if callable(getattr(agent, "aget_state", None)) else None)
            if thread_id == abandonment.get("thread_id") and thread_id != verified_thread:
                recovery = {"agent": agent, "thread_id": thread_id, "interrupts": [],
                            "incomplete": True, "abandon_only": True, "turn_id": abandonment["turn_id"]}
                break
            if state is None:
                continue
            transition = self.mode.get("mode_transition") or {}
            if transition.get("thread_id") == thread_id and not state.next and any(
                message.id == transition.get("message_id")
                for message in state.values.get("messages", [])
            ):
                # Completion can precede the semantic save during a crash.
                self.mode["mode_transition"] = None
            if agent is self.plan_agent and isinstance(state.values, dict):
                stage = state.values.get("planning_stage")
                if isinstance(stage, str):
                    self.mode["planning_stage"] = stage
            interrupts = pending_interrupts(state)
            abandon_only = not state.next and needs_tool_repair(state)
            if not (state.next or interrupts or abandon_only):
                continue
            recovery = {
                "agent": agent, "thread_id": thread_id,
                "interrupts": interrupts, "incomplete": not bool(interrupts),
                "abandon_only": abandon_only,
                "turn_id": str(self.mode.get("turn_id") or ""),
            }
            if self._team_member is not None and not interrupts:
                # Give the private warning the checkpoint evidence for interrupted tool work.
                recovery["interrupted_tool"] = "tools" in state.next or needs_tool_repair(state)
            break
        self.recovery = recovery
        if recovery is None and (
            self.mode.get("executing_plan") or self.mode.get("executing_goal")
        ):
            self.pause_active_artifacts()
            await self.persist_graph_state()

    async def persist_graph_state(self) -> None:
        """Commit one semantic transition before exposing it as successful."""
        if self.semantic_graph is None:
            return
        saved = {key: deepcopy(self.mode.get(key)) for key in self.GRAPH_MODE_KEYS}
        saved["current_plan"] = current_plan(self.record)
        saved["current_goal"] = current_goal(self.record)
        await self.semantic_graph.aupdate_state(
            {"configurable": {"thread_id": f"{self.id}:session"}},
            {"mira_session": saved},
            as_node="save",
        )

    @property
    def id(self) -> str:
        return str(self.record.get("id") or "")

    @property
    def pending_recovery(self) -> str:
        if self.mode.get("checkpoint_abandonment") or (self.recovery or {}).get("abandon_only"):
            return "abandon"
        if self.recovery is None:
            return "none"
        return "incomplete" if self.recovery["incomplete"] else "interaction"

    def can_steer(self, inspection_id: str = "") -> bool:
        """Report whether Lead or the selected native execution accepts steering."""
        if self.runtime_state != "running":
            return False
        if not inspection_id:
            return self._steering.active()
        item = self._inspections.get(inspection_id)
        return bool(
            item and item.namespace
            and item.status in {"RUNNING", "WAITING"} and self._steering.active(item.namespace)
        )

    def steer(self, text: str, *, inspection_id: str = "") -> str | None:
        """Submit to the main agent or one active native Inspector execution."""
        if self.runtime_state != "running":
            return None
        if not inspection_id:
            return self._steering.submit(text)
        if self.can_steer(inspection_id):
            return self._steering.submit(text, self._inspections.get(inspection_id).namespace)
        return None

    def can_cancel_steering(self, message_id: str, *, inspection_id: str = "") -> bool:
        if not self.can_steer(inspection_id):
            return False
        namespace = self._inspections.get(inspection_id).namespace if inspection_id else ""
        return self._steering.can_cancel(message_id, namespace)

    def cancel_steering(self, message_id: str, *, inspection_id: str = "") -> bool:
        """Withdraw one instruction before it is handed off to its native execution."""
        if not self.can_steer(inspection_id):
            return False
        namespace = self._inspections.get(inspection_id).namespace if inspection_id else ""
        return self._steering.cancel(message_id, namespace)

    async def prompt(self, text: str, **kwargs: Any) -> Any:
        """Execute one complete ACT/PLAN/Goal workflow through the MIRA API."""
        if self.runtime_state == "closed":
            raise RuntimeError("MIRA session is closed")
        if self._transitioning or self.application._runtime_transition:
            raise RuntimeError("MIRA session or runtime is changing; retry after the transition")
        if self._active_task is not None and not self._active_task.done():
            raise RuntimeError("MIRA session already has an active turn")
        if self.pending_recovery == "abandon":
            raise RecoveryError("The previous operation requires /recover before new work can begin.")
        if self.recovery is not None:
            if self.recovery["incomplete"]:
                if not kwargs.get("continue_incomplete"):
                    raise RuntimeError(interrupted_tool_warning())
            if "recovery" not in kwargs:
                raise RuntimeError("Answer the pending request or use /recover before submitting another message.")
        if self.agent is None:
            raise RuntimeError(self.application.agent_unavailable_message or "Main model is not configured.")
        current = asyncio.current_task()
        self._active_task = current
        self.runtime_state = "running"
        recovery = kwargs.get("recovery") or {}
        if recovery:
            for run in self.record.get("runs", ()):
                if run.get("inspection_id") and run.get("status") != "DONE":
                    inspection = inspection_from_run(run)
                    inspection.id = run["inspection_id"]
                    self._inspections.restore(deepcopy(inspection))
        self.mode["turn_id"] = str(recovery.get("turn_id") or uuid4().hex)
        emitter = FrontendEmitter(
            self.frontend, session_id=self.id, turn_id=self.mode["turn_id"],
        )
        model_name = str(kwargs.pop("model_name", self.application.model_name) or "")
        context_limit_tokens = kwargs.pop("context_limit_tokens", self.application.context_limit_tokens)
        context_limit_source = str(
            kwargs.pop("context_limit_source", self.application.context_limit_source) or "unknown"
        )
        kwargs.pop("continue_incomplete", None)
        automatic = kwargs.pop("team_automatic", False)
        if automatic and self._team is not None:
            self.team_background_turn = emitter.turn_id
        turn_error: BaseException | None = None
        result = None
        delivery = self._team_delivery
        if delivery is not None:
            kwargs["on_steering_ready"] = partial(delivery.steering_ready, self)
            if self._team is not None and not any(self.mode.get(flag) for flag in ("executing_plan", "executing_goal")):
                kwargs["team_coordination"] = True
        elif self._suppressed_team_inputs:
            def suppress_disbanded_mail(router):
                router.suppressed_team_inputs = self._suppressed_team_inputs

            kwargs["on_steering_ready"] = suppress_disbanded_mail
        try:
            if delivery is not None:
                delivery.turn_started(self, automatic=automatic)
            await self.application._refresh_model(self)
            # Save before invoking the graph so cold recovery keeps this interaction.
            await self.persist_graph_state()
            detail = {"steering": True}
            if automatic and self._team is not None:
                detail["team_background"] = True
            emitter.session_state("turn_started", detail)
            result = await run_user_turn(
                agent=self.agent,
                plan_agent=self.plan_agent,
                frontend=self.frontend,
                store=self.store,
                session=self.record,
                mode=self.mode,
                text=text,
                turn_id=self.mode["turn_id"],
                inspections=self._inspections,
                model_name=model_name,
                context_limit_tokens=context_limit_tokens,
                context_limit_source=context_limit_source,
                persist_always_allow=self.application.persist_tool_always_allow,
                persist_graph_state=self.persist_graph_state,
                synchronize_conversation=synchronize_conversation,
                steering=self._steering,
                **kwargs,
            )
            await self.persist_graph_state()
            return result
        except (Exception, asyncio.CancelledError) as exc:
            from langchain_core.exceptions import ContextOverflowError
            from agent.middleware.context_overflow import context_notice_rendered, mark_context_notice_rendered, pop_context_overflow_notice

            if isinstance(exc, ContextOverflowError) and not context_notice_rendered(exc):
                emitter.system_message(pop_context_overflow_notice(exc), kind="info")
                mark_context_notice_rendered(exc)
            turn_error = exc
            with suppress(Exception):
                await self.restore_graph_state()
            self.pause_active_artifacts()
            if self.recovery is None:
                self.mode.update(goal_staging=None, goal_revision=None, plan_revision=None)
                if self.mode.get("planning"):
                    self.mode["planning_stage"] = PLANNING_STAGE_PLAN_RESEARCH
            await self.persist_graph_state()
            raise
        finally:
            try:
                await self.application.refresh_agents_for_policy()
            except Exception as refresh_error:
                if turn_error is not None:
                    emitter.system_message(
                        f"tool policy refresh failed: {refresh_error}", kind="error"
                    )
                else:
                    turn_error = refresh_error
                    raise
            finally:
                self._active_task = None
                self.runtime_state = "ready"
                self.team_background_turn = ""
                emitter.session_state("ready")
                if delivery is not None:
                    delivery.turn_finished(self, result.final_text if result is not None else None,
                                           turn_error, automatic=automatic)

    async def resume_pending(self) -> Any:
        """Redisplay a checkpointed interactive request and resume after its answer."""
        recovery = self.recovery
        if recovery is None or recovery["incomplete"]:
            return None
        result = await self.prompt("", record_user=False, recovery=recovery)
        self.recovery = None
        if self._team is not None:
            self._team_delivery.main_available()
        return result

    async def continue_incomplete(self) -> Any:
        """Explicitly retry a saved incomplete graph, which may repeat side effects."""
        if self.pending_recovery == "abandon":
            raise RecoveryError("Use /recover to finish abandoning this checkpoint.")
        if self.recovery is None or not self.recovery["incomplete"]:
            return None
        result = await self.prompt(
            "", record_user=False, recovery=self.recovery, continue_incomplete=True
        )
        self.recovery = None
        if self._team is not None:
            self._team_delivery.main_available()
        return result

    async def abandon_pending(self, *, settle: Callable[[], None] | None = None) -> bool:
        """Abandon the actual interrupted thread while this session owns the checkpoint."""
        if (self.runtime_state != "ready" or self._transitioning or self._close_lock.locked()
                or self.application._runtime_transition or self.application._closed
                or (self._active_task is not None and not self._active_task.done())):
            raise RecoveryError("Recovery requires an idle session. Wait for the active operation to settle.")
        async with self._close_lock:
            self._transitioning = True
            try:
                return await self._abandon_pending(settle)
            finally:
                self._end_transition()

    async def _abandon_pending(self, settle: Callable[[], None] | None) -> bool:
        recovery = self.recovery or {}
        intent = self.mode.get("checkpoint_abandonment")
        thread_id = (intent or {}).get("thread_id") or recovery.get("thread_id") or self.id
        graph = self.agent if thread_id == self.id else self.plan_agent
        if graph is None or not hasattr(graph, "aget_state"):
            if recovery or intent is not None:
                raise RecoveryError("The affected native graph is unavailable.")
            return False
        config = {"configurable": {"thread_id": thread_id}}
        before = await graph.aget_state(config)
        if intent is None and not (before.next or pending_interrupts(before) or needs_tool_repair(before)):
            return False
        turn_id = str((intent or {}).get("turn_id") or recovery.get("turn_id") or self.mode.get("turn_id") or "")

        async def preserve(history: dict) -> None:
            previous = self.mode.get("checkpoint_abandonment")
            marker = {"thread_id": thread_id, "turn_id": turn_id, "history": history}
            if previous != marker:
                self.mode["checkpoint_abandonment"] = marker
                await self.persist_graph_state()

        try:
            history = intent["history"] if intent is not None else protected_history(before)
            self.mode["checkpoint_abandonment"] = {"thread_id": thread_id, "turn_id": turn_id, "history": history}
            await self.persist_graph_state()
            await abandon_checkpoint(graph, config, before, history, preserve)
            await self.restore_graph_state(verified_thread=thread_id)
            if self.recovery is not None and self.recovery["thread_id"] == thread_id:
                raise RecoveryError("MIRA still detects interrupted work on the recovered checkpoint.")
            self._reconcile_abandoned_mode(thread_id)
            if self._team is not None:
                self._team_delivery.main_abandoned(turn_id)
            if settle is not None:
                settle()
            marker = self.mode.pop("checkpoint_abandonment")
            try:
                await self.persist_graph_state()
            except (Exception, asyncio.CancelledError):
                self.mode["checkpoint_abandonment"] = marker
                raise
            if self.recovery is not None:
                raise RecoveryError("Another thread still has interrupted work. Recover that thread before new work.")
            return True
        except (Exception, asyncio.CancelledError):
            with suppress(Exception):
                await self.restore_graph_state()
            raise

    def _reconcile_abandoned_mode(self, thread_id: str) -> None:
        """Close only the formal review or mode handoff owned by the abandoned turn."""
        from core.application.artifacts import update_artifact_event_status

        if (self.mode.get("mode_transition") or {}).get("thread_id") == thread_id:
            self.mode["mode_transition"] = None
        if thread_id == self.id:
            return
        goal_thread = (self.mode.get("goal_staging") or {}).get("thread_id")
        plan_thread = self.mode.get("plan_thread_id") or plan_thread_id(self.record)
        pending = self.mode.get("pending_artifact")
        if pending and thread_id == (goal_thread if pending["kind"] == "goal" else plan_thread):
            update_artifact_event_status(self.record, pending["kind"], pending["artifact"]["id"], "cancelled")
            self.mode["pending_artifact"] = None
            self.store.save(self.record)
        if goal_thread == thread_id:
            self.mode.update(goal_staging=None, goal_revision=None)
        elif plan_thread == thread_id:
            self.mode["plan_revision"] = None
        self.mode["planning_stage"] = PLANNING_STAGE_PLAN_RESEARCH if self.mode.get("planning") else None

    async def cancel(self) -> None:
        """Cancel the active MIRA operation for this session."""
        task = self._active_task
        if task is None or task.done() or task.cancelling():
            return
        if self._team is not None:
            self._team_delivery.main_stopping()
        self.runtime_state = "cancelling"
        FrontendEmitter(
            self.frontend, session_id=self.id,
            turn_id=str(self.mode.get("turn_id") or ""),
        ).session_state("cancelling")
        task.cancel()

    async def enable_team(self) -> None:
        """Install team capabilities on this Lead's existing checkpoint connection."""
        from core.application.team_delivery import TeamDelivery
        from core.application.teams import make_team

        if self._team is not None and self._team_delivery.enabled:
            return
        if self._team_member is not None or self.runtime_state != "ready" or self._transitioning:
            raise RuntimeError("Only an idle Lead session can enable a team.")
        if self.application._runtime_transition:
            raise RuntimeError("MIRA runtime configuration is changing")
        self._transitioning = True
        delivery = None
        try:
            delivery = make_team(self.application, self.id)
            delivery.main = self
            await delivery.restore(TeamDelivery.read(delivery.path))
            pair = self._build_team_pair(delivery, self._retired_team_threads)
            delivery.save()
            self._install_team_pair(pair, delivery)
        except BaseException:
            if delivery is not None:
                delivery.restoring = True  # Keep any previous disabled state intact.
                await delivery.close(persist=False)
            raise
        finally:
            self._transitioning = False
        delivery.mode_changed(True)

    def team_disband_needs_confirmation(self) -> bool:
        """Check Lead's lifecycle guards and whether active work would stop."""
        if self._team is None:
            return False
        if self.runtime_state != "ready":
            raise RuntimeError("Lead must be idle before disbanding the team.")
        if self.pending_recovery != "none":
            raise RuntimeError("Recover Lead's pending checkpoint before disbanding the team.")
        delivery = self._team_delivery
        work = delivery.work
        if (delivery.lead_status() != "idle" or delivery.mail.unread_count(LEAD) or work.state.pending
                or self.team_pending_requests() or any(row.status != "completed" for row in work.state.items.values())):
            return True
        for member in self._team.registry.members:
            child = self._team.session(member)
            if (member.status != "idle" or child is None or child.pending_recovery != "none"
                    or not self._team.recovery_ready(member) or delivery.mail.unread_count(member.id)
                    or not work.acknowledged(member.id)):
                return True
        return False

    async def disband_team(self, *, confirmed: bool | None = None) -> None:
        """Require graceful shutdown unless the caller confirms forced disband."""
        async with self._close_lock:
            delivery = self._team_delivery if self._team is not None else None
            if delivery is None or not delivery.enabled:
                return
            # Preserve the original direct disband API for mail-only teams.
            if confirmed is None:
                confirmed = not delivery.work.state.calls
            if self.team_disband_needs_confirmation() and not confirmed:
                raise RuntimeError("Graceful disband requires completed work, idle members, delivered mail "
                                   "and shutdown acknowledgements. Use /team to confirm forced disband.")
            self._begin_transition()
            try:
                retired_team_threads = self._retired_team_threads.union(delivery.transport.native_tasks())
                pair = self._build_team_pair(None, retired_team_threads)
                delivery.disband()
                self._retired_team_threads = retired_team_threads
                self._suppressed_team_inputs = delivery.mail.suppressed_inputs
                self._install_team_pair(pair, None)
                await delivery.close(persist=True)
            finally:
                self._end_transition()
                if not delivery.enabled:
                    delivery.mode_changed(False)

    @property
    def team_enabled(self) -> bool:
        return self._team is not None and self._team_delivery.enabled

    def team_recipient_names(self) -> tuple[str, ...]:
        return self._team_delivery.teammate_names() if self.team_enabled else ()

    def route_team_prompt(self, text: str) -> tuple[bool, Awaitable[None] | None]:
        """Commit a directed human submission. Return an idle Lead prompt, if needed."""
        if not self.team_enabled:
            return False, None
        names, body = addressed_prompt(text)
        # A bare @ token can also be a file. Only a live recipient starts routing.
        if not names or names[0] not in {EVERYONE, *(name.casefold() for name in self.team_recipient_names())}:
            return False, None
        return True, self._team_delivery.send_human(text, body, names)

    def _build_team_pair(self, delivery: TeamDelivery | None, retired_team_threads: frozenset[str]):
        from core.application.app import build_agent_pair

        app = self.application
        if self.agent is None:
            return None, None
        return build_agent_pair(config=app.config, workspace=app.workspace, checkpointer=self.checkpointer,
                                metadata=app.agent_metadata, mcp_manager=app.mcp_manager,
                                action_resources=app.action_resources, team_delivery=delivery,
                                retired_team_threads=retired_team_threads)

    def _install_team_pair(self, pair, delivery) -> None:
        from core.application.app import refresh_agent_specs

        if self.recovery is not None:
            agent, plan_agent = pair
            self.recovery["agent"] = plan_agent if self.recovery["agent"] is self.plan_agent else agent
        self.agent, self.plan_agent = pair
        self._team_delivery = delivery
        self._team = delivery.transport if delivery is not None else None
        refresh_agent_specs(self.mode, *pair)

    def team_snapshot(self, *, include_board: bool = True) -> dict[str, Any]:
        """Read the active roster and public board, including archived entries."""
        from core.application.team_delivery import TeamDelivery

        if self._team_member is not None:
            return {"enabled": False, "members": (), "board": ()}
        delivery = self._team_delivery
        if delivery is None or self.runtime_state == "closed":
            if not include_board or not hasattr(self.store, "session_directory"):
                return {"enabled": False, "members": (), "board": ()}
            saved = TeamDelivery.read(self.store.session_directory(self.id) / "team.json")
            mail = saved.get("mail", {})
            indices = {member["id"]: member["recruitment_index"] for member in saved.get("archived_members", ())}
            indices.update((item["member"]["id"], item["member"]["recruitment_index"])
                           for item in saved.get("members", ()))
            return {"enabled": bool(saved.get("enabled")), "members": (), "board": self._team_board(mail, indices)}
        members = []
        for member in self._team.recruited_members() if delivery.enabled else ():
            child = self._team.session(member)
            members.append({"id": member.id, "name": member.name, "session_id": member.session_id,
                            "status": member.status, "pending": child.pending_recovery if child else "none",
                            "unread": delivery.mail.unread_count(member.id), "recruitment_index": member.recruitment_index})
        committed = {member["id"] for member in members}
        recruiting = tuple(
            {"id": member.id, "name": member.name, "status": "recruiting", "pending": "none", "unread": 0,
             "recruitment_index": member.recruitment_index}
            for member in self._team.registry.members if delivery.enabled and member.id not in committed
        )
        lead = {"id": LEAD, "name": LEAD, "status": delivery.lead_status(),
                "pending": self.pending_recovery, "unread": delivery.mail.unread_count(LEAD)}
        return {"enabled": delivery.enabled, "lead": lead, "members": tuple(members),
                "recruiting": recruiting,
                "board": self._team_board(delivery.mail.snapshot(), delivery.recruitment_indices()) if include_board else (),
                "pending_requests": self.team_pending_requests() if include_board else ()}

    def team_pending_requests(self) -> tuple[str, ...]:
        if not self.team_enabled:
            return ()
        return tuple(
            pending.id for member in self._team.recruited_members()
            if (child := self._team.session(member)) is not None and (pending := child.frontend.pending) is not None
        )

    def team_public_message(self, sequence: int) -> dict | None:
        delivery = self._team_delivery
        if self.team_enabled and (entry := delivery.mail.public_entry(sequence)) is not None:
            return self._team_board_entry(entry, entry["historical"], delivery.recruitment_indices())
        return None

    @staticmethod
    def _team_board(mail: dict, recruitment_indices: dict[str, int]) -> tuple[dict, ...]:
        return tuple(MiraSession._team_board_entry(entry, entry["sequence"] <= mail.get("first_active", 0),
                                                   recruitment_indices)
                     for entry in mail.get("board", ()))

    @staticmethod
    def _team_board_entry(entry: dict, historical: bool, recruitment_indices: dict[str, int]) -> dict:
        fields = ("id", "sequence", "sender", "recipient", "content", "created_at", "state", "delivery_failed")
        projected = {**{key: entry[key] for key in fields}, "historical": historical}
        projected["sender_key"] = entry["sender_key"]
        projected["sender_index"] = recruitment_indices.get(entry["sender_key"])
        if deliveries := entry.get("deliveries"):
            projected["deliveries"] = {
                key: {field: receipt[field] for field in ("recipient", "state", "delivery_failed")}
                for key, receipt in deliveries.items()
            }
            states = {receipt["state"] for receipt in deliveries.values()}
            projected["state"] = states.pop() if len(states) == 1 else "mixed"
            projected["delivery_failed"] = any(receipt["delivery_failed"] for receipt in deliveries.values())
        return projected

    def teammate_history(self, session_id: str) -> tuple[dict, ...]:
        """Read a private transcript through its owning Lead session."""
        from core.application.team_delivery import TeamDelivery
        from session.store import SessionStore

        if self._team_member is not None:
            raise FileNotFoundError("Teammate session is unavailable.")
        directory = self.store.session_directory(self.id)
        saved = TeamDelivery.read(directory / "team.json")
        members = [*saved.get("archived_members", ()), *(item["member"] for item in saved.get("members", ()))]
        if not any(member["session_id"] == session_id for member in members):
            raise FileNotFoundError("Teammate session is unavailable.")
        store = SessionStore(directory / "teammates")
        return tuple(store.read(store.path(session_id))["events"])

    def _teammate(self, member_id: str) -> tuple[Teammate | None, MiraSession | None]:
        if self.team_enabled:
            member = self._team.registry.by_id(member_id)
            if member in self._team.recruited_members() and (child := self._team.session(member)) is not None:
                return member, child
        return None, None

    def teammate_inspection(
        self, member_id: str, *, include_transcript: bool = True,
    ) -> TeammateInspection | None:
        """Read a detached private view through its owning Lead session."""
        from core.application.teams import TeammateInspection

        member, child = self._teammate(member_id)
        if child is None:
            return None
        frontend = child.frontend
        stoppable = self._team.stoppable(member)
        recovery = "none"
        if not stoppable and self._team.recovery_ready(member):
            recovery = child.pending_recovery
        transcript = {key: child.record.get(key) for key in ("current_plan", "current_goal")}
        if include_transcript:
            transcript["events"] = child.record["events"]
        return TeammateInspection(
            self.id, member.id, child.id, member.name, member.status, member.run_id, member.turn_id,
            stoppable, child.can_steer(), recovery, deepcopy(frontend.pending),
            deepcopy(transcript),
            frontend.stream_event_id, tuple(deepcopy(tuple(frontend.drafts.values()))) if include_transcript else (),
            interrupted_tool=bool((child.recovery or {}).get("interrupted_tool")),
        )

    def steer_teammate(self, member_id: str, run_id: str | None, text: str) -> str | None:
        member, child = self._teammate(member_id)
        if child is None or member.run_id != run_id:
            return None
        receipt = child.steer(text)
        if receipt:
            self._team_delivery.public_notice(member_id, f"{member.name} received a human steering instruction.")
        return receipt

    def teammate_steering_cancel_action(self, member_id: str, message_id: str) -> Callable[[], bool] | None:
        _, child = self._teammate(member_id)
        if child is not None and child.can_cancel_steering(message_id):
            return partial(child.cancel_steering, message_id)
        return None

    def respond_to_teammate(self, pending: TeammateRequest, response: Any) -> bool:
        member, child = self._teammate(pending.member_id)
        return bool(child is not None and pending.main_id == self.id and pending.session_id == child.id
                    and member.run_id == pending.run_id and child.frontend.respond(pending, response))

    async def stop_teammate(self, member_id: str, *, run_id: str | None = None) -> bool:
        """Cancel only the selected teammate's current invocation."""
        member = self._team.registry.by_id(member_id) if self._team is not None else None
        return await self._team.stop(member) if member is not None and (run_id is None or member.run_id == run_id) else False

    async def recover_teammate(self, member_id: str, *, run_id: str | None = None) -> bool:
        """Explicitly invoke MIRA's checkpoint recovery in the private session."""
        member = self._team.registry.by_id(member_id) if self._team is not None else None
        return await self._team.recover(member) if member is not None and (run_id is None or member.run_id == run_id) else False

    async def abandon_teammate(self, member_id: str, *, run_id: str | None = None) -> bool:
        """Abandon unfinished work for the selected private session only."""
        member, child = self._teammate(member_id)
        if child is None or (run_id is not None and member.run_id != run_id):
            return False
        return await self._team.abandon(member)

    async def set_mode(self, mode: str) -> None:
        """Select ACT or PLAN without conflating the session and graph thread."""
        from core.application.app import select_mode

        self._begin_transition()
        try:
            proposed = dict(self.mode)
            select_mode(self.record, proposed, mode)
            if proposed["planning"] != self.mode["planning"]:
                if self.agent is None or self.plan_agent is None:
                    raise RuntimeError("Both Act and Plan agents are required for a mode switch")
                source_agent, source_id = (
                    (self.plan_agent, plan_thread_id(self.record)) if self.mode["planning"]
                    else (self.agent, self.id)
                )
                target_agent, target_id = (
                    (self.plan_agent, plan_thread_id(self.record)) if proposed["planning"]
                    else (self.agent, self.id)
                )
                await synchronize_conversation(source_agent, source_id, target_agent, target_id)
            self.mode.update(proposed)
            await self.persist_graph_state()
            self.store.save(self.record)
        finally:
            self._end_transition()

    def _begin_transition(self) -> None:
        if self.runtime_state == "closed":
            raise RuntimeError("MIRA session is closed")
        if self._transitioning or self.application._runtime_transition or (self._active_task is not None and not self._active_task.done()):
            raise RuntimeError("MIRA session already has an active operation")
        if self.pending_recovery != "none":
            raise RuntimeError("Answer the pending checkpoint request before changing modes")
        self._transitioning = True

    def _end_transition(self) -> None:
        self._transitioning = False
        if self._team is not None:
            self._team_delivery.main_available()

    async def begin_goal(self, objective: str) -> None:
        """Stage an explicit Goal request on an isolated planning thread."""
        self._begin_transition()
        try:
            if self.mode.get("goal_staging"):
                raise RuntimeError("Finish or clear the current Goal preparation before starting another")
            if self.agent is None or self.plan_agent is None:
                raise RuntimeError("Both Act and Plan agents are required for Goal preparation")
            run_id = int(self.mode.get("plan_runs") or 0) + 1
            thread_id = plan_thread_id(self.record, run_id)
            source_agent = self.plan_agent if self.mode["planning"] else self.agent
            source_id = plan_thread_id(self.record) if self.mode["planning"] else self.id
            await synchronize_conversation(source_agent, source_id, self.plan_agent, thread_id)
            self.mode["plan_runs"] = run_id
            self.mode["goal_staging"] = {
                "authoritative_objective": objective,
                "objective": objective,
                "context_and_constraints": "",
                "research_evidence": "",
                "success_criteria": "",
                "stage": PLANNING_STAGE_GOAL_RESEARCH,
                "thread_id": thread_id,
                "replacement_confirmed": True,
            }
            await self.persist_graph_state()
        finally:
            self._end_transition()

    async def begin_artifact_revision(self, kind: str, artifact: dict[str, Any], feedback: str) -> None:
        """Stage revision of the exact retained formal artifact."""
        self._begin_transition()
        try:
            await self._begin_artifact_revision(kind, artifact, feedback)
        finally:
            self._end_transition()

    async def _begin_artifact_revision(self, kind: str, artifact: dict[str, Any], feedback: str) -> None:
        if kind == "plan":
            if not self.mode["planning"]:
                await synchronize_conversation(self.agent, self.id, self.plan_agent, plan_thread_id(self.record))
                self.mode["mode_transition"] = {"mode": "plan"}
            self.mode["planning"] = True
            self.mode["planning_stage"] = PLANNING_STAGE_PLAN_RESEARCH
            self.mode["plan_thread_id"] = plan_thread_id(self.record)
            self.mode["plan_revision"] = {"previous_plan": artifact, "feedback": feedback}
            await self.persist_graph_state()
            return
        run_id = int(self.mode.get("plan_runs") or 0) + 1
        source_id = str(self.mode.get("goal_context_thread_id") or "")
        if source_id:
            source_agent = self.plan_agent
        elif self.mode["planning"]:
            source_agent, source_id = self.plan_agent, plan_thread_id(self.record)
        else:
            source_agent, source_id = self.agent, self.id
        thread_id = plan_thread_id(self.record, run_id)
        await synchronize_conversation(source_agent, source_id, self.plan_agent, thread_id)
        self.mode["plan_runs"] = run_id
        self.mode["goal_revision"] = {"previous_goal": artifact, "feedback": feedback}
        self.mode["goal_staging"] = {
            "authoritative_objective": str(artifact.get("objective") or ""),
            "objective": str(artifact.get("objective") or ""),
            "context_and_constraints": "",
            "research_evidence": "",
            "success_criteria": "",
            "stage": PLANNING_STAGE_GOAL_RESEARCH,
            "thread_id": thread_id,
            "replacement_confirmed": True,
        }
        await self.persist_graph_state()

    async def start_artifact(self, kind: str) -> dict[str, Any] | None:
        """Start one explicit retained Goal/Plan execution attempt."""
        self._begin_transition()
        try:
            return deepcopy(await self._start_artifact(kind))
        finally:
            self._end_transition()

    async def _start_artifact(self, kind: str) -> dict[str, Any] | None:
        if (current_plan(self.record) if kind == "plan" else current_goal(self.record)) is None:
            return None
        if kind == "plan" and self.mode["planning"]:
            await synchronize_conversation(self.plan_agent, plan_thread_id(self.record), self.agent, self.id)
        if kind == "goal" and self.mode.get("goal_context_thread_id"):
            await synchronize_conversation(
                self.plan_agent, str(self.mode["goal_context_thread_id"]), self.agent, self.id,
            )
        started = start_plan_attempt(self.record) if kind == "plan" else start_goal_attempt(self.record)
        self.mode[f"current_{kind}"] = started
        if started is None:
            return None
        self.mode[f"executing_{kind}"] = True
        self.mode[f"executing_{'goal' if kind == 'plan' else 'plan'}"] = False
        if self.mode["planning"]:
            self.mode["mode_transition"] = {"mode": "act"}
        self.mode["planning"] = False
        if kind == "goal":
            self.mode["planning_stage"] = None
        await self.persist_graph_state()
        self.store.save(self.record)
        FrontendEmitter(self.frontend, session_id=self.id).artifact(kind, "active", started)
        return started

    async def clear_artifact(self, kind: str) -> dict[str, Any] | None:
        """Clear only the authoritative current artifact, retaining history."""
        self._begin_transition()
        try:
            return deepcopy(await self._clear_artifact(kind))
        finally:
            self._end_transition()

    async def _clear_artifact(self, kind: str) -> dict[str, Any] | None:
        value = clear_current_plan(self.record) if kind == "plan" else clear_current_goal(self.record)
        self.mode[f"current_{kind}"] = None
        if kind == "goal":
            self.mode["goal_context_thread_id"] = None
        await self.persist_graph_state()
        self.store.save(self.record)
        if value is not None:
            FrontendEmitter(self.frontend, session_id=self.id).artifact(kind, "clear", value)
        return value

    def pause_active_artifacts(self) -> None:
        """Leave interrupted formal execution resumable in authoritative state."""
        if self.mode.get("executing_goal"):
            self.mode["current_goal"] = pause_current_goal(self.record)
            self.mode["executing_goal"] = False
        if self.mode.get("executing_plan"):
            self.mode["current_plan"] = pause_current_plan(self.record)
            self.mode["executing_plan"] = False
        self.store.save(self.record)

    def snapshot(self, *, include_transcript: bool = True) -> SessionSnapshot:
        """Return the consumer projection of current authoritative state."""
        from core.application.app import available_tools, mcp_snapshot

        resources = self.mode.get("resources") if isinstance(self.mode.get("resources"), dict) else {}
        update_duration(self.record)
        mcp_state = mcp_snapshot(getattr(self.application, "mcp_manager", None))
        snapshot = SessionSnapshot(
            session_id=self.id,
            workspace=str(self.record.get("workspace") or self.application.workspace),
            mode="planning" if self.mode.get("planning") else "action",
            runtime_state=self.runtime_state,
            title=str(self.record.get("title") or "Untitled session"),
            turns=int(self.record.get("turns") or 0),
            current_goal=current_goal(self.record),
            current_plan=current_plan(self.record),
            transcript=tuple(event for event in self.record.get("events", ()) if isinstance(event, dict)) if include_transcript else (),
            dashboard=dict(normalize_dashboard(self.record.get("dashboard"))),
            model={
                "available": self.agent is not None and self.plan_agent is not None,
                "alias": self.application.effective_model_alias,
                "name": self.application.model_name,
                "context_limit_tokens": self.application.context_limit_tokens,
                "context_limit_source": self.application.context_limit_source,
            },
            tools=tuple(available_tools(self.mode, planning=bool(self.mode.get("planning")))),
            resources={
                key: tuple({field: str(item[field]) for field in (
                    "name", "path", "source", "replaces", "description", "group", "kind",
                    "source_model", "graph_id", "server", "uri", "original_name",
                ) if field in item}
                    for item in (value if isinstance(value, (list, tuple)) else ()) if isinstance(item, dict) and item.get("name"))
                for key, value in resources.items()
            },
            rubric={
                "enabled": bool(self.mode.get("rubric_enabled")),
                "max_iterations": int(self.mode.get("rubric_max_iterations") or 3),
            },
            mcp=mcp_state,
            pending=self.pending_recovery,
            execution={
                "planning": bool(self.mode.get("planning")),
                "executing_plan": bool(self.mode.get("executing_plan")),
                "executing_goal": bool(self.mode.get("executing_goal")),
                "planning_stage": self.mode.get("planning_stage"),
                "goal_staging": bool(self.mode.get("goal_staging")),
                "goal_revision": bool(self.mode.get("goal_revision")),
                "plan_revision": bool(self.mode.get("plan_revision")),
            },
            history={key: self.record.get(key) for key in ("created_at", "updated_at", "custom_title", "pinned")},
            team=self.team_snapshot() if include_transcript else {},
        )
        return deepcopy(snapshot)

    async def close(self, *, persist: bool = True) -> None:
        """Persist duration and close this consumer session projection."""
        async with self._close_lock:
            if self.runtime_state == "closed":
                return
            self._transitioning = True
            if self._team is not None:
                self._team_delivery.begin_close()
            task = self._active_task
            try:
                if task is not None and not task.done() and task is not asyncio.current_task():
                    if not task.cancelling():
                        task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                if self._team is not None:
                    await self._team_delivery.close(persist=persist)
                if persist:
                    update_duration(self.record)
                    self.store.save(self.record)
            finally:
                if self.checkpointer is not None:
                    await self.checkpointer.conn.close()
                self.runtime_state = "closed"
                self._transitioning = False
                self._inspections.clear()
                if self._teammate_store is not None:
                    self.application._sessions.pop(self.id, None)
                FrontendEmitter(self.frontend, session_id=self.id).session_state("closed")

    async def clear(self) -> None:
        """Clear this conversation's transcript, inspections and native threads."""
        if self._team_delivery is not None and self._team_delivery.work.state.calls:
            raise RuntimeError("Disband the team before clearing its shared work checkpoints.")
        self._begin_transition()
        try:
            if self.checkpointer is not None:
                for thread_id in (
                    self.id, f"{self.id}:plan",
                    *(f"{self.id}:plan:{index}" for index in range(1, int(self.mode.get("plan_runs") or 0) + 1)),
                ):
                    await self.checkpointer.adelete_thread(thread_id)
            self.record.update(title="Untitled session", turns=0, events=[], dashboard=normalize_dashboard(None))
            ensure_dashboard(self.record, model_name=self.application.model_name,
                             context_limit_tokens=self.application.context_limit_tokens,
                             context_limit_source=self.application.context_limit_source)
            self._clear_inspections()
            self.store.save(self.record)
            await self.persist_graph_state()
        finally:
            self._end_transition()

    async def dismiss_artifact(self, kind: str) -> None:
        """Retain formal work while marking its historical controls closed."""
        from core.application.artifacts import update_artifact_event_status

        self._begin_transition()
        try:
            artifact = current_plan(self.record) if kind == "plan" else current_goal(self.record)
            if artifact is not None:
                update_artifact_event_status(self.record, kind, artifact["id"], "closed")
                self.store.save(self.record)
        finally:
            self._end_transition()

    async def revise_artifact(self, kind: str, feedback: str) -> Any:
        """Revise the retained artifact through its native preparation pipeline."""
        from core.execution.turns import goal_revision_text, plan_revision_text

        artifact = current_plan(self.record) if kind == "plan" else current_goal(self.record)
        if artifact is None:
            return None
        await self.begin_artifact_revision(kind, artifact, feedback)
        instruction = plan_revision_text(artifact, feedback) if kind == "plan" else goal_revision_text(artifact, feedback)
        return await self.prompt(instruction, display_text=f"Revise {kind.title()}: {feedback}")

    async def create_goal(self, objective: str) -> Any:
        """Prepare and review an explicit Goal through the existing native flow."""
        await self.begin_goal(objective)
        return await self.prompt(objective, display_text=f"/goal {objective}")

    async def compact(self) -> Any:
        """Compact the selected native conversation without submitting a prompt."""
        from agent.middleware.compaction import PostTurnCompactionResult
        from core.execution.compaction import commit_forced_compaction
        from session.context import sync_deepagents_compaction

        self._begin_transition()
        agent = self.plan_agent if self.mode["planning"] else self.agent
        thread_id = str(self.mode.get("plan_thread_id") or plan_thread_id(self.record)) if self.mode["planning"] else self.id
        synchronize = False
        try:
            middleware = getattr(agent, "mira_compaction", None)
            if middleware is None:
                return PostTurnCompactionResult(reason="unavailable")
            snapshot = await agent.aget_state({"configurable": {"thread_id": thread_id}})
            if snapshot.next or snapshot.tasks:
                return PostTurnCompactionResult(reason="pending_work")
            plan = await middleware.aplan_forced_compaction_update(snapshot.values)
            result = await commit_forced_compaction(agent, thread_id, snapshot, plan)
            synchronize = result.compacted
            return result
        except Exception:
            synchronize = True
            raise
        finally:
            try:
                if synchronize and agent is not None:
                    with suppress(Exception):
                        if await sync_deepagents_compaction(self.record, agent, thread_id):
                            self.store.save(self.record)
            finally:
                self._end_transition()

    async def context_report(self) -> Any:
        """Return the existing detached context accounting report for this session."""
        from core.context.report import (
            ContextReportMCPServer, ContextReportObservation,
            build_agent_context_report, mcp_tool_metadata,
        )
        from core.application.app import available_tools

        context = dict(normalize_dashboard(self.record.get("dashboard")).get("context") or {})
        observation = self.mode.get("context_report_observation")
        if not isinstance(observation, ContextReportObservation):
            observation = None
        planning = bool(self.mode.get("context_report_planning", self.mode.get("planning")))
        agent = self.mode.get("context_report_agent")
        if agent is None:
            agent = self.plan_agent if planning else self.agent
        thread_id = str(self.mode.get("context_report_thread_id") or (
            self.mode.get("plan_thread_id") if planning else self.id
        ) or "")
        manager = self.application.mcp_manager
        selected: dict[str, list[Any]] = {}
        if manager is not None:
            tools, _ = manager.tools_for_mode(self.application.config.get("settings"), planning=planning)
            for tool in tools:
                ownership = mcp_tool_metadata(tool)
                if ownership is not None:
                    selected.setdefault(str(ownership.get("server") or "unknown"), []).append(tool)
        servers = tuple(ContextReportMCPServer(
            name=str(state.name), status=str(state.status), error=str(state.error or ""),
            tools=tuple(selected.get(str(state.name), ())),
        ) for state in (manager.servers.values() if manager is not None else ()))
        return await build_agent_context_report(
            agent=agent, thread_id=thread_id, observation=observation,
            current_tokens=context.get("used_tokens"), limit_tokens=context.get("limit_tokens"),
            tool_metadata=tuple(dict(item) for item in available_tools(self.mode, planning=planning)),
            mcp_servers=servers,
        )

    async def run_workflow(self, invocation: str, *, inputs: dict[str, Any] | None = None, record_user: bool = True) -> Any:
        """Validate and execute an existing registered workflow command."""
        from agent.workflows import MiraWorkflowAPI
        from agent.workflows.discovery import validate_runtime_graph, validate_workflow_input
        from core.execution.workflows import execute_workflow
        from session.workflows import PersistentWorkflowHistory

        self._begin_transition()
        try:
            workflows = self.application.workflows if self._teammate_store is None else MiraWorkflowAPI(lambda: self.agent)
            demo = invocation in {"/workflow-demo", "/workflow-demo-phase2"}
            if invocation == "/workflow-demo":
                from core.execution.workflow_demo import build_workflow_demo

                graph = build_workflow_demo()
                inputs = inputs if inputs is not None else {"events": []}
                workflow_name = "workflow-demo"
            elif invocation == "/workflow-demo-phase2":
                from core.execution.workflow_demo_phase2 import build_workflow_demo_phase2

                child = workflows.agent(name="workflow-demo-agent", tools=[],
                    system_prompt="Reply in one short sentence confirming that the Workflow demo agent ran.")
                graph = build_workflow_demo_phase2(child)
                inputs = inputs if inputs is not None else {"messages": [{"role": "user", "content": "Confirm that the Workflow Phase 2 demo is running."}]}
                workflow_name = "workflow-demo-phase2"
            else:
                if inputs is None:
                    resolved = self.application.workflow_registry.resolve(invocation)
                    if resolved is None:
                        raise ValueError("Expected a registered workflow invocation")
                    spec, parsed = resolved
                else:
                    command = invocation.split(maxsplit=1)[0]
                    spec = self.application.workflow_registry.commands.get(command)
                    if spec is None:
                        raise ValueError(f"unknown workflow command: {command}")
                    parsed = inputs
                graph = spec.factory(workflows)
                model = validate_runtime_graph(spec, graph)
                inputs = inputs if inputs is not None else parsed
                validate_workflow_input(model, inputs, spec.usage)
                workflow_name = spec.name
        except BaseException:
            self._end_transition()
            raise
        self._transitioning = False
        self._active_task = asyncio.current_task()
        self.runtime_state = "running"
        self.mode["turn_id"] = uuid4().hex
        emitter = FrontendEmitter(self.frontend, session_id=self.id, turn_id=self.mode["turn_id"])
        history = None
        try:
            if not demo:
                history = PersistentWorkflowHistory(self.frontend, self.record,
                    self.store, command=invocation, record_user=record_user)
                emitter = FrontendEmitter(history, session_id=self.id, turn_id=self.mode["turn_id"])
            emitter.session_state("turn_started")
            return await execute_workflow(
                graph, inputs, emitter=emitter, session=self,
                workflow_id=f"workflow-{workflow_name}:{uuid4()}", workflow_name=workflow_name,
                config={"configurable": {"thread_id": f"workflow:{workflow_name}:{uuid4()}"}},
                context=None if demo else workflows.context, action_agent=self.agent,
                inspection_title="workflow-demo-agent" if invocation == "/workflow-demo-phase2" else "",
                persist_always_allow=self.application.persist_tool_always_allow,
            )
        finally:
            if history is not None:
                history.close()
            self._active_task = None
            self.runtime_state = "ready"
            emitter.session_state("ready")
            if self._team is not None:
                self._team_delivery.main_available()

    async def upload_files(self, paths: list[Path]) -> tuple[list[str], list[str]]:
        """Import selected local files through the active project backend."""
        from core.application.uploads import ingest_local_files

        self._begin_transition()
        try:
            return await ingest_local_files(paths, self.application.project_backend, self.id)
        finally:
            self._end_transition()

    async def clear_uploads(self) -> bool:
        """Remove this conversation's imported files through the project backend."""
        from core.application.uploads import clear_local_uploads

        self._begin_transition()
        try:
            return await clear_local_uploads(self.application.project_backend, self.id)
        finally:
            self._end_transition()


__all__ = ["MiraSession"]
