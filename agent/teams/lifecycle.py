"""Bind one session to its team, including disabled teams with archived threads."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from agent.teams.delivery import TeamDelivery
from agent.teams.mail import EVERYONE
from agent.teams.messages import addressed_prompt
from agent.teams.registry import ACTIVE, LEAD, Teammate
from agent.teams.sessions import LocalTurn, local_delivery, open_teammate
from agent.teams.transport import InProcessAsyncTaskTransport
from core.execution.recovery import RecoveryError

if TYPE_CHECKING:
    from core.application.app import MiraApplication
    from core.application.session import MiraSession


@dataclass
class TeamBinding:
    delivery: TeamDelivery | None = None
    member: Teammate | None = None
    retired_threads: frozenset[str] = frozenset()
    suppressed_inputs: frozenset[str] = frozenset()

    @property
    def lead(self) -> TeamDelivery | None:
        return self.delivery if self.member is None else None

    @property
    def local(self) -> InProcessAsyncTaskTransport | None:
        """Only loopback members support MIRA's native launch and Inspector controls."""
        if self.delivery and isinstance(self.delivery.transport, InProcessAsyncTaskTransport):
            return self.delivery.transport
        return None

    @property
    def enabled(self) -> bool:
        return self.lead is not None and self.lead.enabled

    @property
    def ordinary(self) -> bool:
        return self.delivery is None and not self.retired_threads

    @property
    def busy(self) -> bool:
        return self.lead is not None and any(m.status in ACTIVE for m in self.lead.registry.members)

    def require_clearable(self) -> None:
        if self.delivery is not None and self.delivery.work.state.calls:
            raise RuntimeError("Disband the team before clearing its shared work checkpoints.")

    def mark_private(self, session: MiraSession) -> None:
        if self.delivery:
            self.delivery.mark_private(self.member.id if self.member else LEAD, session.mode["turn_id"])

    def prepare_turn(self, session: MiraSession, options: dict) -> bool:
        automatic = options.pop("team_automatic", False)
        if self.delivery is not None:
            def steering_ready(router):
                self.delivery.steering_ready(session, LocalTurn(session, router))

            options["on_steering_ready"] = steering_ready
            owner = self.member.id if self.member else LEAD
            options["approval_guard"] = lambda action: self.delivery.writes.check(owner, action, reserve=True)
            if self.lead:
                options["team_coordination"] = True
                options["on_plan_implementation"] = lambda: self.lead.start_explicit_action(LEAD)
        elif self.suppressed_inputs:
            options["on_steering_ready"] = self._suppress_retired_inputs
        return automatic

    def _suppress_retired_inputs(self, router) -> None:
        router.suppressed_inputs = self.suppressed_inputs

    def available(self) -> None:
        if self.lead:
            self.lead.main_available()

    def route_prompt(self, text: str, *, recipient: str = "", default_lead: bool = False):
        if not self.enabled:
            return False, None
        if recipient:
            # An Inspector fixes the recipient. Leading file mentions stay in the body.
            names, body = [recipient.casefold()], text
            text = f"@{recipient} {text}"
        else:
            names, body = addressed_prompt(text)
            # A bare @ token can also be a file. Only a live recipient starts routing.
            if not names or names[0] not in {EVERYONE, *(name.casefold() for name in self.lead.teammate_names())}:
                if not default_lead:
                    return False, None
                names, body = [LEAD.casefold()], text
        return True, self.lead.send_human(text, body, names)


def make_team(application: MiraApplication, main_id: str) -> TeamDelivery:
    async def open_member(member: Teammate) -> MiraSession:
        return await open_teammate(application, main_id, TeamBinding(delivery, member))

    delivery = local_delivery(application.store.session_directory(main_id) / "team.json", open_member)
    return delivery


def private_ids(application: MiraApplication) -> set[str]:
    store = application.store
    return store.private_teammate_ids() if hasattr(store, "private_teammate_ids") else set()


def is_private(application: MiraApplication, session_id: str | None) -> bool:
    """Recognize reserved, live and archived private sessions, even before Lead opens."""
    if not isinstance(session_id, str) or not session_id:
        return False
    session = application._sessions.get(session_id)
    if session is not None and session._private_store is not None:
        return True
    key = session_id.casefold()
    for owner in application._sessions.values():
        if lead := owner._team.lead:
            if any(m.session_id and m.session_id.casefold() == key for m in lead.registry.members):
                return True
    return key in private_ids(application)


def session_history(record: dict, directory: Path) -> bool:
    """Annotate legacy references in the detached history record only."""
    events = record.get("events", ())
    if not any(e.get("type") == "team_message" or "team_mode" in (e.get("metadata") or {}) for e in events):
        return False
    if not any(e.get("metadata", {}).get("human_preview") for e in events):
        try:
            history_preview(record, TeamDelivery.read(directory / "team.json"))
        except (OSError, ValueError, RecoveryError):
            # Keep the session visible so opening it can report the recovery error.
            pass
    return True


def history_preview(record: dict, saved: dict) -> None:
    """Resolve older human message references in memory without replaying them."""
    from session.context import compact_line, update_title

    human = {m["id"]: m for m in saved.get("mail", {}).get("board", ()) if m.get("origin") == "human"}
    for event in record["events"]:
        if event["type"] == "team_message" and (mail := human.get(event["message_id"])):
            event.setdefault("metadata", {})["human_preview"] = compact_line(
                mail.get("human_body") or mail["content"]
            )[:160]
    if human:
        update_title(record)


def prepare_open(application: MiraApplication, record: dict) -> tuple[TeamBinding, dict]:
    """Read and validate metadata before constructing either graph."""
    owner = str(record["id"])
    saved = TeamDelivery.read(application.store.session_directory(owner) / "team.json")
    if saved:
        history_preview(record, saved)
    if not saved and any("team_mode" in event.get("metadata", {}) for event in record["events"]):
        raise RecoveryError("Missing team.json. Restore the team file with its matching session checkpoints.")
    binding = TeamBinding(retired_threads=frozenset(m["thread_id"] for m in saved.get("archived_members", ())))
    if saved and not saved.get("enabled"):
        binding.suppressed_inputs = frozenset(saved["mail"]["superseded_inputs"])
    return binding, saved


def prepare_graphs(application: MiraApplication, owner: str, binding: TeamBinding, saved: dict) -> None:
    if saved.get("enabled"):
        binding.delivery = make_team(application, owner)
        binding.delivery.restoring = True


async def restore(session: MiraSession, saved: dict) -> None:
    if delivery := session._team.lead:
        delivery.main = session
        await delivery.restore(saved)
        if local := session._team.local:
            for member in local.recruited_members():
                delivery.writes.restore(member.id, local.session(member).recovery)


async def enable(session: MiraSession) -> None:
    binding = session._team
    if binding.enabled:
        return
    if binding.member is not None or session.runtime_state != "ready" or session._transitioning:
        raise RuntimeError("Only an idle Lead session can enable a team.")
    if session.pending_recovery != "none" or session.mode.get("goal_staging"):
        raise RuntimeError("Resolve pending work before enabling Agent Teams.")
    if session.mode.get("planning"):
        raise RuntimeError("Use /act before enabling Agent Teams.")
    if session.application._runtime_transition:
        raise RuntimeError("MIRA runtime configuration is changing")
    session._transitioning = True
    delivery = None
    try:
        delivery = make_team(session.application, session.id)
        delivery.main = session
        await delivery.restore(TeamDelivery.read(delivery.path))
        proposed = TeamBinding(delivery, retired_threads=binding.retired_threads)
        pair = session._build_pair(proposed)
        delivery.save()
        session._install_pair(pair, proposed)
    except BaseException:
        if delivery is not None:
            delivery.restoring = True  # Keep any previous disabled state intact.
            await delivery.close(persist=False)
        raise
    finally:
        session._transitioning = False
    delivery.mode_changed(True)


def needs_confirmation(session: MiraSession) -> bool:
    delivery = session._team.lead
    if delivery is None:
        return False
    if session.runtime_state != "ready":
        raise RuntimeError("Lead must be idle before disbanding the team.")
    if session.pending_recovery != "none":
        raise RuntimeError("Recover Lead's pending checkpoint before disbanding the team.")
    work = delivery.work
    if (delivery.lead_status() != "idle" or delivery.mail.unread_count(LEAD) or work.state.pending
            or session.team_pending_requests() or any(row.status != "completed" for row in work.state.items.values())):
        return True
    for member in delivery.registry.members:
        if (member.status != "idle" or delivery.transport.recovery_status(member) != "none"
                or not delivery.transport.recovery_ready(member) or delivery.mail.unread_count(member.id)
                or (member.id in work.state.shutdown and not work.acknowledged(member.id))):
            return True
    return False


async def disband(session: MiraSession, confirmed: bool | None) -> None:
    binding = session._team
    if not binding.enabled:
        return
    delivery = binding.lead
    # Preserve the original direct disband API for mail-only teams.
    if confirmed is None:
        confirmed = not delivery.work.state.calls
    if needs_confirmation(session) and not confirmed:
        raise RuntimeError("Graceful disband requires completed work, idle members, delivered mail "
                           "and acknowledgement of any requested shutdowns. Use /team to confirm forced disband.")
    session._begin_transition()
    try:
        retired = binding.retired_threads
        if binding.local:
            retired = retired.union(binding.local.native_tasks())
        proposed = TeamBinding(retired_threads=retired)
        pair = session._build_pair(proposed)
        delivery.disband()
        proposed.suppressed_inputs = delivery.mail.suppressed_inputs
        session._install_pair(pair, proposed)
        await delivery.close(persist=True)
    finally:
        session._end_transition()
        if not delivery.enabled:
            delivery.mode_changed(False)
