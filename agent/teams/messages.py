"""Team addresses, durable steering IDs and Lead coordination responses."""

import re

TEAM_MAIL_ID_PREFIX = "mira-steer-team-"
TEAM_COORDINATION_RESPONSES = frozenset({"WAITING", "NO_UPDATE"})
ADDRESS = re.compile(r"@([A-Za-z][A-Za-z0-9_-]*)(?=\s|$)")


def addressed_prompt(text: str) -> tuple[list[str], str]:
    """Read whitespace-delimited addresses at the start of a prompt."""
    body = text.lstrip()
    names = []
    while match := ADDRESS.match(body):
        names.append(match[1].casefold())
        body = body[match.end():].lstrip()
    return names, body


def is_team_mail(message_id: str) -> bool:
    return message_id.startswith(TEAM_MAIL_ID_PREFIX)


class CoordinationStream:
    """Hold a possible sentinel until it diverges or the visible segment ends."""

    def __init__(self) -> None:
        self.pending = None

    def push(self, text: str, delta: str, identity: dict) -> tuple[str, dict] | None:
        if self.pending is not None:
            delta = self.pending[0] + delta
        if any(response.startswith(text.strip()) for response in TEAM_COORDINATION_RESPONSES):
            self.pending = (delta, identity)
            return None
        self.pending = None
        return delta, identity

    def flush(self) -> tuple[str, dict] | None:
        pending, self.pending = self.pending, None
        if pending and pending[0].strip() and pending[0].strip() not in TEAM_COORDINATION_RESPONSES:
            return pending
        return None
