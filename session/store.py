"""JSON-backed session metadata storage."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from sys import platform
from tempfile import NamedTemporaryFile
from time import sleep
from typing import Any

from core.diagnostics.logging import get_diagnostics_logger
from session.context import normalize_session
from session.dashboard import normalize_dashboard
from session.subagent_runs import reconcile_stale_runs
from session.workflows import reconcile_stale_workflows

RETRY_DELAYS = (0.025, 0.05, 0.1, 0.2, 0.4, 0.4)


def write_json_atomically(path: Path, data: Any) -> None:
    """Replace a JSON file only after its new contents have reached disk."""
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        _replace_with_retry(temporary, path)
        temporary = None  # The replace consumed the temporary path.
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _replace_with_retry(source: Path, target: Path) -> None:
    """Retry a Windows access denial while the caller still owns the commit."""
    for attempt in range(len(RETRY_DELAYS) + 1):
        try:
            source.replace(target)
        except PermissionError as exc:
            if (
                platform != "win32"
                or getattr(exc, "winerror", None) != 5
                or attempt == len(RETRY_DELAYS)
            ):
                raise
            delay = RETRY_DELAYS[attempt]
            get_diagnostics_logger().getChild("persistence").debug(
                "Metadata replacement failed for %s on attempt %d (WinError 5); retrying in %.3fs",
                target, attempt + 1, delay,
            )
            sleep(delay)
        else:
            if attempt:
                get_diagnostics_logger().getChild("persistence").debug(
                    "Metadata replacement succeeded for %s on attempt %d", target, attempt + 1,
                )
            return


def new_session_id() -> str:
    """Return a sortable, readable default session id."""
    timestamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S%z")
    suffix = uuid.uuid4().hex[:8]
    return f"{timestamp}-{suffix}"


class SessionStore:
    """Persist durable session records as JSON files."""

    def __init__(self, root: Path) -> None:
        """Create the session directory if it does not exist yet."""
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def load(
        self,
        session_id: str | None,
        resume: bool,
        workspace: Path,
    ) -> dict[str, Any]:
        """Load an explicit session, resume the latest, or create a new one."""
        if session_id:
            path = self.path(session_id)
            if path.exists():
                return self.read(path, reconcile_running=True)

            record = self.new(session_id=session_id, workspace=workspace)
            self.save(record)
            return record

        if resume:
            latest = self.latest()
            if latest:
                return self.read(latest, reconcile_running=True)

        record = self.new(session_id=None, workspace=workspace)
        self.save(record)
        return record

    def new(
        self,
        session_id: str | None,
        workspace: Path,
    ) -> dict[str, Any]:
        """Build a new session record without writing it to disk."""
        now = datetime.now(timezone.utc).isoformat()

        return {
            "id": session_id or new_session_id(),
            "title": "Untitled session",
            "custom_title": "",
            "pinned": False,
            "workspace": str(workspace),
            "created_at": now,
            "updated_at": now,
            "turns": 0,
            "dashboard": normalize_dashboard(None),
            "current_plan": None,
            "current_goal": None,
            "events": [],
            "runs": [],
        }

    def save(self, record: dict[str, Any]) -> None:
        """Update the timestamp and write the session JSON file."""
        self._write(record, update_timestamp=True)

    def save_metadata(self, record: dict[str, Any]) -> None:
        """Persist session bookkeeping without changing conversation recency."""
        self._write(record, update_timestamp=False)

    def _write(self, record: dict[str, Any], *, update_timestamp: bool) -> None:
        """Normalize and persist one record with explicit timestamp ownership."""
        resume_context_pending = record.get("resume_context_pending") is True
        if update_timestamp:
            record["updated_at"] = datetime.now(timezone.utc).isoformat()
        normalized = normalize_session(record)
        self.session_directory(str(record["id"])).mkdir(parents=True, exist_ok=True)
        write_json_atomically(self.path(str(record["id"])), normalized)
        record.clear()
        record.update(normalized)
        if resume_context_pending:
            record["resume_context_pending"] = True

    def read(self, path: Path, *, reconcile_running: bool = False) -> dict[str, Any]:
        """Read a session record from a JSON file."""
        record = json.loads(path.read_text(encoding="utf-8"))
        normalized = normalize_session(record)
        if reconcile_running:
            workflows_changed = reconcile_stale_workflows(normalized)
            runs_changed = reconcile_stale_runs(normalized)
            if workflows_changed or runs_changed:
                self._write(normalized, update_timestamp=False)
        return normalized

    def latest(self) -> Path | None:
        """Return the session file with the latest saved conversation timestamp."""
        paths = self.session_paths()
        if not paths:
            return None

        return max(paths, key=self._updated_at_timestamp)

    def session_paths(self) -> list[Path]:
        """Return JSON files belonging to sessions in the current layout."""
        paths = []
        for directory in self.root.iterdir():
            if not directory.is_dir() or directory.is_symlink():
                continue
            try:
                path = self.path(directory.name)
            except ValueError:
                continue
            if path.is_file():
                paths.append(path)
        return paths

    def _updated_at_timestamp(self, path: Path) -> float:
        """Read conversation recency without treating metadata writes as turns."""
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            text = str(record.get("updated_at") or record.get("created_at") or "")
            if text.endswith("Z"):
                text = text[:-1] + "+00:00"
            return datetime.fromisoformat(text).timestamp()
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return path.stat().st_mtime

    def delete(self, session_id: str) -> bool:
        """Delete one saved session directory after its SQLite owner has closed."""
        path = self.path(session_id)
        if not path.is_file():
            return False
        shutil.rmtree(self.session_directory(session_id))
        return True

    def clear_all(self) -> int:
        """Delete saved session directories after active sessions have closed."""
        count = 0
        for path in self.session_paths():
            shutil.rmtree(path.parent)
            count += 1
        return count

    def session_directory(self, session_id: str) -> Path:
        """Resolve a single safe session directory inside the configured root."""
        if (
            not isinstance(session_id, str)
            or not session_id
            or session_id in {".", ".."}
            or session_id != session_id.strip()
            or session_id.endswith(".")
            or any(character in '/\\<>:"|?*' or ord(character) < 32 for character in session_id)
        ):
            raise ValueError("invalid session id")
        device_name = session_id.split(".", 1)[0].upper()
        if device_name in {"CON", "PRN", "AUX", "NUL"} or re.fullmatch(r"(?:COM|LPT)[1-9]", device_name):
            raise ValueError("invalid session id")
        directory = self.root / session_id
        if directory.is_symlink() or directory.resolve().parent != self.root.resolve():
            raise ValueError("session directory escapes the session root")
        return directory

    def database_path(self, session_id: str) -> Path:
        """Return the SQLite checkpoint path inside a session directory."""
        return self.session_directory(session_id) / "checkpoints.db"

    def private_teammate_ids(self) -> set[str]:
        """Discover private ownership from the nested session directories."""
        return {
            child.name.casefold()
            for path in self.session_paths()
            if (owned := path.parent / "teammates").is_dir() and not owned.is_symlink()
            for child in owned.iterdir()
            if child.is_dir() and not child.is_symlink()
        }

    def clear_compactions(self) -> int:
        """Delete saved DeepAgents conversation-history files for this workspace."""
        root = self.root.parent / "conversation_history"
        if not root.exists() or not root.is_dir():
            return 0

        count = 0
        for path in sorted(root.rglob("*"), reverse=True):
            if path.is_file():
                path.unlink()
                count += 1
            elif path.is_dir():
                with contextlib.suppress(OSError):
                    path.rmdir()
        return count

    def path(self, session_id: str) -> Path:
        """Return the JSON path for a session id."""
        return self.session_directory(session_id) / "session.json"
