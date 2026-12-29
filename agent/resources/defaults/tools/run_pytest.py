"""Run a selected pytest target in the configured project Python environment."""

from __future__ import annotations

import asyncio
from pathlib import Path

from langchain_core.tools import ToolException, tool

TOOL_GROUP = "Testing"
TIMEOUT_SECONDS = 120
OUTPUT_LIMIT = 16000


def get_tools(project_backend, *, settings=None):
    from agent.resources.builder import execute_env, project_python_command

    workspace = Path(project_backend.cwd).resolve()
    python = project_python_command(settings, workspace)
    env = execute_env(settings=settings, workspace=workspace)

    @tool("pytest")
    async def run_pytest(path: str = "tests", keyword: str | None = None, stop_on_failure: bool = False) -> str:
        """Run pytest on a workspace directory, file or file.py::test_name. Executes project code with host permissions."""
        target, separator, node = path.partition("::")
        if any(c in path + (keyword or "") for c in "\r\n\0"):
            raise ToolException("Use a single test path and keyword expression.")
        if not target or target.startswith(("-", "@", "//", "\\")) or Path(target).drive:
            raise ToolException("Select a workspace test path.")
        try:
            selected = (workspace / target.lstrip("/")).resolve()
        except (OSError, RuntimeError) as exc:
            raise ToolException(f"Cannot resolve test path: {exc}") from exc
        if not selected.is_relative_to(workspace) or not selected.exists():
            raise ToolException("Select an existing test path inside the workspace.")
        args = [*python, "-m", "pytest"]
        if keyword:
            args.append(f"-k={keyword}")
        if stop_on_failure:
            args.append("-x")
        args.extend(["--", str(selected) + separator + node])
        try:
            process = await asyncio.create_subprocess_exec(
                *args, cwd=workspace, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            )
        except OSError as exc:
            raise ToolException(f"Unable to start the configured Python interpreter: {exc}") from exc

        output = bytearray()
        try:
            async with asyncio.timeout(TIMEOUT_SECONDS):
                while chunk := await process.stdout.read(8192):
                    output.extend(chunk)
                    del output[:-OUTPUT_LIMIT]
                await process.wait()
        except TimeoutError as exc:
            raise ToolException(f"pytest exceeded {TIMEOUT_SECONDS} seconds.") from exc
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()

        result = output.decode(errors="replace").strip()
        if len(output) == OUTPUT_LIMIT:
            result = "[output truncated to last 16000 bytes]\n" + result
        if process.returncode:
            raise ToolException(f"pytest failed (exit {process.returncode})\n{result}")
        return f"pytest passed (exit 0)\n{result}"

    run_pytest.handle_tool_error = True
    return [run_pytest]
