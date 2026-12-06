"""Smoke-test Chat steering during native tool approval with the configured model.

Run from a configured MIRA workspace with
``python -m tests.probes.mira_steering_approval_probe``. The run uses a
disposable project for its write and session. For a local connection that
needs MIRA's direct mode, add ``--direct``.
"""

from __future__ import annotations

import argparse
import asyncio
import tempfile
from pathlib import Path

from textual.widgets import Button

from agent.llm import get_llm, get_model_name
from config.loader import load_config
from tests.test_live_steering_integration import steering_test_app
from tests.test_textual_app import wait_until
from ui.textual.widgets import ChatLog, PromptBox, PromptPanel


async def run(*, direct: bool, timeout: float) -> None:
    config = load_config(Path.cwd())
    config["llm_direct"] = direct
    print(f"Smoke model: {get_model_name(config)}", flush=True)
    model = get_llm(config)
    with tempfile.TemporaryDirectory(prefix="mira-live-approval-") as directory:
        workspace = Path(directory)
        target = workspace / "approval-smoke.txt"
        app = steering_test_app(workspace, model)
        async with app.run_test(size=(115, 40)) as pilot:
            prompt = app.query_one("#prompt", PromptBox)
            panel = app.query_one(PromptPanel)
            prompt.value = (
                "Call write_file to create /approval-smoke.txt with exactly OK. "
                "After the result, respond briefly."
            )
            await pilot.press("enter")
            try:
                def allow_buttons():
                    return [button for button in panel.query(Button) if str(button.label).startswith("Allow once")]

                await wait_until(lambda: (panel.active and allow_buttons()) or not app.busy, timeout=timeout)
                assert panel.active, "The model ended its turn without a pending write approval."
                assert not prompt.disabled and not target.exists()

                await pilot.click("#prompt")
                prompt.value = "Use the exact marker STEERING_APPROVAL_SMOKE in your final response."
                await pilot.press("enter")
                receipt = app.query_one(ChatLog).query_one(".steering")
                assert "pending" in str(receipt.border_title) and panel.active and not target.exists()
                print("Steering accepted while the write still awaits approval.", flush=True)

                allow, = allow_buttons()
                allow.focus()
                await pilot.press("enter")
                await wait_until(lambda: not app.busy, timeout=timeout)
                assert target.read_text(encoding="utf-8") == "OK"
                assert "incorporated" in str(receipt.border_title)
                assert any(
                    event.get("type") == "assistant" and "STEERING_APPROVAL_SMOKE" in event.get("text", "")
                    for event in app.core_session.record["events"]
                ), "The final response did not contain the steering marker."
                print("Approval executed the write and the model used the incorporated steering.")
            finally:
                if app.busy:
                    app._cancel_turn()
                    await wait_until(lambda: not app.busy, timeout=8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", action="store_true", help="Use MIRA direct connection mode.")
    parser.add_argument("--timeout", type=float, default=60, help="Seconds to wait at each live model boundary.")
    args = parser.parse_args()
    asyncio.run(run(direct=args.direct, timeout=args.timeout))
