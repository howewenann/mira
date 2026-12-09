"""Patch 4 acceptance through production Textual and independently checkpointed agents."""

import asyncio
import json
import unittest
from unittest.mock import patch

from langchain_core.messages import HumanMessage
from langgraph.config import get_config
from textual.widgets import ContentSwitcher

from core.interface.events import RuntimeEvent
from tests import test_agent_teams as teams
from tests.test_agent_teams import answer, recruit, state
from tests.test_team_communication import ManualTimer, inputs, results, send
from tests.test_textual_app import renderable_plain, wait_until
from ui.textual.adapter import TextualFrontend
from ui.textual.app import MiraApp
from ui.textual.widgets import ChatLog, PromptBox, PromptPanel
from ui.textual.widgets.team import TeamActivity, TeamRoster, TeamRosterItem


class TeamChatroomTests(unittest.IsolatedAsyncioTestCase):
    start = teams.TeamTests.start

    async def launch(self, script):
        application = await self.start(script)
        main = await application.open_session()
        app = MiraApp(workspace=application.workspace, prebuilt={"application": application, "core_session": main})
        application.frontend = TextualFrontend(app)
        return app, main

    async def submit(self, app, pilot, text):
        prompt = app.query_one("#prompt", PromptBox)
        await self.until(lambda: not prompt.disabled and not app._team_toggle_active)
        prompt.focus()
        prompt.value = text + " " if text.startswith("/") else text
        await pilot.press("enter")

    async def until(self, predicate):
        await wait_until(predicate, timeout=15)

    @staticmethod
    def bubbles(app):
        return [widget for widget in app.query_one(ChatLog).query(".message")
                if hasattr(widget, "team_message_id")]

    @staticmethod
    def labels(app):
        roster = app.query_one(TeamRoster)
        return {row.member_id: renderable_plain(row.label) for row in roster.query(TeamRosterItem) if row.display}

    async def test_drawer_and_disband_confirmation_preserve_main(self):
        working, hold, main_working, release_main = (asyncio.Event() for _ in range(4))
        calls = []

        async def script(messages):
            prompts = inputs(messages)
            calls.append(prompts[-1])
            if prompts[0].startswith("Your name is Developer"):
                working.set()
                await hold.wait()
                return answer("PRIVATE DEVELOPER FINAL")
            if prompts[-1] == "Recruit while I continue" and "hire" not in results(messages):
                return answer("", recruit("Developer", "hire"))
            if prompts[-1] == "Hold Main":
                main_working.set()
                await release_main.wait()
            return answer("Main is available")

        app, main = await self.launch(script)
        async with app.run_test(size=(132, 37)) as pilot:
            await self.submit(app, pilot, "My existing conversation")
            await self.until(lambda: not app.busy and len(calls) == 1)
            await self.submit(app, pilot, "/team")
            await self.until(lambda: main.team_enabled and app.sidebar_kind == "team")
            self.assertEqual(calls, ["My existing conversation"])
            self.assertEqual(set(self.labels(app)), {"Main"})
            chat = app.query_one(ChatLog)
            self.assertTrue(any(renderable_plain(w) == "My existing conversation" for w in chat.query(".user")))
            self.assertLess(app.query_one(TeamRoster).region.x, chat.region.x)
            await pilot.click("#rail-team")
            self.assertTrue(app.history_collapsed)
            self.assertTrue(main.team_enabled)
            await pilot.click("#rail-files")
            self.assertEqual(app.query_one("#sidebar-content", ContentSwitcher).current, "files-panel")
            await pilot.click("#rail-chat")
            self.assertEqual(app.query_one("#sidebar-content", ContentSwitcher).current, "history-panel")
            await pilot.click("#rail-team")

            await self.submit(app, pilot, "Recruit while I continue")
            await asyncio.wait_for(working.wait(), 15)
            await self.until(lambda: not app.busy)
            member, = main.team_snapshot()["members"]
            teammate_session = main._team.session(main._team.registry.by_id(member["id"]))
            await self.until(lambda: self.labels(app).get(member["id"]) == "Developer · running")
            row = self.labels(app)[member["id"]]
            self.assertEqual(row, "Developer · running")
            activity = app.query_one(TeamActivity)
            self.assertTrue(activity.display)
            self.assertIn("Developer is working", renderable_plain(activity))
            self.assertLess(activity.region.y, app.query_one("#prompt").region.y)
            first_frame = activity._frame
            await self.until(lambda: activity._frame != first_frame)

            await self.submit(app, pilot, "/team")
            panel = app.query_one(PromptPanel)
            await self.until(lambda: panel.active)
            await pilot.press("c")
            await self.until(lambda: not panel.active)
            self.assertEqual(main.team_snapshot()["members"][0]["id"], member["id"])
            self.assertEqual(main.team_snapshot()["members"][0]["status"], "running")

            await self.submit(app, pilot, "Hold Main")
            await asyncio.wait_for(main_working.wait(), 15)
            with patch.object(app, "notify", wraps=app.notify) as notify:
                await self.submit(app, pilot, "/team")
                await self.until(lambda: notify.called)
                self.assertIn("Main must be idle", notify.call_args.args[0])
                self.assertTrue(main.team_enabled)
                self.assertEqual(main.runtime_state, "running")
            release_main.set()
            await self.until(lambda: not app.busy)

            recovery = {"incomplete": True, "agent": main.agent}
            with patch.object(main, "recovery", recovery), patch.object(app, "notify", wraps=app.notify) as notify:
                await self.submit(app, pilot, "/team")
                await self.until(lambda: notify.called)
                self.assertIn("pending checkpoint", notify.call_args.args[0])
                self.assertTrue(main.team_enabled)

            await self.submit(app, pilot, "/team")
            await self.until(lambda: panel.active)
            # The backend must recheck even when the dialog was opened from idle.
            with patch.object(main, "recovery", recovery), patch.object(app, "notify", wraps=app.notify) as notify:
                await pilot.press("d")
                await self.until(lambda: notify.called)
                self.assertIn("pending checkpoint", notify.call_args.args[0])
                self.assertTrue(main.team_enabled)

            await self.submit(app, pilot, "/team")
            await self.until(lambda: panel.active)
            await pilot.press("d")
            await self.until(lambda: not main.team_enabled and app.history_collapsed)
            self.assertFalse(hold.is_set())
            self.assertFalse(activity.display)
            self.assertEqual(teammate_session.runtime_state, "closed")
            self.assertEqual(main.team_snapshot()["members"], ())

    async def test_public_board_multi_delivery_and_reopen(self):
        model_calls = []

        async def script(messages):
            prompts = inputs(messages)
            thread = get_config()["configurable"]["thread_id"]
            model_calls.append((thread, [msg for msg in messages if isinstance(msg, HumanMessage)]))
            seen = results(messages)
            if prompts[0].startswith("Your name is Developer"):
                if "peer" not in seen:
                    return answer("", send("Reviewer", "@Main is incidental; @reviewer, see the code.", "peer"))
                return answer("PRIVATE DEVELOPER FINAL")
            if prompts[0].startswith("Your name is Reviewer"):
                return answer("PRIVATE REVIEWER FINAL")
            if prompts[-1] == "Recruit and announce" and "hire-a" not in seen:
                return answer("", recruit("Reviewer", "hire-b"), recruit("Developer", "hire-a"),
                              send("everyone", "@everyonex An announcement @Developer", "announce"))
            if prompts[-1] == "Recruit and announce":
                return answer("WAITING")
            if prompts[-1].endswith("check all requirements"):
                return answer("NO_UPDATE is a status. This answer is public.")
            return answer("NO_UPDATE")

        app, main = await self.launch(script)
        application = app.prebuilt["application"]
        async with app.run_test(size=(132, 38)) as pilot:
            await self.submit(app, pilot, "Ordinary NO_UPDATE")
            await self.until(lambda: not app.busy and len(model_calls) == 1)
            await self.submit(app, pilot, "/team")
            await self.until(lambda: main.team_enabled)
            clock = ManualTimer()
            main._team_delivery._call_later = clock.call_later
            await self.submit(app, pilot, "Recruit and announce")
            await self.until(lambda: not app.busy and len(main.team_snapshot()["members"]) == 2)
            await self.until(lambda: all(member["status"] == "idle" for member in main.team_snapshot()["members"]))
            board = main.team_snapshot()["board"]
            member_by_name = {m["name"]: m for m in main.team_snapshot()["members"]}
            reviewer = member_by_name["Reviewer"]
            developer = member_by_name["Developer"]
            self.assertEqual(len(board), 2)
            self.assertEqual(board[0]["state"], "board-only")
            self.assertEqual(board[1]["recipient"], "Reviewer")
            self.assertEqual(board[1]["content"], "@Main is incidental; @reviewer, see the code.")
            self.assertEqual([b.border_title for b in self.bubbles(app)], ["Main", "Developer"])
            self.assertEqual([renderable_plain(b) for b in self.bubbles(app)],
                             ["@everyone @everyonex An announcement @Developer", board[1]["content"]])
            self.assertFalse(any("An announcement" in message.content
                                 for _, messages in model_calls for message in messages))
            checkpoint = await state(main)
            self.assertTrue(any(message.content == "WAITING" for message in checkpoint["messages"]))

            before = len(board)
            with patch.object(app, "notify", wraps=app.notify) as notify:
                await self.submit(app, pilot, "@Reviewer @Missing reject all")
                await self.until(lambda: notify.called)
                self.assertIn("Unknown team recipient", notify.call_args.args[0])
            with patch.object(app, "notify", wraps=app.notify) as notify:
                await self.submit(app, pilot, "@Reviewer @Developer")
                await self.until(lambda: notify.called)
                self.assertIn("Add a message", notify.call_args.args[0])
            self.assertEqual(len(main.team_snapshot()["board"]), before)

            main_calls = sum(thread == main.id for thread, _ in model_calls)
            single = "  @dEvElOpEr @developer update me at dev@example.com about @Reviewer"
            await self.submit(app, pilot, single)
            await self.until(lambda: len(main.team_snapshot()["board"]) == before + 1)
            await self.until(lambda: main.team_snapshot()["board"][-1]["deliveries"][developer["id"]]["state"] == "presented")
            self.assertEqual(sum(thread == main.id for thread, _ in model_calls), main_calls)
            self.assertEqual(main.team_snapshot()["board"][-1]["content"], single)
            self.assertEqual(set(main.team_snapshot()["board"][-1]["deliveries"]), {developer["id"]})

            await self.submit(app, pilot, "@Developer @Reviewer compare notes")
            await self.until(lambda: len(self.bubbles(app)) == 4)
            await self.submit(app, pilot, "@Main @Reviewer check all requirements")
            await self.until(lambda: len(self.bubbles(app)) == 5 and not app.busy)
            await self.submit(app, pilot, "@everyone final instruction")
            await self.until(lambda: len(self.bubbles(app)) == 6 and not app.busy)
            await self.until(lambda: all(state["state"] == "presented" for entry in main.team_snapshot()["board"][2:]
                                         for state in entry["deliveries"].values()))
            self.assertFalse(any(timer.when() == 5 and not timer.cancelled() for timer in clock.calls))
            expected = [{developer["id"]}, {developer["id"], reviewer["id"]},
                        {"Main", reviewer["id"]}, {"Main", developer["id"], reviewer["id"]}]
            board = main.team_snapshot()["board"]
            self.assertEqual([set(entry["deliveries"]) for entry in board[2:]], expected)
            human_mail = [msg for _, messages in model_calls for msg in messages
                          if msg.additional_kwargs.get("mira_team_sender") == "human"]
            self.assertTrue(any(msg.content.endswith("update me at dev@example.com about @Reviewer") for msg in human_mail))
            self.assertFalse(any("@everyone final instruction" in msg.content for msg in human_mail))

            chat_text = [renderable_plain(w) for w in app.query_one(ChatLog).query(".assistant")]
            self.assertEqual(chat_text.count("NO_UPDATE"), 1)
            self.assertIn("NO_UPDATE is a status. This answer is public.", chat_text)
            self.assertNotIn("WAITING", chat_text)
            self.assertFalse(any("PRIVATE" in text for text in chat_text))

            last = board[-1]
            app.application.frontend.emit(RuntimeEvent(kind="team_view", state="published", session_id=main.id,
                                                        detail={"sequence": last["sequence"], "message_id": last["id"]}))
            self.assertEqual(len(self.bubbles(app)), 6)
            await self.until(lambda: all(member["status"] == "idle" for member in main.team_snapshot()["members"]))
            self.assertFalse(app.query_one(TeamActivity).display)
            calls_before_switch = len(model_calls)
            await pilot.click("#new-chat")
            await self.until(lambda: app.core_session is not main)
            self.assertEqual(set(self.labels(app)), {"disabled"})
            await self.until(lambda: not self.bubbles(app))
            main._team_delivery.send(None, "background", "everyone", "Background announcement")
            await pilot.pause()
            self.assertEqual(self.bubbles(app), [])
            self.assertNotIn(developer["session_id"], [row["id"] for row in application.list_sessions()])

            # Reopen a mixed board with old entries that have no transcript reference.
            team_path = main._team_delivery.path
            await main.close()
            saved = json.loads(team_path.read_text(encoding="utf-8"))
            legacy_ids = set()
            for entry in saved["mail"]["board"][:2]:
                entry.pop("human_body")
                entry.pop("deliveries")
                legacy_ids.add(entry["id"])
            team_path.write_text(json.dumps(saved), encoding="utf-8")
            main.record["events"] = [event for event in main.record["events"] if event.get("message_id") not in legacy_ids]
            main.store.save(main.record)
            reopened = await application.open_session(main.id)
            app._activate_core_session(reopened)
            await pilot.pause()
            self.assertEqual(set(self.labels(app)), {"Main", developer["id"], reviewer["id"]})
            self.assertEqual([b.team_message_id for b in self.bubbles(app)],
                             [entry["id"] for entry in reopened.team_snapshot()["board"]])
            prompts = [renderable_plain(widget) for widget in app.query_one(ChatLog).query(".user")]
            self.assertEqual(prompts.count("Ordinary NO_UPDATE"), 1)
            self.assertEqual(prompts.count(single), 1)
            self.assertEqual(len(model_calls), calls_before_switch)
            await self.submit(app, pilot, "/team")
            await self.until(lambda: not reopened.team_enabled)
            self.assertEqual(len(self.bubbles(app)), 7)
            await self.submit(app, pilot, "/team")
            await self.until(lambda: reopened.team_enabled)
            self.assertEqual(set(self.labels(app)), {"Main"})
            self.assertEqual(len(self.bubbles(app)), 7)
            self.assertTrue(all(entry["historical"] for entry in reopened.team_snapshot()["board"]))
            saved = json.loads(reopened._team_delivery.path.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["mail"]["board"]), 7)
            human_refs = [event for event in reopened.record["events"]
                          if event["type"] == "team_message" and event["message_id"] in {entry["id"] for entry in board[2:]}]
            self.assertEqual(len(human_refs), 4)
            self.assertTrue(all("text" not in event for event in human_refs))

    async def test_addressed_steering_uses_existing_invocations_and_independent_receipts(self):
        started = {name: asyncio.Event() for name in ("Main", "Developer", "Reviewer")}
        release = {name: asyncio.Event() for name in started}

        async def script(messages):
            prompts = inputs(messages)
            name = (prompts[0].splitlines()[0][len("Your name is "):-1]
                    if prompts[0].startswith("Your name is ") else "Main")
            tool_results = results(messages)
            if name == "Main" and "Concurrent work" in prompts and "hire-d" not in tool_results:
                return answer("", recruit("Developer", "hire-d"), recruit("Reviewer", "hire-r"))
            if "read" not in tool_results:
                started[name].set()
                await release[name].wait()
                return answer("", {"name": "ls", "id": "read", "args": {"path": "/"}})
            return answer(f"Final from {name}")

        app, main = await self.launch(script)
        async with app.run_test(size=(132, 37)) as pilot:
            await self.submit(app, pilot, "/team")
            await self.until(lambda: main.team_enabled)
            await self.submit(app, pilot, "Concurrent work")
            await asyncio.wait_for(asyncio.gather(*(event.wait() for event in started.values())), 20)
            members = {item["name"]: item for item in main.team_snapshot()["members"]}
            developer = members["Developer"]["id"]
            turn_id = main.mode["turn_id"]
            activity = app.query_one(TeamActivity)
            await self.until(lambda: set(activity.working) == {"Developer", "Reviewer"})
            self.assertEqual(set(activity.working), {"Developer", "Reviewer"})
            self.assertIn("are working", renderable_plain(activity))
            await self.submit(app, pilot, "@Main @Developer Use the same working context")
            await self.until(lambda: len(main.team_snapshot()["board"]) == 1)
            self.assertEqual(len(self.bubbles(app)), 1)
            mail = main._team_delivery.mail.board[0]
            self.assertEqual({key: delivery.state for key, delivery in mail.deliveries.items()},
                             {"Main": "accepted", developer: "accepted"})
            self.assertEqual(mail.deliveries["Main"].invocation, turn_id)
            release["Developer"].set()
            await self.until(lambda: mail.deliveries[developer].state == "presented")
            self.assertEqual(mail.deliveries["Main"].state, "accepted")
            await self.until(lambda: self.bubbles(app)[0].tooltip.plain == "Main: accepted, Developer: presented")
            release["Main"].set()
            release["Reviewer"].set()
            await self.until(lambda: not app.busy and not activity.display)
            self.assertEqual(mail.deliveries["Main"].state, "presented")
            self.assertEqual(main.mode["turn_id"], turn_id)
            checkpoint = (await state(main))["messages"]
            self.assertTrue(any(message.content == "Concurrent work" for message in checkpoint))
            self.assertTrue(any(message.content.endswith("Use the same working context") for message in checkpoint
                                if isinstance(message, HumanMessage)))

    async def test_waiting_and_failed_members_leave_activity_without_public_details(self):
        async def script(messages):
            prompt = inputs(messages)[0]
            if prompt.startswith("Your name is Developer"):
                return answer("", {"name": "ask_user", "id": "ask",
                                   "args": {"question": "PRIVATE QUESTION", "options": ["One", "Two"]}})
            if prompt.startswith("Your name is Reviewer"):
                raise RuntimeError("PRIVATE PROVIDER ERROR")
            if "hire-a" not in results(messages):
                return answer("", recruit("Developer", "hire-a"), recruit("Reviewer", "hire-b"))
            return answer("Main finished")

        app, main = await self.launch(script)
        async with app.run_test(size=(132, 37)) as pilot:
            await self.submit(app, pilot, "/team")
            await self.until(lambda: main.team_enabled)
            main._team_delivery._call_later = ManualTimer().call_later
            await self.submit(app, pilot, "Start work with two teammates")
            await self.until(lambda: not app.busy and "Developer · waiting for input" in self.labels(app).values()
                             and "Reviewer · error · recovery pending" in self.labels(app).values())
            self.assertFalse(app.query_one(TeamActivity).display)
            self.assertFalse(app.query_one(PromptPanel).active)
            transcript = [renderable_plain(widget) for widget in app.query_one(ChatLog).query(".message")]
            self.assertFalse(any("PRIVATE" in text for text in transcript))
            await self.submit(app, pilot, "@Developer Follow up after the question")
            await self.until(lambda: "Developer · waiting for input · 1 unread" in self.labels(app).values())
            entry, = main.team_snapshot()["board"]
            delivery, = entry["deliveries"].values()
            self.assertEqual(delivery["state"], "pending")
