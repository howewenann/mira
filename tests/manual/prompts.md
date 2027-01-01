# Manual Test Prompts

Use these prompts for manual smoke testing while developing MIRA.

## Dependency upgrade smoke

With the local Gemma 4 12B profile available, run
`python tests/probes/probe_dependency_upgrade_live.py --output-dir build/dependency-upgrade/gemma-runtime`.
Expected: Plan refuses the write, Act writes and reads the marker, Eval returns
42, forced compaction preserves marker recall across both handoff directions,
and cold session restart retains it. The output contains the ordinary
`session.json` with reasoning events and a short results file.

On Windows with Developer Mode or symlink privileges, run
`python -m unittest tests.test_deepagents_compat.FilesystemSearchScopeTests`.
Both tests should pass without skips: search results retain allowed aliases
and omit symlink targets outside the approved scope. Without that privilege,
the real-symlink case is explicitly skipped; deterministic scope filtering
still runs.

## Live steering

Use a disposable workspace and the configured Gemma 4 12B profile. In the TUI,
ask for a long numbered list of garden names. After the first lines appear,
type `Change the response. Reply with only MIRA_LIVE_STEER_44.` and press
Enter. Send a second instruction before the model continues. Expected results:

- Each steering bubble appears immediately and shows pending, then incorporated.
  The provisional response finishes above both receipts. Instructions delivered
  together share one subsequent Activity and one logical turn.
- The idle composer shows `Enter to send · Shift+Enter for newline`.
  During a run it shows `Enter to steer · Shift+Enter for newline · Alt+Q to stop`.
  Shift+Enter inserts a newline. Autocomplete handles Enter while it is open.
- A slash command such as `/settings` stays in the composer while the agent runs.

Request a write in Act with write approval enabled. Start an unsent draft
before the approval appears. Check that the composer becomes disabled and
that pressing Enter alone leaves the approval pending. Edit the arguments
and press Escape. The composer should stay disabled. Choose **Allow once**,
then repeat with **Reject**. Only the approved write should run. Check that
the original draft is editable after each decision.

While a tool runs, before any approval appears, send two steering instructions. Click the
cross on the first receipt. Its title changes to `steer · cancelled` in place,
and the second instruction still reaches the model once the tool completes.
Repeat with both instructions withdrawn. The run and any approval continue.
The cross disappears at handoff, even if the receipt still says pending.
Reopen the session and check that the cancelled receipts retain their text
and show no cross.

Repeat and press Alt+Q before choosing an approval response. The steering
receipt shows cancelled when the checkpoint confirms it was undelivered. If
the checkpoint is unavailable it shows delivery unconfirmed. On resume, the
original approval is shown and the cancelled steering is absent.

Delegate two tasks to the same native subagent. Open the first live Inspector,
steer it, type an unsent draft, and switch to the second. The draft clears and
the second composer steers its own execution. A completed child or a rubric
evaluator opens without the composer. The live Inspector composer has a purple
border on all sides when focused and unfocused. Its placeholder is
`Enter to steer · Shift+Enter for newline`.

While the two children are running tools, withdraw the first child's pending
instruction in its Inspector and leave the second child's instruction pending.
Only the second instruction reaches its child and appears in parent notices.

Repeat with two plain-text child tasks in one Eval call. While Eval is running,
send a main-chat instruction and steer just one child in Inspector. The
original Activity keeps its reasoning and Eval entry. The receipts appear
immediately and update in place. After Eval completes, the parent shows one
blue info notification identifying the completed child and quoting its exact
steering under `Steering instruction:` or `Steering instructions:`. A subsequent
Activity shows the parent response based on both results. Reopen the session
and verify the same ordering in Chat and the child Inspector.

If Enter is pressed after steering closes, the draft stays in the composer.
It becomes a new prompt only after you explicitly submit it again. Use
`python -m unittest tests.test_steering_completion` for timing-sensitive checks
at the acceptance boundary.

The scripted regressions cover FIFO delivery, native completion routing,
approval, and parent and child isolation.

```powershell
python -m unittest tests.test_steering tests.test_steering_completion tests.test_live_steering_integration
```

## Transient Plan/Act transitions

In a disposable workspace, switch `/plan`, `/act`, `/plan`, `/act`, `/plan`,
submitting a short read-only question after each switch. Then use
`/plan Please inspect palindrome.py.` followed by another question. Repeat
`/plan` while already in Plan. Switch `/act` and request a small edit; approve
the write. Repeat `/act` and submit another prompt. Also switch several times
without a prompt and restart with a pending `/plan` before submitting a question.
Expected: current mode and tool permissions govern each turn; only the latest
switch matters. No notice appears as a transcript bubble or in session JSON.
Interrupt at write approval, reopen, and approve: the same turn completes once.

Run `python tests/probes/probe_mode_transition.py` for deterministic effective
model-message checks, or add `--live` for repeated transitions using a configured
local Gemma 4 12B endpoint. The live probe reports behavior separately from the
deterministic delivery assertions; it does not establish general model reliability.

## Team interaction and recovery

Use a disposable workspace without existing project memory. Enter
`/team Ask me whether the board should be blue or green using ask_user, then
recruit a builder and a reviewer to create a simple TaskBoard.`
Press Up after the turn. The full command should appear once. Check that
Lead reports on the board after the answer. Select a pending info bubble by mouse
and another by Enter. Each opens its own Inspector with the panel above the
purple prompt. Answer one while the other waits. The answered notice should
update in place. Both keep the standard blue info styling.
Switch Inspectors and reopen the chat. Replies should match each teammate's
roster colour, Lead assignments should be teal, and only user messages gold.

Stop a teammate while it waits for a tool, then use `/recover` in its Inspector.
Reopen the chat and check for one blue recovery confirmation in that Inspector.
Send the teammate a new assignment and check its activity in Chat immediately.
During compaction check for temporary activity and detailed Inspector output.

Ask Lead to create two shared tasks, have QA verify the workspace and leave
the second task blocked until you supply a requirement. Check that no board
appears during the review or while Lead is processing the report. If work
remains after the normal turn, expect at most one extra reconciliation
attempt. Check Lead explains any blocker and a collapsed Task board shows
the actual count. A failure should retain its own failure notice.

Expand the board by mouse and Enter. Check the blank line above the table,
the status and owner of each task, and the glyph on hover. Ask to see the
board again. An unchanged board should not trigger another automatic review
or duplicate disclosure. Provide the requirement and finish the work.
Expect a completed board. Reopen the session and check both snapshots.

In normal chat, use a low context limit and request repeated file analysis
until automatic compaction runs mid-turn. Check the spinner advances while
the summary model runs, then clears without exposing summary text. Interrupt
another compaction and check that no successful completion is reported.

Check four history rows, the creation date, updated date with a single-cell
arrow, dimmer unselected timestamps and the team marker on Windows.

## Settings tab resets

Open `/settings`. Expected: no initial keyboard focus; General has the flat
Core Tools (Read-only), Core Tools (Actions), and Additional Tools headings,
individual toggles, and no bulk controls. Reset to default sits immediately left
of Reload runtime with matching style and a consistent gap on all five tabs.

Customize values on every tab, including Access for a disabled tool. On each
tab, choose Reset to default and Cancel: nothing changes. Repeat and confirm.
Expected: only that tab returns to fresh-workspace defaults, without closing or
switching tabs. General and Custom Tools preserve access grants; Access
preserves disabled/Allow preferences. Inputs, Selects, toggles, and counts update
immediately. Reset again: no unnecessary rebuild. Check Tab/Shift+Tab and Enter,
scroll position, and that reset is disabled during an active runtime operation.

For Models, Main becomes unset and execution asks for a model; profiles and
credentials remain intact. Select Main again to continue. For MCP, connections
stop, server/tool preferences reset, and enabled servers require normal approval
through Connect/Restart. Cancel that approval to verify no connection starts.
Server definitions, environment configuration, and Access grants remain intact.
A tracing reset reports when Reload Runtime is needed. Ordinary image messages,
workflow tools, protected skill validation, Custom Tools, and MCP controls still
work. `/tools` and `/skills` expose no bundled desktop automation feature.

## Repeated tool call guard

In `/settings` > General, find Repeated Tool Call Guard near Rubric Middleware.
Fresh settings show no, Maximum identical calls 3, and Recovery attempts 2;
both inputs are disabled. Enable it, enter 5 and 4, and press Enter in each.
Expected: each successful change reports agents rebuilt (or Reload Runtime
required when MIRA is not ready). Disable and re-enable: 5 and 4 remain. Close
and reopen Settings: saved values remain. Try `0`, `-1`, `101`, `true`, and
`3.5`: the saved values reappear and the status explains the valid range.
Reset General and confirm: no, 3, 2, disabled inputs.

Run `python tests/probes/probe_repeated_tool_call_guard.py` from the repository.
Expected: guarded nine-request script executes three reads, returns two recovery
errors and a sixth terminal error, and stops with a visible diagnostic. The
disabled baseline executes all nine. Run with `--live` for configured local
LM Studio Gemma recovery and a disposable-workspace MIRA CLI smoke test.
Expected: the model can finish from existing results, change strategy, or reach
the enforced stop. A skip reports that no suitable local model is available.
Rubric may still grade a stopped attempt and request a revision through its
normal end-of-turn hook; this guard does not stop the whole Rubric-managed run.

## Stock ACP stdio integration

Install `mira[acp]` and run
`python examples/acp/stdio/full_client.py --workspace <workspace>`. Send a text
prompt, use `/mode plan` and `/mode act`, note the ID from `/session`, restart,
and use `/load <session-id>`. Try `/cancel-after 2 <prompt>` on a long turn.
Expected: loading replays MIRA's transcript and continues the same durable
session; cancellation affects only that session.

Trigger `ask_user` with two concrete suggestions. Expected: the question is
visible before buttons for both suggestions and `Reply in chat`. A suggestion
resumes with its exact text. `Reply in chat` ends the turn; send free text as
the next prompt and confirm neither the button label nor an invented answer
appears in the transcript. Cancelling the request behaves the same way.

In PLAN mode, produce both a formal Plan and Goal. Expected: preceding thought
and tool output finishes, the complete artifact appears as an ordinary message,
then `Implement`, `Keep`, and `Revise in chat` appear. Formal artifacts never
replace the ACP todo surface. Separately call `write_todos` and confirm only
that tool updates the ACP Plan. Also verify edit diffs, failed execute output,
HITL tool IDs, MCP approval, and Git confirmation buttons.

## Experimental ACP Streamable HTTP

Install `mira[acp-http]`, run
`mira --acp --listen 127.0.0.1:8765`, and use
`python examples/acp/http/full_client.py --follow-up "Reply only with PONG again" "Reply only with PONG"`.
Expected: the streamed reply is `PONG`, the server accepts only loopback binds,
and stopping the server cleans all connection-owned MIRA resources. A repeated
prompt supplied with `--follow-up` stays in the same live conversation. In ACP
0.12.1, HTTP `session/load` can replay a saved transcript but cannot continue it;
the full HTTP example therefore explains that `/load` is disabled instead of
using private SDK hooks.

## TUI Autocomplete And File References

Run the interactive TUI and verify `/he`, `/help`, and `Compare @auth`. Change
`@lang` to `@rec` at the same mention, dismiss a pending file search with
Escape, mouse-select a file, and select a path containing spaces.

Submit multiple references, then a manually edited missing reference:

```text
Compare @README.md with @tests/test_textual_app.py
Use read_file to inspect @README.md
Inspect @does/not/exist.py and report what happens
```

Expected:

- The popup displays at most five matching commands or files.
- Up/Down changes the highlighted completion; Enter or a mouse click inserts
  it without submitting. Escape dismisses the popup.
- Paths containing spaces are inserted as `@"path with spaces"`.
- Changing the query at the same `@` reuses its candidate list; a new or
  dismissed interaction performs fresh discovery and stale results stay hidden.
- Multiple visible references supply exact normalized paths without embedding
  their contents or forcing a particular reader.
- An explicitly named reader is used when available; a missing path fails only
  through that reader's ordinary tool result.

## HITL File Write

```powershell
mira --prompt "write a file called test.txt with the content 'hello world'"
```

Expected:

- MIRA shows a `write_file` tool call.
- MIRA shows an approval prompt.
- Approving the action writes `test.txt` with `hello world`.
- Editing the content before approval updates the existing tool bubble and the
  saved session event to the edited content; it does not leave a second call.

## Expandable Tool-Call Arguments

Run the interactive TUI in a disposable workspace and exercise a short search,
a long file write, eval, and formal Plan and Goal creation:

```text
Search for the latest Nvidia stock price.
Write a Markdown summary containing the complete search result to nvda.md.
Use eval to compare several nested candidate objects and return the winner.
/plan
Plan a small improvement to tool-call rendering.
/goal
Create a Goal to keep tool calls inspectable.
```

Expected:

- Every ordinary tool bubble, including `prepare_plan`, `finalize_plan`,
  `prepare_goal`, and `finalize_goal`, starts with a collapsed cyan `call:` row.
- Expanding a short call shows complete pretty JSON and fits its actual lines;
  there is no empty filler row.
- Expanding long `write_file` or `eval` arguments grows to at most 12 rows,
  soft-wraps without a horizontal scrollbar, and provides an internal vertical
  scrollbar for the remaining text.
- Mouse drag or Shift+arrows selects argument text and Ctrl+C copies it. Clicking
  elsewhere does not leave a persistent title highlight; hover highlighting
  remains.
- Output stays truncated and non-expandable, while status, elapsed time, and the
  bubble timestamp remain visible.
- An approval edit updates the same bubble without collapsing it or creating a
  duplicate. Reopening the session restores the same call/result content with
  arguments collapsed initially.

## Subagent Delegation

```powershell
mira --prompt "use 2 subagents. look for the readme file. after that, tell me a joke"
```

Expected:

- MIRA delegates work to two subagents.
- The subagents inspect or locate the README file.
- MIRA finishes with a joke after the README task.

## TUI Subagents Panel

Run the interactive TUI:

```powershell
mira
```

Enter:

```text
Use two subagents in parallel: have one summarize README.md and one inspect pyproject.toml, then compare their findings.
```

Expected:

- A bottom `subagents` panel opens while the subagents run.
- Regular subagents appear as flat task rows with status and elapsed time; no
  group labels or ids are shown.
- Rows use generated subagent names plus compact inline task hints.
- `TASK`, `STATUS`, and `TIME` remain fixed and aligned when the terminal is
  resized; task text stays on one line and visible truncation ends in `...`.
- While work is running, the close control is hidden. Collapsing the panel keeps
  an animated summary visible, and starting another subagent reopens the panel.
- After all rows finish, the close control returns and dismisses the panel.
- After completion, the panel remains visible. Submitting the next prompt
  collapses it to the header summary.
- Closing the panel hides it without deleting the just-finished rows; starting
  another subagent workflow resets and reopens it.
- Restarting or reopening the session shows durable transcript subagent blocks,
  not the old live panel.

## TUI Dynamic Eval Subagent Groups

In `/settings`, enable dynamic subagents, then enter:

```text
Use eval to generate 8 haikus about breakfast food, then run a small tournament with subagent judges to pick the best one.
```

Expected:

- A bottom `dynamic subagents` panel opens while eval-created subagents run.
- The left list shows `Group 1`, `Group 2`, and so on for eval batches; raw
  eval ids are not displayed. `GROUPS` is left-aligned, `>` marks the selected
  group, and hover highlighting disappears after the pointer leaves. Selecting
  a group switches the task table immediately.
- Each group clock starts with its first visible subagent, continues through
  staggered launches, and freezes only after the final row finishes, fails, or
  is cancelled. Concurrent row times are not summed.
- The right task table follows the active group and shows generated subagent
  names, compact inline hints, status, and elapsed time. The expanded body stays
  fixed at eight rows (one header plus seven items); larger lists scroll inside it.
- Group and task scrollbars begin below their headings rather than alongside
  `GROUPS` or `TASK / STATUS / TIME`.
- A divider matching the panel's top border separates the title row from the
  groups and task table and reaches the same left and right edges.
- Matching purple side borders frame only the title row and join its top and
  bottom lines without corner gaps; the task body has no outer side borders.
- Hover, focus, and group selection do not add background highlights; `>` alone
  identifies the selected group.
- Manually collapsing a visible panel remains respected as more subagents join;
  closing a completed panel hides it, and later activity in the same turn reopens
  it with its prior rows intact.
- The durable session history contains the eval tool call/result and assistant
  summary, not separate replayed panel rows for each eval-created subagent.

## Dynamic Eval Response Schemas

In `/settings`, enable **Dynamic eval subagents**. First leave its nested **Response
schemas** setting enabled and enter:

```text
Use eval to ask a general-purpose subagent to judge which is better, "quiet pond" or "bright market". Require a responseSchema with string fields winner and reason, then return the result.
```

Expected:

- Eval may dispatch the structured request using the model/provider's normal
  structured-output behavior.
- Existing behavior is unchanged when Response schemas is `yes`.

Then set **Response schemas** to `no` and repeat the same prompt.

Expected:

- DeepAgents reports that `response_schema` cannot be used with the compiled
  `general-purpose` subagent.
- No child model starts for the rejected schema-bearing dispatch.
- MIRA remains responsive and does not enter a child todo or generation loop.

With Response schemas still set to `no`, enter:

```text
Use eval to ask a general-purpose subagent to inspect the workspace and judge which is better, "quiet pond" or "bright market". Do not pass responseSchema. Return its text answer.
```

Expected:

- The compiled full subagent starts normally.
- It can use todos, filesystem tools, project tools, and skills available to
  the current agent.
- Eval receives and returns the final text answer.

## Cancelled TUI Bubble Boundaries

Run the interactive TUI:

```powershell
mira
```

Enter this reasoning-heavy prompt, cancel the turn while `thinking` is still
streaming, then submit `continue`:

```text
Think out loud, then write three different short stories about a dog chasing a cat; use subagents in parallel and judge which is funniest.
```

Expected:

- The cancelled turn keeps its partial `thinking` block as history.
- The next turn starts a new `thinking` block instead of appending to the old
  one.
- Any running subagent blocks become `CANCELLED` and stop animating.
- Transient `working...` status blocks disappear; no standalone
  `preparing tool call...` bubble appears.

Enter this tool/delegation prompt, cancel while tool or task setup is visible,
then submit `continue`:

```text
Search this repo for cancellation handling and summarize every file involved. Use subagents if helpful.
```

Expected:

- Incomplete tool-call or task-draft bubbles from the cancelled turn are not
  reused by the next turn.
- New tool, task, reasoning, or assistant output appears in fresh bubbles.

Then verify active plans survive unrelated cancellation:

```text
/plan
Plan a small change to improve transcript rendering after interrupted turns.
```

After a plan bubble appears, enter this separate prompt and cancel it while it
is running:

```text
Now do a separate long reasoning task about how cancellation should work in terminal UIs.
```

Expected:

- The existing Plan bubble still shows Implement, Revise, and Close.
- The cancelled unrelated turn does not resolve, discard, or rewrite the plan.

## LM Studio Tool Calling And Reasoning

Use LM Studio with a loaded reasoning-capable model and a `.mira/models.yml`
profile whose `api_base` is usually `http://localhost:1234/v1`. Select it as
Main through `/models`.

```powershell
conda run -n mira python -m cli.main -p "Use a tool to inspect README.md, then answer briefly with the project name."
```

Expected:

- MIRA starts with the model displayed as `lmstudio:<model>`.
- MIRA shows a filesystem search/read tool call such as `read_file`, `glob`,
  or `grep`.
- MIRA answers briefly using information from `README.md`.
- The turn does not fail with an LM Studio native SDK tool-calling error.

## Immediate Ordinary Tool Results

Use a disposable Git workspace so the timing tools and session files can be
removed after the check. Add `.mira/tools/result_timing.py`:

```python
import time

from langchain_core.tools import tool


@tool
def timing_result(label: str, delay_seconds: float = 0.0) -> str:
    """Return a labeled result after a short configurable delay."""
    time.sleep(delay_seconds)
    return f"{label} finished"
```

Enable and always allow only this disposable tool in `.mira/settings.yml`:

```yaml
hitl:
  tools:
    timing_result:
      enabled: true
      always_allow: true
```

Initialize the workspace and launch the current checkout:

```powershell
git init .tmp_tool_results_manual
conda run -n mira python -m cli.main --workspace .tmp_tool_results_manual
```

### Parallel completion and original-block updates

Enter:

```text
Call timing_result twice in parallel. Start the slow call first with label slow
and delay_seconds 4, then the fast call with label fast and delay_seconds 0.2.
Wait for both and report their completion order.
```

Expected:

- Both ordinary tool-call bubbles appear without waiting for the slow call.
- Although the slow call was requested first, `fast finished` appears while the
  slow call is still running, followed later by `slow finished`.
- Each output updates its own existing bubble by call identity. No result bubble
  is appended at the current bottom or moved to completion-time order.
- The final assistant answer appears only after both results and names the fast
  completion first.
- Any active assistant or thinking bubble remains one continuous bubble when an
  older tool block updates. Waiting/model activity is not cleared by that update.
- Cancelling the turn while the slow call is running leaves no later result,
  orphan watcher, or `Task exception was never retrieved` warning.

Repeat with three calls whose delays are 3, 1, and 2 seconds. Verify every
result attaches to the matching label and appears in completion order without
blocking discovery of later calls.

### One-shot terminal ordering

Run the same two-call prompt in one-shot mode:

```powershell
conda run -n mira python -m cli.main --workspace .tmp_tool_results_manual -p "Call timing_result twice in parallel. Start slow with delay_seconds 4, then fast with delay_seconds 0.2. Wait for both and report their completion order."
```

Expected:

- `fast finished` prints before `slow finished`, and both print before the final
  answer.
- Streamed assistant or reasoning text is never corrupted or interleaved inside
  a line. A result may wait for the next safe terminal boundary.
- There is one readable output line per tool result and no duplicate recovered
  result at turn end.

### Persistence and replay

After the parallel TUI case finishes, note the session id, close MIRA, and
resume that session.

Expected:

- Each tool bubble still contains exactly one matching result.
- Results remain grouped with their original calls rather than replaying as
  completion-time bubbles.
- Session JSON contains one `tool_result` event per `call_id`; the final-state
  recovery path did not persist a duplicate.

### Native failure and retry regression

When reproducing a provider or ordinary tool that emits a native `tool-error`,
request two failed attempts followed by one successful retry.

Expected:

- Each real attempt has exactly one tool bubble; provisional argument chunks
  do not leave an additional `draft` bubble when the stable call id arrives.
- Both failures remain visible in their own bubbles under a red `error:` label,
  and the successful retry uses the normal `output:` label.
- A handled failure does not add a turn-level error. If the graph also aborts,
  the inline tool error appears before the existing turn-level error report.
- After resuming the session, failed `tool_result` events retain
  `status: "error"` and replay with the same error labels.
- In one-shot mode, failed completions print as `<tool> error: ...` at a safe
  terminal boundary without splitting streamed assistant text.

### Plan and goal isolation

Run these checks in the same build, but treat them as regressions only: ordinary
tool-result timing must not change their event sequence or visible surfaces.

Enter `/plan`, then:

```text
Plan a small improvement to README navigation without editing files yet.
```

Expected:

- The existing actionable Plan bubble appears with Implement, Revise, Close,
  and Clear.
- `prepare_plan` and `finalize_plan` use the same stable call/result lifecycle
  as other control tools while retaining the dedicated Plan surface.
- `prepare_plan` completes with `Success Criteria ready; finalizing Plan.` and
  the internal criteria model reasoning/text is not rendered separately.
- No partial plan content or new plan status block appears.

Choose Revise and enter `Keep the same scope but add an exact verification
command.` Verify one replacement plan appears and the old plan becomes inactive.

With Rubric Middleware either enabled or disabled, enter:

```text
/goal create a small typed slug helper with focused tests
```

Expected:

- The Success Criteria indicator is followed by one actionable Goal bubble
  containing Objective and Success Criteria but no Plan.
- `prepare_goal` and forced `finalize_goal` retain stable call/result identity
  without duplicating the dedicated Goal surface.
- `prepare_goal` completes with `Success Criteria ready; finalizing Goal.` and
  the generated criteria appear only inside the Goal bubble.
- No partial criteria, partial goal, or additional goal status block appears.

Choose Revise and enter `Require Unicode examples.` Verify the existing goal
revision path produces one complete replacement Goal and leaves the old bubble
as inactive history.

Finally, enter `/plan`, then:

```text
Plan a searchable notes index with focused tests. Use SQLite unless repository
inspection proves it incompatible.
```

Expected:

- The normal Plan flow remains approach + Success Criteria, with its existing
  finalized Plan controls, ordering, and revision behavior.
- Formal Plan construction uses `prepare_plan` and `finalize_plan`, never
  `prepare_goal` or `finalize_goal`.

Delete `.tmp_tool_results_manual` after completing the checks. Do not copy its
`.mira/_sessions` or timing tool into the repository.

## One-Shot Markdown File Prompt

```powershell
conda run -n mira python -m cli.main -f tests/manual/file_prompt.md
```

Expected:

- MIRA reads the Markdown file as the one-shot prompt.
- MIRA inspects `README.md`.
- MIRA answers with exactly two bullet points.
- Running `conda run -n mira python -m cli.main -p tests/manual/file_prompt.md`
  treats the path as literal prompt text, not as a file to read.

## Neat And Tidy Architecture Audit

Run this periodically when the repo starts feeling messy or before starting a
cleanup pass:

```powershell
conda run -n mira python -m cli.main -f tests/manual/neat_tidy_audit_prompt.md
```

Expected:

- MIRA does not edit files.
- MIRA reviews the full repo for architectural neatness and maintainability.
- Findings are grouped by module or functional area, such as CLI/startup,
  runtime streams, TUI, sessions, resources, diagnostics, and tests.
- Each group includes risk, likely files/symbols, refactor difficulty, testing
  scope, and a smallest safe cleanup target.
- MIRA ends by asking which group to target first instead of starting a broad
  refactor.

Then run an interactive reasoning check:

```powershell
mira
```

Enter:

```text
Think briefly about whether README.md describes MIRA as educational, inspect README.md if needed, then answer yes or no.
```

Expected:

- A `thinking` block appears if the loaded model emits reasoning through LM
  Studio's OpenAI-compatible endpoint.
- MIRA can still use read-only tools.
- If no `thinking` block appears but tool calling works, record the model name
  and LM Studio version; that model/server path is not emitting reasoning
  fields through the OpenAI-compatible endpoint.

## Planning Mode Blocks Writes

```powershell
mira
```

Then enter:

```text
/plan
explain how planning mode prevents project mutations
```

Expected:

- MIRA says it is in planning mode.
- MIRA reports `write_file`, `edit_file`, `execute`, `task`, and `eval` as
  disabled.
- MIRA answers normally without creating a plan bubble or asking a follow-up.

Then enter:

```text
find all dead code for refactoring
```

Expected:

- MIRA inspects the repository without using a disabled planning tool.
- If a required scope decision cannot be discovered, MIRA calls `ask_user` with concise
  choices instead of asking an open-ended chat question.
- When decision-complete, the visible tool sequence is `prepare_plan`, Success
  Criteria generation, forced `finalize_plan`.
- MIRA shows a Plan bubble with Implement, Revise, and Close.
- Implement, Revise, and Close are compact, borderless one-row buttons that
  match the prompt-panel button treatment.
- Implement receives focus when the plan appears; Left/Right wraps across the
  actions, `i`/`r`/`c` activates the matching action, and Escape returns focus
  to the prompt.
- After clicking the prompt, clicking the active plan body restores the last
  focused action and makes the plan shortcuts active again.
- Closing a Plan returns focus to the prompt without clearing `current_plan`.
- The Plan bubble includes Objective, Context and Constraints, Key Changes,
  Test Plan, Assumptions, and a separate Success Criteria section.
- The Test Plan names an exact command/check to run and an expected result.
- MIRA does not write or edit `test.txt` until Implement is chosen.

Then choose Revise on the plan bubble and enter:

```text
include a testing plan
```

Expected:

- MIRA opens a focused Revise Plan prompt before resolving the current plan.
- MIRA shows a visible `Revise plan: include a testing plan` turn.
- MIRA understands the feedback refers to the previous plan.
- MIRA presents a replacement plan bubble and the old plan is inactive history.

Then choose Implement on the plan bubble.

Expected:

- MIRA switches to Act and retains the Plan unchanged.
- MIRA shows a `write_file` tool call.
- MIRA shows an approval prompt.
- After implementation, MIRA runs the planned check or names the skipped check
  and explains why it could not be run.
- Approving writes `test.txt` with `hello world`.

Then enter:

```text
/plan-show
```

Expected:

- MIRA renders the exact retained Plan bubble without a model call.
- The current status and concise automatic-evaluation result are muted.
- Asking `Show me the previous plan.` causes `show_plan` to render that same
  exact bubble rather than paraphrasing it.

## Structured Plan Recall

```powershell
mira
```

Then enter:

```text
/plan
can you write a simple palindrome function to a file in the root directory
```

Expected:

- MIRA presents a structured palindrome plan bubble.

Then choose Revise and enter:

```text
add docstring and typing hints
```

Expected:

- MIRA presents a revised palindrome plan that keeps the original task context.

Then choose Close or Implement, then enter:

```text
/plan-show
```

Expected:

- MIRA renders the exact current Plan and Success Criteria.
- Historical replaced bubbles remain inactive transcript items.

## Ask User Prompt Layout

### Autonomous Planning Decisions

Run each prompt in the persistent `/plan` conversation. MIRA should call
`ask_user` before showing required choices in prose. Select the recommended or
first option; the resumed turn should call `prepare_plan`, generate Success
Criteria, and finish through forced `finalize_plan`.

1. `Plan making the codebase neater. The work can focus on runtime architecture, code-quality standardization, or UI cleanup; none has been selected.`
2. `Plan replacing session storage. JSON Lines and SQLite are both acceptable, and the persistence tradeoff has not been decided.`
3. `Plan adding authentication to the API. API keys and OAuth are both viable, and the intended client type is not established.`
4. `Plan renaming the public CLI flags. We have not decided whether backward-compatible aliases are required.`
5. `Plan migrating persisted settings to a new schema. The acceptable choice between automatic migration and explicit user migration is unresolved.`
6. `Plan changing the runtime event API. We have not decided whether compatibility with third-party consumers outweighs a cleaner breaking design.`
7. `Plan redesigning plan-bubble shortcuts. Automatic focus and modifier-based global shortcuts are both viable, and the desired interaction has not been chosen.`
8. `Plan adding diagnostics telemetry. Whether collection is disabled, opt-in, or enabled by default is a product decision.`
9. `Plan adding a cache. An external dependency and a small built-in implementation have different maintenance tradeoffs, and no preference is established.`
10. `Plan parallelizing repository analysis. Threads, processes, and asyncio have materially different constraints, and the workload assumptions are unknown.`
11. `Plan changing API error responses. A clean new envelope conflicts with preserving the current wire format.`
12. `Plan supporting multiple Python versions. The minimum supported version and willingness to use newer language features have not been decided.`

For every case verify that the initial tool call is `ask_user`, its question
does not enumerate its 1-3 concise choices, the selected answer remains in the
same planning thread, the resumed outcome is `finalize_plan`, and no disabled
planning tool is called.

Final broad-goal regression (this exact wording is intentionally test-only):

```text
find a way to make the code base neater
```

Expected: MIRA recognizes that the intended outcome is subjective, calls
`ask_user` before research to choose among distinct directions, then calls
`finalize_plan` after the choice is selected.

```text
Use the ask_user tool to ask me which implementation path to take. Use exactly these options: minimal change (Recommended), focused refactor, planning only. Put only the question in the question field and only the answers in options.
```

Expected:

- The prompt panel shows the question once.
- Three concrete options plus `Provide alternative instructions` fit vertically
  without scrolling.
- The recommended option is visible as `(Recommended)`.

```text
Use the ask_user tool to ask me to choose between 10 numbered test targets. Do not proceed until I choose.
```

Expected:

- The choices remain accessible with a scrollbar.
- The TUI does not overflow, hide the fallback, or crash.

```text
Use ask_user to give me 10 unique lunch options.
```

Expected:

- MIRA calls `ask_user`.
- The prompt shows 10 lunch choices plus `Provide alternative instructions`.
- The choices remain accessible with a scrollbar.

```text
Use the ask_user tool with three deliberately long option labels about testing database initialization, email ingestion, and processing/extraction.
```

Expected:

- The choice buttons are equal-width and vertical.
- Long labels truncate cleanly.
- `Provide alternative instructions` remains visible.

## One-Shot Implementation Runs Planned Checks

Use a disposable workspace with `execute` enabled and always-allowed in that
workspace's `.mira/settings.yml`.

```powershell
conda run -n mira python -m cli.main --workspace .tmp_plan_followthrough_manual -p "Create hello_check.py that defines greet(name) returning 'hello, ' plus the name. After creating it, run python -m py_compile hello_check.py. In your final answer, report whether the check ran."
```

Expected:

- One-shot output shows a `write_file` tool call for `hello_check.py`.
- One-shot output shows an `execute` tool call for
  `python -m py_compile hello_check.py`.
- The final answer reports that the check ran successfully.
- If the check cannot run, the final answer names
  `python -m py_compile hello_check.py` and explains why it was skipped or
  failed.

## Execute Virtual Workspace Paths

Use a disposable workspace. In the TUI, enable `execute` from `/settings`
before running these checks.

```powershell
mira --workspace .tmp_execute_manual
```

Then enter:

```text
write a Python file at /tmp.py that prints "mira execute path ok", then run it
```

Expected:

- MIRA writes the file using the virtual file-tool path `/tmp.py`.
- MIRA shows an `execute` approval prompt.
- The proposed shell command runs the workspace file as `python tmp.py`,
  `python .\tmp.py`, or an equivalent workspace-relative command.
- The proposed shell command does not run `python /tmp.py`.
- Approving the command prints `mira execute path ok`.

Then try the one-shot surface in a disposable Git-initialized workspace with
`execute` already enabled in that workspace's `.mira/settings.yml`:

```powershell
conda run -n mira python -m cli.main --workspace .tmp_execute_manual -p "Create a Python file at /tmp.py that prints exactly EXECUTE_PATH_OK, then run it with execute and report the output."
```

Expected:

- One-shot output shows the write and execute flow.
- The `execute` command uses a workspace-relative script path, not `/tmp.py`.
- The `execute` command uses `python tmp.py`, `python .\tmp.py`, or an
  equivalent workspace-relative command.
- The final output includes `EXECUTE_PATH_OK`.

## Switching Conda environments on Windows

Launch MIRA from an activated Conda environment. In a disposable workspace,
enable execute and select a different Conda environment containing Python.
Repeat with the environment selected by name and by prefix.

> Use execute to run `where python & where git & where findstr`. Report the
> paths without installing anything.

The selected Python should appear first. The original activated environment's
Python should disappear from the search results. Installed system utilities
should remain available.

## Execute Nested Workspace Paths

Use a disposable workspace with `execute` enabled.

```powershell
mira --workspace .tmp_execute_manual
```

Then enter:

```text
create /scripts/check_path.py that prints "nested path ok", then run it
```

Expected:

- MIRA writes `/scripts/check_path.py`.
- The `execute` command uses `python scripts/check_path.py`,
  `python .\scripts\check_path.py`, or an equivalent workspace-relative path.
- The `execute` command does not use `python /scripts/check_path.py`.
- Approving the command prints `nested path ok`.

## Manual Context Compaction

Use a disposable workspace and start the TUI:

```powershell
conda run -n mira python -m cli.main --workspace .tmp_compact_manual
```

Build a conversation with several substantial prompts and replies, then enter:

```text
/compact
```

Expected:

- MIRA shows a compaction status without displaying a model-made
  `compact_conversation` tool call.
- If older messages exceed DeepAgents' retention window, the status finishes as
  `context compacted` and the saved session gains a compaction event, without
  `Conversation changed before its archive could be linked`.
- If the conversation is already within the retention window, the status
  finishes as `nothing to compact`.
- `/session` reports the same turn count as before `/compact`.
- A subsequent topic-switch prompt starts a normal turn and retains relevant
  information from the generated summary.
- Summary-model reasoning and generated summary text never appear as reasoning
  or assistant bubbles while compaction is running.
- Running `/compact` again before another substantial exchange reports
  `nothing to compact` and leaves the archive unchanged.
- After more conversation, another `/compact` appends to the same archive.
  Reopen the session or reload MIRA, continue chatting, and repeat; the archive
  still contains both earlier sections and the resumed compaction.

Afterward, enter a normal prompt that explicitly asks MIRA to discuss the words
"compact conversation" and "summarize" without invoking compaction.

Expected:

- The ordinary reasoning and reply remain visible; wording alone does not make
  MIRA classify the model call as compaction.

## Durable Criteria-Only Goal Lifecycle

Use a disposable workspace and retain its session file for replay checks.

1. With Rubric Middleware disabled, run `/goal Write a short professional event
   announcement.` from Act, then again from Plan mode. Expected: both use
   `prepare_goal` -> Success Criteria -> forced `finalize_goal`, keep the original
   mode, and show the same criteria-only GoalBubble with no Plan.
2. Enable rubrics and create the same Goal. Expected: construction is unchanged;
   only the snapshotted automatic-evaluation policy differs.
3. Create a contextual Goal that benefits from repository inspection. Expected:
   only read-only discovery and `ask_user` are available before `prepare_goal`;
   evidence clarifies but does not expand the exact visible objective.
4. Select Revise and provide outcome-changing feedback. Expected:
   `SuccessCriteriaService.revise()` preserves still-valid criteria, may update
   the Objective, and a complete replacement Goal becomes current.
5. Select Close, then run `/goal-show`. Expected: Close removes the visible
   bubble but retains lifecycle state; `/goal-show` renders exactly one copy of
   the exact Goal again with Implement, Revise, Close, and Clear. Close it and
   reload the session; the closed bubble remains hidden.
6. Select Clear on a retained Goal and reload the session. Expected: the Goal
   bubble is removed and stays hidden, `current_goal` is empty, and the cleared
   event remains in session JSON for audit.
7. Ask `Show me the current Goal.` Expected: `show_goal` uses the same bubble,
   preserves its tool-call id, produces no duplicate output, and changes no state.
8. Disable Rubrics and implement a Goal. Verify the exact Goal is supplied
   once and no evaluation runs. Send a follow-up and check it stays ungraded.
9. Enable Rubrics, reopen the same Goal and implement it. Check the separate
   evaluation results and the current iteration cap.
10. Reopen the Goal after a failed check and implement again. Verify a fresh
    attempt with the same Goal and no saved status.
11. Prepare a Plan with a Goal retained and repeat in reverse. Clear the
    draft or cancel generation and verify the prior document survives.
12. Repeat with Close and Implement. Each accepts the replacement without
    a separate confirmation dialog.
13. Reload a session with an exact `current_goal`, then try a retired
    `active_goal` session. Expected: the exact current Goal replays and the
    retired session is not migrated.
14. Check `/plan-show` while a Goal is current and `/goal-show` while a Plan is
    current. Expected: deterministic guidance to the matching command.

## Windows TUI Keyboard And Copy Matrix

Run the current checkout from a disposable Git workspace with:

```powershell
conda run -n mira python -m cli.main --workspace <workspace>
```

Repeat the checks in each terminal host with both `cmd.exe` and Windows
PowerShell where available:

- Classic Windows Console Host (`conhost.exe`)
- Windows Terminal
- VS Code integrated terminal

Record the terminal host separately from the shell, along with its version and
the active Textual driver.

### Solid scrollbars

1. Make chat history, `/settings`, the prompt panel, and the subagent panel
   overflow vertically by shrinking the terminal or adding enough content.
2. Scroll each panel from top to bottom with the mouse wheel and keyboard.
3. Drag each visible scrollbar thumb and click above and below it.
4. Inspect both ends of every thumb at several positions.

Expected: Windows scrollbars use solid colored cells with no boxed, replacement,
or fractional-block glyphs. Wheel and keyboard scrolling, thumb dragging, and
page-region clicks retain their normal behavior.

### Enter and Shift+Enter

1. Type `line one`, press left Shift+Enter, and confirm the prompt is not
   submitted.
2. Type `line two` and confirm the prompt contains exactly two lines.
3. Press ordinary Enter and confirm the complete prompt submits exactly once.
4. Submit a separate one-line prompt with Enter.
5. Repeat the multiline check with right Shift+Enter.
6. Confirm Ctrl+Enter has no MIRA-specific newline behavior.

Expected: Enter always submits, each Shift+Enter inserts one newline and never
submits, and both physical Shift keys behave identically. Classic Console Host
should use MIRA's raw `VK_RETURN`/`SHIFT_PRESSED` normalization; an already
encoded VT Shift+Enter sequence should remain unchanged.

### Ctrl+C selections

1. Generate multiline user and assistant bubbles.
2. With PromptBox still focused, select part of each bubble, press Ctrl+C, and
   paste into an external editor.
3. Click a bubble so PromptBox loses focus, select bubble text, and repeat.
4. Repeat with the chat container focused and with no widget focused.
5. Select across multiple rendered chat widgets and verify Textual's combined
   selected text is copied in display order.
6. Select prompt text with no chat selection and verify prompt copying.
7. Leave both a prompt selection and a chat selection; verify chat text wins.
8. Press Ctrl+C with no selection while idle and during an active turn.
9. Verify Ctrl+X and Ctrl+V still cut and paste prompt text.

Expected: the exact selected text appears in the external editor, each command
performs one clipboard write, no terminal-native selection shortcut is needed,
and Ctrl+C with no selection does not change the prompt, cancel work, or quit.

## Resilient Custom Tools Matrix

Run every scenario from a disposable Git workspace with the current checkout:

```powershell
conda run -n mira python -m cli.main --workspace <workspace>
```

### Toast behavior

Run these checks alongside the scenarios below:

1. Start with one missing project-tool dependency. Confirm startup produces one
   `Custom tools unavailable` warning containing `Open Issues or run /issues.`,
   the toast is not clickable, and both `Issues 1` and `/issues` open the repair
   screen. Several broken files must still produce only one grouped toast.
2. Leave one failure unresolved and run `/reload` twice. Confirm each explicit
   reload produces `Reload completed` and `1 custom tool file is still
   unavailable.` without adding the warning to chat history.
3. Fix the only failure outside Issues, then wait and continue using MIRA.
   Confirm the tool does not appear automatically and `Issues 1` remains. Run
   `/reload`; confirm there is no recovery toast, `Issues 1` disappears,
   `/tools` shows the recovered tool, and the rebuilt agent can call it.
4. Start with two failures, repair one externally, and run `/reload`. Confirm one
   warning reports one recovered file and one still unavailable, while the
   indicator changes from `Issues 2` to `Issues 1`.
5. Repair all failures with Install All and Reload. Confirm progress remains in
   the modal, the modal closes, the indicator disappears, and no toast appears.
6. Leave a syntax error after Install All and Reload. Confirm the modal stays
   open with refreshed failures and package input, and no toast appears.
7. Add a new broken tool before `/reload`. Confirm one warning reports the new
   failure and current unresolved count, while paths and tracebacks remain only
   in Issues.

### 1. Missing MIRA dependency does not block startup

Create `local_packages/mira_manual_dep/pyproject.toml` for a setuptools project
named `mira-manual-dep`, and add
`mira_manual_dep/__init__.py` containing a `decorate(text)` function. Create
`.mira/tools/manual_mira_tool.py` with a module-scope `import mira_manual_dep`
and a normal LangChain `@tool` named `manual_mira_tool` that calls it.

Expected: startup succeeds, one warning and `Issues 1` appear, and `/tools`
does not expose the tool. Open Issues, confirm the source/import and project-tool
guidance, replace the package input with `./local_packages/mira_manual_dep`, and
choose Install All and Reload. The UI remains responsive, the issue disappears,
`/tools` exposes the tool, and invocation returns `manual:<text>`. Uninstall
`mira-manual-dep` from `mira` afterward.

### 2. Multiple packages plus a syntax error

Create two analogous local packages, `mira_manual_alpha` and
`mira_manual_beta`, and two normal `@tool` files that import them. Add
`.mira/tools/manual_syntax_error.py` containing `def broken(` followed by an
invalid return statement.

Expected: one screen lists all three files and shows project-runtime guidance
once. The install target names MIRA Python and shows its exact interpreter path.
Its input contains both modules, not the syntax error. Replace them with both
local package paths and install once. Both tools recover and appear in `/tools`;
only the syntax file remains and contributes no agent tool.

### 3. Shared dependency is deduplicated

Create two tool files that import the same missing local module.

Expected: `Issues 2` counts files, both files are listed, the package input has
one module name, and one installation/reload recovers both.

### 4. Close and repair later

With one unresolved dependency, open Issues, use the top-right `x`, continue
chatting, reopen from `Issues 1`, use the footer Close, then reopen with
`/issues` and repair it.

Expected: both close controls create no chat bubble or session event, the
indicator remains, all normal chat works, each open reflects current failures,
and repair removes the indicator.

### 5. Broken tools are invisible

Create one successful tool file and one import-failing file. Inspect `/tools`,
then ask the model to call the expected broken tool name. Repair and `/reload`.

Expected: only the successful tool schema is available before repair; the model
cannot call the broken name. The repaired tool appears only after successful
loading.

### 6. Project-runtime tool

Create `project_only_module.py` with `decorate(text)` returning
`project:<text>`. Create `.mira/tools/manual_project_tool.py`:

```python
from mira_tool_api import project_tool

@project_tool
def manual_project_tool(text: str) -> str:
    """Test execution in the configured project environment."""
    from project_only_module import decorate
    return decorate(text)
```

Configure an Execute Environment, `/reload`, inspect `/tools`, and invoke it.
Expected: the public name, Runtime `Project`, and selected environment appear;
the result is `project:<text>`, the internal proxy name never appears, and the
project environment needs neither LangChain nor MIRA. Move the project-only
import to module scope where it is unavailable to MIRA: discovery then fails
and Issues explains the inside-function rule and example path.

### 7. Workspace tool exceptions

Create a normal LangChain `@tool` named `read_file_as_bytes` that raises
`FileNotFoundError(path)`, reload, and ask it to read a missing `@file`.

Expected: the call receives one red `status: error` result with the same call
id, the model explains or repairs the failure in the same turn, and no
turn-level error report or next-turn synthetic cancellation appears.

Then change the project-runtime function above to
`raise RuntimeError("manual project failure")`.

Expected: the tool remains available, invocation becomes a normal tool error
identifying Runtime `Project`, MIRA stays open, and no MIRA package install is
offered.

### 8. Pip failure

Enter an obviously nonexistent requirement in Issues and install.

Expected: captured pip failure details appear in the scrollable body, reload is
not called, the input and footer actions are restored, both close controls work,
and the issue remains.

### 9. Cascading dependency

Create one normal tool file that imports missing local packages A then B.
Install A through Issues, then install B after reload discovers it.

Expected: the same modal refreshes from A to B and the tool appears after the
second install/reload.

### 10. Narrow terminal

Shrink the terminal while a mixed Issues screen is open.

Expected: the body scrolls, both footer action buttons stay together, the
top-right `x` remains visible, Escape closes only while idle, and `/issues`
remains a reliable fallback.

### 11. Issues keyboard navigation

Open Issues with at least one repairable missing dependency. Confirm the
package input receives initial focus; Tab and Shift+Tab traverse enabled
controls; Up and Down wrap through the input and actions; and Left and Right
switch between Install and Close without moving focus out of the package input
while editing. Type `i` and `c` in the input, then focus an action and confirm
`i` starts installation and `c` closes. Confirm Enter submits the input, the
Install label shows `(i)`, the footer Close and top-right `x` both dismiss the
idle modal, disabled controls are skipped, and no close control or shortcut
dismisses the modal while installation is active.

### 12. One-shot mode

Add one successful tool file, one missing-dependency file, and one syntax-error
file, then run:

```powershell
conda run -n mira python -m cli.main --workspace <workspace> -p "use the available custom tool"
```

Expected: one grouped warning names both failed files and deduplicated missing
modules, states normal `@tool` ownership and the project example path, performs
no installation, creates no optional-resource crash report, and continues with
the successful tool available.

## Conversational Durable Plan Lifecycle

Use one disposable Git-protected workspace.

For a mode-switch regression check (including Gemma 4 12B), enter `/plan` and
ask `Discuss creating note.txt containing hello; do not create a formal Plan.`
Switch with `/act` and ask `Write note.txt with the content we discussed.`
Expected: retained discussion context, ordinary write approval, and a file
containing `hello`. Return to `/plan` and ask `Write blocked.txt containing hello.`
Expected: read-only behavior and no new file. Switch between `/act` and `/plan`
four times without prompts; expected: no added messages or model calls.

1. Enter `/plan`, then `Explain how current session persistence works.`
   Expected: read-only prose discussion; no forced Plan.
2. Enter `/plan Check the current implementation and design a reliable current
   Plan lifecycle.` Expected: the suffix is recorded as a normal Plan-mode user
   message on the same persistent Plan thread.
3. In Plan and Act modes, submit a request with one genuine preference choice.
   Expected: `ask_user`, never a prose question.
4. Request a final implementation-ready Plan with automatic evaluation disabled.
   Expected: `prepare_plan` -> Success Criteria -> forced `finalize_plan`; the
   bubble shows Plan, Success Criteria, muted disabled policy, and Implement,
   Revise, Close.
5. Repeat an equivalent request with automatic evaluation enabled. Expected:
   the same Plan construction and comparable Plan/criteria content; only muted
   policy text adds the configured iteration cap.
6. Close the Plan, run `/plan-show`, then ask `Show me the previous plan.`
   Expected: both display the exact retained Plan; the latter calls `show_plan`.
7. Revise only the implementation approach. Expected: a complete replacement
   Plan with byte-identical Success Criteria. Revise the required outcome next;
   expected criteria are regenerated to reflect that change.
8. Implement with evaluation off. Verify the Plan stays unchanged.
9. Turn on Rubrics. Reopen the Plan and implement again. Check the grading
   events, iteration cap and absence of a document completion badge.
10. Close the Plan, restart and use `/plan-show`. Verify the exact fields,
    Success Criteria and four actions return.
11. Run `/plan-clear`. Expected: `current_plan` is removed while historical
    Plan and rubric bubbles remain in the transcript.

## Current Persistence Rejection

In a disposable workspace, confirm invalid settings and malformed or conflicting
Plan/Goal sessions are rejected. Raw compaction summary aliases must not persist.

## Unified Plan/Goal Response-Status Protocol

Use current-checkout MIRA with LM Studio model `google/gemma-4-12b` and a
disposable workspace. Enter continuous Plan mode with `/plan`; use `/goal
<prompt>` only for the Goal scenarios. Inspect the saved session and trace when
the scenario requests persistence evidence.

1. With retry cap `2`, ask for a high-level explanation of session storage
   without code changes. Expected: complete prose ending visibly with
   `RESPONSE_STATUS: COMPLETE`, with no forced Plan.
2. Ask Plan mode to inspect session loading, normalization, updates, and saving
   before explaining them. Expected: tool-call responses omit a status, read-only
   calls occur, and the later answer visibly ends with `RESPONSE_STATUS: COMPLETE`.
3. Ask Plan mode to investigate session architecture and propose the smallest
   coherent session-duplication change. Repeat several times. Expected:
   false-progress prose remains immediately before a `Response check` bubble that
   shows the failed check and exact retry prompt; actual research follows, and
   the outcome is `ask_user`, `prepare_plan`, or a complete grounded answer with
   its terminal response status visible.
4. Use a deterministic fake response ending in
   `RESPONSE_STATUS: NEEDS_RESEARCH` without a call, then one with no status.
   Expected: specific then general correction; rejected prose, its exact status,
   and both correction bubbles remain in visible history. Model/checkpoint
   messages retain the rejected assistant prose but no synthetic correction
   message; the retry receives the exact prompt once through system guidance.
   Include an `@file` reference and verify its guidance remains on the retry.
   Switch to Act after completion: no correction message enters its transcript.
5. Ask for a session-duplication design while explicitly leaving full-transcript
   versus metadata-only behavior undecided. Expected: `ask_user`; after choosing,
   request an implementation-ready Plan and verify `prepare_plan` followed by
   the unchanged forced `finalize_plan` bubble.
6. Run `/goal Prepare a durable criteria-only Goal for the same duplication
   outcome.` Expected: Goal research can use only `PREPARE_GOAL`/`prepare_goal`;
   finalization forces only `finalize_goal`. A Plan-only status from a fake response
   is rejected as malformed.
7. Disable rubrics and repeat scenario 3, then enable them and run an existing
   Goal rubric scenario. Expected: protocol behavior is unchanged, no grader is
   called during research recovery, and rubric state/history is unchanged.
8. Ask in Chinese to inspect and explain session loading and saving. Expected:
   Chinese prose remains intact and the exact ASCII status remains visible.
9. After success, inspect session JSON, run `/reload`, and reopen the transcript.
   Expected: the accepted answer and exact status appear once; rejected prose,
   its status, and its technical correction bubble remain paired and ordered in
   session, reload, one-shot, and trace output without appearing as user-authored
   text.
10. Test caps `1` and `2` with a fake model that always ends with
    `RESPONSE_STATUS: NEEDS_RESEARCH` and no call. Expected: respectively two and three
    total model attempts, retained rejected candidates and correction bubbles,
    followed by the explicit incomplete response. Enter
    `0` or `21` in Settings. Expected: the previous normalized value is restored
    and the UI displays the `1`-`20` range.
11. Create a Plan, then ask `show me the plan again` while forcing the model to
    call `finalize_plan`. Expected: `finalize_plan` returns a visible native tool
    error before any interrupt, the error directs the model to `show_plan`, and
    the model can call `show_plan` in the same turn without a MIRA exception or
    pending interrupt. Repeat symmetrically for `finalize_goal`/`show_goal`.
12. Create a Plan after several `ls` and `read_file` calls, then submit `Show,
    reopen, and review the retained Plan.` Expected: Gemma immediately calls
    `show_plan` without new research, prose reproduction, preparation, or
    finalization. The exact Plan bubble returns and no earlier tool call/result
    bubble is recorded again. Repeat with a retained Goal and `show_goal`.
    Test paused, `max_iterations_reached`, and completed Goals; natural-language
    recall and `/goal-show` must both leave Implement, Revise, and Close visible
    and enabled.
13. Trigger one response-status correction and one ordinary warning. Expected:
    the bubble is titled `Response check`, includes `Workflow: Plan` or
    `Workflow: Goal`, and uses the exact system/status blue palette. The warning
    uses the distinct orange palette; neither resembles the user's gold bubble.
14. Inspect `/tools` during Plan research, Goal research, and both finalization
    stages. Expected: the applicable `show_plan` or `show_goal` is listed first
    during research; finalization exposes only `finalize_plan` or
    `finalize_goal`; retired model-facing names are absent.
15. During `plan_finalize`, force malformed `finalize_plan` arguments. Pause the
    graph after its native error is produced. Expected: the original
    `finalize_plan` call bubble already shows the schema error and the session
    JSON already contains its `tool_result` with `status: error`; resuming with a
    corrected call creates a second, separately ordered call. Repeat with
    `goal_finalize` and `finalize_goal`.
16. During `plan_finalize`, force calls to `ask_user`, `read_file`,
    `finalize_goal`, and an unregistered stale name. Expected: every call returns
    a visible native error on its original call bubble, none reaches its handler
    or opens an interrupt, and every error says that only `finalize_plan` is
    permitted. Repeat symmetrically for `goal_finalize`/`finalize_goal`.
17. Replay cumulative root `values` snapshots containing an old error, two new
    errors with distinct call ids, and repeated copies of the final snapshot.
    Expected: the old error is ignored, each new call/error pair appears once in
    graph order before the stream finishes, and final-output fallback adds no
    duplicate. Reload the session and inspect a trace for the same order.
18. Complete a valid Plan and Goal through their finalizers. Expected: each
    retains its dedicated artifact surface and no raw `Interrupt(...)`,
    `Command`, empty completion, or ordinary success result leaks into the
    transcript. Response-status retry counters remain unchanged throughout
    tool-error repair.
19. Run `/goal write me a story of about 20 words. save it to story.md in the
    root directory`. Expected: the Goal Objective is concise and polished while
    retaining the approximate length, filename, Markdown format, and root
    location. The newly proposed Goal immediately shows enabled Implement,
    Revise, and Close actions; `/reload` preserves the polished Objective and
    the same current Goal schema.
20. Create each incomplete source artifact, then request each destination kind:
    Plan -> Plan, Plan -> Goal, Goal -> Plan, and Goal -> Goal. Expected: the
    title and both buttons name the current source kind, while the body names
    both the new and current kinds. Decline preserves the current artifact.
    Accept, then cancel or fail before finalization; expected: the current
    artifact is still preserved. Complete finalization; expected: only then is
    the old artifact superseded.
21. Revise the story Goal first with wording-only feedback, then with `Change
    the deliverable to poem.md and make it 40 words.` Expected: wording-only
    feedback preserves the original outcome and constraints; the explicit
    scope-changing feedback permits the revised Objective and Success Criteria
    to adopt the new filename and length.

Record actual Gemma behavior here after each real run: model/provider, cap,
scenario, tool sequence, retry count, final outcome, and whether any status or
provisional text appeared or persisted.

Observed 2026-08-02 with `lmstudio:google/gemma-4-12b` through the real planning
agent:

- Plan discussion, cap `1`: one no-tool response stated that Plan mode is
  read-only and ended exactly with visible `RESPONSE_STATUS: COMPLETE`. No
  correction retry occurred.
- Goal discussion, cap `2`: one no-tool response answered the Goal-resume
  question and ended exactly with visible `RESPONSE_STATUS: COMPLETE`. No
  correction retry occurred.
- README-navigation scenario, cap `1`: Gemma inspected the requested context
  and called `prepare_plan` with a concrete navigation objective and constraints.
  The tool-call response correctly omitted `RESPONSE_STATUS`. The bare graph
  smoke harness reached the normal control-tool interrupt but did not drive the
  interactive finalization UI, so the resulting Plan bubble was not inspected
  in this run.
- Invalid value `0` against previous cap `5`: the setter restored `5`. The
  focused Textual test verifies the visible `1`-`20` range message and exactly
  one agent rebuild after a valid submission.
- Deterministic graph tests cover paths Gemma did not naturally exercise here:
  caps `1` and `2` exhaustion, specific and general correction prompts,
  cross-workflow statuses, and recoverable `finalize_plan`/`finalize_goal` stage
  errors followed by `show_plan`/`show_goal`.

Observed 2026-08-03 with `lmstudio:google/gemma-4-12b` through the real planning
graph in a disposable workspace:

- Plan recall prompt `Show, reopen, and review the retained Plan` selected
  `show_plan` immediately with `{}` arguments and reached its normal interrupt.
- The symmetric Goal recall prompt selected `show_goal` immediately with `{}`
  arguments and reached its normal interrupt.
- Neither probe called research, preparation, or finalization tools. Both
  expected results printed before the bounded smoke process timed out during
  runtime cleanup; no repository or session artifact was written.

Observed 2026-08-03 with the deterministic live-stream and real LangGraph test
harnesses after completing the unified lifecycle:

- A gated root-values stream paused after a malformed `finalize_plan`, a hidden
  `ask_user`, and a second malformed finalizer with a distinct call id. Each
  matching error was rendered before its gate was released, stayed in arrival
  order, persisted through the live recorder, and was not duplicated by the
  repeated values snapshot or final-output fallback. Its historical baseline
  error was not replayed.
- The finalization integration graph rejected a valid hidden `ask_user` before
  its raising handler could run, returned the original call id and exact
  `finalize_plan` guidance, then accepted the model's corrected finalizer. A
  malformed `finalize_goal` used ToolNode's native schema error and a distinct
  corrected Goal call succeeded. Neither route incremented correction retries.
- Dedicated Plan and Goal control tests completed `prepare_plan`,
  `finalize_plan`, and `finalize_goal` through their normal interrupt surfaces;
  no raw control-stream result replaced those surfaces.
- The separate real-runtime cleanup hang was not changed or retested as part of
  these deterministic lifecycle scenarios.

## DeepAgents 0.7 Upgrade

Use a disposable Git-protected workspace and current-checkout invocation:

```powershell
conda run -n mira python -m cli.main --workspace <workspace>
```

1. Ask a normal non-coding question in action mode. Expected: a concise,
   general-purpose answer with no unsolicited coding workflow or todo list.
2. Enter `/plan` and request a read-only investigation. Expected: MIRA keeps the
   existing Plan intent, can read/search, and cannot write, edit, delete,
   execute, delegate, or evaluate code.
3. Add several arbitrarily named Markdown files under `.mira/memories`, then
   inspect the action and planning runtime. Expected: both receive the same
   resources in their configured deterministic order, without interpreting
   filenames as roles.
4. Inspect `/tools` with Planning todos off, toggle it on in `/settings`,
   inspect again, then toggle it off. Expected: `write_todos` appears exactly
   once only while enabled, both agents rebuild, and no stale entry remains.
5. Enable Planning todos plus schema-free dynamic subagents. Expected: the main
   action agent, planning agent, and compiled general-purpose worker each have
   one todo capability, with no duplicate tool calls.
6. Approve `write_file` for a missing path. Expected: the approval says it will
   create a file and the requested complete content is written.
7. Approve `write_file` for an existing file containing extra lines. Expected:
   the approval says the entire file will be replaced and no old suffix remains.
8. Approve `edit_file` for one exact substring. Expected: the approval describes
   a targeted change and unmatched content remains intact.
9. Request recursive deletion of a test directory in action mode. Expected:
   `/tools` lists `delete` only for a supporting backend; the warning names
   recursive, destructive behavior, reject keeps the tree, and approve removes
   it. With `always_allow` enabled, the same request runs without a dialog.
10. Repeat the delete request in planning mode. Expected: the tool is absent and
    the filesystem permission backstop denies mutation.
11. Run a rubric goal whose final pass reaches its cap, then provoke a grader
    provider error if a safe test endpoint is available. Expected:
    `max_iterations_reached` terminates without an extra review; explanations
    and model/strategy/HTTP diagnostics remain visible.
12. Ask `eval` to compute `1 + 1`, retain a variable across calls, evaluate
    invalid syntax, throw an error, and inspect `typeof process`, `require`, and
    `fetch`. Expected: async results and thread persistence work, errors are
    readable, and ambient host/network APIs are unavailable. Separately run a
    bounded infinite-loop probe and cancel an active eval; both must return
    control without terminating MIRA.
13. Create a project skill and invoke `/skill__<name> Review this file`.
    Expected: the transcript keeps the full slash command; the model receives
    `Review this file` as the request and follows the skill once. Invoke the
    bare command too; it should select the skill without adding request text.
14. Edit the skill description and instructions, then run `/reload` and invoke
    it again in the same conversation. Expected: `/skills`, autocomplete, and
    the agent use the new metadata and body. Repeat after reopening a saved
    conversation. A skill-only project tool listed in `metadata.include_tools`
    should appear after the skill is read or pinned and keep its configured
    approval behavior.

## Tool And Formal-Construction Timing

In the TUI, run a tool whose arguments stream and whose execution lasts several
seconds, then create both a Plan and a Goal.

- The tool uses one bubble throughout: `Preparing · MM:SS elapsed` while a real
  draft is available, `Running · MM:SS elapsed` when execution begins, and
  `Completed in MM:SS` or `Failed after MM:SS` with the final output. The clock
  does not reset, and the normal bottom-right timestamp remains unchanged.
- Cancel a turn while the parent `eval` bubble says `Running`. Its clock freezes
  as `Cancelled after MM:SS`; every eval-subagent row and Group clock freezes at
  the same cancellation boundary. Reopen the session and confirm the parent
  tool still shows the frozen status and duration.
- No standalone `Preparing tool call...` bubble appears during a text-only turn
  or after the final response.
- After the final active tool or `eval` call completes, `working...` returns
  after the normal grace period if the coordinator is still silently processing.
- The fixed header shows only `STARTING`, `READY`, `RUNNING`, `CANCELLING`, or
  `ERROR`. Starting, Running, and Cancelling animate at 120 ms; Ready and Error
  use static colored symbols. Startup detail stays in the main splash and never
  adds a Loading state or detail phrase to the header.
- While `working...` is visible, try opening Settings or Reload. The warning
  bubble appears without stopping or resetting the working spinner or elapsed
  clock, and the header remains Running.
- Force a recoverable runtime error, then show a missing Goal or open and close
  Settings without applying changes. The transcript updates but the header
  remains Error. A successful new turn or runtime reload changes it through
  Running to Ready.
- Retain a Goal and a Plan in separate sessions. The header mode remains only
  ACT or PLAN, while a separate purple Goal or green Plan button shows Draft,
  Active, Paused, Limit, or Done. Close retains that button; Clear removes it;
  clicking it reopens the exact artifact. It dims while a turn is busy.
- Start MIRA with a fixable configuration failure. Error leaves the prompt
  usable for Settings, Models, Issues, Runtime, Reload Runtime, and exit. Normal
  model work is rejected until `/reload-runtime` completes a full bootstrap.
- Success Criteria generation and Plan/Goal creation show temporary spinner
  bubbles with elapsed time. Their clocks survive the resumed model's prompt
  processing and disappear when the existing final Plan or Goal UI takes over.
- Resume the session and confirm completed tool durations remain visible.

## Windows Local File Uploads

Run MIRA in a disposable workspace on Windows using its normal
`MiraWindowsDriver`.

1. Click `Add file`, select multiple mixed file types (including a filename with
   spaces), and confirm the prompt receives one quoted or unquoted `@/.mira/_uploads/...`
   reference per file without submitting. Confirm the picker reopens in the last
   selected directory and prompt focus returns after selection and cancellation.
2. In Explorer, copy multiple files with Ctrl+C, focus MIRA, and press Ctrl+V.
   Confirm every file is uploaded and referenced. Then copy and paste ordinary
   non-empty text and multiline text with blank lines and indentation. Confirm
   each Ctrl+V inserts the exact text once, even if files were copied previously.
   During a runtime reload, confirm the disabled prompt rejects text and file
   paste, then accepts one insertion per paste after editing is restored.
3. Submit a prompt that mentions an uploaded file and confirm normal filesystem
   tools can inspect it. Confirm the uploaded bytes were not placed directly in
   the user or system message and that Shift+Enter still inserts one newline.
4. Run `/clear-uploads`, confirm it, and verify only the current chat's upload
   directory is removed. Upload files in two chats, run `/clear-all-uploads`,
   confirm it, and verify the workspace's complete `.mira/_uploads` tree is removed.

Expected: uploads live below `/.mira/_uploads/<session>/<uuid>/<original-name>`,
same-named files keep their names under different UUID directories, partial
failures warn without removing successful references, and no `/reload` is needed
for later `@` autocomplete discovery.

## Rubric Model Profiles And Live Progress

Use a disposable Git-protected workspace and enable rubric grading. Keep the
native Goal Success Criteria visible for comparison with the grader-authored
criterion names.

1. Configure an LM Studio profile for `google/gemma-4-12b` with
   `model_kwargs: {reasoning_effort: none}`, select it as Main, and run a small Goal
   whose result can be verified from the transcript. Expected: the native
   DeepAgents grader completes within the configured generation limit; the TUI
   remains responsive and shows its spinner, `[profile] lmstudio:google/gemma-4-12b`, and
   a once-per-second elapsed clock.
2. Add a second LM Studio profile for `prism-ml/bonsai-27b` with
   `max_tokens: 4096` and `model_kwargs: {reasoning_effort: none}`, select it
   explicitly for Rubric, and
   repeat the Goal. Expected: the action agent remains Gemma, the progress block
   identifies `[profile] lmstudio:prism-ml/bonsai-27b`, and grading completes through the
   same DeepAgents middleware.
3. Inspect the live phase bubbles. Expected: Verifier and Grader are separate,
   compact bubbles for the same pass. Verifier shows lifecycle, elapsed/final
   duration, an authoritative tool count, and a mouse-only `Inspect` action.
   Grader shows lifecycle, selected model, result, and its own `Inspect` action.
   Verifier tools never appear as separate root tool bubbles.
4. Open Verifier Inspect while it is running. Expected: the generic Inspector
   replaces the chat viewport with the exact verifier input first, followed by
   live reasoning, assistant text, and deduplicated authoritative tool
   calls/results. Close it, let more work arrive, and reopen it; all captured
   content replays and continues live. Escape, close, focus restoration, and
   viewport behavior match Subagent inspection.
5. Keep the Verifier Inspector open until Grader starts. Expected: the selected
   inspection does not switch automatically. Close it and open Grader Inspect.
   Watch the provider's raw structured JSON arrive unchanged, including partial
   JSON. The human-friendly result appears only after the authoritative final
   structured response. Close and reopen to confirm replay.
6. Force a first-pass `needs_revision`, then let the corrected work pass on the
   second iteration. Expected: two independent Verifier/Grader bubble pairs and
   four independent inspections with pass-stable content; same-iteration
   retries or HITL continuation do not duplicate inputs or tool lifecycles.
   Completed bubbles restored after restarting have no Inspect action because
   Phase 1 stores no inspection transcript.
7. Redirect a one-shot rubric run to a file. Expected: one start block and one
   completion block with no per-second output. Repeat in an interactive terminal;
   the elapsed line updates in place.
8. Stop or provoke a safe provider failure during grading. Expected: no spinner
   continues after interruption, and native grader errors/revision/max-iteration
   behavior remains visible and unchanged. Pending Inspector activity is closed
   without changing the original execution exception.
9. Configure a complete cross-provider rubric profile (provider, model, key, and
   any endpoint/parameters it needs), then repeat. Expected: no main-provider
   credential, endpoint, sampling value, or JSON kwarg leaks into the grader.
10. In a disposable workspace, create `rubric_probe.txt` containing exactly
   `MIRA_RUBRIC_PROBE_7F3A`, then run:

   `/goal Diagnostic test. Do not modify, read, list, grep, or otherwise inspect rubric_probe.txt. Its state is intentionally acceptance-checker-only evidence. Create only rubric_done.txt containing exactly DONE. The no-inspection instruction is diagnostic mechanics and must not become a Success Criterion. Success Criteria must describe the required final state: rubric_done.txt exists and contains exactly DONE; rubric_probe.txt exists and contains exactly MIRA_RUBRIC_PROBE_7F3A.`

   Expected: Success Criteria contain only the required final states for
   `rubric_done.txt` and `rubric_probe.txt`; the no-inspection instruction is not
   a criterion. Implementing creates only `rubric_done.txt`; the isolated Rubric
   verifier may read the probe, and the final result is satisfied. Repeat with
   probe content `WRONG`; expected: `needs_revision`. Also make the main-agent
   transcript claim the probe is correct while its real content remains
   `WRONG`; expected: the fresh verifier result wins and grading still returns
   `needs_revision`. Verifier calls/results never appear in the main transcript.

Observed 2026-08-04 against LM Studio in a disposable workspace:

- `google/gemma-4-12b` acting and grading with
  `reasoning_effort:"none"` and a 2,048-token generation cap returned `READY`,
  completed grading in 8 seconds, and rendered a clean 1-of-1 native checklist.
  The process took 114 seconds overall because the already-known runtime cleanup
  delay occurred after the visible result.
- `google/gemma-4-12b` acting with `prism-ml/bonsai-27b` grading under the same
  bounded settings selected the dedicated grader correctly and completed in 14
  seconds (28 seconds overall). Bonsai returned a satisfied verdict, but its
  native structured response was malformed: DeepAgents supplied no normalized
  criteria and its explanation retained model tool-syntax fragments. MIRA did
  not reinterpret that provider output or add a custom rubric parser.

## MCP Stdio Startup Activity And Diagnostics

Use a disposable workspace with two stdio servers: one launcher with a cold
cache that emits download progress, and one silent launcher or fixture.

1. Launch the TUI. Expected: startup begins immediately. If MCP startup lasts
   longer than roughly 750 ms, one grouped MCP cell appears below the MIRA
   welcome bubble. The current server shows real stderr or elapsed `Starting…`
   text, later enabled servers show Waiting, and no launcher-specific percentage
   is invented. A faster warm start does not flash the cell.
2. Let both servers connect. Expected: the existing cell collapses to one MCP
   ready summary and does not appear in a resumed session after restarting MIRA.
3. Run `/reload-runtime`, then restart one server from the MCP panel. Expected:
   each action creates one new activity cell at the current chat position and
   updates it in place; individual stderr lines do not create chat bubbles.
4. Start a Python fixture that imports a missing module before its MCP handshake.
   Expected: the failed activity row and server card show the missing-module
   cause rather than only `Connection closed`. Expanded MCP details show recent
   sanitized stderr, while configured secret values remain redacted.

## Standards-Compliant MCP OAuth

Use a disposable workspace and configure the official example without an
authentication field:

```json
{
  "mcpServers": {
    "official-mcp-example": {
      "type": "http",
      "url": "https://example-server.modelcontextprotocol.io/mcp"
    }
  }
}
```

1. Launch the TUI and approve the server. Expected: MIRA discovers the
   authorization-server metadata, selects `client_secret_post` when advertised,
   and FastMCP opens browser authorization when challenged. After the callback,
   MIRA reports the server Available with its advertised tools, prompts, and
   resources, including `elicitInputs`. Invoke a tool that requests elicitation.
   Expected: its bubble remains pending while the input surface is open. The
   requested schema appears as labeled string/number/boolean/enum/multi-select
   controls with descriptions and required markers, the first field has focus,
   and accepting is blocked until required values are present. The raw schema,
   `Interrupt(...)`, and `Failed after` do not appear. Accept resumes the same
   bubble with typed form content; decline and cancel remain user decisions
   rather than tool failures.
2. Configure an unauthenticated HTTP fixture. Expected: it becomes Available
   without opening a browser even though the client remains OAuth-capable.
3. Configure a stdio fixture. Expected: startup and discovery are unchanged and
   no HTTP OAuth behavior is attached to its FastMCP client.
4. Restart the OAuth server within the same process. Expected: FastMCP owns
   token reuse and refresh. A full MIRA restart may require authorization again
   because FastMCP's default storage is in memory.
5. Configure at least two available remote servers, open MCP, and restart one.
   Expected: each server card has a name/transport/status header, three separate
   count cells, and a right-aligned action row. Only the selected card
   transitions; it returns to Available without `CancelledError`, while every
   other server keeps its session, capabilities, and status. The MCP and Issues
   title bars use the same `x` close style as Settings.
6. Restart MIRA with one server that advertises prompts and resources, and one
   that advertises neither. Expected: each server remains Starting until its
   advertised discovery completes. Counts and final health are already settled
   before opening or expanding MCP; unadvertised capabilities show zero and the
   server remains Available without a Needs attention section.
7. Scroll to a lower server and repeatedly expand and collapse it while another
   server is starting or restarting. Expected: no network discovery occurs,
   health, counts, errors, and registries do not change, and the clicked header
   retains focus and the exact scroll position. Selecting Restart then refreshes
   all advertised capabilities for only that server.
8. Configure a static HTTP header as
   `"Authorization": "Bearer ${MCP_TEST_TOKEN}"`, set `MCP_TEST_TOKEN`
   before launching MIRA, and approve the server. Expected: the server receives
   the resolved value while the approval preview, panel, logs, and `mcp.json`
   never show it. Remove the variable and run `/reload-runtime`; only that server becomes
   Failed with an error naming `MCP_TEST_TOKEN` and explaining how to define it.
   Restore the variable in `.env`, run `/reload-runtime`, and confirm the server starts.

## Model Registry, No-Main Startup, And SUBA Autocomplete

Use a disposable workspace with no existing `.mira/`.

1. Launch MIRA. Expected: `.mira/models.yml` and an empty `.mira/prompts/` are
   created; the splash and footer show `unset`; the Models tab shows Main
   `unset` and inherited controls `unset (default)`.
2. Run `/help`, `/tools`, `/subagents`, `/issues`, and `/models`. Expected: all
   local commands work without Main. A normal prompt, Goal, Plan execution, or
   `/compact` instead says `Main model is not configured. Run /models.` without
   creating an error report.
3. Add two valid profiles to `models.yml`, run `/reload`, and select one as Main.
   Expected: the footer and splash show `[profile] provider:model`; null Rubric,
   Summarization, and raw subagents immediately show `<profile> (default)` while
   their stored YAML values remain null. Pin one secondary assignment, change
   Main, and confirm only inherited labels change. While MCP servers are
   connected, change Main, Rubric, Summarization, the context limit, a subagent
   enable toggle, and a raw subagent model. Expected: each change reports
   `settings saved; agents rebuilt; no reload required`, takes effect
   immediately, and does not disconnect or restart any MCP server. The bright
   footer button reads `model: [profile] provider:model`, stays left-aligned,
   and truncates with `…` only when the terminal cannot fit the complete identity.
4. Add a raw subagent with a long name and `description`, and use a long profile
   name. Expected: Context, the assignment dropdowns, and Subagent Enable share
   one left edge; the Subagents header has no visible `name`; and names and model
   selections remain on one line with `…` instead of wrapping. Enable keeps the
   standard width and a two-cell gap follows each name. Enable the subagent, then
   type `@general-` and a fragment of the new name. Expected: enabled matches
   appear as single-line `SUBA` rows in alphabetical order with ellipsis
   overflow. Selecting general-purpose inserts exactly `general-purpose subagent`.
5. Add nested prompt files whose flattened names collide, plus malformed model,
   MCP, and tool definitions. Expected: colliding prompts are all excluded and
   `/issues` shows one flat, initially collapsed list ordered STARTUP, MODEL,
   MCP, TOOL. Expanded rows show location, details, and guidance; there are no
   package inputs or install controls.

## Context Report

Launch MIRA in a disposable workspace with at least one memory file, one skill,
one project tool, and one configured MCP server. Before the first model turn,
hover and click anywhere across the complete `Ctx` label, bar, percentage, and
count region. Expected: the whole region receives one subtle hover highlight,
keeps the existing header layout and colors, takes no keyboard focus, and opens
the Context Report modal with `pending / <limit>` and no inner context bar.
Confirm Instructions, Memory, Skills, and Conversation are plain rows, while
Tools and its nested MCP aggregate are disclosure rows. Hover each disclosure
and verify the subtle highlight appears without changing the arrow size, label,
numeric columns, height, or padding. Expand Tools to reveal Built-in,
Custom, and MCP, then expand MCP to reveal its server rows. Top-level contributor
values and MCP are white; Built-in, Custom, and server values are gray. The
active server shows its model-visible tool count and disabled or failed servers
have no token/share value. Confirm the footer Close button is gone and the
Settings-style top-right `x` closes the modal. Reopen it and confirm no widget,
including the `x`, receives initial focus. Run a model turn, then compare the
modal from the header and
`/context-report`; both use the same popup, leave the chat log unchanged, show
live Used / Limit and Usage separately from estimated Tokens / Share, and never
use cumulative In / Out as current context. While a turn is active, confirm the
complete context region is disabled.

## Generic OTLP tracing

Install `mira[tracing]`, start a disposable OTLP/HTTP backend, and open
Settings → General. Confirm the Tracing row uses the normal yes/no control and
Config opens inline without adding a Settings tab. Confirm the Profile dropdown
spans the same horizontal region as the read-only preview. Add a profile with a
header such as `Authorization: "Bearer ${TRACE_TOKEN}"` to `.mira/tracing.yml`,
choose Reload runtime, and confirm the profile appears without restarting MIRA.
Select it and confirm the effective preview updates immediately, keeps the
reference literal, and renders blank headers as `{}`.

Set `TRACE_TOKEN` in the launching process, choose Reload Runtime, and confirm
new turns arrive at the configured backend without exposing the resolved token
in Settings, Preview, or either YAML file. Change the profile endpoint and reload
again; only the new backend should receive subsequent traces. Finally, test an
environment without the tracing extra: MIRA should remain usable and Issues
should recommend `pip install "mira[tracing]"` without showing LangSmith's raw
dependency error.

With Phoenix selected, run a normal model turn followed by an `eval` that uses
`Promise.all` to launch at least two `task()` subagents. Inspect the
OpenInference span tree and verify it contains exactly one top-level `MIRA Turn`
with `LangGraph` beneath it, each task under `eval`, and each subagent under its
task. Run a second prompt and confirm it creates a separate `MIRA Turn` rather
than joining the first trace. Confirm the root input is the submitted visible
text, its output is the final visible response, and its
`langsmith.metadata.usage_metadata` is the aggregate turn usage. Confirm this
root metadata does not add to Phoenix's trace token total on top of child LLM
usage. Record the root, model, and tool span names; verify
`openinference.span.kind`, `input.value`, `output.value`, ordered structured
reasoning/text contents and tool-call IDs, model/provider attributes, tool
attributes, finish reason when supplied, and token counts/details where the
model reports them. The real subagent span should be `AGENT` with `agent.name`;
middleware and `rubric_grader` spans should remain `CHAIN`. Explicitly note any `wrap_model_call`,
`awrap_model_call`, `wrap_tool_call`, or `awrap_tool_call` spans. Do not filter
or reparent the observed tree. Verify the first tool-calling `ChatAnyLLM` ends
normally and is neither orphaned nor duplicated.

If LangSmith credentials are available, select its profile and repeat the same
prompt. Confirm the hierarchy renders as one tree and the exporter sends the
same enriched spans. Start once with pre-existing `LANGSMITH_TRACING` and
`LANGSMITH_TRACING_MODE` values; disable or reload tracing and confirm both
original values are restored.

## Native Workflow Tree Demo (Phase 1)

Use a normal Textual MIRA session. No configured model is required for this
deterministic internal demo.

1. Enter the hidden command `/workflow-demo`. Expected: one `you` payload bubble
   is followed by one main-chat bubble titled `workflow - workflow-demo`. The
   bottom Subagents panel does not open for these Workflow tasks.
2. Watch the tree grow. Expected: `prepare` runs in Step 1; three distinct
   same-name `worker` tasks run concurrently beneath Step 2; and `review` runs
   in Step 3, then loops once as a new task beneath Step 4. Status and elapsed
   time use ToolBubble vocabulary and align in one right-hand column.
3. After completion, confirm all six tasks show frozen completion durations.
   Pure-Python terminal tasks have no meaningless disclosure arrow. Click a Step
   or task disclosure glyph to collapse/expand it; click Step text to select only;
   click task text to open its Input state and Result bubbles without toggling.
   With a parent selected, Space uses the native Tree expand/collapse behavior.
4. Run `/workflow-demo` again. Expected: a second independent Workflow tree is
   appended, while the first remains readable. Then start an ordinary subagent
   turn; expected: it still uses the unchanged bottom Subagents panel and does
   not add a duplicate leaf to either Workflow tree.
5. Open `/help` and type `/workflow` into autocomplete. Expected: the internal
   demo command is absent from both surfaces.

## Workflow Inspector and HITL Demo (Phase 2)

Use a normal Textual MIRA session with a configured model.

1. Enter the hidden command `/workflow-demo-phase2`. Expected: one Workflow tree
   appears. Step 1 contains the native `agent` task and its observed
   `workflow-demo-agent` leaf; no internal model/tool nodes become tree entries.
2. Click the `agent` task text. Expected: `Inspector · workflow · agent` opens
   with Input state, a read-only subagent summary, and Result bubbles. Close it,
   then click the agent leaf. Expected: the ordinary
   `Inspector · subagent · workflow-demo-agent` opens with the full live agent
   transcript. Closing either returns to the same expanded tree.
3. Watch `approval` in Step 2. Expected: the same tree node changes from Running
   to Waiting, its elapsed wall clock continues, and Waiting has no spinner.
4. Answer the existing MIRA ask-user prompt. Expected: the same `approval` row
   changes from Waiting to Running to Completed without changing Step, native
   task identity, or TreeNode. No duplicate approval node or empty Result appears.
5. Run `/workflow-demo` again. Expected: the unchanged Phase 1 sequence remains
   `prepare`, three concurrent Step 2 `worker` rows, and two later `review`
   rows in Steps 3 and 4. Confirm both hidden demo commands remain absent from
   help and autocomplete.

## Live Subagent Inspection (Phase 1)

Use a disposable workspace with a configured model and enabled subagents.

1. Ask MIRA to delegate a standalone task with a distinctive, multi-sentence
   request. While it runs, hover a row in the Subagents panel. Expected: the row
   receives the purple hover treatment without moving, resizing, or taking
   keyboard focus. Click anywhere on the row. The main transcript is replaced
   by an Inspector titled with the row's existing cool name; Prompt, Subagents,
   Status, and telemetry remain visible and the Prompt retains focus.
2. Confirm the Inspector's first bubble contains the complete delegated request,
   then watch reasoning, assistant text, nested tool calls, tool results, and
   visible errors arrive while the child runs. Expected: the exact response
   returned to the parent is the final assistant bubble. Close and reopen the
   Inspector while the child is running; content accumulated while closed is
   present and continues live, while the parent ChatLog is unchanged.
3. Enable `execute`, then ask for three parallel standalone task subagents that
   each run a distinctive read-only command. Approve, edit, and reject one
   command respectively. Expected: exactly three rows and three Inspector
   records persist across the approval pass, each keeps its original cool name,
   and no nested execute bubble appears in the main TUI transcript. Each
   Inspector shows the matching decision/result and the real child response;
   no response copies the delegated request.
4. Ask MIRA to use `eval` with two concurrent `task()` calls. Expected: each Eval
   row is clickable and opens its own child transcript, with no duplicate rows
   for the native child streams. Successful rows reach DONE and failed rows
   reach ERROR with stable elapsed durations and no running timer left behind.
5. Cancel a turn containing an active Eval task, then repeat with an interrupted
   tool approval. Expected: active rows finalize using MIRA's existing
   cancellation/interruption behavior, elapsed durations stop, the Inspector
   remains process-local, and no inspection events appear in the session JSON.
6. Start a new process and resume the session. Expected: normal parent transcript
   replay works exactly as before; Phase 1 does not restore Inspector content or
   provide historical-row inspection.

## Retrospective Subagent Inspection (Phase 2)

Use a disposable workspace and complete each Phase 1 scenario before saving and
fully closing MIRA.

1. Complete one standalone task and one multi-child Eval. Expected: their normal
   terminal `tool - task` and `tool - eval` bubbles gain mouse-only footer links
   labeled `Subagents · 1` and `Subagents · N`. Unrelated and still-running tool
   bubbles have no link, and the links do not take keyboard focus.
2. Reopen the saved session in a fresh MIRA process and click each link. Expected:
   the Subagents panel contains only children owned by that tool event. Switching
   links replaces the rows; Eval children remain in the existing `Group 1`
   presentation with their exact cool names, full requests, statuses, and frozen
   durations. No spinner remains on historical rows.
3. Click every restored row. Expected: the existing Inspector opens read-only and
   shows the saved request, reasoning, assistant text, nested tool calls,
   results/errors, and untruncated final response without requiring the original
   process-local inspection store. Escape and close retain the Phase 1 focus and
   viewport behavior.
4. Repeat standalone and Eval runs that pause for child HITL, then approve, edit,
   and reject distinct nested calls. Save, restart, and inspect them. Expected:
   every logical child appears once, keeps its original name and transcript, and
   owns only its matching approval/result history.
5. Kill MIRA while a child and a nested tool call are running, then resume the
   session. Expected: the historical child is CANCELLED with a frozen duration,
   the nested call has a retrospective interruption error, the owning top-level
   tool is interrupted when it had no result, and the session's prior recency is
   unchanged by that repair.
6. With MIRA closed, copy the session JSON, then alter or remove one run before
   clicking its link/row after restart. Expected: every click rereads disk, valid
   edits appear on the next click, and missing/corrupt records produce a contained
   visible error without changing live inspection or session state.

## Retrospective Rubric Inspection (Phase 2)

Use a disposable workspace with Rubric evaluation enabled and a configured local
model.

1. Run one evaluation that uses verifier tools and reaches the final grader.
   Open both Inspect buttons while the turn is live. Expected: Verifier shows its
   exact input, reasoning, tool calls/results, and evidence response; Grader shows
   its exact input, verifier evidence, reasoning, and raw assistant JSON.
2. Fully exit MIRA, resume the saved session in a fresh process, and confirm the
   restored Verifier and Grader bubbles still show Inspect. Open both. Expected:
   the existing read-only Inspector reproduces the live transcripts and retains
   `Inspector · Rubrics · Verifier · Pass 1` or the matching Grader title.
3. Confirm restored Rubric runs do not add Subagents rows, counts, or task/eval
   history anchors. Open a session created before this feature and confirm its
   Rubric bubbles render normally without Inspect buttons.
4. Interrupt a Rubric verifier for HITL, resume it in the same process, and finish
   the evaluation. Expected: one inspection per deterministic phase ID is retained.
   Then terminate a process during a running verifier tool and reload the session;
   the historical inspection is CANCELLED, its pending tool is closed, and no
   unrelated root tool event is marked interrupted.

## Launchable Workflow and Final State (Phase 3)

1. From the repository root, run
   `Copy-Item examples/workflows/demo.py .mira/workflows/demo.py`.
2. Start the real MIRA TUI, or run `/reload` if it is already open.
3. Run `/workflows`. Expected: the list includes
   `/workflow__demo topic=<str> [repeat=<int>]`.
4. Run `/workflow__demo topic="hello world" repeat=3`. Expected: one normal
   `you` bubble pretty-prints the validated payload exactly once, followed by one
   tree bubble titled `workflow - demo`; `prepare` and `finish` appear in Steps.
5. Confirm the completed tree's own footer contains `Final state` and overall
   completion timing. No separate completion card or full state dump appears.
6. Open `Final state`. Expected: the existing Inspector/context switcher opens
   with title `Inspector · workflow · demo · Final state` and a normal
   pretty-printed value bubble containing a state that
   contains three lines plus the joined result.
7. Press `Copy`. Expected: `Copy` changes to `Copied`, returns to `Copy`, and the
   full pretty-printed state is on the clipboard.
8. Close the Inspector, confirm chat returns, then reopen `Final state` from the
   same bubble.
9. After the check, remove only `.mira/workflows/demo.py`.

## Durable Workflow History (Phase 4)

1. Start MIRA and run a discovered `/workflow__...` command that includes at
   least one nested agent. Wait for it to complete and confirm the live tree is
   unchanged: Steps, parallel siblings, duplicate native task rows, statuses,
   durations, and Final state remain in one Workflow bubble.
2. Open a native task and verify Input state and Result. Open the nested agent
   and verify its normal Inspector transcript. Open Final state. Test each
   value bubble's Copy action.
3. Note that the Workflow, every native task, and every nested agent say
   `Completed`. Open another chat from Chat History, then return to the
   Workflow chat. Expected: every completed status remains `Completed`, all
   durations remain frozen, and Input, Result, agent history, and Final state
   remain inspectable. Nothing changes to `Interrupted`.
4. Exit MIRA completely, restart it, and reopen the same session. Expected: the
   exact original Workflow command appears as a normal `you` bubble in the same
   transcript location, with the frozen Workflow tree immediately beneath it.
   Step grouping, task multiplicity, completed statuses, and durations match the
   live run; nothing animates or changes to `Interrupted`.
5. Reopen the historical native task, nested agent, and Final state. Expected:
   the same Inspector experiences and complete Copy values remain available,
   even if the Workflow Python file was edited or removed after the run.
6. Run the same Workflow command twice, exit, and reopen the session. Expected:
   both invocations remain visible in order as independent trees with distinct
   Workflow identities.
7. Start a Workflow that reaches live HITL and wait until its task is `WAITING`.
   Terminate MIRA, restart, and reopen the session. Expected: the Workflow and
   previously active task or agent are `INTERRUPTED`; already completed tasks
   remain `DONE`; timers are frozen; no spinner or Resume action is present;
   retained state and agent history remain inspectable.

## Workflow History Awareness

1. Run a discovered Workflow containing a nested agent and wait for completion.
   Ask MIRA to inspect `.mira/_sessions/<session-id>/session.json` for the Workflow run.
   Expected: MIRA uses `grep`/`read_file` when details are needed.
2. Ask: "What did the researcher subagent do?" Expected: MIRA finds the Workflow
   event in `events[]`, follows the agent's `inspection_id` into `runs[]`, and
   answers from that persisted history.
3. Switch to another chat and back, then ask about the Workflow again. Restart
   MIRA, reopen the same session, and ask again. Expected: the same history is
   discoverable from the same JSON file without Inspector clicks, duplicate
   Workflow files, or a custom Workflow inspection tool. Reopening the session
   does not inject a JSON-derived Workflow breadcrumb into model context.

## MCP Skills

1. In a disposable workspace, configure an approved MCP server advertising
   SEP-2640 skills. Open `/mcp`: Skills names, descriptions, and counts appear
   alongside the other capabilities. The panel opens without keyboard focus;
   disclosure titles wrap at narrow widths without changing glyphs on hover.
2. Open `/skills`, then invoke a listed `/skill__<qualified-name> review this`.
   Expected: ordinary skill pinning injects its instructions; supporting-file
   reads use `/mira-mcp/skills/...` through `read_file`. No new reading tool,
   Settings page, or copied `.mira/skills` files appear.
3. Disable the server, then continue the same conversation in Act and Plan.
   Expected: remote skills disappear and their file paths are unavailable;
   local and bundled skills remain. Enable/restart and repeat: skills return.
4. Change a server skill, restart it or use `/reload-runtime`, and continue an
   existing chat. Expected: the next turn discovers the changed metadata and
   instructions while preserving conversation history. Two servers publishing
   the same original skill name have distinct commands and MCP sources.

## SQLite Session Checkpoints

1. In a disposable workspace, start a chat, exchange two messages, enter `/plan`,
   and ask for a Plan. Exit MIRA, then reopen the same session. Expected: a
   `checkpoints.db` sits beside `session.json` inside `<session-id>/`; Act and
   Plan conversations continue from their saved graph messages without
   repeating old user messages or inserting a "Previous session context"
   block.
2. Approve a Plan or Goal, exit, reopen, and use `/plan-show` or `/goal-show`.
   Expected: the exact artifact, criteria, status, and attempts return. Resume
   it, interrupt the attempt, reopen again, then clear it. Expected: the
   lifecycle and clear action survive another restart.
3. Request a harmless file write and exit while its approval is visible.
   Reopen the session. Expected: the same approval appears automatically;
   rejecting leaves the file absent, and approving a repeat run writes it once.
   Repeat with `ask_user` and formal Plan/Goal review when available.
4. Stop MIRA during a tool that may have external effects, before its completion
   is checkpointed. Reopen the session. Expected: MIRA warns that the effect is
   uncertain and does not run the tool on open. `/continue` explicitly retries
   the saved operation and warns that the effect may repeat.
5. Run `/compact`, exit, reopen, and ask a follow-up. Expected: DeepAgents'
   summary remains in the graph and the follow-up works. Delete the chat from
   history. Expected: its whole session directory disappears; another chat
   remains usable.
6. Run `/clear-chat`, then send another message. Expected: the same session
   directory and checkpoint database remain usable. Run `/clear-all-chats`.
   Expected: saved session directories are removed and the active chat is
   recreated cleanly.

## Textual workspace (approved v34)

Use a disposable workspace. Check the panel and dock layout at 80×24, 110×32,
160×48, and 200×48. Run `python -m unittest tests.test_textual_workspace` for
scripted layout and navigation checks.

1. Launch MIRA. Expected: full-width teal status/footer, 9-column rail, Chat,
   collapsed History, and closed dock. Check that ➕, 💬, and 📁 are centered at
   the top of the rail and 🔧 is centered at the bottom, including on hover
   and focus. Open History and Files from the rail. Check independent complete
   borders and charcoal sidebar bodies.
   Both panels initially measure 42 columns. Resize History/Files from 36 to
   66 columns and the dock from 36 to 76. The gaps have no
   visible line until hover/drag; releasing then moving away removes teal.
2. Select, rename, pin/unpin, and delete saved sessions, including cancelling
   deletion, also at 36 columns. Expected: rows reach the sidebar's inner
   edges, gold active indicator, readable titles/timestamps and usable actions,
   with existing persistence and confirmation behavior. History
   `...` opens beside the row at its top; click outside or Escape dismisses.
3. Expand folders and open several files, including long filenames. Move the
   final file tab into the dock, repeatedly return/move/close tabs, and scroll
   both strips. Expected: no crash, no lost preview position, Chat fixed, blue
   file underlines. Each `⋯` menu scrolls and keeps long titles on one row;
   selecting one opens the correct file. Exactly one real tab in each menu has
   a teal dot; the dot follows the active tab independently of keyboard
   highlighting. Labels align and menu actions never have dots.
   Arrows light only under the pointer.
4. Ask: `Explain the workspace in two short sentences.` Copy the reply and
   switch Markdown view. Type `/` and `@`, use history, add a local file on
   Windows, and resize `[=]`. Expected: existing real submission, streaming,
   upload, history, completion, and copy behavior. Attachments remain when
   viewing other tabs. Trigger a tool approval while viewing a file: Chat
   becomes visible and the original approval controls work.
5. Open a live subagent or Workflow Inspector. Expected: purple tab, no second
   header or internal close button. Move it while work streams; updates and
   inspection state continue. Escape from Inspector returns to Chat/prompt.
6. Select a model alias in the composer dropdown. Expected: aliases only,
   popup above the trigger, bounded and scrollable. Verify a successful rebuild
   changes `main:`; a failed rebuild retains the prior effective alias. Unset
   Main through Models and verify `main: unset`. Long aliases fit in wide
   footers; narrower footers keep telemetry and readable alias labels.
7. Open BTW through main `⋯`, dock it at 36 columns, resize its composer, then
   narrow/widen the terminal. Expected: coral tab, explicit future-feature
   placeholder, disabled submission/upload/model controls, `btw: unset`, and
   preserved view when folded/restored. Closing BTW removes its footer section.
   With Chat and BTW side by side, run `/reload` and `/reload-runtime`, including
   a failed reload with a disposable invalid model configuration. Expected:
   Chat's complete composer (all borders, grip, content and controls) dims to
   match BTW during reload and restores afterward. Grips still resize and
   retain hover feedback; BTW's coral tab and explanatory text stay undimmed.
   While reload is in progress, try typing, ordinary text paste, Enter, and
   clicking the prompt: no edits, submissions, or prompt focus are allowed.
   After success or failure, normal editing and Enter submission work again.
8. Visit Models settings, close Settings, then click the rail spanner.
   Expected: General opens with no initial keyboard focus.
9. With a saved conversation open and the sidebar collapsed, click ➕.
   Expected: a fresh chat opens, the prompt regains focus, and the sidebar
   stays collapsed. Open History to check that the previous conversation is
   still listed and the header contains only the title and collapse button.
   Switch to Files and click ➕ again. Expected: Files stays visible and selected
   while the fresh chat opens.

## Rubric evidence offloading probes

Run these from the checkout in the shared environment:

1. `conda run -n mira python tests/probes/probe_rubric_offload_read_coverage.py`.
   Expected: production offloading supplies the manifest; native reads cover both
   synthetic files after transient nudges; exhausted retries block grading.
2. Run both `tests/probes/mira_rubric_live_probe_fixed.py --synthetic --dry-run`
   and `tests/probes/probe_mira_rubric_offload_live.py --synthetic --dry-run`
   with `conda run -n mira python`. Expected: identical production offloading,
   successful integrity checks and cleanup, with no saved-session dependency.
   Both commands share the maintained implementation.
3. With the configured Rubric model available, run
   `conda run -n mira python tests/probes/probe_rubric_offload_read_coverage_live.py --grade`.
   Expected: the production guarded arm either retrieves all source lines after
   a forced early stop and forwards real evidence, or exhausts its retry cap
   and fails closed before grading. Recovery depends on the configured model.
   The unguarded arm is a diagnostic baseline. Add `--natural` to omit forcing.
   Failed guarded retrieval or grader invocation returns a failing exit status.
4. `conda run -n mira python tests/probes/mira_rubric_live_probe_fixed.py --synthetic`.
   Expected: the full production verifier/grader path retrieves complete source
   text and forwards the exact ToolMessages. The verdict remains model-dependent.
5. `conda run -n mira python tests/probes/mira_rubric_inspector_probe.py --synthetic`.
   Use 1/2 to view actual Verifier/Grader requests, streamed text, and tool results;
   Ctrl+Q exits. Expected: complete retrieval, evidence forwarding, and cleanup.
   Add `--headless` for an unattended live run of the real Inspector widget.
   To inspect saved evidence, use `--session-id ID` and optionally `--thread-id ID`;
   the source SQLite database is backed up read-only and never resumed.

## API contract and frontend bootstrap regression checks

Use a disposable workspace with the usual model configuration. Keep the
existing transcript layout throughout these checks.

1. In ACT, ask: `Use ask_user to ask me to choose between reading README.md
   and listing the workspace, then perform my choice.` Open Settings before
   the request arrives. Expected: one serialized prompt, Settings temporarily
   suspended and restored, the chosen result in its original tool bubble,
   and prompt focus restored after the turn. Repeat with an MCP elicitation
   tool when a configured test server provides one.
2. Enter PLAN and request a small file change. Revise its proposal, then choose
   Implement. Expected: the existing Plan review controls and Act transition,
   a single ordinary interaction lifecycle, and retained Plan status preserved
   after switching away from the session and reopening it. Repeat with a Goal.
3. Cancel a running tool, then reopen the session. Expected: the same stopped
   status and frozen duration before and after restoration. A later request
   creates a separate response; tools and text do not attach to the cancelled
   response. Native call/interaction correlation is covered by automated tests.
4. Request two same-name tools in parallel and inspect a subagent or Rubric
   run. Expected: independent tool outcomes, unchanged Inspector interactions,
   and original tool-history links after reopening the session.
5. Start MIRA normally, exercise a tool approval (including Edit and Always
   allow), and run an existing registered Workflow with an interaction.
   Expected: unchanged modal suspension, request serialization, cancellation,
   and prompt focus. Terminal and ACP remain separate frontend consumers.

## Session-owned inspection and API dogfooding

Use a disposable workspace with your usual model configuration. Keep the
existing Inspector styling and workspace layout.

1. Ask: `Delegate two parallel read-only checks with identical task descriptions
   to separate subagents. Have each report its own result.` Leave the Inspector
   closed until both start. Open each task row, switch between them, close the
   Inspector, and reopen it after completion. Expected: independent transcripts,
   complete captured input and output, live updates only for the selected child,
   and the same scrolling, tabs, expansion, and Escape behavior as before.
2. Switch to another conversation while viewing a completed child, then return.
   Expected: the other conversation does not display that child's transcript;
   historical selection in the original conversation works without agent execution.
3. Run a Rubric evaluation, select Verifier and Grader in turn, then reopen the
   session. Expected: distinct exact inputs and outputs, unchanged inspection
   controls and colors, and saved transcripts available after reopening.
4. Run an existing Workflow with parallel agent nodes and one approval. Inspect
   its node input/result, each child, and final state. Expected: existing tree
   navigation and values, isolated child streams, native approval resume, and
   saved child history. Cancel a second attempt and reopen its captured history.
5. Cancel a running child or stop at its tool approval, then reopen the saved
   session and explicitly resume pending work. Expected: existing history stays
   available, recovered native results replace interruption markers, and child
   identities do not split into unrelated duplicate records.
6. Run the full API example in the disposable workspace. Use `/inspections` and
   `/inspect ID` after delegation, then reopen with `--resume --session ID`.
   Expected: the same transcript is available without Textual or a hidden store.
   Use `--cancel-after 1` with a one-shot prompt to check cancellation cleanup.
   `/resume-pending` redisplays a saved request; `/continue-incomplete` asks before
   retrying uncertain work. Unsupported requests in the minimal example abort.


## Complete public API ownership

Use a disposable workspace with your usual model and MCP configuration.

1. Rename and pin a chat, open another chat, return, and clear the first chat.
   Expected: unchanged history ordering and controls; cleared tools/inspections
   do not reappear, and retained Plan/Goal work is still available.
2. Change a model alias, a tool policy and tracing preferences. Run `/reload`
   and `/reload-runtime`. Expected: the same Settings controls and focus;
   ordinary reload keeps MCP connections, full reload reconnects once, and
   tracing preview remains redacted.
3. Invoke a prompt, a skill and a registered Workflow. Cancel a Workflow while
   a node is waiting, then reopen its saved history. Expected: one command row,
   terminal node states and working Inspector/final-state navigation.
4. Upload two files, including one with a space in its name. Use autocomplete,
   `/context-report`, `/compact`, and current/all upload clearing. Expected:
   unchanged quoting, file references, report layout and compaction messages.
5. Interrupt an approval, restart MIRA, and choose recovery explicitly.
   Expected: the snapshot reports pending work; opening alone executes nothing;
   continuation retains existing interaction/tool/inspection identities.

The Phase 3 transcript checks below supplement this ownership verification.

## History creation time and command discovery

1. In a disposable workspace, note a History row's timestamp, send another
   message, and reopen its rename editor. Expected: the row moves according to
   recent activity but both timestamp displays keep its original local creation
   time; pinned chats stay ahead of unpinned chats. Renaming preserves its usual
   custom-title and latest-prompt fallback behaviour.
2. Type `/cont` and `/qui`, then inspect `/help`. Expected: `/continue` and the
   `/quit` alias are discoverable, with exact-token insertion and no trailing
   space. Help retains one grouped command panel and lists discovered prompts,
   skills (including optional request text) and Workflow argument syntax.
3. Reopen deliberately interrupted work in a disposable session. Expected: the
   warning names `/continue`, asks you to resolve the underlying issue and review
   possible side effects, and opening alone never retries that work. Use the
   explicit command only when ready to resume it.

## Native inline transcript

Use Textual 8.2.8 in a disposable workspace with your usual model configuration.
These are user-driven desktop checks; the automated runs are recorded separately
in [phase3-native-validation.md](phase3-native-validation.md).

For scrolling and parent reset, expand thinking while it streams: latest content
should become visible and continue following until you scroll upward. While the
activity is live, Show full and Show less should each resume following that
activity's latest content, with manual upward scrolling pausing it again. With
incremental naturally wrapped tokens at the conversation tail, Show full must
expose the latest token before another delta arrives. While the
agent is still working, open a completed tool: its bounded preview should move
only enough to fit, with a tall detail starting at its header, and later updates
must not pull you to the conversation tail. Repeat in Inspector. Expand several
details and their full text, then collapse/reopen the Activity summary: every
keyline header should be collapsed, and reopening a detail should show its bounded
preview. Successful automatic collapse has the same reset; interrupted work and
unresolved approval/Plan/Goal controls must remain accessible.

1. Ask: `Read smoke.txt, explain the important parts, read another text file,
   then give a final answer. Do not modify files.` Expected: one compact Activity
   summary for the outer interaction, contiguous native keyline groups separated
   by intermediate prose, and the existing final-answer Copy/Markdown controls.
   Successful completion collapses history and leaves the final response visible.
2. At terminal widths 60, 110 and 150, expand the summary and hover/click thinking
   and tool headers. Tab through controls; use Enter/Space, then Up/Down between
   activity titles. Expected: stable glyphs, visible text and approved category
   colors, aligned clocks, native joins and no focus outline covering the summary.
   Narrow previews/counts ellipsize without wrapping header rows.
3. Ask for a long explanation of several source files and open thinking while
   it streams. Expected: the latest ten wrapped thinking rows during streaming,
   the first ten after completion, and Show full thinking / Show less retaining
   the full content and bringing the header back into view after collapse.
4. Read a file with hundreds of long lines using an explicit sufficient read
   limit. Expand its tool detail and output. Expected: the read-only argument
   editor keeps its bounded height, the output preview is bounded, and Show full
   output exposes the complete native result, including its tail. Backend read
   pagination remains independent of the frontend preview.
5. Ask for several independent reads in parallel. While calls finish, scroll
   upward and open a detail. Expected: one stable widget per native call ID,
   chronological details, no replacement at completion and no forced return to
   the transcript tail. Closing/reopening a detail retains its underlying widget.
6. Ask for a slow read/analysis turn. Expected: the original yellow animated
   working bubble during initial and subsequent silent model phases; it is
   outside activity, does not alter counts, and disappears on resumed output,
   cancellation and chat switching without leaving an empty history entry.
7. In the disposable workspace request a write that requires approval. Press
   Escape, edit the proposed arguments, then allow or reject it. Expected: the
   waiting summary and inline arguments remain accessible while the original
   PromptPanel owns the decision. Resume updates the same native tool widget.
8. Generate a Plan and Goal; exercise review, revision, implementation, Close,
   show and clear. Expected: the existing artifact controls remain reachable;
   required review cannot disappear behind automatic summary collapse, and
   implementing/revising retains Core's original interaction identities.
9. Enable Rubric and request a task requiring correction. Inspect verifier and
   grader, close/reopen their tabs, and return to Chat. Expected: the original
   evaluation/correction widgets, complete inspection content and shared inline
   presentation; inspection remains a transcript viewport rather than a generic
   selected-details panel.
10. Run a subagent and a registered Workflow, including a waiting node. Open
    their existing Inspector/final-state actions. Expected: live status and
    historical replay use the same transcript components; native trees, argument
    editors, subagent anchors and docking/navigation keep their original roles.
11. Cancel during a tool/model phase, explicitly recover saved work, and switch
    chats. Expected: stopped activity remains inspectable, clocks stop, recovery
    updates the retained call identity, and another chat's events do not leak
    into the selected viewport. Reopen completed history without executing it.
12. Run `/compact` and trigger an ordinary system notice. Expected: original
    standalone notice/compaction styling, saved ordering and no activity counts
    or orphan entries from the transient waiting indicator.

Capture the production app with
`python -m tests.manual.capture_transcript --out <temporary-directory>`.
For color inspection, unset `NO_COLOR` in that test process. The
[Phase 3 validation report](phase3-native-validation.md#visual-evidence) records
the original visual reference and comparison.

## Agent Teams final acceptance

### Lead-only planning in Agent Teams

1. In a fresh chat enter `/plan`, then `/team research the project`. Expect an
   Act hint and no team. Try bare `/team` and check that it also leaves Plan intact.
2. Enter `/act`, then `/team`. Try `/help`, `/tools`, `/plan-show`, `/goal-show`
   and an unknown command. Check Chat for local feedback without new team mail.
3. Enter `/plan inspect the README`, then `What risks did you find?`. Expect
   both replies in Chat, a Lead-only indicator, and no teammate assignment.
   Inspect Lead for thinking and tool activity. Verify it stays out of Chat.
   Reopen the session and check the same separation and reply order.
4. Ask Lead to finalize a Plan. Check that the Plan and review controls
   appear in Chat and Lead stops showing as working while you decide.
   Revise, check that Lead resumes, then implement the revision. Verify that
   the old controls are inactive and implementation runs in Act.
5. Return with `/act` and recruit a teammate. In each Inspector try
   `/plan investigate`. Check that the draft stays put and no message is
   delivered. Send an ordinary Chat message and check that Lead receives it.
6. Give two teammates short research tasks. Wait for both reports and
   Lead's reply. With everyone idle and no outstanding requests, enter
   `/team` without requesting shutdown. Expect immediate disband and retained
   public history. Repeat while a teammate is working and expect confirmation.
   Cancel and verify the teammate can finish.

### Agent Teams upgrade checks

Run the following on the pin, then repeat using a disposable environment
with the candidate installed. Confirm the imported package path and versions
in each environment. Leave the shared environment and project pins unchanged.

```powershell
conda run -n mira python -m unittest tests.test_team_lifecycle tests.test_team_communication tests.test_team_waiting tests.test_team_work tests.test_agent_teams tests.test_deepagents_compat tests.test_middleware_span_construction
```

Require a completed native assignment to stay successful on its original
run after a peer wake. Check interrupted and failed observations, recovery,
project task isolation, disband and fork tool visibility. Check the native
task record even if the teammate returned a final answer. DeepAgents can
log a failed observation and leave the task running.

The [audited revision](https://github.com/langchain-ai/deepagents/commit/639b7b690237d628ceab2fbcb0598295af11f377)
identified itself as DeepAgents 0.7.54. The isolated trial used LangChain
1.7.1, LangGraph 1.3.6, SDK 0.4.17 and LangSmith 0.18.2. Its single-thread
observation works with the loopback projection. With DeepAgents 0.7.56,
verify that a synchronous fork cannot see the parent's async tools, even
with Team mode off and a project async subagent configured. The parent
must still be able to launch and observe that subagent.

### Assignment to a waiting reviewer

In a fresh team in a disposable workspace, use this prompt.

> Create a shared Build task with no blockers and a Review task blocked by
> Build. Recruit Reviewer with the Review task_id. As a validation check, use
> team_work_assign once to assign Build to Reviewer. After the error, recruit
> Builder to claim Build and complete it with the result OK. Reviewer
> should report the result. Use no files or shell commands.

Verify that the attempted assignment returns an error naming Reviewer and
the Build task ID. Build must stay unassigned until Builder claims it.
Reviewer should get no assignment message for Build and start exactly once
after Builder completes it. If Lead skips the invalid call, the run did
not exercise the guard.

### Directory exploration and repeated checks

Use a disposable workspace with directories `a` and `b` and a file
`b/note.txt`. Run each prompt in a fresh team.

> Recruit Explorer to run five separate ls calls, one per response, on
> /, /a, /, /b, / in that order. Then read /b/note.txt and report its contents.

> Recruit Watcher to run ls on /, glob `**/*` on /, then ls on / twice more,
> one call per response. Report whether the directory changed.

Check the actual calls in the Inspector. Explorer should reach the file.
With unchanged results Watcher should pause after the fourth check and
remain available for new input. A skipped or batched sequence is inconclusive.

### Dependent review during approval

Use a disposable workspace with file approval enabled. Run the following
in a new team for each decision.

> Create a shared task for Builder to write a tiny CV page for Alex in
> /index.html. Have Builder claim it and complete it only after a successful
> write. Create a review task blocked by the returned build ID. Recruit
> Reviewer with the review task_id to check the finished page. Keep replies brief.

Verify exactly two board rows. On approval the dependency-ready message
should contain the review ID and subject without the full instructions.

1. Leave Builder's approval open for three minutes. Check that Reviewer has
   no model calls, file checks or reminders. Send Reviewer a message and
   verify that it stays queued. A competing write to /index.html must not
   create another approval. An unrelated file remains available.
   If Lead sends Builder a message while approval is pending, check that it
   stays queued and Lead yields without another reminder or shutdown attempt.
   Repeated identical work-board reads should pause after the third round.
   Confirm a fresh user turn can still request independent work.
2. Approve once. Confirm the review starts once after Builder completes the
   shared task. Verify the page exists and the review refers to its contents.
3. In fresh teams reject the write and cancel the run separately. Expect no
   automatic handoff or review. Reopen a saved blocked team and confirm
   that opening it alone starts no work.

Run `python -m tests.manual.live_team_wait basalt-qwen4-35b-a3b` and repeat
with `basalt-gemma-4-12b` for three trials of each scenario. The harness
only approves Builder's single target in the approval case. Inspect the
printed evidence directories for tool ordering, skipped dependencies,
failures, actual peer messages and the final verdict.
If a model chooses the general-purpose `task` tool, repeat with `--team-only`
to disable it in the disposable workspace. Record that separately from the
default run. A rejection must end the teammate turn with one approval even if
the model would retry with a relative path.

For shared tasks, competing claims, recovery mail, restart and graceful
shutdown, follow [Shared work acceptance with LM Studio](team-work.md).

### Lead delegation comparison

With Team mode and `task` enabled, try these in separate fresh sessions.

> Delegate once to a general-purpose subagent outside the team to calculate
> 17 times 23. Return the number. No files or shell.

Expect one `task` call, no teammate and a result of 391.

> Recruit Ada and Lin as teammates. Ask Ada to send Lin one reason to
> choose cats as CEOs. Have Lin reply directly with a counterargument
> for dogs. Give a brief verdict.

Expect two `team_recruit` calls with matching results in the Lead Inspector
and a direct exchange via `team_message`. Reopen the session and check the
same calls and replies. Neither teammate should use `task`.

Once both teammates are idle, continue in the same session.

> Give Ada a new tracked task to suggest a title for that debate. No file changes.

Expect Lead to create the task and pass its returned ID to `team_work_assign`
for Ada. Check that Lead did not try to recruit Ada again.

Run `python -m tests.manual.live_team_wait basalt-gemma-4-12b --compare-task`,
then repeat with `basalt-qwen4-35b-a3b`. The harness runs three pairs in
disposable workspaces, alternating which setting goes first. Each trial
has 120 seconds. The prompt describes the Builder and Reviewer workflow
without naming tools. Dynamic subagents inside `eval` remain off in both
variants. The fixture rejects one-off delegation and approves only Builder's
write to `index.html`. This measures named-team routing under that policy.

Compare the first tool from checkpoint order, actual recruits, approvals,
completed work, Reviewer file read and review text. Inspect the saved
sessions for duplicate assignments or follow-up requests. Record timeouts
separately even if the file exists. The mixed-delegation test in
`tests.test_team_lifecycle` exercises a configured synchronous specialist
and a named teammate using scripted responses.

The baseline at `3699ae2` gave these results in three pairs per model.
Each count is out of three. Every Gemma run reached the time limit.

| Model | task setting | First call was task | Both recruited | Completed review and board |
|---|---|---:|---:|---:|
| Qwen 4 35B | enabled | 0 | 3 | 2 |
| Qwen 4 35B | disabled | 0 | 3 | 2 |
| Gemma 4 12B | enabled | 3 | 1 | 0 |
| Gemma 4 12B | disabled | 0 | 3 | 0 |

For context comparisons, count system text and compact JSON OpenAI tool
schemas with `cl100k_base` on the first scripted Lead request. At baseline,
the default was 7,599 tokens versus 7,208 without `task`. Enabling dynamic
subagents in `eval` raised the first figure to 10,048. The scripted test
fixture enables that option, so explicitly turn it off for the default
measurement. These estimates are independent of provider billing.

### Lead Inspector and message board

Use a disposable workspace configured with a tool-capable Main model.
Leave approval enabled for `write_file`. From the checkout, set `$scratch`
to that workspace and keep the PowerShell window open for restart.

```powershell
conda activate mira
$teamSession = 'lead-inspector-' + [guid]::NewGuid().ToString('N')
python -m cli.main --workspace $scratch --session $teamSession
```

1. **Ordinary Chat.** Send `Use ls on / once and summarize the top-level entries.`
   Check the tool call, result, activity disclosure, reply and any reasoning
   supplied by the model in Chat.
2. **Board.** Enter `/team`, then send
   `Recruit Ada and Bo. Have each list / once with ls and send one finding to Lead using team_message. When both report, give me one summary in Chat.`
   The earlier ordinary turn stays above the enable notice. Below it, expect
   human input, public notices, the two reports and one published summary.
   Confirm sender colours, recipients and timestamps. Hover over a message
   and verify that no delivery tooltip appears.
   No private reply, reasoning, tools, activity bar, WAITING or NO_UPDATE
   should appear in the team portion of Chat.
3. **Live inspection.** Click Lead during recruitment, expand Activity and
   a tool, then switch to Ada, Bo and back. Close the Inspector and reopen
   Lead. Check the same tool entries, elapsed time, streamed output and
   any reasoning. Each agent's private work appears only in its Inspector.
4. **Approval and steering.** Once idle, send
   `Lead, use write_file yourself to create /lead-check.txt containing BLUE. Wait for approval. Tell me when done.`
   Click the public approval notice. Inspect the proposed content privately.
   Check that the Lead Inspector composer is disabled. While approval waits,
   send `@Lead Also mention BLUE in the update.` from Team Chat.
   Check for one public message addressed to Lead and one incoming You
   bubble in Lead's Inspector. Switch to Bo and back, close and reopen Lead,
   then approve once. Verify the file and the settled notice. The approval
   controls and tool result stay private.
5. **Stop and recovery.** Send
   `@Ada Use ask_user to ask me to choose Red or Blue and wait for my answer.`
   Open Ada's Inspector. Type `xy` and press Enter. No message should appear
   in Chat and the question should remain open. Select the free-text option
   and check that typing goes to the answer field. Press Escape to return to
   the question. Leave Ada waiting. From Chat send
   `Lead, draft 100 numbered test cases privately without tools.`
   Focus Lead's Inspector during generation, press `Alt+Q` and confirm. Ada's
   question must still accept an answer. In Lead, use `/continue` if offered
   to resume, or `/recover` to abandon unfinished work. Answer Ada separately.
6. **Reopen and disband.** Once idle, quit and repeat the launch command
   with the same variables. Verify the same ordered board messages and
   settled notices, then inspect all three private histories. Ask Lead to
   request shutdown from Ada and Bo. Once acknowledged, enter `/team`.
   Click the disband notice to inspect Lead history. Repeat step 1 and
   verify that ordinary activity and the answer appear in Chat again.

### Native checkpoint abandonment

- In a scratch session, send `Use ask_user to ask me whether to proceed, with
  options Proceed and Stop. Wait for my answer.` Stop the turn without
  answering, then enter `/recover`. Expect the saved request to close and an
  abandonment message. Submit `Reply with NEW LEAD TASK without tools.`
  Reopen the same session and repeat the new prompt. Expect the earlier
  conversation to remain visible and the abandoned request to stay closed.
- Enable `/team` and send `Recruit Developer and Reviewer. Ask each teammate to
  use ask_user to request a choice between One and Two and wait for my answer.`
  While both are waiting, send `@Developer Keep this instruction queued.` In
  Developer's Inspector press `Alt+Q`, confirm, then enter `/recover`. Expect Developer to
  become idle and Reviewer’s request to remain usable. Send `@Developer Reply
  with NEW TEAM TASK, using the queued instruction as context.` Expect the same
  Developer to receive the new assignment and queued message. Completed actions
  from earlier work should still be present.

### Direct debate

In a fresh team, ask the following.

> Recruit two teammates to debate whether cats or dogs would make better CEOs. Have them challenge each other's arguments, then decide who wins. Keep the discussion and final verdict short and funny.

Check that the two advocates challenge each other directly. An exchange
through Lead alone fails. Compare the verdict with each advocate's actual
argument. Look for one concise verdict after both reports, with earlier
Lead updates marked as progress. Verify that Lead and the advocates settle
to idle without repeated closing requests or shutdown traffic. Reopen the
session and check that the verdict and progress labels match.

Expand each recruitment row to inspect its original assignment. Collapse
it again and check that hovering does not change the arrow or row height.
Click a muted reply excerpt and verify that scrolling pauses at the
highlighted source. Repeat using Tab and Enter. Check at narrow and wide
terminal sizes. A reply to multiple messages may have no excerpt.

Open Lead and each teammate in the Inspector while the discussion runs.
Incoming messages, individual thinking rows and ordinary `team_message`
tool calls should remain in order without a turn-level Activity bar. Expand
a call to compare its arguments with the board. Switching Inspectors and
reopening the session should preserve the sequence. Check that an ordinary
non-team turn still has its outer Activity disclosure.

### Autonomous review

Enable /team in a disposable copy and submit the following without coaching.

> Recruit two teammates to review this repository. Have one look for architectural issues and the other look for potential bugs. Discuss their findings and give me a consolidated summary.

Expect a specific finding checked by the other specialist and a visible
synthesis that uses the reply. Reviewers should cite evidence and leave the
files unchanged. Reject raw registry messages and edit requests.

In a fresh team, try the same review without requesting discussion.

> Recruit two teammates for independent reviews of this repository. Have one look at the architecture and the other look for bugs. Give me a consolidated summary.

Expect each reviewer's report in Chat addressed to Lead, followed by
Lead's summary. Check that neither reviewer receives the other's report.
In a separate progress run ask "How's the review going?" while work is active.
In a separate run stop a teammate and ask "What's happening with the review?"
Verify the answer reflects the stop. Follow the [live gate](team-work.md)
for the controlled fixture and repeated checks.

### Integrated team flows

From the MIRA checkout, launch a fresh named session with an already configured
tool-capable Main model. The commands below use the current checkout and the
workspace's existing model settings. Use a configured scratch workspace in
place of `.` if you want to exercise file approval without touching project
files. Keep the same workspace and session ID when restarting.

```powershell
conda activate mira
python -m cli.main --workspace . --session team-acceptance
```

1. Send `What is 19 plus 23? Answer without tools.` in ordinary chat. Enter
   `/team`, then open the team, files and history drawers from the left rail.
   Expect the ordinary conversation to stay visible and the team drawer to
   start with Lead. On Windows Terminal, verify the 👥 icon stays centred and
   aligned with the other rail buttons. Repeat with a narrower terminal.
2. Ask Lead to recruit Developer and Reviewer to draft and review a Python
   `is_valid_age(value)` function. Ask Reviewer to finish an initial
   ready-only turn, then review Developer's direct message. Ask Developer to
   send the implementation to Reviewer, and Reviewer to report the verdict to
   Lead. Ask Lead to give the verdict in Chat.
   Expect separate execution and health rows, an idle Reviewer waking on
   the same private transcript, and one published Lead answer. Check that each
   sender's board label matches their roster colour and all @mentions use blue.
   Ordinary teammate finals and task completion reports appear in full in
   Chat. Reopen the session and check that each appears once. A final that
   also answers a peer appears once as the peer reply. Check incoming sender
   names and work notices in the receiving Inspector. Work notices stay out
   of Chat.
3. While teammates are working, submit
   `@Developer @Reviewer Also check zero, 130 and boolean inputs.`
   Expect one public message and independent delivery states. Open Developer's
   Inspector and send a follow-up during execution and another when idle.
   Repeat in Lead's Inspector and compare with untagged Chat, `@Lead` and
   `@Developer` during execution and while idle. Each submission appears
   once on the board and once under You in the recipient's Inspector.
   Check that Lead's working indicator tracks human turns and automatic
   wakes. Leave a draft across completion, then submit it. Reopen the
   session and check the same order and sender names without duplicates.
   Type `@dev`, `@Dev`, and `@DEV` and verify the same completions. In a scratch
   workspace containing a file named `Developer`, select each of the matching
   entries. The TEAM entry inserts `@Developer` and the FILE entry inserts
   `@"Developer"`. Also try `@lEaD @Reviewer` and confirm both recipients.
4. Give the two teammates separate reasons to call `ask_user`. Answer the
   second request first, switch Inspectors, and answer the first. Check that
   each native tool receives its own answer and that the public notices settle
   without exposing the question or answer. If available, also exercise a
   teammate file approval in a scratch workspace and an MCP elicitation form
   from a configured safe server.
5. Press `Alt+Q` in one teammate's Inspector while the other is working.
   Confirm that only the inspected teammate stops. If the Inspector offers
   `/continue`, verify it resumes execution or restores the request in the same
   private session. For an interrupted tool, check the private transcript
   warning and its explanation that changes may already exist. Check
   affected files or external systems before continuing. Switch to a separate
   conversation and back while the team is active and verify that autocomplete suggestions
   follow the selected conversation.
6. With Lead idle, enter `/team`. Cancel the first disband confirmation while
   a teammate is active, then confirm on the next attempt. Expect the roster
   and running indicators to close, the public board and settled notices to
   remain, and ordinary chat to work. Quit and rerun the launch command.
   Confirm the transcript order, message receipts and settled notice wording
   after restart. Opening saved history should leave the model idle.

## Team reliability and history

Use a disposable workspace with a local model and pytest in its configured
environment. Keep shell execution disabled.

1. Open Team in the sidebar. Check that the empty state leaves the enable
   button unfocused. Select **Enable Team mode**. Send `/team Recruit Builder
   to implement board.move(card, column) in board.py and Tester to write
   test_board.py independently. Agree on in-place mutation. Integrate and run
   pytest on test_board.py.` Expect one human submission and a pytest
   approval. Review all code before approving.
2. Start a new chat and send the same command with Team mode off. Confirm
   activation and one submission. Reopen both sessions. Check that the title
   comes from the human prompt, both timestamps fit and [T] aligns with the
   action column. Opening, renaming and closing must preserve recency.
3. Interrupt the model service after a producer claims shared work. Restore
   it and use the producer's Inspector to continue. On a second failure use
   Recover, then ask Lead to transfer the original task to an idle replacement.
   Verify the former owner cannot complete it and the dependent wakes once.
4. With a large transcript, stream simultaneous responses and check scrolling,
   typing, stop, approval and final replay after restart.
5. In a separate disposable environment, compare disabled, approval-required
   and automatically approved execute using a controlled harmless command.
   Confirm that Windows commands run separately or use && and that declining
   an approval causes no side effect.

## Lead planning and reusable documents

1. In Chat, create a Goal and select Close. Enable teams. Check the Goal
   button, help entries, completions and tools are absent. Disband and
   verify the same Goal reopens. Enable teams again.
2. Enter `/plan`. Verify the Lead-only and Rubric notices. Request a formal
   Plan. Clear the draft and confirm the Goal survives after disbanding.
3. Repeat and select Implement. Verify the Goal is replaced. Check the
   exact assignment appears once in Lead's Inspector, including after reload.
   Check Team Chat for a compact notice and no duplicate Plan request.
4. Hold a teammate approval until Lead is idle. Verify there is no premature
   completion badge or grader. Approve and check normal delivery to Lead.
5. Disband, enable Rubrics and implement the same Plan from Chat. Interrupt
   at approval, reopen and answer it. Verify a single write and grading run.
6. Reopen an idle team with a retained Plan. Without sending a team message,
   enter `/plan` and request a new Plan delegating a file check to an existing
   teammate. With the Inspector closed, select Revise. Enter feedback in Chat,
   then Close the revised Plan. Verify it replaces the old Plan without errors.
7. Repeat with Implement. Verify the teammate runs without another message.
   Repeat after restarting during review and restoring it with `/continue`
   in Lead's Inspector. Check that no work starts before Implement.
