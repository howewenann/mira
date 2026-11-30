# Activity scrolling and hierarchical disclosure reset

Baseline: `bce89af7e4da142c7fdb852d93b010441c01cd0b`.
Validated with the shared Conda `mira` environment and pinned Textual 8.2.8.

## Behavior

Expanding a running/preparing detail selects it as the transcript's scroll target
and enables the existing `ChatLog.follow_tail` flag. Its own projected status,
not the outer agent or turn status, determines this behavior. Later streaming
updates reveal that detail's latest content even if other entries follow it.
Manual upward scrolling clears the selection and pauses queued following before
animation; subsequent preview/layout callbacks cannot re-enable it. Following
stops when the selected detail becomes terminal. End or a newly submitted prompt
restores the existing conversation-tail behavior.

Completed details never enable following. Native `scroll_to_region` moves only
far enough to reveal the bounded preview. A preview already inside the viewport
causes no movement; a detail taller than the viewport targets its header and
beginning. Later activity does not drag the reader to the conversation bottom.
Existing full-text controls retain their deliberate viewport-pause behavior.

Individual collapse still resets thinking/output through the native Collapsed
handler. Parent summary collapse now closes its contained details as well;
successful automatic collapse uses the same path. Reopening a summary therefore
shows collapsed keylines and reopening a detail restores its bounded preview.
Waiting requests and active Plan/Goal controls block parent collapse, while
interrupted completion keeps the activity open automatically.

Only presentation state changes. Complete contents, widget identities, argument
editors, native controls and first-use composition remain intact. Unopened
details are not mounted, and hidden preview text is not reprojected by reset.

## Shared implementation and native scrolling

Chat and Inspector keep using the same ChatLog, ActivityTurn, ActivityDetail and
TranscriptPreview classes. There is one selected-widget reference alongside the
existing follow flag, not a second execution or transcript state store.

Native Expanded/Collapsed/Resize events and existing preview projection callbacks
feed one ChatLog scroll policy. First-use previews can finish projection after
the disclosure event; the policy waits for that projection instead of scrolling
to a temporary placeholder. Native virtual regions, content offsets and scroll
offsets map the retained detail into its ChatLog. This avoids double-counting a
new scroll offset against screen geometry that has not repainted yet. Native
region scrolling then supplies the minimum movement or selected live-content
reveal. Default whole-Collapsible scroll callbacks are suppressed, including
callbacks from child collapses hidden by a parent reset.

No widget rebuilding, extra wrapper widgets, timers, rendering framework,
virtualization, frozen probe imports or execution/persistence changes were added.

## Production Python accounting

Production Python: **53,853 -> 53,942 physical lines; +98 / -9, net +89**.
There are no relocations or new production modules. The changed production files
are `activity.py` (+15/-6), `chat_log.py` (+71/-3) and
`transcript_preview.py` (+12/-0), all under `ui/textual/widgets/`.
Tests, documentation, examples and all of `probe/` are excluded from these totals.
Styles, Core, public API schemas, persisted data and dependencies are unchanged.

## Regression coverage

Four new mounted tests exercise both Chat and the visible Inspector viewport:

- Live expansion, a growing thinking preview, latest-content visibility with
  later entries still below it, and manual upward scrolling stopping updates.
- Completed expansion while the app and outer turn are running: no movement when
  the preview fits, exact minimum-distance movement otherwise, and header-first
  positioning for details taller than the viewport. Native scroll calls are
  checked for intermediate jumps as well as the final actual scroll offset.
- Multiple expanded/full-content details, summary close/reopen, automatic
  successful collapse, interrupted completion, unchanged widget identity and
  content, no mounting of unopened details and no hidden text updates or scrolls.
- Separate waiting-tool, Plan and Goal cases where parent collapse is blocked
  and the original actionable widgets can be brought into the actual viewport.

The existing individual-preview reset test also waits for native projection
readiness before inspecting its content. It continues to verify complete content,
stable identities and no extra hidden projection or scroll callback.

The final focused regression run passed **26 tests in 64.291 seconds**. It covers
the native transcript suite, individual preview reset, normal/paused conversation
tail following, fixed subagent-panel resizing, initial artifact implementation,
approval Escape/edit handling, transient working indicators and native argument
editor bounds/copy/refitting. An earlier 22-test run had one fixed-panel tail
timeout; that test passed alone without source changes and passed in the final
run. No panel-specific workaround was introduced.

All five changed Python files compiled without caches, sixteen documentation
targets resolved, protected production/probe paths were unchanged, and
`git diff --check` passed.

The existing configured-model smoke utility also passed in a disposable
workspace: one-shot CLI returned `PHASE3_CLI_OK`; live MiraApp completed one file
read with its full retained tail and `PHASE3_NATIVE_OK`; cold reopening preserved
the result and completed a new turn with `RESTORED_NATIVE_OK`. Successful turns
collapsed automatically and left no waiting indicator. The provider was fast
enough that the delayed working bubble did not appear in this run; its lifecycle
is covered by the mounted regression tests. These are functional checks, not
restoration performance measurements.

## Limits

Manual desktop/terminal interaction was not performed; user-driven checks are
in [prompts.md](prompts.md#native-inline-transcript). Mounted tests verify actual
positions, native clicks/key input and retained content, not just disclosure
flags. The full repository suite and new performance benchmarks were not run
for this targeted presentation change.
