# Native inline transcript implementation and validation

Baseline: completed Phase 2C `d3484c5720aa980f65c9585e1662098d4da91259`.
Validated on 2026-11-29 with the shared Conda `mira` environment and pinned
Textual 8.2.8. The previous Phase 3 implementation was not restored or
cherry-picked. Validation preceded the commit; version and remote main were
unchanged during validation.

## Delivered presentation

- One compact, solid-border Activity summary per public outer turn identity,
  with the approved fill, category counts, status indicator and right-hand clock.
  Successful completion collapses history while retaining the final answer.
  Interrupted/cancelled work stays open; blocking requests and unresolved formal
  artifact controls cannot disappear behind automatic collapse.
- Native parent keylines group contiguous activity. Each native Collapsible
  opens its original detail at that chronological position. Intermediate and
  final assistant messages retain their original bubbles, Markdown and Copy
  actions. There is no selected-details panel below history.
- Thinking and tool output keep complete Rich text behind bounded previews.
  Thinking shows the latest ten wrapped rows while streaming, then the first
  ten after completion. Output also honors the configured character limit.
  Show full / Show less controls reveal retained content and restore the header
  after shrinking. Tool arguments reuse the bounded, read-only TextArea directly.
- The original animated yellow working bubble, delay/grace logic, clock and
  cleanup paths remain intact. It is transient, directly owned by ChatLog,
  never counted or persisted as activity. Compaction and system notices retain
  their own styling and chronological position without adding activity counts.
  Its worker now receives a native async callable rather than an eagerly created
  coroutine: immediate cancellation before the first worker step otherwise left
  an unawaited coroutine. A regression reproduced that warning before the change;
  delay, generation checks and actual waiting behavior are unchanged.
- Chat and Inspector share ChatLog, ActivityTurn, ActivityDetail, ToolBubble,
  TranscriptPreview and the original detail widgets. Inspection status and user
  boundaries adapt another data source to this same renderer. Workflow state/node
  views remain distinct Inspector capabilities; subagent anchors and docking,
  Plan/Goal controls, Rubric/correction widgets and tree navigation are reused.

## Native components and remaining custom logic

Textual owns Collapsible mouse/Enter handling, reactive collapsed state,
Contents visibility, composition, focus traversal, layout, scrolling, styles,
hover/focus feedback and keyline junctions. Space and Up/Down bindings delegate
to native disclosure/focus operations. Rich grids align clocks and ellipsize
previews; Rich wraps preview text. No border drawing, terminal-cell rendering,
virtualization or alternate renderer was added.

Small custom components remain necessary:

1. `activity.py` groups existing widget references, formats the multi-column
   title, collapses successful history while leaving the final answer/notices
   visible, and tracks presentation clocks. Native CollapsibleTitle accepts
   text rather than a Rich grid, so a narrow subclass supplies that title.
2. Native Collapsible normally calls `scroll_visible()` on the entire expanded
   widget. A detail can span hundreds of rows, so ActivityDetail redirects this
   call to its stable header. Preview shrinking returns focus to that header.
3. Closed contents compose on first expansion. Once opened, the same widgets
   remain mounted and native display changes hide them. This preserves argument
   selection, native tree controls, clipboard actions and widget identity.
4. `transcript_preview.py` centralizes bounded wrapping and full-content controls.
   Hidden contents defer formatting until native Show/Resize events reveal them.
   A content/width/view key avoids reprocessing unchanged historical text, and
   an expanded view leaves wrapping to the original native text rendering path.

The original flat argument-disclosure/output path is retained for unassigned
legacy entries. Inline tools omit the redundant nested argument disclosure and
status line; unused argument Collapsibles are not constructed in that mode.
Existing assistant viewport anchoring now locates its containing ChatLog through
ancestors because messages have a presentation parent. No widgets are detached
and remounted at tool completion or when changing selection.

## Ownership and compatibility

Only Textual production files change. Core, agents, terminal rendering, public
API contracts, native execution, persisted schemas and interaction identities
remain at Phase 2C. Source tool dictionaries and widgets retain the existing
observed payloads; execution remains authoritative in Core. Activity objects
contain presentation references/state only.
Native call IDs continue to correlate draft promotion, concurrent completions,
approval edits and recovery. No production import references `probe/`.

Historical entries without turn provenance remain flat in saved order. Public
inspection payloads have child identity and user boundaries, not parent turn
IDs; Inspector viewport keys remain local. No public API expansion was needed.
The current payloads do not contain historical outer-turn/inspection timing.
Completed history therefore says `Completed`; a newly observed live segment
explains its local elapsed clock in the summary tooltip. Exact historical totals
would require optional timing fields on the detached payloads; this change does
not fabricate them or alter storage.

The approved executable probe and frozen dependencies stay available locally and
uncommitted. They are UX references, excluded from production accounting. The
new code adapts the actual Phase 2C widgets rather than copying frozen modules.

## Performance

Median results from three samples on the same machine:

| Workload | Phase 2C | Native transcript | Change |
| --- | ---: | ---: | ---: |
| Restore 100 tools | 1,466.7 ms | 873.3 ms | 40% faster |
| Mounted descendants, 100 tools | 900 | 460 | 49% fewer |
| Streaming chunk, 100 tools | 66.6 ms | 48.6 ms | 27% faster |
| Restore 500 tools | 6,719.8 ms | 3,464.9 ms | 48% faster |
| Mounted descendants, 500 tools | 4,200 | 1,820 | 57% fewer |
| Streaming chunk, 500 tools | 217.4 ms | 85.5 ms | 61% faster |

The streaming values are medians of each sample's median chunk latency. The
native maximum-chunk medians were 223.8 ms and 627.0 ms respectively. This is
an improvement in these workloads, not a promise of smooth rendering at every
transcript size. Raw samples and source fingerprints are retained in
[baseline](artifacts/phase3-native/baseline-benchmark.json),
[production](artifacts/phase3-native/production-benchmark.json) and
[eager-detail](artifacts/phase3-native/eager-benchmark.json) results.

The same benchmark runs at 110 x 44, with three samples per workload. It replays
100 calls across ten turns and 500 across twenty, with 400-line thinking blocks
per turn and 350-line results per tool. It measures actual native registrations,
prune operations, mounted descendants and rendered chunk latency. Expansion,
collapse and explicit removal/remounting are measured separately. Timings include
Pilot's screen-idle synchronization; they are not frame-rate guarantees.
Phase 2C has no outer-summary or inline-detail counterpart, so those new
operations are reported separately rather than presented as direct speedups.

| Native operation | 100 tools | 500 tools | Registrations / removals |
| --- | ---: | ---: | --- |
| Expand summary | 89.9 ms | 508.0 ms | 0 / 0 |
| Collapse summary | 53.8 ms | 96.7 ms | 0 / 0 |
| First detail expansion | 75.1 ms | 150.4 ms | 7 / 0 |
| Collapse detail | 78.8 ms | 130.8 ms | 0 / 0 |
| Explicitly detach that detail | 40.6 ms | 93.6 ms | 0 / 7 |
| Remount that detail | 53.7 ms | 89.4 ms | 7 / 0 |

Summary expansion at 500 tools varied substantially between samples; the median
508 ms remains a visible large-history cost. Native hiding is not universally
faster than detachment in these samples. It does avoid registration churn and
preserves widget state; first expansion adds only that detail's seven nodes.
Restoration performed no prune operations, and streaming registered eleven new
nodes for the new user/turn/assistant presentation, with no removals.

`benchmark_transcript.py --eager-details` deliberately composes every hidden
detail to compare retention. An initial eager 500-tool run timed out in native
screen-idle synchronization. Investigation found expensive wrapping of hidden
previews, including children with zero width before layout. Deferring projection
until visible and sized fixed that bottleneck; the hidden-thinking regression
checks both live tail and completed head on first reveal.

After that fix, eager restoration completed in 2,123.4 ms / 1,200 widgets for
100 tools and 10,022.2 ms / 5,400 widgets for 500. Eager streaming medians were
67.4 ms and 233.4 ms. This benchmark-only configuration is not a production
option. The late eager sample overlapped a short screenshot export, so small
timing differences should not be overinterpreted. First-use composition avoids
its initial cost; previously opened details remain mounted, so opening every
detail can still grow the retained DOM. No virtualization is claimed.

Reproduce with `conda run -n mira python -m tests.manual.benchmark_transcript --out <path>`;
add `--eager-details` for the comparison. Baseline samples were
taken from an exact Phase 2C archive before production edits.

## Production code accounting

Production Python: **53,201 before, 53,813 after; +678 / -66, net +612 physical
lines**. There are no code relocations. The two new modules contribute 366
lines; the remainder adapts existing Textual code.

| Production file | Added | Removed |
| --- | ---: | ---: |
| `ui/textual/adapter.py` | 19 | 4 |
| `ui/textual/app.py` | 7 | 3 |
| `ui/textual/widgets/activity.py` | 280 | 0 |
| `ui/textual/widgets/chat_log.py` | 238 | 50 |
| `ui/textual/widgets/inspector.py` | 32 | 1 |
| `ui/textual/widgets/tool_bubble.py` | 16 | 8 |
| `ui/textual/widgets/transcript_preview.py` | 86 | 0 |

Separate from production Python: tests and manual Python utilities are
82,058 -> 82,898 (+843 / -3, net +840); production CSS is 2,300 -> 2,382
(+82 / -0); examples remain 1,649 lines. Documentation is 10,191 -> 10,630
(+446 / -7, net +439). Probe source and frozen UI copies are excluded.

Scope: tracked production Python plus the new production modules, excluding
`tests/`, `examples/`, `docs/` and `probe/`. Tests, manual verification scripts,
documentation and CSS are reported separately. No production code relocation
or wholesale frozen-module reuse is claimed.

## Verification results

Final full command: `conda run -n mira python -B -m unittest discover -s tests -t .`.
It ran **1,710 tests in 649.286 seconds: seven failures, ten errors, one skip**.
The eleven added transcript/waiting tests also passed together in a final
standalone run (14.850 seconds). There are no newly identified implementation
failures; the full repository suite remains non-clean for the issues below.

The untouched Phase 2C comparison checkout ran 1,699 tests in 615.785 seconds:
six failures, eleven errors and one skip. All six failures and ten of its errors
recurred. Its Settings scrollbar timeout did not recur in the final run.

| Result | Existing failure area |
| --- | --- |
| Failure | ACP HTTP permission expectation |
| Failure | Case-insensitive autocomplete filtering |
| Failure | Unset Main model settings message |
| Failure | Inspector header CSS assertion |
| Failure | Narrow ask-user button geometry |
| Failure | Git configuration dialog focus |
| Error | MCP close-panel / approval / reload fixture |
| Error | Middleware construction `setUpClass` |
| Error | Dynamic subagent model image capability |
| Six errors | Retired footer model-button selectors |
| Error | Policy-refresh fixture without a live session |

The seventh final failure is
`test_issues_screen_is_flat_collapsed_and_view_only`. The archived baseline passes
it from its clean temporary workspace, but both current and untouched Phase 2C
code show four issue rows from this workspace: the injected model issue plus
existing `concurrency`, `decision_brief` and `stream_capture` workflow startup
diagnostics. The assertion expects exactly one. Running untouched baseline code
against this same workspace reproduces the failure. No workflow/local user files
were removed to make the check pass. The prior Phase 2C report also records this
test's failure. This is a workspace-dependent baseline issue, not a new transcript
regression.

The native acceptance suite covers real mounted Chat/Inspector widgets via the
public adapter: durable turn grouping, legacy restoration, chronological
interleaving, parallel completions, full retained thinking/output, preparation
and error states, cancel/recover identity, approval controls/resume, active
artifact controls, waiting/reset/replay, viewport preservation, keyboard/mouse
navigation and rendered palette/glyph checks. Existing Textual regressions were
adapted only where they need to open lazy native workflow details or read
retained semantic content through its new presentation parent.

The configured-model smoke utility uses a disposable workspace, the current
checkout, real MiraApp startup, real public session execution and cold reopening.
It copies model preferences but never edits or copies `.env` or project sessions.
Rubric/tracing and Git setup are disabled only in that disposable workspace to
keep the smoke focused. It exercises one-shot CLI, a live Textual file read,
retained output, restoration, and another live turn after reopening.
The final run passed: CLI returned `PHASE3_CLI_OK`; live Textual observed nine
public transitions and one tool, retained all 102 read lines including
`LAST_LINE`, and returned `PHASE3_NATIVE_OK`; cold reopening preserved the result
and completed a new turn with `RESTORED_NATIVE_OK`. Both completed summaries
collapsed and no working indicator remained. Responses were fast enough that
the delayed waiting bubble did not appear in this provider run; the native
mounted tests cover that lifecycle separately. Only the library's existing
experimental v3-stream warning appeared; the waiting-coroutine warning did not
recur after the native callable fix.

Focused execution/public API/persistence/inspection checks ran 243 tests in
15.777 seconds: 242 passed, with the same pre-existing Inspector CSS assertion
failure as Phase 2C. The command covered `tests.test_public_api`,
`tests.test_runner`, `tests.test_sqlite_sessions`, `tests.test_subagent_inspection`,
`tests.test_rubric_inspection`, `tests.test_workflow_phase2` and
`tests.test_workflow_persistence`.

Final static checks compiled all twelve changed/new Python files, checked for
probe imports, verified protected production paths are unchanged, matched the
benchmark's source fingerprint, checked relative documentation targets, and
passed `git diff --check`. At validation time, local HEAD and remote main were
`d3484c5720aa980f65c9585e1662098d4da91259`; the index was empty.

## Visual evidence

Representative final exports were inspected against the approved probe:

- [Approved reference](artifacts/phase3-native/approved-reference.png).
- [Production expanded history](artifacts/phase3-native/production-expanded.png).
- [Production inline output](artifacts/phase3-native/production-inline.png).
- [Narrow production viewport](artifacts/phase3-native/production-narrow.png).
- [Production Inspector](artifacts/phase3-native/production-inspector.png).

The native keylines, teal filled/solid summary, category colors, aligned clocks,
inline details and original message bubbles match the reference's presentation
inside the existing production application layout. At narrow width, labels and
counts ellipsize without covering the clock; full arguments/output remain inside
the detail. Native tests inspect rendered strips as well as geometry, including
hover/focus and collapsed/expanded glyphs at 60, 110 and 150 columns. Additional
temporary exports covered waiting and successful collapse; only distinct
representative images are retained here.

Capture uses the actual production MiraApp and native compositor, not a mockup.
The supplied probe was executed separately and its actual frames compared.
`NO_COLOR` was unset in the export processes so palette checks inspect colors.
Headless Chrome rasterizes the exported SVGs; it does not implement the UI.

## Remaining limits

- Manual Windows desktop interaction was not performed. Corresponding prompts
  and expected results are in [prompts.md](prompts.md#native-inline-transcript).
- Configured-provider smoke covers an ordinary read and restored conversation.
  Provider-backed approvals, formal artifacts, Rubric, subagents and Workflows
  are not claimed as live-model smoke coverage; their mounted UI/native runtime
  regression coverage is reported with the tests.
- Native screen-idle timings vary with machine load. Narrow count/argument
  previews ellipsize; full details remain available. The approved minor summary
  background spill is retained.
- The full repository suite has the existing failures/errors listed above;
  it is not a clean pass.
