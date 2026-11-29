# History timestamps and slash-command discoverability

Baseline: `0982bc9ac8733a90c6db7b79296d0f34689d8062`.
Implementation and checks performed on 2026-11-30 in the shared Conda `mira`
environment. Validation was completed before committing these changes.

## Complete command stocktake

The [user command reference](../../docs/advanced.md#slash-commands-and-frontend-availability)
lists all 38 native Textual command tokens, including the `/quit` alias, and
describes every operation and argument form. This inventory was checked against
both `MiraApp.submit_prompt` and `commands.dispatcher.handle_command`, including
the destructive-history set handled directly by the app.

| Category | Complete native inventory |
| --- | --- |
| General | `/help`, `/mira`, `/session`, `/exit`, `/quit` |
| Inspection | `/context-report`, `/runtime`, `/tools`, `/memories`, `/skills`, `/subagents`, `/issues`, `/prompts`, `/mcp` |
| Workflow and modes | `/workflows`, `/plan [prompt]`, `/plan-show`, `/plan-resume`, `/plan-clear`, `/goal <prompt>`, `/goal-show`, `/goal-resume`, `/goal-clear`, `/act` |
| Configuration | `/settings`, `/models`, `/reload`, `/reload-runtime` |
| Chat, recovery and cleanup | `/continue`, `/compact`, `/new-chat`, `/clear`, `/clear-chat`, `/clear-all-chats`, `/clear-uploads`, `/clear-all-uploads`, `/clear-errors`, `/clear-prompts` |

The four registered command families are `/prompt__<path-components>`,
`/mcp__<server>__<prompt>`, `/skill__<qualified-name> [request]` and
`/workflow__<name> name=value ...`. Exact discovered names and arguments come
from `MiraApplication.commands()` rather than an additional frontend registry.
Required-only prompts use positional arguments; prompts with any optional
argument use named arguments for every supplied value. Workflow arguments use
their existing typed name/value contract.

## Discrepancies and corrections

- `/continue` was executable in the app but absent from native help/completion.
  Both now describe explicit recovery and possible repeated side effects.
- `/quit` was an executable alias but absent from help/completion. It is now
  listed alongside `/exit`, with its alias relationship explicit.
- Help listed native commands only, while completion also listed registered
  prompts, skills and Workflows. The existing grouped Commands table now includes
  detached public catalog entries in three additional functional sections.
- Prompt usage displayed positional-looking placeholders even when optional
  arguments require named values. The existing `PromptSpec.usage` now shows the
  actual syntax; help, completion, `/prompts` and argument errors consume that
  same usage. The duplicate `/prompts` argument formatter was removed.
- Skill usage omitted its supported free-form `[request]`. The public command
  metadata now includes it; completion still inserts only the exact command.
  Workflow descriptions likewise come from that catalog rather than a separate
  autocomplete literal.
- Incomplete-operation errors and restoration warnings did not identify the
  command. They now instruct users to resolve the underlying issue, review side
  effects and type `/continue`. The Core error explicitly identifies Textual,
  since other frontends do not parse that command.
- The developer full-frontend example's startup hint omitted its two recovery
  conveniences. The hint now names `/resume-pending` and `/continue-incomplete`.
- No obsolete entry was found in the existing native help registry. `/model`,
  `/config` and `/plans` are unsupported, not aliases, and remain unadvertised.
  The two executable `/workflow-demo` variants are internal fixtures and remain
  intentionally hidden.

## Preventing drift and preserving boundaries

The existing `COMMAND_HELP_SECTIONS` remains the single native discovery source;
no replacement registry or dispatch framework was introduced. Both help and
completion consume it, including alias entries and argument syntax. A regression
extracts actual command tokens from both dispatch paths and checks that discovery
contains exactly the user-facing set, accounting explicitly for internal demos.

Dynamic help and completion consume the same detached public catalog. Metadata
remains owned by the existing prompt/skill/Workflow implementations. Help reads
already discovered metadata without contacting MCP servers; `/prompts` retains
its existing lazy discovery behavior. Public schemas and execution semantics
are unchanged. No private Core data or native resolver/factory is exposed.

History uses one creation-time display helper in normal and rename states.
Invalid/missing legacy creation timestamps fall back to `updated_at`, and local
timezone formatting is unchanged. The sorting helper still uses updates and
pinned precedence. Session IDs, timestamps on disk, storage schemas, title
precedence and preview wrapping are unchanged.

## Frontend differences

- Textual is the interactive native slash-command frontend. CLI `--help` lists
  launch/task flags; `-p` and `-f` accept task text, not Textual commands.
- One-shot local/MCP prompt expansion remains supported. One-shot explicit skill
  pinning and Workflow slash launching remain existing availability limitations;
  this audit does not add execution paths or pretend those commands work there.
- ACP stdio/HTTP have text prompts and protocol mode/configuration operations,
  not Textual help/completion or native slash parsing. No ACP behavior changed.
- The full Python API example intentionally has its own small convenience loop,
  listed in the user reference. Its names are not added to Textual discovery.
  Other API consumers select their own UI and explicitly invoke public methods.

## Production Python accounting

Tracked production Python excludes `tests/`, `examples/`, `docs/` and all of
`probe/`, including frozen historical dependencies. Physical lines are
**53,822 before -> 53,853 after; +59 additions / -28 removals, net +31**.
There are no relocations or new production modules. Tests, documentation and
the one-line example hint are separate from these totals. No styles, transcript
widgets, execution/checkpoint logic, persisted schemas, dependencies or version
were changed; only the relevant metadata, error wording and History display
paths changed. No restoration performance work, caching or diagnostic probe
was introduced.

## Verification

The final relevant regression run executed **237 tests in 180.079 seconds**:
236 passed, with only the pre-existing autocomplete failure described below.
Coverage included Plan/Act and conversation handoff dispatch, one-shot CLI
inputs, public API and operation isolation, SQLite cold recovery, skills,
Workflow discovery/UI, prompt argument parsing, native inline transcripts,
History sorting/pinning/rename geometry, help rendering and autocomplete
interaction. The nine new command-inventory, frontend-availability, History and
explicit-recovery tests also passed together in a final focused run.

An earlier broad run exposed a History test still asserting the old update date;
its expectation now reflects creation time. That run also hit two lazy-preview
readiness errors in the existing preview-reset test. The preview test passed in
isolation and in the final broad run without changing any transcript production
code. This timing observation is retained rather than claiming that no earlier
run failed.

The existing configured-model smoke utility passed using a disposable workspace:
one-shot CLI returned `PHASE3_CLI_OK`; live MiraApp performed one read, retained
its full tail and returned `PHASE3_NATIVE_OK`; cold reopening retained that
output and completed another live turn with `RESTORED_NATIVE_OK`. The live run
observed the original transient waiting bubble and left no orphan indicator.
These were functional smoke checks, not restoration performance measurements.

All 15 changed/new Python files compiled without caches, 236 relative
documentation targets resolved, protected production/probe paths were unchanged,
and `git diff --check` passed. The full repository suite was not rerun; the
relevant regression run and its known failure are reported here without implying
a clean full-suite result.

The existing autocomplete test
`test_file_filtering_is_case_insensitive_alphabetical_and_capped` fails because
it expects five entries while the current implementation returns all thirteen.
The same failure was reproduced from an untouched archive of the exact baseline;
file filtering is outside this change.

CLI `python -m cli.main --help` was checked with UTF-8 process output and Conda
`--no-capture-output`. Conda's default captured-output relay initially failed
with its Windows code-page encoding error; no CLI code change was needed.

Manual desktop interaction was not performed. User-driven checks are in
[prompts.md](prompts.md#history-creation-time-and-command-discovery). No claim is
made that every configured provider or ACP client was manually exercised.
