# MIRA Architecture Decisions

This is MIRA's living explanation of how the system works and why its main
boundaries exist. For commands and configuration examples, see the
[advanced guide](docs/advanced.md). The source code remains authoritative when
behavior changes; update this document when a change alters a decision.

## Table of Contents

- [Architecture overview](#architecture-overview)
  - [Project shape and package ownership](#project-shape-and-package-ownership)
  - [Startup and Git protection](#startup-and-git-protection)
- [Application, Core, and frontend boundaries](#application-core-and-frontend-boundaries)
  - [Headless application and public API](#headless-application-and-public-api)
  - [ACP protocol adapter](#acp-protocol-adapter)
- [Configuration and project resources](#configuration-and-project-resources)
  - [Models, settings, and reloads](#models-settings-and-reloads)
  - [Resource discovery and replacement](#resource-discovery-and-replacement)
- [Agents, models, and runtime](#agents-models-and-runtime)
  - [DeepAgents and LangGraph ownership](#deepagents-and-langgraph-ownership)
  - [Repeated tool call protection](#repeated-tool-call-protection)
  - [Model correction and control-tool recovery](#model-correction-and-control-tool-recovery)
- [Tools, permissions, and execution](#tools-permissions-and-execution)
  - [Execute backend and environment](#execute-backend-and-environment)
  - [Tool approval and human review](#tool-approval-and-human-review)
- [Plan and Goal architecture](#plan-and-goal-architecture)
  - [Read-only Plan conversation](#read-only-plan-conversation)
  - [Plan construction and review boundary](#plan-construction-and-review-boundary)
  - [Goal construction and criteria](#goal-construction-and-criteria)
  - [Formal artifact review and execution](#formal-artifact-review-and-execution)
  - [Rubric verification and streaming](#rubric-verification-and-streaming)
- [Live steering](#live-steering)
- [Sessions and persistence](#sessions-and-persistence)
  - [Session files and graph checkpoints](#session-files-and-graph-checkpoints)
  - [Durable transcript and subagent history](#durable-transcript-and-subagent-history)
- [Conversation handoff](#conversation-handoff)
  - [Why Act and Plan have separate conversations](#why-act-and-plan-have-separate-conversations)
  - [What a handoff copies](#what-a-handoff-copies)
  - [Transient mode guidance](#transient-mode-guidance)
  - [When transfer is allowed](#when-transfer-is-allowed)
- [Context management and compaction](#context-management-and-compaction)
  - [DeepAgents summarization and archives](#deepagents-summarization-and-archives)
  - [Context limits and observed pressure](#context-limits-and-observed-pressure)
- [Workflows and subagents](#workflows-and-subagents)
  - [Dynamic eval subagents](#dynamic-eval-subagents)
  - [Workflow execution and durable history](#workflow-execution-and-durable-history)
- [MCP integration](#mcp-integration)
  - [Server lifecycle and capabilities](#server-lifecycle-and-capabilities)
  - [MCP-hosted skills](#mcp-hosted-skills)
  - [MCP skill checkpoint refresh](#mcp-skill-checkpoint-refresh)
  - [Authentication, configuration, and elicitation](#authentication-configuration-and-elicitation)
- [Tracing and diagnostics](#tracing-and-diagnostics)
  - [Error reports and the diagnostic sidecar](#error-reports-and-the-diagnostic-sidecar)
  - [OTLP trace export](#otlp-trace-export)
- [UI architecture](#ui-architecture)
  - [Textual and one-shot presentation](#textual-and-one-shot-presentation)
  - [Tool and interrupt lifecycle](#tool-and-interrupt-lifecycle)
  - [Status, commands, and inspection](#status-commands-and-inspection)
  - [Live subagent panel](#live-subagent-panel)
  - [Windows input and rendering](#windows-input-and-rendering)

## Architecture overview

MIRA keeps its own application and presentation code small while letting DeepAgents and LangGraph run the agent graphs. The package layout shows who owns each responsibility.

### Project shape and package ownership

**Decision:** MIRA stays small, direct, and educational.

**Why:** The project is meant to be readable by people learning how a coding
agent is assembled. Small modules and plain control flow are preferred over
clever abstractions.

**Where to check:** [AGENTS.md](AGENTS.md), [cli/](cli/), [agent/factory.py](agent/factory.py),
[core/execution/runner.py](core/execution/runner.py), [ui/textual/app.py](ui/textual/app.py).

**Update this when:** A new abstraction, framework layer, or package boundary
changes how a reader should trace the system.

### Repository ownership

**Decision:** The source tree expresses ownership directly: [agent/](agent/) contains
DeepAgents-native machinery; [core/application/](core/application/) contains the headless MIRA
application; [core/execution/](core/execution/) interprets native turns; [core/interface/](core/interface/) is the
internal Core Interface; [mira/](mira/) is the supported MIRA API facade; [session/](session/)
persists durable state; [ui/textual/](ui/textual/) and [ui/terminal/](ui/terminal/) are MIRA-owned
consumers; [protocols/](protocols/) is reserved for external interoperability; and
[tracing/](tracing/) remains an independent concern. The former miscellaneous `runtime/`
package does not exist.

**Why:** Directory ownership should be understandable to a person or a simple
documentation generator without requiring a registry or reverse-engineering
class names. [core/](core/) is an organizational namespace, not a replacement agent
framework: native DeepAgents, LangChain, and LangGraph objects remain native.

**Where to check:** Package `README.md` files, [core/](core/), [ui/](ui/), [protocols/](protocols/),
[pyproject.toml](pyproject.toml), and [tests/core/interface/test_contract.py](tests/core/interface/test_contract.py).

**Update this when:** A responsibility crosses package ownership or a new
owned interface or external protocol adapter is introduced.

### Startup and Git protection

**Decision:** Startup builds runtime state in one path: CLI command, config,
headless `MiraApplication`, and headless `MiraSession`, followed by a Textual
or one-shot frontend adapter.

**Why:** A single startup shape keeps TUI and one-shot mode consistent. Git is
diagnostic rather than a startup gate, so a missing repository never prevents
MIRA from starting or running a one-shot prompt.

**Git protection behavior:** The setting is tri-state: enabled, declined, or
undecided. An undecided workspace outside a Git worktree receives a startup
Issue while startup continues. Settings offers Configure; accepting runs
`git init <workspace>` and persists enabled only after success, while declining
persists disabled. Worktree detection and initialization live in
[core/workspace.py](core/workspace.py); the initializer only creates the repository and does not
stage files or create an initial commit.

**Where to check:** [cli/main.py](cli/main.py), [cli/commands.py](cli/commands.py), [core/workspace.py](core/workspace.py),
[core/application/app.py](core/application/app.py), [core/application/session.py](core/application/session.py), [config/loader.py](config/loader.py), [config/metadata.py](config/metadata.py).

**Update this when:** Startup order changes, a new runtime mode is added, or Git
protection again becomes more than a non-blocking diagnostic and Settings action.

## Application, Core, and frontend boundaries

A frontend talks to a headless MIRA session through one event and interaction contract. It does not own agent state or graph execution.

### Headless application and public API

**Decision:** MIRA's application lifecycle and complete turn orchestration are
headless. `MiraApplication` owns shared resources, MCP, and shutdown; each
`MiraSession` owns its Act/Plan agents, SQLite checkpointer, and durable projection and
offers prompt, cancellation, mode, snapshot, and close operations. The Core
Interface under [core/interface/](core/interface/) implements ordered event emission plus
blocking interaction requests. The thin `mira` and `mira.api` facades expose
those exact classes and types as the one supported MIRA API. Textual and
one-shot terminal output use that surface for normal turns. Textual uses supported application/session operations for runtime reconstruction,
settings, history, recovery, workflows, uploads, diagnostics and compaction too.
Preferences are detached data edited through `mira.settings`; Core applies them
and prepares native pairs before installation. One reconstruction path serves
startup, reload, preference changes and completed always-allow policy changes.
Provider context metadata refresh also belongs to Core and rebuilds only when
the context window changes.

Outer interactions use opaque IDs distinct from completed-turn counts and
native model-message IDs. The ID is saved in the session's semantic checkpoint
before graph execution; checkpoint recovery retains it. Persisted display
events retain that ID and available native provenance, while live events link
to the existing durable event and tool origin IDs. Historical events without
provenance remain unassigned. Model phases and user bubbles are not turn
boundaries. Per-tool cancellation/interruption events carry persisted timing.

Snapshots detach nested payloads without a second immutable type hierarchy.
Their full transcript copying is reserved for consumer snapshot requests, not
streaming or telemetry ticks. Textual startup explicitly selects its adapter;
the shared renderer projection retains the complete typed event for callbacks
that accept it, and Textual retains provenance on existing message/tool widgets.
Foreground guards remain around requests, including Workflow requests.

Each session now owns its existing `LiveInspectionStore`. Capture consumers
receive it explicitly; renderer traversal and hidden frontend capabilities are
removed. `PersistentSubagentRuns` still projects child observations into the
existing durable `runs[]` schema because live streams and historical records
have different lifetimes. Native namespace correlation remains necessary for
parallel and out-of-order child streams. Established origin IDs are cached
rather than repeatedly scanning the transcript for each delta.

The public `inspection(id)` query returns one detached live or historical
transcript, and `inspections(origin_event_id=...)` returns detached run metadata
without event contents. Incremental updates use the existing `RuntimeEvent`
channel with kind `inspection`; Textual consumes these directly once. There
is no public mutable store, extra persistence layer, or snapshot-wide copy of
inspections. Closing a session releases live contents; recovery restores saved
inspection identities. Core Workflow execution constructs and closes inspection capture and typed
workflow-history projection with the session. Its history observer forwards
observations once, keeps the existing durable workflow event shape and resolves
the canonical event by index after storage normalization. Transcript clearing
uses the public session operation and clears native threads and inspections
together. Runtime recovery state is projected as `pending` without exposing
graphs or native resume descriptors.

The [frontend walkthrough](docs/frontend-architecture.md) explains current
ownership and capability coverage; the [API guide](docs/frontend-api.md)
teaches a complete minimal integration before the detailed contracts.


**Why:** A frontend should render state and collect choices without owning
agent execution, HITL resume, Plan/Goal phases, compaction, persistence, usage,
or resource lifecycle. Contract events retain native LangChain content blocks,
structured tool arguments, message/tool identifiers, namespaces, and graph
provenance. Interaction requests carry native LangGraph interrupts and return
native decisions; MIRA does not translate them into a second execution model.
MIRA-only Goal, Plan, Rubric, session, and MCP lifecycle data are explicit
contract values and snapshots remain read-only projections of authoritative
session/runtime state. A MIRA session id is not a generic graph thread id;
planning continues to use its deliberately separate thread identity.

**Dependency rule:** [agent/](agent/), [core/](core/), and [session/](session/) never import [ui/](ui/);
[core/](core/) never imports [protocols/](protocols/). The Core Interface under [core/interface/](core/interface/)
imports no consumer framework. `mira.api` re-exports selected Interface types
without copying or wrapping them. UI, protocol, and external consumers depend
on `mira.api`; Core implementation modules continue to use the Interface
directly to avoid an inward dependency on their public facade. Future
consumers must not change event or interaction semantics merely to fit a
transport.

**Where to check:** [core/application/app.py](core/application/app.py), [core/application/session.py](core/application/session.py),
[core/execution/turns.py](core/execution/turns.py), [core/interface/](core/interface/), [mira/api.py](mira/api.py),
[session/recorder.py](session/recorder.py), [ui/shared/adapter.py](ui/shared/adapter.py), [ui/textual/app.py](ui/textual/app.py), and
[cli/commands.py](cli/commands.py).

**Update this when:** Core lifecycle ownership changes, a new frontend-facing
event or interaction family is added, or a frontend needs data not represented
by the snapshot or native event projections.

### ACP protocol adapter

**Decision:** MIRA's optional stdio and experimental Streamable HTTP ACP
integrations implement the public `agent-client-protocol` Agent interface
directly. ACP lifecycle calls terminate at `MiraApplication` and `MiraSession`;
the adapter never treats the internal DeepAgents/LangGraph graph as its protocol
surface. Stdio remains the default. HTTP is an optional localhost-only bootstrap
over the SDK's public ASGI adapter and creates one MIRA agent per connection.

**Why:** MIRA must remain the single owner of normalized workspaces, shared
application resources, durable sessions and transcript replay, modes,
cancellation, permissions, MCP trust, and formal Goal/Plan state. Keeping ACP
on the public frontend/application boundary preserves those semantics for every
consumer.

The public ACP 0.12.1 HTTP API has no per-connection agent teardown callback,
so the HTTP bootstrap owns all created agents until deterministic server
shutdown. It does not inspect the SDK connection registry. The same SDK version
can load and replay durable sessions on a new HTTP connection but does not make
the loaded session routable for later session-scoped HTTP requests. MIRA exposes
that limitation rather than adding private transport integration.

The adapter uses ordered frontend queues so streamed messages, reasoning, tool
lifecycle updates, and formal artifacts are flushed before dependent review
requests. Stable permission buttons provide all blocking interaction. The
`Reply in chat`/`Revise in chat` paths raise an adapter control cancellation to
end the current turn without resuming a graph with fabricated text. Formal
MIRA Goals and Plans render as ordinary agent-message content after their
finalizer tool is completed and flushed, giving clients an explicit non-message
boundary instead of relying on optional message-id presentation. AskUser
questions stay on their permission surface rather than becoming adjacent
agent-message content. Only the DeepAgents `write_todos` tool maps to an ACP
plan update.

## Configuration and project resources

Workspace configuration chooses models and policies; project resources contribute memories, tools, skills, subagents, and prompts to the agents built from those settings.

### Models, settings, and reloads

**Decision:** Ordered model profiles live in `.mira/models.yml`; assignments and
the usable context cap live in `.mira/settings.yml`. Profiles contain only
AnyLLM construction fields and are constructed directly as
`ChatAnyLLM(**profile_data)`. Main, Rubric, Summarization, and raw-subagent
overrides share one assignment resolver. Null secondary assignments inherit
Main; missing explicit assignments never fall back. Environment variables are
secret/value inputs only. Generic configuration interpolation resolves `${NAME}`
recursively and rejects alternate, escaped, malformed, or unresolved forms.
The shared model-import boundary defaults `DEFER_PYDANTIC_BUILD=false` without
overwriting an explicit environment value so streamed OpenAI-compatible model
objects remain serializable by LangSmith.

### Launch options and reload behavior

Immutable launch options are process-local and overlay freshly loaded values to
form the effective runtime configuration. `/reload` reloads environment and
workspace configuration, then reapplies the same launch options. Launch options
are never recovered from the previous effective config or persisted in settings
or sessions. `--direct` is currently the only launch option in this layer;
trace-window state remains separate.

### Runtime inspection and model rebuilds

The active runtime state is derived from effective configuration: model
metadata, model identity, action/planning agents, normalized resource
projections, and a sanitized runtime snapshot. Focused read-only commands expose
one section at a time without loading configuration, constructing a model, or
checking connectivity: `/runtime`, `/tools`, `/memories`, `/skills`, and
`/subagents`. Launch-scoped flags are displayed as rows in the Runtime table so
their process scope remains visible beside the effective connection state.
Startup discovers settings, profiles, MCP, prompts, memories, skills, tools,
and subagents before requiring Main. `/reload` repeats configuration and
non-MCP project-resource discovery while preserving the live MCP manager;
`/reload-runtime` also reloads MCP before rebuilding agents. Expected configuration
failures retain a usable TUI and local commands; model readiness is enforced at
construction and execution boundaries. Endpoint display is allowlisted and strips URL
credentials, query strings, and fragments; API keys and arbitrary config values
never enter the snapshot or inspection output.
LM Studio retains its metadata probe when a profile declares `lmstudio`; MIRA
does not remap that provider or use an alternate registry-profile constructor.
Models-tab changes rebuild the Act/Plan pair from the already loaded registry
and current MCP manager. Main and context-cap changes also refresh model
metadata and visible identity; secondary assignments and subagent controls
reuse the active metadata. These settings never restart MCP servers. Explicit
`/reload` remains the boundary for rereading environment and workspace
configuration without disturbing MCP connections. `/reload-runtime` is the
explicit boundary for also restarting MCP runtimes.

**Why:** Named profiles make provider configuration ordered, inspectable, and
reusable without duplicating secrets. Keeping null inheritance makes Main
changes propagate without rewriting dependent settings.

A missing `.mira/settings.yml` uses defaults in memory. Unknown fixed keys and
invalid shapes become STARTUP Issues; valid omitted known fields retain current
defaults. Secrets are absent from persisted settings, model fingerprints, and
Issue details.

**Where to check:** [config/loader.py](config/loader.py), [config/runtime.py](config/runtime.py), [config/llm.py](config/llm.py),
[agent/llm.py](agent/llm.py), [config/settings.py](config/settings.py), [cli/commands.py](cli/commands.py), [ui/textual/app.py](ui/textual/app.py),
[ui/textual/runtime_report.py](ui/textual/runtime_report.py), [agent/subagents/compilation.py](agent/subagents/compilation.py),
[ui/textual/widgets/settings_panel.py](ui/textual/widgets/settings_panel.py).

**Update this when:** A value moves between reloadable and launch-scoped
configuration, model profile fields change, or `/settings` changes ownership.

### Resource discovery and replacement

**Decision:** MIRA loads bundled defaults first, then project `.mira/` resources.
Bundled defaults stay minimal: default memories plus MIRA's built-in project
tools. Project resources replace defaults by memory filename, skill name,
subagent name, or tool name, except for the protected `validate_skill` checker
described under [Runtime policies and built-in tools](#runtime-policies-and-built-in-tools).

**Why:** Defaults make MIRA useful immediately without prescribing a skill or
subagent style. Project resources let a workspace customize behavior without
editing package files. Name-based replacement makes overrides explicit and easy
to inspect.

**How it works at a high level:**

- Defaults live under [agent/resources/defaults/](agent/resources/defaults/) and are mounted read-only at
  `/mira-defaults/...`; default memories, skills, and built-in tools are shipped
  there.
- Project resources live under the workspace's `.mira/` folder and are mounted
  at `/.mira/...`.
- A fresh project creates empty active `memories/`, `skills/`, `subagents/`,
  `tools/`, and `prompts/` directories. Teaching material lives only under
  `.mira/examples/`, which none of the project resource loaders scan. This
  keeps an example `AGENTS.md` from replacing MIRA's bundled default.
- `build_resources()` loads memories, skills, subagents, and tools, then passes
  the final lists to `create_deep_agent(...)`.
- Metadata keeps `source` and `replaces` fields so `/tools`, `/memories`,
  `/skills`, `/subagents`, and `/settings` can show what happened. Tool
  projections also retain their MIRA-or-Project runtime boundary and the
  concrete Python environment used for execution.

### Replacement and bootstrap rules

**Overwrite rules:**

- Bootstrap distinguishes project-owned configuration from MIRA-owned
  guidance. `models.yml`, `tracing.yml`, `mcp/mcp.json`, and active resource
  files are created only when missing. `.mira/README.md`, `.mira/.env.example`,
  `mcp/schema.json`, and `.mira/examples/` are inert documentation for the
  installed MIRA version and refresh when shipped content changes. Repository
  examples are packaged into the wheel as the source for those local copies.
- Memories load from `*.md` and replace by filename. For example, a project
  `.mira/memories/AGENTS.md` replaces the bundled `AGENTS.md`, and a project
  `.mira/memories/software-development.md` replaces the bundled software
  development guide; extra Markdown files are added as additional memories.
- DeepAgents parses and merges skill metadata from bundled and project folders
  containing `SKILL.md`. MIRA projects the effective metadata into `/skills`
  and autocomplete. Project skills win when names match. A `/skill__<name>`
  command passes its trailing text as the user request and names the skill in
  DeepAgents' `pinned_skills` state; DeepAgents loads and injects the body once.
  A rebuilt agent refreshes cached skill metadata on each conversation's first
  turn, including conversations restored from checkpoints.
- Project tools named by a skill's `metadata.include_tools` use DeepAgents'
  deferred disclosure. Their settings, execution permissions, and HITL policy
  still apply.
- Subagents load from Python files exporting `SUBAGENTS = [...]` in file/list
  order. `general-purpose` is always first and enabled; newly discovered raw,
  compiled, and async definitions default disabled. A single project definition
  may replace a single bundled definition. Ambiguous same-tier names are
  excluded and reported. MIRA applies raw model overrides to shallow copies and
  never mutates or serializes user source objects.
- Tools load from module-level LangChain `@tool` objects, optional `TOOLS`, and
  optional `get_tools(project_backend)`. Duplicate tool names inside one file
  keep the first tool. Across layers, project tools replace defaults by tool
  name. A project tool can also replace a known DeepAgents built-in tool name,
  which is shown as `replaces: built-in` when no MIRA default tool already
  occupied that name.
- Default tool-file failures remain fatal because they indicate a broken MIRA
  installation. Project tool files are attempted independently and failures
  are retained as structured `ToolLoadFailure` values. Only tools from files
  that finish loading enter merge, settings, approval, schema, or agent paths;
  a failed file never creates a disabled placeholder. `/reload` retries all
  files, and one-shot mode prints one grouped warning while continuing with the
  successful subset. The TUI shows one grouped startup warning and keeps
  unresolved failures behind its persistent Issues entry point. Tool failures
  become generic TOOL Issues with either `@project_tool` guidance or an exact
  quoted interpreter install command; MIRA never installs from the Issues UI.

### Project tool execution and failures

- Standard LangChain `@tool` runs in MIRA's interpreter. The dependency-free
  `mira_tool_api.project_tool` decorator is an explicit alternative: it leaves
  the original callable unchanged and adds versioned metadata. The loader
  derives its LangChain schema from the original signature and registers a
  `StructuredTool` proxy under the public name. Imported marked functions are
  ignored, and project-only imports must stay inside the marked function
  because discovery still imports the containing file in MIRA.
- Enabled workspace tools run behind a project-name-scoped error middleware in
  coordinator and MIRA-compiled raw subagents. Ordinary `Exception` values
  become native `ToolMessage(status="error")` results with the original call
  id so the model can recover without leaving a dangling call. Graph control
  flow, cancellation, process-level exceptions, bundled/MCP tools, and
  user-owned compiled or remote subagents keep their native behavior.
- A project proxy launches one standard-library child runner per call using the
  existing Execute Environment selection. It exchanges JSON through the child
  process's stdin and stdout, redirects project-tool prints to stderr so they
  cannot corrupt the response, and uses Conda's no-capture mode so stdin reaches
  Conda-hosted runners. The runner uses the workspace as cwd and import root and
  loads the exact standalone [mira_tool_api.py](mira_tool_api.py) bridge file as `mira_tool_api`
  before importing the source. This exposes neither MIRA's site-packages nor a
  second environment setting. JSON-compatible results are preserved; other
  values fall back to `repr`, and child exceptions become normal project-runtime
  tool errors. Before crossing the child boundary, conventional structured path
  arguments (`path`, `*_path`, `paths`, and `*_paths`) reuse the project
  backend's virtual-path resolver so `/file` refers to the workspace rather
  than the host filesystem root.
- A normal `@tool` that delays a missing import until its function body loads
  remains outside startup repair; invocation returns the import failure through
  the model-visible workspace tool-error path.
- Disabled project tools stay in metadata for the settings UI but are not
  exposed to the agent.

**Where to check:** [mira_tool_api.py](mira_tool_api.py), [agent/tools/discovery.py](agent/tools/discovery.py),
[agent/tools/failures.py](agent/tools/failures.py), [agent/tools/project.py](agent/tools/project.py),
[agent/tools/project_runner.py](agent/tools/project_runner.py), [agent/resources/defaults/](agent/resources/defaults/),
[agent/resources/project_setup.py](agent/resources/project_setup.py), [agent/resources/project_kit/](agent/resources/project_kit/),
[tests/test_resources.py](tests/test_resources.py), [tests/test_project_tools.py](tests/test_project_tools.py).

**Update this when:** Resource locations, overwrite rules, display metadata, or
supported export shapes change.

## Agents, models, and runtime

The agent factory assembles native DeepAgents components. MIRA adds narrow middleware for its formal controls, presentation, and confirmed integration edges.

### DeepAgents and LangGraph ownership

**Decision:** MIRA uses DeepAgents and LangGraph native behavior for agent
construction, tool calls, subagents, HITL resume, backend routing, permissions,
and runtime context compaction.

**Why:** MIRA should show how the underlying agent stack works instead of
reimplementing it. Local workarounds are kept narrow and tested when a real
library or provider edge case is confirmed.

**Where to check:** [agent/factory.py](agent/factory.py), [agent/middleware/compaction.py](agent/middleware/compaction.py),
[agent/middleware/context_overflow.py](agent/middleware/context_overflow.py), [core/execution/runner.py](core/execution/runner.py), [session/checkpoint.py](session/checkpoint.py).

**Update this when:** MIRA takes ownership of behavior that DeepAgents or
LangGraph used to handle, or when a workaround becomes part of the normal path.

### Runtime policies and built-in tools

The bundled `pytest` tool belongs to Testing. It uses the configured project
Python interpreter and argument-list execution independently of the shell
backend. Its default approval applies even when shell execution is disabled
because pytest imports workspace code. Direct arguments limit accidental
shell operations but provide no isolation. The Windows project backend
rechecks a transient extended-path containment mismatch once before file I/O.
Both checks use the native resolver and persistent mismatches fail closed.

General Settings and Access share the hierarchy in
[ui/shared/tool_groups.py](ui/shared/tool_groups.py): Core Tools keeps Read-only before
Actions using existing policy definitions (`grep` and `eval` remain Core).
Additional Tools lists explicitly configurable features. A bundled tool
module declares `TOOL_GROUP = "Feature name"`; discovery carries this metadata
through resource display items, including disabled tools and project overrides.
Settings and Access flatten these groups into one alphabetical list. Internal
Plan/Goal tools have no group declaration and stay out of these settings.

Settings presents a flat sequence of Core Read-only, Core Actions, and Additional
Tools with individual toggles. The shared footer resets only the active
tab after one confirmation. `reset_tab_settings()` in
[config/settings.py](config/settings.py) restores owned fields from canonical
defaults and removes dynamic policy overrides to use existing default behavior;
Enable/Allow and Access remain separate owners. Models may reset Main to unset,
using the ordinary unavailable-agent path without selecting a fallback profile.

Reset submits one settings application and refreshes controls without firing
change callbacks. MCP reset uses `MCPManager.reset_policy()` as one lifecycle
batch: clear session trust, stop connections, and leave enabled servers awaiting
normal approval. It neither reconnects nor saves approval during a successful
reset. A failed rebuild reconnects only previously running, approved servers and
restores prior session grants; the old agent registration is then rebuilt against
the reopened clients. Server definitions stay untouched. Atomic file
replacement and the existing settings rollback retain previous settings on
save/rebuild failure. Tracing-only resets request a manual runtime reload;
combined General resets also rebuild changed tool policies immediately.

`validate_skill` intentionally bypasses ordinary project override resolution.
[agent/resources/builder.py](agent/resources/builder.py) removes every discovered
tool and metadata item with that name, then registers the trusted implementation
and its Skill Validation metadata from
[agent/tools/skill_validation.py](agent/tools/skill_validation.py). Arbitrary
project code must not inherit the validator's intrinsic read-only approval or
its permitted Plan, PTC, and Rubric access. The validator only reads skill files
through the combined backend and reports validation results; it does not execute
or edit skills. Group metadata changes its presentation without changing these
privileges. The override and safe-access regression lives in
[tests/test_skill_validation.py](tests/test_skill_validation.py).

**Decision:** MIRA pins DeepAgents 0.7.56, LangChain 1.7.1, and
`langchain-quickjs` 0.4.3. LangGraph stays below 1.4 until the runner and
workflows migrate off the deprecated v3 event stream.
MIRA supplies capabilities, execution
infrastructure, and engineering discipline. Users define the agent's identity,
personality, and purpose through project memory. Action and planning prompts set
operating rules, and DeepAgents owns the filesystem, delegation, streaming, and
middleware execution.

Both modes load the same Markdown memory sources. Files in `.mira/memories/`
override bundled memories by filename. Users can replace `AGENTS.md` or add any
Markdown file, such as `SOUL.md`, to supply identity and preferences.
`software-development.md` is loaded automatically for engineering guidance and
can also be overridden by filename. Existing bundled slots keep their precedence
and additional project files follow the resolver's deterministic order. Live
and restored responses are labeled `assistant` while the application keeps the
MIRA name. When the DeepAgents Codex profile matches a configured model, the
model boundary removes its assigned profession and status-update style while
preserving the operational guidance.

Planning todos are optional and disabled by default because the upstream
DeepAgents [evaluation](https://github.com/langchain-ai/deepagents/pull/4929)
found no statistically significant accuracy improvement.
Enabling the workspace setting adds one `TodoListMiddleware` to action and
planning agents and to compiled dynamic subagents. `/tools` is derived from the
actual middleware stack, so toggling or reloading cannot retain a stale or
duplicate `write_todos` entry.

DeepAgents 0.7 defines `write_file` as create-or-complete-replacement and
`edit_file` as targeted replacement. MIRA keeps both behind the normal HITL
policy, labels their different consequences in the approval surface, and
exposes recursive `delete` only where the selected backend implements it.
Delete is action-only and destructive; like other consequential tools, it uses
the workspace's configurable HITL policy. Filesystem backends use explicit
virtual paths rooted in the selected workspace.

DeepAgents search results preserve permitted symlink names and exclude targets
outside an approved read-search scope. Default MIRA reads do not require
per-directory approval, so the change does not introduce a new read prompt.
Native refusal middleware now raises `ModelRefusalError` for main-model
refusals; native delegated refusals return a notice to the parent. The forced
compaction adapter follows the native message-ID cutoff anchor so prefix
removal cannot silently discard retained messages. Paused native tool streams
without a payload leave the result pending until resume; an explicit empty
string remains a valid completed result. See the
[upgrade report](docs/dependency-upgrade-report.md) for verification and limits.

Rubric terminal events are accepted directly from DeepAgents, including
`max_iterations_reached`. MIRA preserves the explanation and available grader
diagnostics instead of synthesizing another iteration. QuickJS runs with
explicit memory, timeout, thread-persistence, and read-only PTC limits; it does
not receive ambient filesystem, network, process, or clock access. Inner PTC
calls use QuickJS' native tool lifecycle callbacks and therefore appear on the
same LangGraph v3 tool-call stream MIRA already consumes; MIRA does not maintain
a parallel PTC event bridge. QuickJS supplies callbacks and stable delegation
IDs across approval replay. MIRA adds Inspector correlation metadata and
restores JavaScript state before retrying an interrupted Eval.

**Where to check:** [agent/factory.py](agent/factory.py), [agent/middleware/](agent/middleware/),
[agent/subagents/compilation.py](agent/subagents/compilation.py), [agent/tools/specs.py](agent/tools/specs.py), [core/execution/runner.py](core/execution/runner.py),
[core/execution/streams/rubric.py](core/execution/streams/rubric.py), [config/settings.py](config/settings.py).

**Update this when:** DeepAgents or QuickJS versions change, prompt ownership
moves, todo defaults change, or filesystem/rubric semantics change.

### Repeated tool call protection

**Decision:** An optional, self-contained LangChain middleware detects consecutive
tool requests by name and schema-normalized arguments, using retained conversation
history since the last human message. It has no MIRA-specific imports or shared
session counters. The source preserves kxleee's DeepAgents PR #3581 attribution
and MIT notice.

`RepeatedToolCallMiddleware(max_repeats=3, max_blocked_attempts=2)` executes
requests 1–3, returns paired error ToolMessages for requests 4–5, and blocks
request 6 with a terminal marker. Its before-model hook appends an assistant
diagnostic and uses the supported `jump_to="end"` route. No exception, model
call, or checkpoint rewrite is needed to end that tool loop. Sync and async
graphs share this behavior; serialized messages retain the decision on resume.

General Settings persist `system.repeated_tool_call_guard` with `enabled: false`,
`max_repeats: 3`, and `max_blocked_attempts: 2`. Both threshold controls accept
integers from 1 to 100, remain saved while disabled, and use the ordinary agent
rebuild/rollback workflow. General reset restores these defaults. The builder
installs the guard only when enabled, in Act, Plan, and owned raw subagents
before native, compiled dynamic, or workflow specialization. Existing guards
on owned raw specs are replaced by the saved configuration. External compiled
and remote graphs are left intact. The Rubric verifier receives no guard.

**Limits:** Different arguments, pages, tools, or an intervening write break the
sequence. Failed results count as attempts too; there is no automatic retry
exemption for side effects. Parallel calls count in declaration order, independent
of completion order; siblings in an already dispatched batch finish and receive
paired results before termination. Calls within Eval code are not independently
counted by tool wrappers; the model's Eval request itself is guarded. Invalid
arguments and JSON-schema-only tools use stable raw serialization; Pydantic
schemas normalize defaults and coercions while excluding injected runtime fields.
Detection cannot recover calls removed from the retained history, detect semantic
progress, or recognize alternating-tool cycles.

The pinned LangChain end route **still runs after-agent hooks**. Rubric grading
therefore retains its normal policy: a `needs_revision` verdict can inject a new
human message and start another attempt, resetting the sequence. A strict stop
of the entire Rubric-managed run is not provided; implementing that would require
changing Rubric's revision behavior or framework routing. Tests explicitly cover
this limitation instead of bypassing grading or claiming an unconditional stop.

**Where to check:** [middleware API and license](agent/middleware/repeated_tool_call_guard.py),
[construction](agent/middleware/builder.py), [standalone graph tests](tests/test_repeated_tool_call_guard.py),
[regression and live probe](tests/probes/probe_repeated_tool_call_guard.py).

### Model correction and control-tool recovery

**Decision:** MIRA treats deterministic response correction and semantic Rubric
grading as separate harness capabilities. `CorrectionMiddleware` owns only the
generic no-tool natural-stop lifecycle: transient reminders, rule selection,
bounded counters, correction events, model feedback, retry jumps, acceptance,
and exhaustion. Workflow rules under [agent/planning/](agent/planning/) define Plan/Goal response
statuses, checks, prompts, and terminal failure text. Rubrics remain optional semantic
review by a grader model and share no implementation with deterministic
correction.

Planning stages have two matching enforcement layers. Request-time filtering
shows only the formal controls valid for the current stage. A native
`wrap_tool_call` guard rejects remembered or hallucinated wrong-stage formal
controls before their handlers can call `interrupt()`. Finalization is stricter:
`plan_finalize` permits only `finalize_plan`, and `goal_finalize` permits only
`finalize_goal`. That execution boundary covers registered controls, ordinary
tools, cross-workflow controls, and stale or unregistered names. The standard
agent edge returns an error `ToolMessage` with the original call id and exact
repair guidance, so the model may select the finalizer. These calls never
consume natural-stop correction retries. A valid finalizer still reaches
ToolNode, whose schema validation can return its own repairable error before
the finalizer's interrupt body runs.

**Why:** A weak model may call a registered control remembered from transcript
history even when its schema is hidden from the current request. Tool visibility
is guidance, not an execution boundary. LangGraph deliberately bubbles
`GraphInterrupt` out of ToolNode and checkpoints the suspended tool. An error
raised later by MIRA's UI control surface is outside ToolNode, so re-raising it
leaves no error `ToolMessage` for the model and the invocation remains pending
at the interrupt. Model-correctable stage and argument failures must therefore
use native tool errors before interruption. Unexpected criteria-service,
persistence, or renderer failures remain fatal because another model attempt
cannot repair them.

The middleware package mirrors these ownership boundaries:
`builder.py` returns the ordered `AgentMiddlewareBundle`; `correction.py`
implements generic correction; `planning_stage_enforcement.py` enforces formal
stages; and `execute_tool_description_rewrite.py`,
`model_tool_visibility.py`, and `model_compatibility.py` each name the
behavior they own. Correction events are durable transcript events and are
projected as correction context, not user context, when a saved session is
resumed. Accepted response statuses need no special projection because they are
preserved as ordinary assistant prose.

The authoritative retained artifacts and lifecycle fields are in the session's
LangGraph checkpoint; JSON retains `current_plan` and `current_goal` for visible
history. Act and Plan checkpoints also retain model messages, planning stage,
native rubric and compaction channels, and interrupt/resume state. Natural-language recall enters the graph so
the model can choose `show_plan` or `show_goal`, after which the control surface
reads the artifact directly from the session. `/plan-show` and `/goal-show`
bypass model interpretation and read the same fields.

**Where to check:** [agent/middleware/](agent/middleware/), [agent/planning/response_status.py](agent/planning/response_status.py),
[core/execution/streams/corrections.py](core/execution/streams/corrections.py), [core/execution/runner.py](core/execution/runner.py), [session/context.py](session/context.py).

**Update this when:** A new correction rule is added, correction visibility or
persistence changes, a control tool gains a stage precondition, or recoverable
and fatal control-surface errors are reclassified.

## Tools, permissions, and execution

Tool visibility, execution capability, and human approval are separate decisions. A tool exposed to a model still has to pass the applicable execution and review boundaries.

### Execute backend and environment

**Decision:** `execute` is special. When enabled, MIRA switches the project
backend from `FilesystemBackend` to `LocalShellBackend`; when disabled, MIRA
uses the filesystem backend. MIRA keeps `inherit_env=False` and provides a small
allowlisted host environment. Project settings can select the system shell, a
Conda env name, a Conda env prefix, or a venv for `execute` commands without
persisting host env values.

**Why:** Shell execution changes the capability surface of the project backend.
Keeping it behind a setting and HITL approval preserves the normal safer path
while allowing trusted local workflows. The allowlist gives Windows tools enough
path context for standard locations such as `%SystemDrive%`, `%ProgramData%`,
`%AppData%`, and `%LocalAppData%`, but avoids exposing the full user environment
or secrets. Extra variables in `.mira/settings.yml` are names only; values are
read from the current process environment at runtime. Conda modes wrap commands
with `conda run`. When available, the shared launch environment for execute,
pytest and project tools passes `CONDA_PREFIX` and `CONDA_SHLVL` together so
Conda can replace the active environment's entries in `PATH`. System tools
remain reachable. Venv mode prepares `PATH` and `VIRTUAL_ENV` for the local
shell backend. MIRA adds custom execute-tool prompt guidance so file-tool
virtual paths such as `/tmp.py` are run from the project shell as
workspace-relative paths instead of host-root absolute paths.

**Where to check:** [agent/resources/__init__.py](agent/resources/__init__.py), [config/settings.py](config/settings.py),
[agent/factory.py](agent/factory.py), [agent/middleware/](agent/middleware/), [ui/textual/app.py](ui/textual/app.py).

**Update this when:** `execute` is exposed by a different backend, default
approval behavior changes, or shell environment inheritance changes.

### Tool approval and human review

**Decision:** Dangerous built-in tools require approval by default. Built-in
dangerous tools and project tools can be enabled or disabled through settings;
disabled project tools remain visible in metadata even when they are not
exposed to the agent. Newly discovered project tools are enabled by default but
require approval unless explicitly configured as always allowed. QuickJS
programmatic tool calling is limited to
`ls`, `read_file`, `glob`, and `grep`; dynamic subagent delegation uses
QuickJS' top-level `task()` helper only when the System Settings toggle is
enabled, while destructive file tools, shell execution, and interrupt/control
flow tools stay outside that bridge.
MIRA also owns display of `ask_user` interrupts: the interrupt payload keeps
`question` and `options` separate, the TUI shows the question once, and options
render as vertical choice buttons with the open-ended fallback last. Larger
choice sets are allowed for compatibility and explicit user requests, but the
default tool prompt asks the agent to prefer 1-3 concise options. Prompt-panel
keyboard focus styles the selected button itself, not a parent row; ask_user
option buttons fill their row to provide a full-row selection feel without
extra focus bookkeeping.
Across every LangGraph human-review surface, Escape or a nested Cancel means no
decision: the caller reopens the same approval or question and does not issue
`Command(resume=...)`. Cancelling an approval JSON editor returns to the same
approval, and cancelling ask_user freeform input returns to its choices. Alt+Q
instead cancels the whole outer MIRA turn and clears any pending review waiter.

**Why:** Approval prompts make file edits, eval, subagent delegation, and shell
execution transcript-compatible and user-controlled. Keeping disabled project
tools in metadata lets the settings UI manage them without exposing them to the
model, while disabled built-ins are hidden through the same excluded-tools path
MIRA uses for mode-specific tool visibility. `ask_user` stays a normal
LangGraph interrupt/resume path; MIRA only formats the prompt surface so user
decisions remain readable in narrow terminals.

**Where to check:** [config/settings.py](config/settings.py), [agent/factory.py](agent/factory.py),
[agent/middleware/](agent/middleware/), [agent/resources/__init__.py](agent/resources/__init__.py), `ui/interrupts.py`,
[core/execution/runner.py](core/execution/runner.py).

**Update this when:** Approval defaults, interrupt payload handling, or
settings-panel tool behavior changes.

## Plan and Goal architecture

A **Plan** records an Objective, approach, and Success Criteria. A **Goal** records only an Objective and Success Criteria, leaving the approach to Act. Only one can be current in a session. Both use read-only preparation and an explicit review before execution.

### Read-only Plan conversation

**Decision:** `/plan` enters one persistent read-only Plan conversation;
`/plan <prompt>` enters that same mode and submits the suffix through the normal
Plan message path. Imperative language never enables execution. The Plan prompt
uses four non-persisted outcomes: `DISPLAY_RETAINED` immediately calls the
applicable `show_plan` or `show_goal` control, `DISCUSSION` returns ordinary
read-only prose, `NEEDS_DECISION` calls `ask_user`, and `PLAN_READY` calls
`prepare_plan`. Display requests do not research, reproduce retained work in
prose, prepare a replacement, or enter finalisation first. There
is no classifier model, structured response format, prose regex, or semantic
grader.

Both Plan and Act compose one shared question policy: discover facts from
available context first and use `ask_user` whenever user input is required.
Plan mode additionally hides write, delete, execute, evaluation, and delegation
tools and denies filesystem writes as a backstop.

Plan user messages retain the exact submitted text. Read-only instructions and
behavioral policy live in the Plan system prompt, so conversation handoff does
not carry duplicated Plan instructions into Act through user messages.

### Plan construction and review boundary

Formal construction is always criteria-first:

```text
prepare_plan
-> SuccessCriteriaService
-> forced finalize_plan
-> Plan bubble
```

The staging middleware exposes `prepare_plan` during conversation and only
`finalize_plan` during finalisation, with required tool choice. The generated
Success Criteria are binding context. The model supplies Title, Key Changes,
Test Plan, and Assumptions around the staged Objective and Context and
Constraints; no Summary field exists. This path and its model inputs are
identical whether automatic rubric evaluation is enabled or disabled.
`prepare_plan` is a normal async tool: `ToolRuntime` injects the per-agent
`SuccessCriteriaService`, and the tool returns a state-updating `Command` that
sets `planning_stage=plan_finalize` and preserves the exact generated criteria.
It does not interrupt. The following model inference constructs the Plan and is
constrained to the sole required finalizer. `finalize_plan` remains the real
human-review interrupt and is `return_direct`, so its resumed result ends that
PLAN graph without another model call.

The user's request is authoritative for meaning, while `prepare_plan` may
rewrite the visible Objective for clarity. That rewrite is wording-only: it
must not add, remove, or materially change the intended outcome, scope,
deliverables, or constraints. The preparation handoff is trusted without a
second semantic grader or model call; the original request remains in the Plan
conversation as binding context.

### Plan response-status recovery

Plan research also uses a deterministic terminal response-status contract. The
generic `CorrectionMiddleware` appends the Plan-owned rule's contract
transiently to every model request, including requests after tool results,
because a reminder stored only on the initial user message becomes stale as the
tool loop grows. Research keeps optional tool choice. A response with any tool
call bypasses correction. At a natural no-tool stop, the final non-empty textual
line must be exactly one stage-valid `RESPONSE_STATUS` line; only
`RESPONSE_STATUS: COMPLETE` may terminate. `NEEDS_RESEARCH`,
`NEEDS_USER_INPUT`, and `READY_TO_PREPARE_PLAN` retain the rejected assistant
response, store private pending guidance, and use LangGraph's native jump to
the model node without replaying completed tools. Missing, duplicated,
malformed, non-terminal, empty, reasoning-only, or Goal-only statuses take the
same bounded recovery path with general feedback. Finalisation is isolated from
this contract and remains a forced single `finalize_plan` call.

The retry cap counts retries after the initial rejected candidate. Plan and Goal
correction prompts are appended to the existing system message through a model
request override, never inserted into conversation messages. This preserves the
original user request and its file-reference guidance on retries, and keeps
procedural nudges out of conversation handoff. Private pending guidance is keyed
by rule, retained for checkpoint resume of the intended retry, and cleared on
acceptance, exhaustion, or a tool call. A new external turn resets both guidance
and counters, including after cancellation; inactive rules supply no old guidance.
Correction events still retain the exact feedback in durable visible history.
A generic `Response check` bubble shows the workflow, failed check, exact retry prompt,
and retry count. Its rule-owned display name keeps the middleware free of
Plan/Goal vocabulary.
Exhaustion retains the last candidate, shows the failed check and exhausted
limit, then appends an explicit incomplete response. The exact status line is
ordinary assistant text: it remains visible and byte-identical in model state,
checkpoints, sessions, reload context, one-shot output, TUI output, and traces.
There is no separate accepted-status event or bubble. This reliability check is
always active and does not call or mutate user rubrics. It deliberately trusts
an exact `COMPLETE` classification: a dishonest model can still label unfinished
prose as complete. Provider-specific channels, English false-progress
heuristics, and always-on semantic grading were rejected because they are less
portable or would add a second model judgment.

### Plan persistence and review

When a Plan is current, `current_plan` stores its stable id, Plan fields,
separate Success Criteria, status, rubric policy and cap, latest overall rubric
result, completion source, attempts, and timestamps while `current_goal` is
null. Supported
statuses are `proposed`, `active`, `paused`, `max_iterations_reached`, and
`completed`. Dedicated Plan events remain durable history, while their chat
projection may be hidden after an explicit Close or Clear. A session-level
LangGraph checkpoint owns the current artifact; JSON retains its visible copy.
Session normalization requires the exact current `current_plan` fields and
types. A populated malformed or retired Plan artifact rejects the session;
retired Summary, generic-stage, and pre-staging transcript event shapes are
not projected as Plan events.

The Plan bubble uses Plan colours for Plan content, rubric colours for Success
Criteria, and muted text for automatic-evaluation policy and status. A newly
finalized Plan is provisional while its exact identity-bound review waiter is
pending; rendering it does not replace durable current work. Implement and
Close accept it and only then supersede the previous artifact. Implement starts
the attempt and the same outer MIRA turn runs the separate ACT graph and rubric.
Revise rejects the draft, runs another PLAN phase inside that same outer turn,
and calls `SuccessCriteriaService.revise()`; approach-only feedback preserves
criteria exactly. Clear rejects the draft and leaves any older retained formal
artifact untouched. Later retained-artifact actions keep their deliberate
new-turn behavior. Close and Clear remove the resolved bubble from live and
replayed chat without deleting its durable event. Explicit Show reopens a
retained artifact, and repeated Show calls replace the same identity-bound
bubble rather than appending duplicates.

`/plan-show` and the read-only `show_plan` control tool call the same renderer
and make no Plan-generating model call. `/plan-clear` removes only
`current_plan`. `/plan-resume` accepts every incomplete state, including a
never-run `proposed` Plan, switches to Act, and continues immediately; completed
Plans must be deliberately reopened and implemented again.

### Plan execution and completion

Rubric-disabled successful attempts complete as `agent-declared`. Rubric-enabled
attempts pass the exact Success Criteria to DeepAgents: `satisfied` completes as
`rubric-verified`, `needs_revision` continues upstream iteration,
`max_iterations_reached` remains resumable, and runtime, grader, or cancellation
failures pause the Plan. Detailed evaluations remain separate rubric events.

**Why:** This preserves safe conversational planning while making the final
artifact exact, durable, criteria-led, and independently recallable after
compaction or reload. Rubrics evaluate execution rather than changing what Plan
MIRA constructs.

**Where to check:** [agent/planning/policy.py](agent/planning/policy.py),
[agent/planning/criteria.py](agent/planning/criteria.py), [agent/middleware/](agent/middleware/), [session/plans.py](session/plans.py),
[core/execution/runner.py](core/execution/runner.py), [core/execution/turns.py](core/execution/turns.py), [core/application/artifacts.py](core/application/artifacts.py),
[ui/textual/app.py](ui/textual/app.py), and
[ui/textual/widgets/chat_log.py](ui/textual/widgets/chat_log.py).

**Update this when:** Plan tools, construction stages, `current_plan` schema,
review actions, recall commands, or execution completion rules change.

### Response-status retry setting

The always-on Plan/Goal response-status protocol has one workspace System Setting,
`system.planning_response_status.max_retries` (default `2`, range `1`-`20`). It
counts recovery calls after the first rejected response. Changing it follows
the normal settings application path and rebuilds both agents; it is a bound,
not a feature toggle.

### Goal construction and criteria

**Decision:** Plan and Goal are alternative forms of formal work. A Plan stores
an Objective, prescribed approach, and Success Criteria. A Goal stores only an
Objective and Success Criteria, leaving the approach to the Act agent. Sessions
have explicit `current_plan` and `current_goal` fields and normalization rejects
a record when both are populated; timestamps never pick a winner.

### Goal preparation pipeline

`/goal <prompt>` uses a dedicated read-only planning thread without changing
the current Plan/Act mode: optional investigation and `ask_user`, then
`prepare_goal` -> `SuccessCriteriaService` -> forced `finalize_goal` ->
`GoalBubble`.

Goal research exposes discovery tools, `ask_user`, `prepare_goal`, `show_plan`,
and `show_goal`. Finalization exposes only `finalize_goal` with required tool
choice. The raw `/goal` request remains authoritative for meaning in transient
staging. `prepare_goal` may provide a concise, user-facing Objective rewrite,
but may not add, remove, or materially change the request's intended outcome,
scope, deliverables, or constraints; a blank Objective falls back to the raw
request. Both texts are passed as binding context to criteria generation and
finalization, while only the polished Objective is persisted in the existing
Goal artifact. Bounded evidence may clarify but not enlarge either. Failed or
cancelled generation leaves current formal work unchanged. Goal construction
never calls `finalize_plan` and never produces a hidden implementation Plan.
Like Plan preparation, `prepare_goal` is a normal async `ToolRuntime`-injected
tool that generates or revises exact criteria and updates the graph to
`goal_finalize`. `finalize_goal` alone interrupts for review and its
`return_direct` result terminates the resumed Goal graph.

Goal research uses the same transient natural-stop protocol and bounded retry
state as Plan research, but its only preparation marker and tool are
`RESPONSE_STATUS: READY_TO_PREPARE_GOAL` and `prepare_goal`. Plan preparation is
not exposed and a Plan-only status is malformed. Conversely, Goal preparation
is absent from Plan research. Goal finalisation remains outside validation and
retains the single required `finalize_goal` call.

`SuccessCriteriaService` receives the raw authoritative request alongside the
polished Objective for initial Goal construction, plus optional research
context. It receives the effective Objective, previous criteria, feedback, and
optional research context during revision, never a previous Plan. There is no
semantic grading call between preparation and finalization; a material
Objective change during revision is permitted only when explicit feedback
changes the desired outcome. Criteria describe required final state rather than
diagnostic mechanics or instructions controlling how execution gathers
evidence, unless that execution behavior is itself part of the required result.

### Formal artifact review and execution

The durable `GoalArtifact` stores id, title, objective, Success Criteria,
status, snapshotted rubric policy and cap, latest overall rubric result,
completion source, attempts, and timestamps. Its statuses are `proposed`,
`active`, `paused`, `max_iterations_reached`, and `completed`. Dedicated `goal`
events preserve exact artifacts. Session normalization requires the exact
current `current_goal` fields and types; a populated malformed or retired Goal
artifact rejects the session. Retired proposal events are not projected as
Goal events.

`GoalBubble` shows Objective and Success Criteria with the same status-aware
primary action, Revise, Close, and Clear controls as a Plan. Newly finalized
Goals follow the same provisional review contract: only Implement or Close
commits them, Revise creates another provisional draft in the same outer turn,
and Clear discards them without disturbing older retained work. The primary
action starts or restarts one explicit Act attempt. Later retained revisions use
the read-only Goal pipeline and `SuccessCriteriaService.revise()` in a new turn.
Close and Clear hide the resolved Goal bubble from live and replayed chat while
retaining its event for audit; explicit recall remains duplicate-free by Goal
identity.
`/goal-show` and `show_goal` share the exact renderer, `/goal-resume` accepts
incomplete states, and `/goal-clear` removes only the current Goal.
Explicit Goal recall always reopens the retained artifact for review, including
`paused`, `max_iterations_reached`, and `completed` Goals. Ordinary model-turn
cleanup must not resolve that newly rendered bubble. Only the dedicated Goal
execution path resolves its execution bubble after completion, pausing,
cancellation, failure, or rubric exhaustion.

MIRA replaces current formal work only after the new Plan or Goal is presented
and explicitly accepted. Acceptance does not clear the old artifact early.
Successful replacement marks the old transcript event `superseded`, clears the
opposite current field, and stores the new artifact. Rejected, revised, cleared,
failed, or cancelled provisional work never becomes current.

Goal construction is identical with rubrics on or off. A non-rubric successful
attempt completes as `agent-declared`. A rubric-enabled attempt passes exact
Success Criteria to DeepAgents: `needs_revision` continues, `satisfied`
completes as `rubric-verified`, and `max_iterations_reached` remains resumable.
Runtime, grader, or cancellation failures pause the Goal.

### Rubric verification and streaming

**Streaming and persistence:** One custom-event dispatcher independently
routes QuickJS Eval subagent events and DeepAgents Rubric events. Rubric passes
are displayed one-based in one non-collapsible Rubric bubble. Stock evaluation
start/end events bracket explicit verifier and grader phases. The isolated
verifier is consumed through LangGraph's nested `messages` and `values` stream
modes: tool-call chunks reuse MIRA's `ToolCallDrafts` partial-JSON projection,
while a verifier-only tool middleware emits authoritative call starts and real
results with their LangChain call IDs. These custom events are Rubric-scoped and
never enter the root `ChatLog.tool_call*()` path.

Compact verifier rows reuse the normal tool argument editor, state colors,
spinner, elapsed/final duration vocabulary, draft promotion, ID correlation,
and pending-result behavior without mounting bordered transcript ToolBubbles.
The verifier phase itself keeps a live `Verifying · elapsed` row visible until
it transitions to `Verifier · Complete` or `Failed`.
Only their one-line output preview is width-truncated. Full arguments and raw
outputs remain in verifier ToolMessages, the private final-grader evidence, and
the completed Rubric evaluation. Starts, chunks, and animation ticks are
transient; completed evaluations are durable Rubric events, never root tools.
The final bubble retains `Verifier · Complete` or `Failed`, `Grader · Complete`
or `Failed`, and the existing criteria, gaps, explanation, and verdict.

MIRA reads completed checkpoint `_rubric_status` because the final streamed
event can still say `needs_revision` when the cap was reached; newer terminal
statuses are accepted directly. MIRA does not rename criteria to match Goal
Success Criteria or introduce a second grading call. Rubric colors are
centralized as `#C58FD6` for headers/borders and `#F1DCF5` for body text and are
isolated to Rubric UI.

Each Rubric grader pass in the pinned DeepAgents runtime runs two separate static nested agents
with the configured Rubric model. MIRA owns the verifier's effective Rubric
tools and normal HITL middleware; the verifier has no response format and may
naturally finish without calling a tool. DeepAgents' grader-owned tool and
middleware fields truthfully describe MIRA's final grader, which is tool-free
and uses `ProviderStrategy(GraderResponse)`. Both receive the stock bounded,
sanitized DeepAgents transcript view, with references replacing oversized selected
messages. Production offloading preserves the full coerced text in native
`StateBackend` files local to that verifier invocation, with an authoritative
path and source-line manifest. The dedicated native `read_rubric_evidence` tool
reads only those in-memory files; it does not enable project filesystem access
or change configured project tool/HITL permissions. No evidence files or manifest
are added to parent state, workspace storage, or saved sessions.

The verifier must retrieve every offloaded source line before grading. A nested
guard checks linked successful tool results, pagination bounds, and exact page
bodies against the source. A premature finish triggers at most two native
`after_agent` retries, using transient system guidance instead of synthetic user
messages. Exhaustion raises through the stock grader-error lifecycle without
calling the final grader. This gate establishes retrieval, not comprehension or
rubric satisfaction; verification without offloaded messages remains optional.
The verifier receives its transcript material in a
dedicated evidence-only payload with no grading or structured-response
instructions. Only the final grader receives the stock DeepAgents grading
payload and any coverage correction. Matched verifier `AIMessage` tool calls
and their real `ToolMessage` results are copied without truncation into a
private evidence channel for that final grader call. Verifier prose and all
verifier messages remain outside the main agent state and transcript.

The pinned DeepAgents runtime continues to own grading iterations, frozen criteria,
coverage retry, revision injection, caps, and terminal status. MIRA inserts its
isolated verifier before each final grader call without replacing that stock
lifecycle. Transcript and verifier evidence are independently valid; additional
current-state verification supplements transcript evidence. MIRA does not
summarize, truncate, or separately budget verifier tool results. Consequently a
very large tool result can exceed the final grader provider's context window;
that failure is surfaced through the stock grader-error lifecycle rather than
silently making verification evidence lossy.

**Why:** Outcome-focused work should not force users to approve an approach.
Keeping Goals criteria-only makes execution flexible while retaining the same
durability, review, recall, replacement, and evaluation guarantees as Plans.

**Where to check:** [agent/planning/criteria.py](agent/planning/criteria.py), [agent/factory.py](agent/factory.py),
[agent/middleware/](agent/middleware/), [agent/resources/defaults/tools/prepare_goal.py](agent/resources/defaults/tools/prepare_goal.py),
[agent/resources/defaults/tools/finalize_goal.py](agent/resources/defaults/tools/finalize_goal.py), [core/execution/runner.py](core/execution/runner.py),
[core/execution/streams/rubric.py](core/execution/streams/rubric.py), [core/execution/streams/subagents.py](core/execution/streams/subagents.py), [session/goals.py](session/goals.py),
[session/context.py](session/context.py), [core/execution/turns.py](core/execution/turns.py), [core/application/artifacts.py](core/application/artifacts.py),
[ui/textual/app.py](ui/textual/app.py), [ui/textual/widgets/chat_log.py](ui/textual/widgets/chat_log.py), and
[ui/textual/widgets/rubric_bubble.py](ui/textual/widgets/rubric_bubble.py).
Offloading and read recovery live in [agent/rubric/offload.py](agent/rubric/offload.py).

**Update this when:** Goal construction, persistence, replacement, review,
recall, migration, or execution completion rules change.

## Live steering

A MIRA prompt opens a router shared by the main graph and its native subagents.
`MiraSession.steer()` accepts the main chat or an active Inspector identity.
The Inspector identity resolves to the exact LangGraph execution namespace,
including the task instance, and the runtime context carries the router
through approval resumes and delegation.

`SteeringMiddleware` inserts uniquely identified human messages in receipt
order before a model call. Its after-model hook requests another model
iteration for a terminal text response with pending steering. At the final
after-agent hook, steering checks the same model response for late arrivals.
It routes back through the native model loop or stops accepting input in the
same event-loop step, before delivery callbacks run. A private checkpointed
message ID identifies that response across exit hooks and resumes. Structured
responses, terminal tools, and explicit stops retain their completion behavior.
The current approval or review still needs its own answer.

In Textual an interaction panel temporarily disables the composer on its
own surface. Approval choices start with focus on the panel so Enter alone
cannot authorize a tool. The Inspector routes free-text, JSON and form input
to the selected request. Other conversations remain available, and the
session steering API and queued receipts keep their usual behavior.

LangChain runs after hooks in reverse registration order. Main graphs and
MIRA-owned subagent specs register steering before continuation hooks so
Correction and Rubric can route back to the model with the inbox still open.
Owned compiled and forked workers retain that order when DeepAgents builds
their graphs.

Receipt and status share one transcript entry. The invocation metadata
transformer acknowledges IDs from native state snapshots and associates newly
incorporated instructions with the next model output in that exact namespace.
State snapshots include middleware writes with tracing disabled. Chat and
Inspector publish the boundary as they consume the associated output, after
draining the preceding response. The next visible activity mounts its segment
under the same logical turn. Cancellation distinguishes an instruction known
to be undelivered from one whose checkpoint could not be verified.

On native child completion, confirmed instructions go to its immediate
parent's inbox in one attributed notification. The exact execution namespace
derives a stable notification ID. Native task output and checkpoint artifacts
continue through the task tool. The notification carries explicit metadata
and appears as an info bubble at the parent's Activity boundary. It identifies
the quoted instructions as already applied to the completed child and directs
the parent to use the returned result. Recovery can reconcile receipts and
restore outstanding automatic notifications for the interrupted turn.

**Where to check:** [steering middleware](agent/middleware/steering.py),
[execution inboxes](agent/execution/steering.py),
[ordered invocation metadata](core/execution/streams/message_metadata.py), and
[session steering lifecycle](core/execution/steering.py).

### Agent Teams delivery

[Agent Teams](agent/teams/) owns team policy and coordination. Each session
has a [binding](agent/teams/lifecycle.py) that identifies its role and keeps
retired thread IDs and suppressed inputs available after disband. The
application opens and registers sessions, owns SQLite connections and rebuilds
agent pairs. The session retains its lifecycle lock and native turn, stop and
recovery operations. Both delegate team decisions to the package, including
private ID checks, restart preparation, disband eligibility and graph scope.
[Construction](agent/teams/construction.py) applies role and fork restrictions
at the factory's existing middleware positions. Tool visibility calls the
team recovery guard before executing a tool, including a resumed tools node.

[Delivery](agent/teams/delivery.py) accepts a transport. The work registry uses
committed membership and the same mail transaction for all transports.
[Local session wiring](agent/teams/sessions.py) binds the SDK transport and
validates the active router, thread, root namespace and turn before admitting
native team operations. The [loopback transport](agent/teams/transport.py)
owns native run associations, private session access and teammate checkpoint
checks. The Lead still runs through its own MIRA session. A transport without
local sessions cannot offer native recruitment, private inspection or local
recovery. The deterministic transport in [shared work tests](tests/test_team_work.py)
exercises coordination only. There is no remote execution adapter.

Native task observation uses the same public thread summary for both
`threads.get` and the single-ID `threads.search` projection used by newer
DeepAgents. The latter returns only status, thread ID, interrupts and a
synthetic last message. Unknown or uncommitted IDs have no search result.
During recruitment observation the summary follows the initial run even
when later inbox work has reactivated the teammate. MIRA still needs its
local client binding and task partitioning for restored, retired and project
tasks. See the [upgrade checks](tests/manual/prompts.md#agent-teams-upgrade-checks).

[Team views](agent/teams/views.py) project public and owner-only data.
[Interface types](core/interface/teams.py) carry detached inspection and
request details through [mira.teams](mira/teams.py). The headless teammate
frontend owns each live waiter. [Textual](ui/textual/teams.py) owns the team
drawer and commands, and the [Inspector](ui/textual/widgets/teammate_inspection.py)
mounts and detaches controls without transferring ownership of the request.

An enabled Lead session owns the team registry and public message board.
Lead retains the configured synchronous `task` tool for one-off project
delegation alongside `team_recruit` for independent sessions. Disabling
`task` also disables dynamic subagents inside `eval`. That optional feature
has its own prompt cost and defaults to off. Compare both settings separately
when [measuring delegation](tests/manual/prompts.md#lead-delegation-comparison).

MIRA prefixes its Team tools with `team_` so models can distinguish persistent
collaboration from a one-off `task`. The private native launch uses the same
`team_recruit` name as its public call so the Inspector can pair it with its
result. Project async tools retain their native names. Recovery recognizes
historical work records and inspection receipts without exposing old names
to the model.
Directed inboxes reference the same board records. The root
team tool checks the native thread and steering router for the current turn
before taking the sender from its session binding. Agents must name one
recipient. An invalid destination returns the available names without
publishing anything. Agent-authored directed mail enters the addressed Act agent's
context, and the team roster shows current status and routing without peer
message bodies.

For tracked work, Lead creates each task once, using returned IDs for
`blocked_by`. The optional `task_id` on `team_recruit` identifies the new
teammate's own pending, unassigned task. Ownership is rechecked after the
native launch and saved in the same snapshot. Recruitment creates no board
rows. Existing deferred assignments keep their stored IDs on restore.
While any dependency remains open the initial run waits without inference.
Mail stays queued. The dependency-ready notice carries the ID and subject
and releases that run once. Full instructions arrive with the initial turn.
Until then, `team_work_assign` protects the initial assignment and rejects additional
work for that teammate. Even an unrelated task cannot wake the pending run.
If an older session already assigned extra pending work, the task board shows
an `assignment_warning` so Lead can reassign it without rewriting saved history.
On reopen the same check runs when the team is explicitly reactivated.
An idle producer, an approval decision and a cancelled run never complete a
task. The producer must submit `team_work_complete`. Immediate recruitment is unchanged.

The bundled `agent-teams` skill teaches division of work and integration.
Lead retains essential recruitment and dependency rules even when the model
does not load the skill. Enabling Team mode is an explicit user operation.
The sidebar and `/team <prompt>` reuse the idle-session activation path.

Lead may explicitly transfer an in-progress task after the owner's failed
invocation has settled. The transport retains the failed run after abandonment.
Outstanding recovery, write reservations and active execution block transfer.
The existing assignment transaction returns the same task to pending with its
new owner, preserving dependency edges and stale-owner rejection.

Lead reconciles the shared board with delivered results. After ordinary mail
and lifecycle wakes settle, a changed board with outstanding work can wake
Lead once more per explicit Lead turn. Delivery consumes the allowance before
invoking Lead, so a failed or inconclusive review cannot schedule itself.
The unchanged-polling guard also consumes it. Lead asks owners to claim and
complete delivered work with evidence, then verifies the board. Failures
and pending interactions retain their own handling.

When everyone settles idle, delivery publishes a changed, nonempty board as
a collapsed info notice, including when all tasks are complete. Only the brief
task rows are retained in the transcript. The TUI renders those historical
rows with Rich, so later assignments cannot rewrite an earlier board.
Restoring a session establishes the current comparison baseline without
scheduling a review or publishing a notice.

The team middleware pauses when a batch of `ls`, `glob`, `team_work_list`
or `team_work_get` calls repeats a query for at least the third time with
unchanged results and every check in
the last two batches was already seen before those batches. Returning to the
root between visits to new directories therefore counts as exploration.
The native before-model hook ends the turn, leaving the teammate available
for new input. A changed result, substantive tool or fresh input breaks
the sequence. A change in owner activity counts as progress. The opt-in
consecutive call guard remains independent. Fixed model and tool
budgets cannot distinguish polling from inspecting different directories.
During a teammate interaction, identical consecutive reports to Lead from
the same sender share one delivery until the report or request changes.
When a batch only contacts teammates waiting for user input or conflicts
with their reserved writes, the same native hook ends the sender's turn without
generating another report. Queued messages survive. Independent calls in
the same batch can still return their results to the model.

The runner passes native approval actions through an optional guard before
asking for decisions. Team sessions reserve normalised virtual file targets
for `write_file` and `edit_file` across that batch. A conflicting call is
rejected in its original position. The execution guard also covers tools
that bypass approval. Reservations end at the next model boundary or turn
settlement and are reconstructed from retained approval interrupts on reopen.
When checking `team_work_complete`, a pending or failed write still counts across
messages from Lead or peers delivered through the active steering inbox.
Their receipts distinguish them from explicit human instructions and
messages that wake an idle teammate. A successful retry on the same path
resolves the failure.
After a rejected teammate file change, the native HITL decision metadata
ends that turn before another model call. This prevents retries through path
aliases. A new explicit instruction can start another turn.
This protects named file calls only. It cannot identify writes made by shell
commands or other tools.

Active recipients use their native steering inbox. Idle teammates use a
trusted SDK run with `multitask_strategy="reject"` on their existing thread
and SQLite session. A reservation owns the thread from admission through turn
completion. Native recruitment continues to observe its initial run. Idle
Lead reuses its normal session prompt path with a five-second coalescing timer
for agent reports. An explicit human address to idle Lead starts the normal Act
prompt immediately. The timer yields to a human turn, which can pick up the
pending mail through steering. Routine results alone start the timer once
teammates settle. A directed request can wake Lead earlier with the preceding
results in order. The timer rechecks eligibility when it fires. Lead replies
during active work or with unread mail are marked as progress. An idle
transition after a progress update can wake Lead once even without a report.
An automatic synthesis can race with the end of a native run. When every
still-running execution has already reported in that Lead invocation and
all teammates settle idle without further mail, the same publication becomes
final. An explicit human progress request never qualifies for this shortcut.
Lead's waiting status follows current execution. Failed, stopped and paused
teammates are unavailable for that check. Lifecycle context describes earlier
events and gives Lead the current roster separately. Failures and explicit
teammate stops can wake Lead once. Recruitment alone never wakes Lead. Native
observations update async task bookkeeping, while team lifecycle notices use
the registry's transitions and contain status and identity only.

An Inspector selection is scoped to its Lead and the registry's logical
teammate ID. The initial view replays the teammate's session record. Subsequent
typed events update that Inspector's ChatLog in place, with tool calls scoped
to their turn. The conversational prompt stays available across native runs.
Its identity follows the selected member so a turn ending cannot erase a draft.
Both input surfaces use the same human delivery path. Inspectors address the
selected member and unaddressed Team Chat input defaults to Lead. Recovery
commands and native interaction controls remain scoped to the owning session.

Each live teammate interrupt has a waiter owned by the teammate frontend.
The request retains its original native payload and Lead, session, teammate,
run and turn identifiers. Textual mounts the normal prompt controls inside
the selected Inspector. Detaching those controls leaves the native waiter
intact. Stopping the invocation or closing its owning team releases the
waiter. Live requests keep the member unavailable for a new invocation.
Directed mail waits in its existing inbox until the current interaction
resumes. Recorded request notices use historical wording unless their
runtime request is still pending.

Read Before Reply checks unread mail and publishes the outgoing message in one
synchronous event-loop step. The board commit is durable before dispatch.
Steering and wake-up IDs count as presented at the final model request after
context transformations. This records the input boundary before calling the
provider. It cannot establish provider-side execution or exactly-once tool
effects. An unconfirmed receipt returns to pending in its original order.
Retries use fresh input IDs and preserve the original board record. A failed
automatic delivery parks the unread queue and records a lifecycle indication.
An explicit Lead interaction or checkpoint recovery can retry it. The roster
includes unread counts even when a recipient has finished its invocation.

An addressed human submission commits one board entry with a delivery receipt
for each resolved member. The entry retains the submitted text for display.
The inboxes deliver its body with trusted human provenance. Human `@everyone`
expands to the current roster. The same address is unavailable to agent tools.

During Team mode, Chat shows human submissions, public notices and messages
from the board. TeamDelivery routes a successful Lead final to Chat and a
teammate final to Lead, using the native turn result. Explicit publication
to that destination in the same turn takes precedence. Lead publications
address You. Old announcements remain readable. Standalone WAITING and
NO_UPDATE stay hidden for compatibility and have no scheduling effect.
Explicit private API steering marks that turn private across checkpoint
recovery. Interactive requests keep the original delivery destination.
The Inspector owns the request and answer. The model can still use the
answer in its public response.
Explicit messages remain public. Never reconstruct publications by scanning
old assistant events.

When one peer's message is the only source of presented mail in a normal
teammate turn, a prose answer can also serve as the reply to that peer.
The report and public fallback are saved together before dispatch. The
optional `team_message` argument `reply_to` uses the board number in the
model's input. Only a message presented to the caller from the addressed
recipient in the active team can be referenced. The board stores its durable
ID. MIRA infers a parent only for a single matching peer message in the turn.
An answer to several messages still suppresses automatic replies even when
it has no precise parent. Older linked replies retain this protection.
Explicit replies, newer unread mail from that peer, mixed
origins, human input, work notifications and recovery exclude this path.

Results use the same durable delivery receipts as directed messages. A
result belongs to the finishing invocation, so a later queued assignment
cannot block it. Live and replayed Chat show teammate finals and task
completion reports as ordinary messages addressed to Lead. Visibility does
not add recipients or wake peers. When one final also answers a peer, Chat
shows only the peer reply so its source link survives. Work notices stay in
Inspectors. Original sequence numbers and older untyped messages are retained.
Core emits session-owned notifications
after publication and delivery changes. Transcript references carry durable
board IDs. Older entries without references merge by time and board order.
Inspectors filter incoming mail by recipient. An outgoing message's turn and
tool-call IDs keep subsequent mail behind that call even if the native
transcript records it late. Older sessions retain time-based ordering.
In Team Inspectors only, the outer Activity control is hidden and the turn
stays expanded. Individual thinking and tool disclosures remain available.
Inspectors label internal work and results separately.
Team Chat links a one-line excerpt to its source when both messages are
visible. Successful recruitment exposes the original assignment through
a disclosure without sending it to the teammate again.
Team Chat derives its working indicator from the live
execution roster, independently of shared task status. Compaction temporarily
takes precedence over the working label. Pending notices open the owner's
Inspector, where the interactive panel sits above the composer. Successful
abandonment records an info event in that agent's transcript.

[TeamUI](ui/textual/teams.py) selects the execution log independently of the
visible tab. Lead is still the main session. Its existing renderer targets a
retained [ChatLog](ui/textual/widgets/chat_log.py) in the shared Inspector.
Switching members or closing the tab preserves the live stream, tool drafts,
activity disclosures and prompt panel. The original frontend request waits
for the answer. Only a status notice is public. Lead controls use the main
session's steering, cancellation and checkpoint operations. A saved Team
request can be restored with `/continue` or abandoned with `/recover` there.

Replay partitions the existing session events at `team_mode` notices and
uses tagged coordination turns for older Lead output. Ordinary conversation
stays in Chat. The disband notice opens Lead history after the roster closes.
Only transient stream identity and unpublished argument drafts need to
survive switching away from a running background conversation in memory.

Lead and recruited teammates appear in the existing `@` completion list.
A leading bare address matches the team case-insensitively. A quoted or
explicit relative path such as `@"Developer"` or `@./Developer` references
the file even when Developer is on the roster. The roster shows execution
and recovery health separately. Recruitment order supplies the identity
colour shared by each roster card and public message label.

`team.json` lives next to Lead's `session.json` and `checkpoints.db`. Version 1
stores the enabled flag, active identities and native task/run associations,
archived membership, Lead's last execution and a derived waiting value for
older readers, pending lifecycle
notices, and an ordered board with delivery state, receipts and superseded input
IDs. Each snapshot replaces the prior file atomically. Teammates retain their
own JSON transcripts and SQLite checkpoints under `teammates/<session-id>/`.
Public session operations use that nested storage to recognize private IDs
before Lead opens, including after disbanding. Deleting Lead or clearing history
closes owned connections before removing the directory.
Older team metadata maps the owner and inbox references to Lead when loaded.
If a legacy teammate already used that name, restoration appends an available
numeric suffix while preserving its private session, logical ID, and mail.

Returning to a live Lead reattaches its existing team. Reopening Lead from
disk rebuilds its per-instance SDK transport and opens the original
private sessions. An unfinished invocation becomes interrupted. A native
interactive checkpoint stays available for an explicit answer. The Inspector
can continue an interrupted checkpoint, restore a request, or abandon the
selected teammate's work. Abandonment leaves queued mail available for a later
assignment and keeps the original run interrupted. Opening the session leaves
automatic delivery paused until an explicit interaction. Native task records
can be reconstructed from committed recruitment associations. Only archived
local thread IDs are retired. Project async tasks keep their native tools and
checkpoint records. DeepAgents builds the ordinary async stack directly. The
team-specific stack stays on Lead when DeepAgents builds synchronous forks.

Lead Stop leaves teammates running and suppresses completion-triggered wakes.
Genuinely new directed mail can start the usual five-second batch if Lead has no
blocking checkpoint or parked delivery. Teammate Stop targets one invocation
and keeps the member and its checkpoint. A subsequent assignment can wake that
member when its session is ready. Disband requires an idle Lead with no pending
checkpoint recovery. It commits the disabled state, closes
team routing and timers, and cancels owned invocations. Unread deliveries are
discarded and both the public board and private transcripts stay accessible
through the owning Lead. Enabling again starts an empty roster and preserves
the board's sequence numbers.

See [team mail](agent/teams/mail.py), [delivery](agent/teams/delivery.py),
and [native transport](agent/teams/transport.py).

### Shared team work

Recruitment starts an independent assignment without a task row.
Lead delegates distinct scopes and preserves the human's constraints.
For reviews the agents compare documented requirements with implementation
and propose changes unless asked to edit. When discussion is requested,
Lead names the collaborators in their assignments. Peers exchange findings
directly and report the outcome to Lead. The requested scope and length
belong in the assignment. The runtime does not prescribe discussion rounds.

Lead can create a shared backlog explicitly. The model sees management tools
once a row exists. Newly eligible work advances its claim epoch silently. Idle
members need an assignment or directed request to take up fresh work.
Assignment, dependency readiness and shutdown use concise internal mail.
`team_work_get`, `team_work_list` and the current work summary join current owner execution
to work status. Finishing an invocation never completes a row.

Each active TeamDelivery owns one [work registry](agent/teams/work_registry.py).
Native tasks identify recruited threads. A thread may own many work items
over its lifetime. Only root team Act graphs get the role-specific
[tools](agent/teams/work_tools.py). The communication middleware verifies the
session router, thread, member and original tool object. Programmatic tools
and synchronous forks have no access. Teammates must inspect eligible work
in a prior `team_work_get` or `team_work_list` result for the current availability epoch.
[Transitions](agent/teams/work.py) recheck eligibility while committing the
claim so concurrent readers cannot both win. `team_work_claim` also starts unblocked
work already assigned to the caller. `team_work_start` stays registered for checkpoint
recovery and is omitted from the tools shown to the model.

`team_work_complete` takes a task ID and nonempty findings. The first completion
stages a task-labelled result for Lead in the same transaction as
the status change and dependency notices. Dispatch follows persistence.
The result counts as the teammate's reply for that turn, so a closing
assistant response does not repeat it. Each task has its own result even
when the same teammate finishes several in one turn. Replaying an old
committed completion without findings returns its saved response without
creating mail. New calls require findings.

The first mutation upgrades the active team file to version 2. One
checksummed replacement covers the roster, board, items, saved tool results,
shutdown exchanges and pending notices. Admission uses the same native
read-before-reply check as ordinary mail. Dispatch happens only after the
replacement succeeds. Deferred notices retry at the sender's next trusted
model input, retaining their identity and original turn. Assignment changes,
starting work or a new eligibility epoch supersede stale notices.

[Restart checks](agent/teams/work_store.py) compare retained, team-tagged
SQLite results and each actor's latest mutation source checkpoint with the
team file. A repeated mutation ID for that actor returns its saved result
only for the same tool and arguments. Checkpoints, session transcripts and
the team file remain independent commits. This detects conflicting evidence
but cannot prove exactly-once external effects or detect every rollback of
an entire set of files. Preserve matching backups. Clear the chat only
after disbanding a team that has persisted shared work.

Recovery may resume a model or tools node before steering runs. Until queued
instructions reach native input, the execution guard allows registry reads
and committed result replay. A second missing model boundary stops recovery.
With or without shared tasks, Lead sees `team_shutdown_request` on human-led
turns once teammates settle and at least one non-deferred member is free
of user interactions, pending shutdown requests and acceptances. A stale
call cannot request shutdown of a teammate awaiting user input. Automatic synthesis omits
that tool. Only the recipient sees `team_shutdown_respond` after an unanswered
request reaches model input. Both tools stay registered for replay.
Shutdown exchanges use directed mail. Unfinished ownership forces refusal.
Graceful disband requires idle sessions, completed work, delivered replies
and empty queues. Explicit forced disband retires the entire team and its
registry. It never deletes a single native teammate.

## Sessions and persistence

A MIRA session has replayable user-facing history and native graph checkpoints. These serve different purposes.

### Session files and graph checkpoints

**Decision:** MIRA stores JSON for replayable UI history and one SQLite
checkpoint database per session for native graph restoration. DeepAgents
handles runtime context counting and compaction.

`SessionStore` keeps each session's `session.json` and `checkpoints.db` under
`<session_dir>/<session_id>/`; older flat files are ignored.

**Why:** Session files should be stable user-facing history after restart.
Starting a new chat is therefore non-destructive: MIRA creates another session
record and makes it active instead of clearing the previous one.
Session records require the current fields; missing or conflicting formal
artifacts are rejected rather than repaired. Transient fields are not saved.
Act uses the session ID as its thread ID. Plan and Goal planning keep their
existing thread IDs in the same database. A terminal session-state graph owns
retained artifacts, execution mode, attempts, revision/staging identity, and
other MIRA-specific semantics. Session reopening reads these checkpoints and
never injects a JSON-derived transcript summary into a new request. Pending
interrupts are displayed before graph continuation. `/continue` resumes an
incomplete operation and may repeat uncheckpointed side effects. `/recover`
abandons unfinished work and preserves completed actions. Closing a session
closes its SQLite connection before deletion removes that session's directory,
including SQLite sidecars.

Lead and teammate abandonment share [native checkpoint recovery](core/execution/recovery.py).
Recovery takes the same session's lifecycle boundary after the native stream
settles. Native `END` drains pending work. The native tools writer supplies
explicit error results for unmatched calls, and `END` drains the graph again.
Recovery verifies the latest checkpoint, existing message identities and
completed results before reopening the session to new work. The existing
semantic checkpoint retains an in-progress verification record so a partial
failure can be retried after restart. Recovery does not run the graph.

The native patch middleware pairs error results with invalid calls too.
Checkpoint validation recognizes their IDs. For AnyLLM, model-bound history
projects the invalid call once with its ID, name and empty arguments alongside
its error result. This avoids replaying stream fragments as separate calls.
The graph retains its original malformed message.

### Durable transcript and subagent history

The recorder coalesces streamed reasoning and text writes over 250 ms.
It flushes at message settlement and preserves synchronous lifecycle saves.
Abrupt termination may lose unsaved streaming text. Graph checkpoints retain
their native lifecycle. Duration accumulates active monotonic time, counting
overlapping invocations once on Lead. Session close and configuration saves
preserve conversation recency.

Human Team references carry a short preview for the history list only.
Older records resolve human bodies from the board in memory. Neither path
adds synthetic user messages to the graph. Both timestamps remain visible
and the optional ASCII team indicator shares the existing action column.

Saved session events replay the visible transcript in order. They do not become a synthetic prompt when a session reopens; the graph checkpoint supplies model state. This distinction lets UI history remain readable even after model context is compacted.

Regular subagent completions remain durable `subagent` transcript events so
past sessions can replay them.
The live panel's open/collapsed/closed state and row layout are intentionally
not persisted or replayed. Reopening a session projects those durable subagent
events back into chat transcript blocks rather than reconstructing the old live
panel. Eval-created subagent rows are not stored separately; their durable
history is the surrounding eval tool call/result plus the assistant's summary.

**Where to check:** [session store](session/store.py), [checkpoint handling](session/checkpoint.py), [session recorder](session/recorder.py), and [session restoration](core/application/session.py).

## Conversation handoff

### Why Act and Plan have separate conversations

Act and Plan use separate LangGraph thread IDs in the same session checkpointer:
Act uses the session ID and the persistent Plan conversation uses
`<session-id>:plan`. Plan can therefore enforce read-only tools and keep its
own planning stage, todos, and other graph state without turning the Act graph
into a planning graph. A Goal uses another isolated planning thread seeded
from whichever conversation is current. The MIRA session ID identifies the
durable chat; it is not a universal graph thread ID.

```mermaid
flowchart LR
    A1["Act checkpoint"] -->|enter Plan| P["Plan checkpoint"]
    P -->|return to Act| A2["Act checkpoint after handoff"]
```

The two Act boxes are the same thread before and after the Plan conversation.
Each arrow transfers the source's effective conversation, not its whole graph
state.

### What a handoff copies

When the user switches Act ↔ Plan, `MiraSession.set_mode()` selects the current
thread as source and the requested mode's thread as destination. Starting a
Goal selects the current Act or Plan thread and seeds a new Goal staging
thread. Revising a Plan from Act first transfers Act into the persistent Plan
thread; revising a Goal prefers its retained Goal context thread, then the
current Plan or Act thread, and seeds a new Goal staging run. Implementing a
newly accepted Plan or Goal copies the completed planning conversation into Act
before the action phase. Resuming a retained Plan transfers Plan to Act when
the session is in Plan mode; resuming a retained Goal transfers its saved Goal
context thread when present.

The *effective conversation* is the message sequence DeepAgents would present
to the model after applying any summarization event. It can differ from the
raw `messages` channel, which retains pre-compaction messages. If neither
side has compacted, the effective conversation is simply the source messages.
If the source has compacted, its projected summary and retained messages are
copied. When that summary refers to an archive, the destination backend must
be able to read the archive before MIRA changes the destination.

The destination's message channel is replaced, not appended or merged. Its
previous messages may represent an earlier branch of the conversation; merging
would duplicate turns or reintroduce context that compaction removed. MIRA
compares provider-visible message content and tool linkage while ignoring
generated message IDs, which are unstable for projected summaries. Identical
effective conversations need no replacement. A replacement clears the
destination's `_summarization_event` and `_summarization_session_id` because
that metadata describes its former messages; leaving it in place could apply
an obsolete summary over the newly inherited conversation. The source remains
unchanged, and the destination's todos and all other non-message channels stay
independent.

### Transient mode guidance

Mode switches queue one notice in session semantic state; requesting the active
mode leaves that queue unchanged, and another switch replaces it. The first user
turn binds the notice to its real HumanMessage ID before starting the graph.
`ModeTransitionMiddleware` reads this trusted runtime context and inserts a
temporary HumanMessage immediately before that message in each model request,
including continuations after tools and checkpoint resume. Completion clears the
binding. Pending and interrupted bindings survive session restart; only mode,
thread, and message IDs are checkpointed, never the synthetic notice. Ordinary
conversation messages, session JSON, compaction archives, and handoffs therefore
contain no injected notices. The middleware runs after native summarization;
if compaction summarizes the bound user message during a long turn, guidance
precedes its retained continuation without restoring archived messages.

See [mode_transition.py](agent/middleware/mode_transition.py).

### When transfer is allowed

Both checkpoints must be complete: pending execution or an interrupt blocks
handoff. MIRA rechecks both states before committing, verifies the resulting
conversation and unrelated destination state, and commits mode or formal
artifact execution state only after transfer succeeds. Reopened sessions show
pending interrupts before continuation. The user can continue or abandon
unfinished execution once the session is idle. A failed or cancelled Goal
preparation does not replace the current Plan or Goal.

See [handoff.py](core/execution/handoff.py),
[session.py](core/application/session.py), and
[turns.py](core/execution/turns.py).

## Context management and compaction

DeepAgents decides when to compact the model's conversation. MIRA uses its native summarization event and archive, then reports the observed context pressure to the UI.

### DeepAgents summarization and archives

Runtime compaction is agent-execution behavior and belongs to DeepAgents. MIRA
replaces DeepAgents' default `SummarizationMiddleware` by its native name with
one instance built from Main's model-aware defaults. The model-triggered
`compact_conversation` tool and TUI `/compact` use that same instance. An
optional dedicated summarization model occupies only LangChain's summary-call
slot; Main still determines profile limits, token counting, and triggers. The
request observer calls the instance's `_count_tokens` on the effective model
request, after compaction, so the UI can show context pressure without counting
summary-model calls. MIRA does not run a parallel dashboard counter or compute
provider prompt tokens.

Automatic and agent-selected eligibility remain
DeepAgents decisions. The explicit TUI `/compact` command is
the narrow exception: it applies the shared middleware's retention policy
immediately without an agent turn. It writes the canonical `_summarization_event`
and `_summarization_session_id`, preserving raw messages in LangGraph state and
appending history to the same archive across later compactions and reloads.
MIRA's tool middleware plans forced compaction with DeepAgents' native cutoff,
summary, and archive primitives. The TUI coordinates a completed checkpoint:
it checks for a newer checkpoint, appends the archive, then writes the summary
event through LangGraph's state update. If the state update fails, it restores
the prior archive content so a retry cannot duplicate history. Archive read
errors cannot be mistaken for an empty archive.

Provider
`In` and `Out` usage are cumulative per-call totals, not current context
occupancy. ChatAnyLLM reports usage but omits the matching `model_provider`
response metadata required by DeepAgents' reported-token validation. MIRA's
model-response normalization fills only that missing integration identity and
leaves DeepAgents' eligibility thresholds unchanged.
DeepAgents filters tagged prior summaries from archives; MIRA also strips
reasoning and provider metadata from archive messages and replayed summary
messages because DeepAgents does not sanitize those fields. MIRA reads
compaction summary prose only from the canonical
`_summarization_event.summary_message`; retired raw `summary` and
`summary_text` aliases are ignored.
DeepAgents marks summary-model invocations with `lc_source="summarization"`.
LangChain tags native summaries with `nostream`, so the message stream alone
cannot drive progress feedback. A turn-scoped LangChain callback matches
those calls by thread and run ID and reports start and finish, including an
unsuccessful finish on interruption. For streamed summaries MIRA still drains
marked streams without rendering or recording their internal reasoning or
summary text. Compaction classification never depends on model
wording, prompt fragments, or task-local flags; unmarked reasoning and replies
remain visible even when they discuss compaction or summarization.

### Context limits and observed pressure

**Decision:** MIRA resolves model context metadata before turns, sets the
DeepAgents context profile, and shows observed DeepAgents context pressure in
the UI.

**Why:** Providers expose context limits differently. MIRA normalizes the
effective limit so the model profile, dashboard, and overflow handling agree.
Provider `In` and `Out` usage are cumulative session totals and are not used as
current-context occupancy; after multiple turns they include repeated
conversation history and are not expected to add up to the latest `Ctx` value.

**Where to check:** [config/metadata.py](config/metadata.py), [cli/commands.py](cli/commands.py), [ui/textual/app.py](ui/textual/app.py),
[agent/middleware/context_overflow.py](agent/middleware/context_overflow.py).

**Update this when:** New providers need special metadata handling, context
fallback rules change, or the dashboard changes how context is reported.

**Where to check:** [compaction middleware](agent/middleware/compaction.py), [execution compaction](core/execution/compaction.py), [context observation](core/context/observation.py), and [session context](session/context.py).

## Workflows and subagents

A Workflow is an ordinary LangGraph graph that may call MIRA-configured agents and tools. The running graph is process-owned; its completed projection is session history. Project subagents and their replacement rules are described under [resource discovery](#resource-discovery-and-replacement).

### Dynamic eval subagents

Dynamic eval subagents are also
workspace behavior: they let JavaScript eval spawn subagents through
QuickJS' top-level `task()` helper, so MIRA keeps them disabled by default and
requires an explicit System Settings toggle. Dynamic response schemas default
on for compatibility, but can be disabled independently for models that do not
reliably complete the synthetic structured-output tool protocol. In that mode,
MIRA materializes every raw synchronous isolated subagent with its inherited
model, tools, middleware, skills, permissions, and interrupts, then passes it
to DeepAgents as a `CompiledSubAgent`. A raw subagent with `mode="fork"` stays
declarative so DeepAgents can apply its native parent-message, prompt,
middleware, and state inheritance; forking is opt-in and an omitted mode stays
isolated. A compiled `general-purpose` replaces the auto-added raw one by name.

DeepAgents therefore rejects a dynamic
`responseSchema` before starting the child while ordinary text delegation and
static response formats continue to work. Keeping these choices in workspace
settings makes them inspectable without changing QuickJS or installed packages.

### Workflow execution and durable history

**Decision:** MIRA treats a Workflow invocation as a rich inspectable execution
record analogous to a compound tool call. Live runtime state is process-owned.
Durable session history retains the retrospective Workflow projection and its
associated agent Inspector runs. A process restart freezes unfinished
invocations as `INTERRUPTED` rather than attempting to resume old LangGraph
execution.

Ownership remains explicit:

```text
session events
    -> Workflow transcript/tree history

session runs
    -> nested agent Inspector history

LangGraph session checkpoint
    -> durable Act, Plan, and session semantics
```

MIRA supplies an in-memory checkpointer to each Workflow execution when its
compiled graph has none, so native interrupts resume without asking Workflow
authors to configure checkpoints. This state remains process-owned.

Workflow commands are stored inside their Workflow events so replay can restore
the visual `you` bubble without adding a conversational user message to the
Act graph. Historical values are frozen as display and Copy text while the
live Python objects exist; session JSON never owns arbitrary runtime objects.
Detailed state stays in that sole durable source and can be retrieved through
existing filesystem tools; MIRA has no
duplicate Workflow artifact store or Workflow-specific inspection tool. An agent
row's `inspection_id` in the Workflow event links to the matching `runs[]` entry
when nested-agent detail is needed.

**Where to check:** [core/execution/workflows.py](core/execution/workflows.py), [session/context.py](session/context.py),
[session/workflows.py](session/workflows.py), [session/subagent_runs.py](session/subagent_runs.py), and
[ui/textual/widgets/workflow_bubble.py](ui/textual/widgets/workflow_bubble.py).

**Update this when:** Workflow transcript ownership, restart reconciliation, or
historical inspection behavior changes.

## MCP integration

MIRA manages configured server lifecycles and projects each server's tools, prompts,
resources, and skills into the current agents and UI. LangChain and FastMCP handle
the protocol connection.

### Server lifecycle and capabilities

**Decision:** Bootstrap creates one `MCPManager` outside agent construction.
It owns one runtime/session and one capability cache per configured server,
plus the shared prompt and fixed-resource registries. Act and Plan receive
policy-filtered tool views when the existing agent-pair pathway rebuilds.
MIRA owns configuration, lifecycle and status, approvals and fingerprints,
tool policy, UI state, prompts, and resources. A narrow per-server integration
constructs LangChain's first-party `MCPAdapter`; LangChain and FastMCP own MCP
transport, protocol negotiation, and low-level client behavior. Stdio uses
FastMCP's public `StdioTransport.log_file` option pointed at the platform null
device so server stderr cannot corrupt the TUI.

Each server runtime has one long-lived owner task and command queue. That task
both enters and exits the adapter session context; UI workers request lifecycle
transitions but never directly close SDK task groups or cancellation scopes.
Start and restart discover every capability advertised by the initialized MCP
session before publishing `Available` or `Partially available`. An absent
tools, prompts, resources, or Skills extension capability is optional and is
cached as an empty result without an invalid RPC or degraded server health. A
failed advertised capability makes the overall projection partially available
with its concrete error.

Panel expansion reads those completed caches and only changes presentation.

### MCP-hosted skills

**Decision:** Both transports negotiate FastMCP's native `SkillsClientExtension`
(SEP-2640). Discovery uses `list_skills()` and `get_skill()` independently of
ordinary resource discovery. `agent/mcp/skills.py` mounts a read-only backend at
`/mira-mcp/`; DeepAgents' existing `SkillsMiddleware` remains the only discovery,
progressive-disclosure, and pinning implementation. Ordinary Resources still
require explicit user attachments. Skills are server-approved instruction
packages whose supporting files can be read through normal `read_file` paths.
They do not require `include_tools` or `allowed-tools`, and confer no tool access.

The [user-facing lifecycle](docs/advanced.md#mcp-skills-lifecycle) shows the
connection, assembly, and file-read sequence. `MCPManager` awaits advertised
skill discovery during connection startup, before resources are constructed.
`discover_skill()` fetches and validates `SKILL.md` and retains a snapshot in
the server's capability cache. It projects only the frontmatter name in the
backend view, after verification; the server's original file is unchanged.

`build_resources()` mounts `MCPSkillsBackend` in `CompositeBackend`, then calls
`load_skills()` synchronously. The adapter's synchronous `ls()` and
`download_files()` expose the cached instructions to native `SkillsMiddleware`.
The agent's asynchronous discovery reads that same cache. This boundary avoids
`asyncio.run()` or `run_until_complete()` inside the application's event loop
and keeps UI and agent inventories on the same native parser. Supporting files
are not prefetched: `adownload_files()` and `aread()` fetch them asynchronously
through the live MCP session when requested.

Static manifests require exact raw-byte SHA-256 and size matches before
projection; dynamic manifests use scoped resource reads without invented hashes.
Files are limited to 10 MiB, discovery snapshots to 16 MiB per server. Malformed
entries produce diagnostics while other entries and capabilities remain usable.

MCP skill names combine a readable server label, a deterministic digest of the
server/name pair, and the original skill name, within Agent Skills' 64-character
limit. This avoids collisions between servers and ordinary local names. An exact
collision with a local name skips the MCP entry with a diagnostic. Local and
bundled precedence is unchanged. No remote files are copied into `.mira/skills`.
The server cache owns the inventory; resource displays and slash commands are
projections of the same `SkillsMiddleware` discovery used by the agents.

Backend reads check current server availability and connection state, including
after awaited reads. Disable, restart, trust reset, and reload revoke old access.
The backend follows the manager's current server cache across reloads. Instruction
snapshots refresh on reconnect/restart or runtime reload; live server skill-list
notifications are not subscribed to.

**Where to check:** [MCP discovery](agent/mcp/manager.py),
[backend and validation](agent/mcp/skills.py),
[resource assembly](agent/resources/builder.py), and
[native skill inventory projection](agent/resources/skills.py).

### MCP skill checkpoint refresh

**Decision:** Invalidate DeepAgents' native `skills_metadata` through ordinary
new-turn input, preserving checkpoint messages and execution state. The
[advanced guide's numbered timeline](docs/advanced.md#checkpoint-refresh-for-mcp-skills)
explains the visible refresh/reuse cycle.

The factory attaches the MCP manager and its current `skills_generation` to
each constructed agent, and initializes `mira_skills_refreshed_threads` as an
empty set. A restored conversation therefore refreshes on its first normal
turn with that agent, even if its checkpoint already contains skill metadata.

At turn entry, the runner compares the manager's generation with the agent's
last observed value. `skills_generation` combines a lifecycle counter with the
currently connected servers that have skills, so transport loss also expires
metadata. A change clears the refreshed-thread set and updates the observed
value. This is a local availability check, not MCP rediscovery on every turn.

For a new-turn dictionary payload whose thread is absent from that set, the
runner supplies `skills_metadata = None`. Native `SkillsMiddleware` then loads
metadata from the current backend view, including cached MCP `SKILL.md` files.
After a successful stream pass with that refresh input, the runner records the
thread. Subsequent normal turns reuse checkpointed metadata until the generation
changes or the agent is rebuilt. Each thread gets its own first-turn refresh.

Incomplete execution resumes keep their native `None` input; HITL resumes keep
their `Command(resume=...)` input. Neither is replaced by a new discovery input,
and neither marks a pending metadata refresh as completed. That refresh waits
for the next normal new turn. Only skill metadata is invalidated: conversation
messages, checkpoint history, and pending execution semantics are preserved.
This cache does not prefetch supporting files, which remain remote reads.

**Where to check:** [factory attachments](agent/factory.py),
[generation calculation](agent/mcp/manager.py),
[turn input and refresh tracking](core/execution/runner.py),
[resume coverage](tests/test_runner.py), and
[protocol and checkpoint coverage](tests/test_mcp_skills.py).

### Authentication, configuration, and elicitation

Every remote HTTP integration enables FastMCP's native OAuth capability. Before
constructing that provider, MIRA uses the MCP SDK's public authorization-server
metadata helpers to select the strongest advertised DCR token authentication
method in this order: `client_secret_basic`, `client_secret_post`, then `none`.
If metadata is unavailable, MIRA leaves the client metadata unset so FastMCP's
SDK default remains authoritative. Unauthenticated servers connect without
user interaction, while protected servers delegate discovery, browser consent,
PKCE, callback handling, token exchange, and refresh entirely to FastMCP. User
JSON has no OAuth field, and stdio integrations receive no HTTP
authentication.

MCP string values may contain explicit `${NAME}` references. Loading keeps
the normalized template for approval previews and fingerprints while building
a separate resolved configuration in memory for the connection. Resolution is
single-pass, never substitutes mapping keys, never writes resolved values, and
fails only the affected server when a referenced variable is missing.
`/reload-runtime` loads `.env` before rebuilding MCP connections so updated
values take effect.

Reusable prompt signatures stay compact as `<required> [optional]`. Prompts
with only required arguments use positional values; the presence of any
optional argument switches the whole invocation to `name=value` so omissions
cannot shift later values onto the wrong MCP argument.

MCP tool elicitation uses the adapter's native LangGraph interrupt payload.
Core sends that payload through the existing frontend request boundary and
resumes the same graph thread with the upstream `responses` mapping; terminal,
Textual, and ACP consumers only collect the requested form or URL decision.
Textual form mode projects the request's top-level JSON Schema properties into
native input, checkbox, select, and multi-select controls, validates required
and numeric values locally, then returns typed content without displaying the
raw schema in the ordinary prompt surface.

**Why:** The shared agent factory builds project resources twice, once per
mode. Starting MCP there would duplicate child processes, discovery, and
mutable health state. Manager-owned lifecycle methods also ensure Settings,
the MCP panel, autocomplete, reload paths, and shutdown observe and mutate the same
server registry. Eager advertised-capability discovery prevents a panel action
from changing server health and gives autocomplete, prompts, and attachments
the same settled startup view. Persisted user-event attachment metadata is
projected into LangGraph message metadata, which lets the implicit resource
reader enforce the attachment boundary without a second session allowlist.

FastMCP owns OAuth credentials and dynamically registered client information;
MIRA does not add its own token store or authentication state machine. With
FastMCP's default in-memory storage, credentials do not survive a MIRA restart.

Task-owned entry and exit are required by the AnyIO scopes used by remote HTTP
sessions. They also keep restart, disable, reload, and
shutdown deterministic if the requesting panel recomposes or closes.

**Where to check:** [agent/mcp/auth.py](agent/mcp/auth.py), [agent/mcp/configuration.py](agent/mcp/configuration.py), [agent/mcp/errors.py](agent/mcp/errors.py),
[agent/mcp/integration.py](agent/mcp/integration.py), [agent/mcp/manager.py](agent/mcp/manager.py), [agent/mcp/runtime.py](agent/mcp/runtime.py),
[agent/factory.py](agent/factory.py),
[ui/textual/app.py](ui/textual/app.py), [ui/textual/widgets/mcp_panel.py](ui/textual/widgets/mcp_panel.py), [ui/textual/widgets/autocomplete_input.py](ui/textual/widgets/autocomplete_input.py).

**Update this when:** MCP transport ownership, capability caching, attachment
authorization, or the Act/Plan rebuild boundary changes.

## Tracing and diagnostics

MIRA has two distinct diagnostic paths: local error and transcript artifacts for troubleshooting, and optional OTLP export of agent traces.

### Error reports and the diagnostic sidecar

**Decision:** MIRA treats the TUI as a friendly display layer, the trace
sidecar as an optional live plain-text stream, and automatic error reports as
durable failure artifacts.

**Why:** Some TUI exceptions are intentionally caught and rendered as concise
messages, so uncaught-exception hooks are not enough. Reports are written at
the boundaries that already catch one-shot and TUI turn failures, with a small
top-level backup for unexpected escaping exceptions. Reports use the current
session id whenever one exists and are only created when an exception happens.
They are durable diagnostics, not chat history, so `/clear-chat` and
`/clear-all-chats` leave them in place; `/clear-errors` is the explicit TUI
command for deleting `.mira/_errors/`.

The trace sidecar mirrors visible TUI activity such as startup progress, user
prompts, coalesced assistant text, tool calls, tool results, subagent
lifecycle, and system messages through a bounded current-session diagnostics
log. Trace transcript formatting is shared with one-shot terminal output, while
sidecar color remains display-only in the log tailer. The trace sidecar is not
the authoritative ordered transcript; saved session JSON is. It remains
optional, so MIRA keeps running if that window cannot open or is closed, and
normal non-trace TUI runs do not create live trace logs solely for successful
activity.

**Where to check:** [core/diagnostics/error_report.py](core/diagnostics/error_report.py), [core/diagnostics/logging.py](core/diagnostics/logging.py),
[ui/shared/trace.py](ui/shared/trace.py), [ui/shared/terminal/transcript.py](ui/shared/terminal/transcript.py), [cli/commands.py](cli/commands.py),
[ui/textual/app.py](ui/textual/app.py).

**Update this when:** Error artifact layout, reporting boundaries, diagnostic
log behavior, or trace-window behavior changes.

### OTLP trace export

**Decision:** LangSmith owns LangChain run collection and trace topology in
OTel-only mode. MIRA enriches those same LangSmith-created OpenTelemetry spans
with OpenInference semantic conventions before one standard batch processor and
OTLP/HTTP exporter. Backend-neutral endpoint, header, and profile-wide span
attribute templates stay in a bootstrapped `.mira/tracing.yml` profile registry.
`settings.yml` retains only enablement, the selected profile, and middleware-span
visibility. Only the selected runtime copy resolves environment references.

[core.execution.turns.run_user_turn()](core/execution/turns.py) defines MIRA's semantic tracing boundary. While the
MIRA-owned tracing runtime is active, each complete call opens one LangSmith
`chain` run named `MIRA Turn`; every LangChain invocation in that call inherits
the run through LangSmith context propagation. MIRA does not parent individual
graph, model, tool, subagent, or rubric spans. Consecutive calls therefore
produce separate roots, while all work inside one call shares one trace.
The root records the submitted visible text, the final visible aggregate
response, and the existing aggregate `TurnResult` usage through LangSmith's
RunTree API. OpenInference span kinds follow explicit LangSmith agent metadata
or the LangSmith run type; middleware names are not classification signals.
One call may now contain multiple PLAN revision graph runs followed by one ACT
graph run; these remain internal phases of the same submitted MIRA interaction,
with one persisted user message and one session turn increment.

**Why:** DeepAgents already emits the LangChain run structure users need.
LangSmith preserves DeepAgents and QuickJS parentage that a second callback tree
cannot reliably recover. The small semantic processor only augments attributes;
it never creates or reparents spans. OTel freezes attributes before processor
callbacks, so the processor uses the same `ReadableSpan._attributes` replacement
pattern as OpenInference's upstream conversion processors. That same processor
adds configured profile attributes to every span before downstream export. A
fresh LangSmith client, provider, processor chain, exporter, and resource
identity are installed on each full reload. MIRA temporarily enables LangSmith
callback collection, restores the user's prior environment on teardown, closes
the client, then performs a bounded provider flush and shutdown. Missing
optional dependencies and initialization failures are non-fatal Issues.

AgentMiddleware spans default to `hidden`; `full` preserves native
LangChain/LangGraph tracing. Suppression happens only while agent graphs are
constructed, at the two framework boundaries that create the noise:
`langchain.agents.factory.traceable` for wrap hooks and the outer compiled
`RunnableSeq` callback lifecycle for before/after nodes. Middleware callables,
graph writers, useful child work, and their natural surviving parentage remain
unchanged. Export-time filtering was rejected because it leaves broken parent
topology or requires rewriting it, and LangGraph's `TAG_HIDDEN` was rejected
because it does not suppress these raw spans. All private framework coupling,
shape checks, scoped patching, and construction locking are intentionally
quarantined in [tracing/middleware_spans.py](tracing/middleware_spans.py).

**Where to check:** [config/tracing.py](config/tracing.py), [tracing/bootstrap.py](tracing/bootstrap.py),
[tracing/semantic_processor.py](tracing/semantic_processor.py), [tracing/middleware_spans.py](tracing/middleware_spans.py), [core/execution/turns.py](core/execution/turns.py),
[config/runtime.py](config/runtime.py), [ui/textual/widgets/settings_panel.py](ui/textual/widgets/settings_panel.py), [pyproject.toml](pyproject.toml).

**Update this when:** tracing ownership, OTLP transport, reload behavior, or
secret-resolution boundaries change.

## UI architecture

The Textual application renders ordered session events and collects decisions; one-shot mode renders the same core lifecycle for terminal use.

### Textual and one-shot presentation

The Textual workspace follows the approved v34 probe's separate bordered
panels, native tab strips, compact composer, and anchored menus. `Workspace`
owns the tab registry and placement in `ui/textual/widgets/workspace.py`.
Its views share a stable layout parent: docking moves only native header tabs,
so live Inspector subscriptions, preview scroll positions, and prompt state
survive without reconstructing transcripts. Serialized tab mutations select a
surviving tab before removal and reject queued activation from removed tabs.
The small custom layout is needed because Textual 8.2.7 has no public operation
for reparenting a mounted widget between TabPanes.

`workspace_controls.py` owns the v34 interactions and dropdowns;
`workspace_surfaces.py` owns read-only file previews, composer controls, and the
disabled BTW placeholder. Production Chat, prompt/HITL, history, uploads, and
inspection remain the existing widgets and runtime paths. The model dropdown
uses `_apply_settings`; effective footer aliases are captured at successful
runtime installation or rebuild boundaries rather than inferred from selections.
BTW has no runtime or durable conversation state in this release.

**Decision:** The Textual TUI is the primary interactive experience. One-shot
terminal output uses a separate renderer. One-shot mode accepts literal prompt
text through `--prompt/-p` or any readable, non-empty UTF-8 text file through
`--file/-f`. Optional invocation-only rubric text comes from `--rubric` or
`--rubric-file`; it enables the existing rubric middleware in memory for that
one-shot run, uses the saved iteration cap, and does not persist a settings
change or formal-artifact state.

**Why:** The TUI can preserve chat order, tool calls, tool results, subagent
progress, settings, and session history in one place. The one-shot renderer
stays simpler for scripts and quick prompts.

Textual's inline activity presentation is owned by
`ui/textual/widgets/activity.py`, with bounded full-content previews in
`transcript_preview.py`. ChatLog retains its existing event/tool projection and
source widgets; the activity layer holds only display references, disclosure
state and local clocks. Chat and Inspector use those same components. Public
turn identities group Chat, while inspection user boundaries and public status
notifications define the child viewport's local presentation. No execution,
checkpoint or persistence ownership moves into the frontend.

Native Collapsible contents compose on first use and remain mounted thereafter.
Measurements rejected eager mounting of hidden historical details; hiding an
already opened detail preserves its editors and controls without repeated
removal/remounting. Native keylines supply border joins. Small custom title and
viewport-anchor handling is necessary for the right-aligned clock and very long
inline details. The approved probe is an isolated, uncommitted UX reference,
not production source. See the
[frontend architecture](docs/frontend-architecture.md#native-inline-activity-presentation)
and [validation report](tests/manual/phase3-native-validation.md).

### Tool and interrupt lifecycle

All tools share one underlying lifecycle for call identity, visible start,
completion or error, persistence, and replay. This includes the control
tools `ask_user`, `prepare_goal`, `prepare_plan`, `finalize_goal`, `finalize_plan`,
`show_goal`, and `show_plan`: their dedicated surfaces remain, but
no longer suppress the ordinary call/result block. The stable call id associates each surface outcome
with its original call, so the completed result updates that block in place and
two calls with identical output remain distinct.

TUI tool bubbles keep a compact, collapsed call preview in the transcript while
their complete arguments remain available through a native Textual
`Collapsible` and read-only `TextArea`. Expanded arguments soft-wrap, grow to
their rendered content up to a bounded height, and then scroll internally so
large file writes or eval programs remain selectable without dominating the
chat. In grouped transcripts that same editor appears directly inside the
activity disclosure; thinking and tool output have bounded previews and explicit
full-content controls. Complete source content is retained. Older unassigned
flat bubbles keep their existing compact output presentation. One-shot rendering
remains separate and unchanged.

Non-input menus, panels, reports, and diagnostic modals are passive when they
open: no widget receives initial keyboard focus, including a close control.
Surfaces whose purpose is immediate input, such as prompt/HITL editors, may
focus that input. Native disclosure interactions follow the proven tool-bubble
title behavior: automatic title height, stable padding and text style, and no
focus cursor styling. A target surface keeps its own requested hover palette;
the disclosure glyph, label, and row geometry remain fixed. Do not remove hover
feedback to address a glyph-rendering issue. Align the title sizing and state
rules with the tool-bubble disclosure instead.

When HITL edits a call, MIRA binds the decision back to the current-loop call
by stable id, with ordered tool-name matching only for idless compatibility.
The TUI and saved event replace the proposed arguments in place; immutable
one-shot output prints an explicit amendment before execution resumes.

Local `@file` mentions add ephemeral, tool-neutral model guidance containing
only normalized paths. Their contents are never injected. An explicitly named
reader takes precedence; otherwise the model chooses an appropriate available
read-only tool, so specialized readers are not contradicted by a hard-coded
`read_file` instruction.

Completed tool results update their original tool blocks before the overall turn
ends when the provider exposes a live terminal event. MIRA also consumes root
v3 `values` snapshots during every invocation and resume. The first snapshot is
the invocation baseline; later snapshots are compared by call id, with counted
name/output identities for idless error messages. A newly appended native
`ToolMessage(status="error")` is authoritative: MIRA recovers its matching AI
tool call from graph state when necessary, then sends both through the same
live recording and rendering path. This covers middleware-short-circuited and
unregistered calls that never create a tool-call completion handle. Repeated
full-state snapshots do not duplicate either event.

Successful Plan/Goal, `ask_user`, and MCP elicitation controls retain dedicated
interrupt-driven surfaces. Pinned LangGraph stringifies both successful
`interrupt()` control flow and ordinary failures into `ToolCallStream.error`, so
that projection cannot classify the value by native Python type. MIRA defers
those ambiguous projected errors until the runner reads the authoritative
native interrupt state: a native interrupt keeps the tool pending while its UI
collects a decision, and the absence of an interrupt flushes the projected value
as a visible failure. Native error `ToolMessage` values remain authoritative and
render immediately. Unexpected service, persistence, and UI failures remain
fatal.

Final graph-state recovery remains the fallback for providers that omit a live
terminal projection. Before each top-level turn MIRA
snapshots the checkpoint's existing lifecycle, then subtracts that occurrence-
aware baseline from the final graph state. Only lifecycle entries introduced by
the current turn are eligible for recovery, so complete checkpoint history
cannot recreate already-saved tool bubbles. Stable call ids are preferred;
idless entries use normalized call/result fingerprints and counts. If an
established checkpoint cannot be read, recovery is skipped rather than risking
historical duplication. Reopened sessions replay saved events in their order.
Native tool failures use the same path with explicit error status: terminal
watchers get a bounded chance to publish an already-observed error before an
overall stream failure propagates, and saved sessions replay the result with an
inline error label. Provider drafts without their final call id are promoted
FIFO by tool name when the stable id arrives, while distinct stable ids remain
separate retry attempts. If a turn ends before an invoked tool publishes a
result, MIRA freezes the tool's monotonic clock as cancelled or interrupted,
retires its live matching state, and stores that terminal status and duration
on the call event. Draft-only calls remain transient. A later authoritative
result clears the stop marker and becomes the durable terminal outcome.

### Status, commands, and inspection

Context pressure belongs to the top
operational status row; model identity, cumulative token totals, turn count,
and elapsed time remain in the bottom passive telemetry row. The operational
state is a fixed, bold badge with only Starting, Ready, Running, Cancelling, and
Error. Ready and Error use static terminal symbols; the other states share the
120 ms spinner. Startup detail remains in the main splash instead of introducing
a separate Loading state. Transcript bubbles are presentation-only and cannot
stop the working clock or change lifecycle state. Error remains sticky until a
real user-initiated recovery succeeds. If initial bootstrap fails, the prompt
admits a small local recovery command set and `/reload-runtime` retries the full
bootstrap path. A separate Goal/Plan button projects the retained artifact's
canonical status and reopens its exact bubble; it is disabled while runtime work
is busy. The badge and tool lifecycle text share muted semantic colors without
recoloring the entire header.

Harness response checks use the system/status blue palette in both Textual and
terminal traces. Warnings use a distinct orange palette rather than the user's
gold, while errors remain red and formal artifacts retain their own colors.

### Windows input and rendering

On Windows, MIRA pins Textual 8.2.7 and selects a narrow Windows driver adapter.
Textual's Win32 event monitor normally reduces each `KEY_EVENT_RECORD` to its
Unicode character before parsing, which loses the Shift state on Return in
classic Console Host. MIRA preserves Textual's existing parsing for every
other record, but encodes raw Shift+Return as Textual's enhanced
`shift+enter` sequence before that state is discarded. This boundary could
normalize other raw modifier combinations later, but MIRA currently limits it
to Shift+Enter.

The prompt owns only Enter submission and Shift+Enter newline insertion. The
application's priority Ctrl+C binding first copies Textual's screen-level
rendered selection, then falls back to the focused widget's internal selection,
and quietly consumes the shortcut if neither exists. Windows clipboard writes
use `CF_UNICODETEXT` directly while keeping Textual's in-process clipboard in
sync, so copying does not depend on terminal selection mode or OSC 52 support.
Non-Windows launches retain Textual's default driver and clipboard behavior.

Windows also replaces Textual's fractional scrollbar-edge glyphs with solid
cells. Textual still owns scrollbar sizing, colors, mouse actions, and scroll
state; MIRA changes only the renderer's sub-cell glyph table. This avoids tofu
or mojibake in older console/font combinations without changing non-Windows
rendering.

### Commands and inspection surfaces

TUI-only commands that need live app state stay in [ui/textual/app.py](ui/textual/app.py); for example,
`/settings` persists workspace settings before rebuilding agents, while
`/reload` reloads `.env`, current settings, and project resources before
rebuilding agents without restarting the session or MCP. `/reload-runtime`
adds the existing MCP lifecycle reload. Read-only process and agent
inspection is split across `/runtime`, `/tools`, `/memories`, `/skills`, and
`/subagents`; each command renders one focused section without rebuilding agents
or making a model/network request. `/help` keeps every command in one table but
groups related commands under visually distinct soft-blue section headers.
Native help and completion consume the existing Textual command metadata,
including the `/quit` alias and explicit `/continue` recovery command. Help
also receives the same detached public prompt/skill/Workflow catalog used by
completion; it never discovers servers or executes commands to list them.
Dynamic usage comes from its owning registry, including named optional prompt
arguments and free-form skill requests. Dispatch remains in its existing paths;
an inventory regression compares both the dispatcher and app-owned commands with
discovery, while keeping internal Workflow demos hidden.
`/session` stays separate because it
summarizes durable conversation state, including the current Goal or Plan.
`/new-chat` and the sidebar
`+ New` action create and switch to a fresh saved session without deleting the
current session. `/compact` is also TUI-only because it needs the active agent,
thread, checkpoint, and session store; it runs outside a normal model turn and
does not create synthetic assistant or tool messages.
Configuration and resource diagnostics share immutable `Issue` records ordered
as STARTUP, MODEL, MCP, and TOOL. `/issues` opens one view-only flat list of
initially collapsed rows; expansion shows location, details, and guidance.
Startup and reload emit at most one current-count toast and none when the list
is empty. Closing the screen never changes settings, resources, or sessions.

### Live subagent panel

The subagents bottom panel is live TUI state only. It opens for running
subagents and renders task, status, and elapsed time as fixed single-line
columns; task text yields width first and truncates with `...` when needed.
Its presentation uses Textual's native `Collapsible`, `OptionList`, and
`DataTable`: regular-only work gives the table the full width, while eval and
mixed work add a selectable group column and keep overflow inside the bounded
body. The expanded body reserves eight rows: one column header plus seven visible
items, then scrolls below fixed group/task headings. The selected group is
identified only by MIRA's `>` marker; the panel adds no hover, focus, or selection
backgrounds.

Each row keeps its own reported runtime. Group time is event-observed wall time
from that group's first row start through its last terminal row, so staggered
launches remain part of the batch clock while overlapping row runtimes are not
summed.

While work is active, the native disclosure control collapses the panel to an
animated summary and the close control is hidden. Runtime updates never override
the collapse choice of an already-visible panel. Hidden or reset state opens for
new subagent activity. Once all rows are terminal, `x` becomes available;
closing it hides but retains the current turn's rows, while the next prompt marks
completed state for reset by later activity.

While the panel owns live subagent progress, the chat log suppresses separate
task delegation and subagent bubbles so the running turn has one live progress
surface. The task rows belong in the panel, and delegation detail stays out of
the fixed operational header entirely.
Eval-created subagents are grouped in that panel by internal `eval_id`, but the
UI labels them as `Group 1`, `Group 2`, and so on.
When a parent eval result arrives, the panel reconciles any child rows that did
not receive a terminal event as cancelled, freezing their clocks and restoring
the close control without changing the reported outcome of completed children.
As the fixed panel opens or collapses, a tail-following transcript reanchors
after layout while a transcript that the user scrolled upward remains paused.

**Where to check:** [ui/textual/app.py](ui/textual/app.py), [ui/textual/widgets/issues.py](ui/textual/widgets/issues.py),
[ui/textual/widgets/context_report.py](ui/textual/widgets/context_report.py), [ui/textual/styles/mira.tcss](ui/textual/styles/mira.tcss), [ui/textual/platform/windows/input.py](ui/textual/platform/windows/input.py),
[ui/textual/platform/windows/driver.py](ui/textual/platform/windows/driver.py), [ui/textual/platform/windows/clipboard.py](ui/textual/platform/windows/clipboard.py), [ui/textual/widgets/](ui/textual/widgets/),
[ui/terminal/renderer.py](ui/terminal/renderer.py), [core/execution/streams/](core/execution/streams/), [tests/test_context_report.py](tests/test_context_report.py),
[tests/test_textual_app.py](tests/test_textual_app.py).

**Update this when:** Rendering responsibility moves, a new UI mode appears,
keyboard or clipboard ownership changes, or tool/subagent events are projected
differently.
