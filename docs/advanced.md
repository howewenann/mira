# Advanced MIRA guide

This guide explains how to use MIRA's workspace features after completing the
[quick start](../README.md). For implementation choices and trade-offs, follow
the links to [Architecture Decisions](../ARCHITECTURE_DECISIONS.md).

## Table of Contents

- [Models, settings, and reloads](#models-settings-and-reloads)
  - [Choose models and context limits](#choose-models-and-context-limits)
  - [Apply changes safely](#apply-changes-safely)
- [Project resources](#project-resources)
  - [Customize memories, skills, subagents, and tools](#customize-memories-skills-subagents-and-tools)
  - [Use reusable local prompts](#use-reusable-local-prompts)
- [MCP servers, tools, resources, and prompts](#mcp-servers-tools-resources-and-prompts)
  - [Configure and approve a server](#configure-and-approve-a-server)
  - [Use discovered capabilities](#use-discovered-capabilities)
  - [MCP Skills Lifecycle](#mcp-skills-lifecycle)
  - [Checkpoint refresh for MCP Skills](#checkpoint-refresh-for-mcp-skills)
- [Tools and execution environments](#tools-and-execution-environments)
  - [Choose a custom tool runtime](#choose-a-custom-tool-runtime)
  - [Enable shell execution and understand approval](#enable-shell-execution-and-understand-approval)
- [Plans, Goals, and sessions](#plans-goals-and-sessions)
  - [Develop and run a Plan](#develop-and-run-a-plan)
  - [Create and run a Goal](#create-and-run-a-goal)
  - [Resume sessions and compact context](#resume-sessions-and-compact-context)
- [LangGraph Workflows](#langgraph-workflows)
  - [Build a Workflow with a MIRA agent](#build-a-workflow-with-a-mira-agent)
  - [Use the execution context](#use-the-execution-context)
- [OTLP tracing](#otlp-tracing)
  - [Configure an export profile](#configure-an-export-profile)
  - [Reload and troubleshoot tracing](#reload-and-troubleshoot-tracing)
- [Safety, storage, and diagnostics](#safety-storage-and-diagnostics)

## Models, settings, and reloads

Models and workspace policies are separate. MIRA creates `.mira/models.yml` for
ordered, named model profiles, and `.mira/settings.yml` for assignments and
behavior. Open `/settings` to manage models, tool policy, execution environments,
Git protection, dynamic eval subagents, planning todos, rubric grading, and
tracing. `/models` opens the model part of Settings directly.

### Choose models and context limits

Assign a Main model first. Rubric, Summarization, and raw-subagent assignments
can inherit Main when left null. An explicitly named but missing profile is an
Issue, not a fallback. `${NAME}` is the supported environment reference syntax
in model profile values; MIRA reports unresolved or malformed references,
including `${env:NAME}` and `$${NAME}`. The usable context limit is the smaller
of the Settings cap and trustworthy model/provider metadata. See
[configuration and resource ownership](../ARCHITECTURE_DECISIONS.md#configuration-and-project-resources)
for the precedence and reload rules.

### Apply changes safely

After changing `.mira/` resource files or settings on disk, run `/reload` to
reread the environment, workspace configuration, and non-MCP project resources
and rebuild agents. Run `/reload-runtime` when MCP connections or tracing must
also be recreated. Settings changes use the active application path; model
changes rebuild the Act/Plan agents without restarting MCP. Use `/runtime` to
inspect the effective model and connection, and `/issues` for configuration
errors. Neither inspection command asks the model a question.

## Project resources

MIRA loads bundled defaults and then active project resources. A project memory,
skill, subagent, or tool with the same name replaces its bundled counterpart,
except for the protected `validate_skill` checker described under
[Tools and execution environments](#tools-and-execution-environments).
Examples under `.mira/examples/` are inert until you copy them into an active
resource directory.

```text
.mira/
  models.yml
  settings.yml
  mcp/
    mcp.json         # active MCP configuration
    example.json     # inert examples
    schema.json      # supported contract
  prompts/           # recursive Mustache prompt files
  memories/          # always-on Markdown context
  skills/            # DeepAgents SKILL.md folders
  subagents/         # Python SUBAGENTS definitions
  tools/             # active custom tools
  workflows/         # launchable Python Workflow factories
  examples/tools/    # inert tool examples
```

### Customize memories, skills, subagents, and tools

Put always-on Markdown context in `memories/`, `SKILL.md` folders in `skills/`,
Python `SUBAGENTS = [...]` definitions in `subagents/`, and custom Python tools
in `tools/`. `/memories`, `/skills`, `/subagents`, and `/tools` show what was
loaded and which defaults were replaced. Project tool files load independently:
a failed file is omitted, appears in `/issues`, and is retried on `/reload`.
Newly discovered subagents are disabled by default except `general-purpose`;
use Settings to enable them. The [resource rules](../ARCHITECTURE_DECISIONS.md#resource-discovery-and-replacement)
describe collisions, replacement, and execution boundaries.

### Use reusable local prompts

Put Mustache prompt files under `.mira/prompts/`. Path components become a
slash command separated by `__`: `prompts/review/python.md` is available as
`/prompt__review__python`. Run `/prompts` to see the effective commands.
Colliding names are excluded and reported in Issues. This directory is for
prompt templates; it does not load a memory or tool.

## MCP servers, tools, resources, and prompts

MCP connects MIRA to separately configured servers. A server can advertise
tools, reusable prompts, fixed resources, and skills; each capability is optional.
MIRA discovers supported capabilities when the connection starts, then exposes
the allowed results to the current mode. The [MCP architecture](../ARCHITECTURE_DECISIONS.md#mcp-integration)
explains lifecycle and trust boundaries.

### Configure and approve a server

Edit `.mira/mcp/mcp.json`, the active file. For example, these are a local stdio
server and a remote Streamable HTTP server:

```json
{
  "mcpServers": {
    "local": {
      "type": "stdio",
      "command": "python",
      "args": ["/absolute/path/to/server.py"],
      "env": {}
    },
    "remote": {
      "type": "http",
      "url": "https://example.com/mcp",
      "headers": {"Authorization": "Bearer ${REMOTE_MCP_TOKEN}"}
    }
  }
}
```

Replace the illustrative paths and endpoint with a real server. The shipped
`example.json` is never loaded; `schema.json` documents accepted keys. MCP
string values may reference `${NAME}`. MIRA keeps templates on disk and in the
approval preview, then resolves a separate copy in memory for the connection.
A missing variable fails that server, not the entire MIRA runtime. Use
`/reload-runtime` after editing server configuration or environment values.

Local and remote servers require launch/use approval before first use. The
approval preview shows the command or URL and environment or header names.
Allow approves that server configuration for this process; Always allow saves
the approval fingerprint in Settings. A changed configuration needs approval
again. Server and tool enablement and Plan access are separate Settings
controls. Use `/mcp` to inspect server state or restart a server. Remote HTTP
servers use FastMCP's browser OAuth flow when protected. With its current
default in-memory storage, OAuth credentials do not survive a MIRA restart.

### Use discovered capabilities

MCP tool names look like `mcp__local__search`; tool policy still controls
whether the agent may use them. Fixed resources appear in `@` completion as
`@mcp__<server>__<exact-uri>` and are read on demand. MCP prompts appear as
`/mcp__<server>__<prompt>`. For a prompt with only required arguments, pass
positional values. If it has any optional arguments, use `name=value` for all
supplied values and quote values with spaces. `/prompts` lists the available
prompt commands. Some tools can request a form or URL decision during use;
answering that request resumes the same interrupted turn.

Servers advertising the MCP Skills extension (SEP-2640) also expose portable
`SKILL.md` packages. `/mcp` shows their Skills inventory and diagnostics; `/skills`
shows effective server-qualified names and MCP sources. Use the corresponding
`/skill__<qualified-name> [request]` command to pin instructions with the ordinary
skill workflow. Local and bundled skills remain available.

Skills discovery uses `skills/list` and `skills/get`, so publishing ordinary MCP
Resources alone does not publish a skill. Skills need no MIRA-specific metadata.
Their instructions and supporting files use normal `read_file` paths under
`/mira-mcp/skills/`; they are read-only and require the existing MCP server
approval. Tool permissions still apply to every tool mentioned by a skill.
Static file manifests are checked against raw content sizes and SHA-256 hashes;
dynamic resources are read within their skill directory without hash checks.
Files over 10 MiB are rejected. Discovery errors appear in the MCP panel while
working capabilities remain available.

### MCP Skills Lifecycle

MIRA loads MCP skills in two stages: it first fetches their instructions from the
server, then makes them available through the same skill system as local skills.

1. MIRA connects asynchronously to an approved MCP server.
2. FastMCP discovers advertised skills through `skills/list` and `skills/get`.
3. MIRA downloads each `SKILL.md`, validates it, and caches its content in memory.
4. MIRA synchronously builds its resources and mounts the MCP Skills virtual
   backend at `/mira-mcp/`.
5. DeepAgents' existing `SkillsMiddleware` discovers skills from those cached
   files, alongside local and bundled skills.
6. The skills become available through `/skills`, `/skill__...`, and ordinary
   `read_file` paths. Full instructions are disclosed when read or pinned.
7. Supporting files stay on the server and are fetched asynchronously on demand.

The prefetch bridges two kinds of work: MCP requests are asynchronous, while
MIRA's DeepAgents resource assembly is synchronous. Caching `SKILL.md` first
lets assembly read it immediately, without nesting an event loop inside an
already running loop. Only `SKILL.md` is prefetched; supporting files remain
remote. For dynamic manifests, use supporting paths referenced by the skill
instructions because the manifest cannot enumerate their filenames.

Restart a server or use `/reload-runtime` to fetch updated skill instructions
and manifests. Editing a server skill does not trigger automatic rediscovery.
See the [implementation decisions](../ARCHITECTURE_DECISIONS.md#mcp-hosted-skills)
for integrity checks, identities, and ownership.

### Checkpoint refresh for MCP Skills

DeepAgents saves discovered skill metadata in the conversation checkpoint.
MIRA **checks the generation at the start of each normal turn** to decide
whether that metadata needs refreshing. It does **not rediscover skills on
every turn** or request `skills/list` and `skills/get` each time you send a message.

For example, follow one conversation through these steps:

1. **First new turn after agent construction:** MIRA sends
   `skills_metadata = None`, asking `SkillsMiddleware` to refresh the skill list.
   MCP entries come from the prefetched `SKILL.md` cache. MIRA then remembers
   this conversation in `mira_skills_refreshed_threads`, its set of conversations
   already refreshed for that agent. This also applies when reopening a checkpoint.
2. **Next turn, nothing changed:** MIRA checks `skills_generation`, the value
   identifying current MCP skill availability. Since it has not changed and this
   conversation already refreshed, DeepAgents reuses the checkpointed metadata.
3. **A server restarts or is disabled:** The generation changes. When MIRA sees
   the change, it clears the set of refreshed conversations. Rebuilding an agent
   also starts that set empty. Lost connections can trigger a refresh too.
4. **First new turn after that change:** MIRA sends `skills_metadata = None`
   again. The middleware refreshes from the current backend view, picking up
   updated skills or excluding unavailable servers, then MIRA remembers the
   conversation as refreshed again.
5. **Following turns, no further changes:** MIRA keeps checking the generation
   but reuses the metadata. It does not download `SKILL.md` again just because a
   new turn starts; server connection/restart or runtime reload performs that work.

Refreshing metadata does not clear conversation messages or checkpoint history.
An incomplete-turn resume continues its saved execution with the existing
resume semantics; it does not become a new discovery turn. If a refresh is
pending, it remains pending until the next normal new turn. Supporting-file
reads remain asynchronous requests to the server, independent of this metadata
cache. See [checkpoint refresh details](../ARCHITECTURE_DECISIONS.md#mcp-skill-checkpoint-refresh)
for the runner and factory code paths.

## Tools and execution environments

General Settings lists **Core Tools (Read-only)**, **Core Tools (Actions)**,
and **Additional Tools**. Additional tools appear in alphabetical order.
Access uses the same layout for individual Plan, PTC and Rubric permissions.

**Reset to default**, beside Reload runtime, asks for confirmation and resets
only the active tab. General resets system, tracing, Git preference, execution
environment, and built-in Enable/Allow values while preserving Access. Models
clears assignments and subagent overrides; Main becomes unset until selected
again, without changing model profiles. Custom Tools resets discovered tools'
Enable/Allow values. MCP resets server/tool Enable/Allow preferences and saved
trust; connections stop and enabled servers wait for normal approval through
Connect/Restart. Access resets Plan/PTC/Rubric grants without changing Enable,
Allow, or server approval. Project files and server definitions are retained.
Tracing changes may still require Reload Runtime, as the status message explains.

You can edit your own skills and create custom tools, but a custom tool named
`validate_skill` cannot replace MIRA's trusted validator. MIRA registers this
read-only checker separately so its safe access in Plan, PTC, and Rubric cannot
be given to arbitrary project code.

MIRA distinguishes a tool's Python runtime, the project file backend, and the
human approval policy. Enabling one capability does not automatically allow
every tool to call it. See [tools and permissions](../ARCHITECTURE_DECISIONS.md#tools-permissions-and-execution)
for the boundaries.

### Choose a custom tool runtime

Ordinary LangChain `@tool` functions run in MIRA's Python environment. Use
`mira_tool_api.project_tool` when the function body needs the configured project
Execute Environment. Keep project-only imports inside the function: discovery
still imports the containing file in MIRA. The child environment does not need
MIRA or LangChain installed. Start with the generated examples under
`.mira/examples/tools/`, then place active tools in `.mira/tools/`.

If a project tool file fails to load, its tools are omitted and `/issues`
explains the failure. Repair the file and run `/reload`. Ordinary exceptions
from an enabled workspace tool become model-visible error results; interrupts
and turn cancellation retain their native control flow.

### Run Python tests

The bundled `pytest` tool runs the selected Python environment's
`python -m pytest` without enabling shell execution. Ask for a workspace
directory, test file or node ID such as `tests/test_board.py::test_move`.
The default path is `tests`. A keyword expression filters tests and
`stop_on_failure` stops after the first failure. The tool limits the run to
120 seconds and returns the output tail. Install pytest in the selected
environment if it is missing.

Review the test code, local plugins and fixtures before approval. They can
modify files and access host resources. Configure the tool under **Additional Tools**. Approval is required by default.

### Enable shell execution and understand approval

Enable `execute` in Settings to switch the project backend to a local shell.
Choose the system shell, a named Conda environment, a Conda prefix, or a virtual
environment. Additional inherited environment variables are an allowlist of
*names*; their values come from the current process. MIRA does not inherit the
entire host environment into shell commands.

Dangerous built-in tools and newly discovered project tools require human
approval unless their Settings policy explicitly allows them. Plan mode is
read-only even if shell execution is enabled. `write_file` creates or fully
replaces a file; `edit_file` changes targeted text; recursive `delete` is
action-only and follows its approval policy. Tool enablement, always-allow
approval, Plan, programmatic tool calling (PTC), and Rubric access are distinct
policies. Review the proposed call before approving it; cancelling a review
returns to the same question, while Alt+Q cancels the outer turn.

## Slash commands and frontend availability

The interactive Textual app (`mira`) supports the following native commands.
`/help` and `/` completion share their names, descriptions and usage metadata;
selecting a completion inserts only the command token, without a trailing space.
`/quit` is an alias of `/exit`. Required arguments use `<...>`; optional arguments
use `[...]`.

| Purpose | Commands and behaviour |
| --- | --- |
| General | `/help` shows keys, completion, usage and commands; `/mira` adds a fresh splash; `/session` shows the current conversation; `/exit` or `/quit` exits. |
| Inspection | `/context-report` shows context usage; `/runtime` shows the active connection and launch options; `/tools`, `/memories`, `/skills` and `/subagents` list effective resources; `/issues` shows configuration/resource problems; `/prompts` lists local/MCP prompts; `/mcp` opens server status and controls. |
| Workflows and modes | `/workflows` lists registered Workflow commands and inputs; `/plan [prompt]` enters persistent read-only Plan mode and optionally sends a request; `/act` returns to Act without implementing a Plan. |
| Plans | `/plan-show` opens the retained Plan for review or implementation. `/plan-clear` removes it. |
| Goals in Chat | Use `/goal <prompt>` to create a Goal, `/goal-show` to reopen it and `/goal-clear` to remove it. |
| Configuration | `/settings` opens General settings; `/models` opens model management; `/reload` rereads configuration/resources and rebuilds agents; `/reload-runtime` also restarts MCP. |
| Recovery and context | `/continue` resumes an interrupted operation, `/recover` abandons unfinished execution, and `/compact` summarizes older context. |
| Chat and history | `/new-chat` starts another saved chat; `/clear` clears only the display; `/clear-chat` clears the current saved transcript; `/clear-all-chats` deletes saved chats/compaction archives and leaves the active chat empty. |
| Local cleanup | `/clear-uploads` deletes the current chat's uploads; `/clear-all-uploads` deletes workspace uploads; `/clear-errors` deletes workspace error reports; `/clear-prompts` clears input history. These and the saved-chat clearing commands ask for confirmation. |

Registered commands use the existing public catalog in both completion and
`/help`. Help lists already discovered entries without contacting servers;
`/prompts` refreshes lazy MCP prompt discovery. Available names depend on the
workspace and connected servers:

| Family | Usage |
| --- | --- |
| Local prompt | `/prompt__<path-components> <required-argument> ...` |
| MCP prompt | `/mcp__<server>__<prompt> <required-argument> ...` |
| Skill | `/skill__<qualified-name> [request]`; the request is free-form text. |
| Workflow | `/workflow__<name> required=<value> [optional=<value>]`; follow the discovered input types. |

Prompts with only required arguments take positional values. If a prompt has
any optional arguments, **all** supplied values use `name=value`; help and
completion show that form, for example
`/mcp__github__review repo=<repo> pr=<pr> [focus=<focus>]`. Quote values with spaces.
Prompt/workflow argument validation and execution are unchanged.

The one-shot CLI (`mira -p ...` or `mira -f ...`) accepts task text, not Textual's
native slash-command language. Use `mira --help` for CLI options, including
`--resume/-r`, `--session/-s`, `--workspace/-w`, `--direct/-d`, `--trace/-t`,
`--rubric` and `--rubric-file`. ACP transport uses `--acp` and optional
`--listen HOST:PORT`; see the [ACP guide](../protocols/acp/README.md).
Its existing local/MCP prompt expansion remains
available. Explicit skill pinning and Workflow slash launching are currently
Textual capabilities, not one-shot CLI features. For checkpoint recovery,
reopen the saved session in Textual with `mira --session SESSION_ID`, then
use `/continue` or `/recover`.

ACP stdio and HTTP accept text prompts and protocol mode/configuration requests;
they do not advertise or dispatch the Textual slash-command catalog. Python API
consumers choose their own command language and explicitly call public operations
such as `prepare_input`, `run_workflow` or `continue_incomplete`. The developer
`examples/mira_api/full_frontend.py` loop has its own `/sessions`, `/runtime`,
`/context`, `/compact`, `/workflows`, `/workflow__...`, `/inspections`, `/inspect ID`,
`/resume-pending`, `/continue-incomplete` and `/quit` conveniences; these are not
additional MIRA Textual commands.

`/workflow-demo` and `/workflow-demo-phase2` remain internal fixture demos and
are intentionally absent from help/completion. `/model`, `/config` and `/plans`
are unsupported names, not aliases.

## Plans, Goals, and sessions

Use a **Plan** when you want to review an approach before implementation. Use a
**Goal** when you want to specify an outcome and its Success Criteria while
letting Act choose the approach. MIRA retains one current Plan *or* Goal, and
the proposed artifact is reviewed before it replaces existing formal work.
The [Plan and Goal architecture](../ARCHITECTURE_DECISIONS.md#plan-and-goal-architecture)
explains the stages, graph threads, and rubric behavior.

### Develop and run a Plan

```text
/plan Add a search command for saved sessions
```

`/plan` alone enters the same persistent read-only conversation; `/plan <prompt>`
also sends a request. Continue discussing requirements in that mode. When MIRA
prepares a formal Plan, it generates Success Criteria, presents the Plan bubble,
and waits for review. Choose **Revise** and provide feedback to update the
draft; choose **Implement** to switch to Act and start the approved work;
**Close** retains the Plan without running it; **Clear** discards the draft.
Use `/plan-show` to reopen a Plan and **Implement** to run it again.
Use `/plan-clear` to remove it or `/act` to return to Act without running it.

In Agent Teams, Lead plans with you while teammates stay in Act. Implement
sends the Plan to Lead. The full request appears in Lead's Inspector. Lead
verifies the result against the Success Criteria and may delegate review.
Automatic Rubric evaluation is disabled in teams.

### Create and run a Goal

```text
/goal Saved sessions can be found by title and opened from search results
```

`/goal <prompt>` prepares a criteria-only Goal on a separate read-only planning
thread without changing the current Act/Plan mode. Review its Objective and
Success Criteria, then choose **Revise**, **Implement**, **Close**, or **Clear**
in the Goal bubble. Use `/goal-show` to reopen it or `/goal-clear` to remove it.
Goals remain available when you return from Agent Teams unless you replace
one with a Plan.

Each session keeps one Plan or Goal. Close and Implement accept a new document
and replace the previous one. Clear on a draft leaves the previous document
intact. In Chat, each Implement uses your current Rubric settings. You can
review the grading results and select Implement again after a failed check.

### Resume sessions and compact context

MIRA saves sessions under `.mira/_sessions/`. `/new-chat` creates a new saved
chat without deleting the old one. History rows, including inline rename, show
the creation time in your local timezone; legacy records without a valid creation
time use their last update time. Rows still sort by last activity, with pinned
conversations first. Start MIRA with `--resume` to reopen the
most recent session or `--session <id>` for a specific session:

```bash
mira --resume
mira --session SESSION_ID
```

Pending approval or question interrupts are shown again on reopening. Once the
execution has stopped, use `/continue` to resume an interrupted operation or
`/recover` to abandon unfinished work and submit new instructions. Review any
possible side effects before continuing. Recovery keeps conversation history and
completed actions. `/compact`
immediately applies the active DeepAgents summarization policy to older
context; it does not erase the saved transcript. Use `/context-report` to
inspect current context pressure. See [sessions](../ARCHITECTURE_DECISIONS.md#sessions-and-persistence),
[handoff](../ARCHITECTURE_DECISIONS.md#conversation-handoff), and
[compaction](../ARCHITECTURE_DECISIONS.md#context-management-and-compaction).

### Agent teams preview

In the Textual interface, select **Enable Team mode** in the Team drawer
or enter `/team`. Use `/team <prompt>` to enable the team and send the prompt
in one step. With a team already enabled this sends to Lead and keeps the team.
The bundled `agent-teams` skill describes how to coordinate parallel work.
Ask Lead to recruit specialists and summarize
their findings. Recruitment starts the work. Teammates return results to
Lead automatically. Lead's final answer appears in Chat. Use a shared task
list when several people need to claim work or track dependencies.

Address @Lead or a teammate by name, or use @everyone for the current roster.
Directed messages are visible in Chat. Select a pending notice to review the
request in the agent's Inspector. Answering a question keeps the usual reply
destination. The board does not automatically copy the question or answer,
but an agent may refer to your answer in its response. A second /team disbands
an idle team. Confirm before stopping unfinished work. Public history is retained.

After a teammate stops, open its Inspector to **Continue**, **Restore request**,
or **Recover** as available. **Recover** abandons only that teammate's unfinished
execution and keeps the same teammate available for new assignments. Existing
queued messages and other teammates' requests stay available.

If a failed teammate owns unfinished work, resolve any pending recovery in
its Inspector. Ask Lead to recruit a replacement, review partial changes and
transfer the original task ID to the idle replacement. Dependent work remains
blocked until the replacement completes that task.

## LangGraph Workflows

A MIRA Workflow is an ordinary LangGraph graph. Your Python code owns its
state, nodes, edges, branches, loops, reducers, and input/output mapping. The
running application exposes `application.workflows` for building a graph with
configured MIRA subagents and tools. This is useful when a repeatable task
needs structured intermediate state rather than one free-form agent turn.
Runnable examples are under `.mira/examples/workflows/`; see
[workflow ownership](../ARCHITECTURE_DECISIONS.md#workflows-and-subagents).

### Build a Workflow with a MIRA agent

`mira.agent(...)` creates an independent, workflow-local specialization of a
configured subagent; it does not change the reusable base. The default base is
`general-purpose`. The selected base determines the model. `tools=None`
inherits its tools, while `tools=[]` selects none. Tool replacements use MIRA's
normal resolver. Configure and select another subagent by name if the Workflow
needs a different model.

This graph maps a domain-shaped `topic` into an agent message, then maps the
agent response back into `research`:

```python
from typing import NotRequired, TypedDict

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from mira import MiraContext


class InputState(TypedDict):
    topic: str


class State(InputState):
    research: NotRequired[str]


def workflow(mira):
    researcher = mira.agent(name="researcher", system_prompt="Research carefully.")

    async def research(state: State) -> dict[str, str]:
        result = await researcher.ainvoke(
            {"messages": [HumanMessage(state["topic"])]}
        )
        return {"research": result["messages"][-1].text}

    graph = StateGraph(State, input_schema=InputState, context_schema=MiraContext)
    graph.add_node("research", research)
    graph.add_edge(START, "research")
    graph.add_edge("research", END)
    return graph.compile()

```

Save this factory in `.mira/workflows/research.py`, then reload and launch it
from the TUI:

```text
/reload
/workflows
/workflow__research topic="pineapples"
```

The file name determines the command name; `/workflows` shows the required and
optional arguments from the graph's `input_schema`. From Python code that
already has a running `application`, the same factory can be invoked directly:

```python
graph = workflow(application.workflows)
result = await graph.ainvoke(
    {"topic": "pineapples"}, context=application.workflows.context
)
```

The dedicated `input_schema` defines a discovered Workflow's launch arguments.
The node does the state mapping explicitly; MIRA does not provide a Workflow
DSL or automatic domain-state adapter. User code also owns parallelism and
`Send()`. If the state already follows the
agent's `messages` contract, direct insertion such as
`graph.add_node("worker", mira.agent())` also works.

For a standalone LangGraph + DeepAgents version, replace `mira.agent(...)`
with `create_deep_agent(model=model, ...)` and omit MIRA's `context_schema` and
execution `context`. The graph topology and state mapping can remain the same.
A standalone DeepAgents agent may have its own `task` tool and nested subagents;
a `mira.agent(...)` worker is specialized from MIRA's configured environment.

### Use the execution context

Nodes can request `Runtime[MiraContext]`, and ordinary LangChain `@tool`
functions receive `ToolRuntime`. Both can use
`runtime.context.tools["..."]` and `runtime.context.agents["..."]`. This is a
capability-bearing API for trusted in-process Python. Direct context-tool
calls implement an already-invoked trusted operation and do not open a second
HITL prompt. Disabled tools, backend rules, unavailable MCP capabilities, and
other hard restrictions still apply. Delegated agents use native DeepAgents
task execution. Intermediate Python values can pass directly between
capabilities without entering the parent model messages; marked nested-call
payloads are redacted by MIRA's trace export policy. Workflows that use these
MIRA context capabilities are intentionally coupled to MIRA.

## OTLP tracing

Phoenix 21 supports FastMCP 4 in the same environment. Its default loopback
server keeps authentication disabled unless explicitly configured; non-loopback
deployments now enable authentication by default and require exporter
credentials. `phoenix serve --host` was removed; use `PHOENIX_HOST` instead.
Before upgrading an existing Phoenix deployment, review the
[upstream migration guide](https://github.com/Arize-ai/phoenix/blob/arize-phoenix-v21.0.0/MIGRATION.md).

Optional OTLP tracing exports agent runs to a selected OTLP/HTTP destination.
This differs from `--trace`, which opens a local diagnostic transcript. Install
the optional tracing runtime first:

```bash
pip install "mira[tracing]"
```

### Configure an export profile

MIRA creates `.mira/tracing.yml` once with Phoenix, MLflow, and LangSmith
examples. Add a complete profile there, then select it in `.mira/settings.yml`:

```yaml
# .mira/tracing.yml
profiles:
  corporate:
    endpoint: https://example.com/otel/v1/traces
    headers:
      Authorization: "Bearer ${TRACE_TOKEN}"
      tenant: my-team
    span_attributes:
      deployment.environment: production
```

```yaml
# .mira/settings.yml
tracing:
  enabled: true
  profile: corporate
```

Existing profile registries are not overwritten. Environment references stay
literal in the file and Settings preview; MIRA resolves the selected profile's
in-memory copy when it builds OTLP export. Supply referenced values before
startup or `/reload-runtime`. Phoenix is the recommended local viewer, while
LangSmith and compatible custom destinations use the same profile contract.

### Reload and troubleshoot tracing

`/reload-runtime` closes the current OTel-only LangSmith client and OTel
provider, then builds the selected exporter again. LangSmith supplies the
LangChain and DeepAgents trace tree; MIRA adds OpenInference span kinds,
structured inputs and outputs, model messages, tool attributes, and token
counts before standard OTel batch export. It temporarily sets the LangSmith
callback activation values and restores the previous process values on reload,
disable, or shutdown. Missing optional dependencies appear in Issues with the
install command; exporter connection errors follow OpenTelemetry behavior and
do not stop the agent. See [tracing design](../ARCHITECTURE_DECISIONS.md#tracing-and-diagnostics).

## Safety, storage, and diagnostics

MIRA reports missing Git protection as a startup Issue while keeping the
workspace usable; Settings can initialize a repository if you choose. Dangerous
tools require approval unless explicitly allowed. Error reports are written
under `.mira/_errors/` only for failures, and `/clear-errors` removes them.
`--trace` opens the local diagnostic transcript at `.mira/_logs/mira.log`; this
is separate from OTLP agent tracing. `/runtime`, `/session`, `/tools`,
`/memories`, `/skills`, and `/subagents` inspect current state without a model
request. Contributor rules are in [AGENTS.md](../AGENTS.md), design rationale
in [Architecture Decisions](../ARCHITECTURE_DECISIONS.md), and manual scenarios
in [tests/manual/prompts.md](../tests/manual/prompts.md).
