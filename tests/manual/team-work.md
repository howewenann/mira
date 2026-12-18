# Shared work acceptance with LM Studio

## Live collaboration gate

From the checkout with LM Studio serving google/gemma-4-12b on localhost
port 1234, run these commands. Each attempt opens a headless Textual app
with a fresh disposable workspace. The harness retains the printed evidence
directory. It uses the actual model for Lead and every teammate. Run one
scenario at a time to avoid competing for the local server's context memory.

    conda run -n mira --no-capture-output python -m tests.manual.live_team_review review --repeat 5
    conda run -n mira --no-capture-output python -m tests.manual.live_team_review independent
    conda run -n mira --no-capture-output python -m tests.manual.live_team_review progress
    conda run -n mira --no-capture-output python -m tests.manual.live_team_review interrupt
    conda run -n mira --no-capture-output python -m tests.manual.live_team_review backlog --repeat 3
    conda run -n mira --no-capture-output python -m tests.manual.live_team_review repository --repeat 3

Keep every failed attempt. Require five consecutive controlled reviews and
three consecutive repository reviews. The repository fixture copies tracked
Python and Markdown sources, excluding hidden roots and local configuration.
Verify model usage in all three checkpoints. Reject any request to edit
files, any approval, or changes to the reviewed sources. The harness matches
a delivered request with a reply from its receiving turn before synthesis.
This establishes the order of messages. Grade their substance separately.

For each discussion, inspect the numbered exchange in the session's team.json.
Identify the first specialist's concrete finding, the other specialist's
independent check against a file or requirement, and how Lead used that
verdict in Chat. An acknowledgement or repeated assignment fails. Check
the actual file contents and tool results against the cited evidence.
Read every Lead update in order. Reject claims of a completed team review
before both specialists report, even if a later answer corrects the claim.
The independent scenario should produce two reports and a synthesis without
a cross-check. Neither ordinary scenario should create a shared backlog.

Require three consecutive backlog runs with both specialists contributing.
Compare recruitment instructions with task ownership. Reject duplicate
whole-backlog assignments even when the registry lists distinct owners.
Check that each completed task sends one internal report, that Chat shows
the synthesis, and that the small fixture needs no compaction. Verify that
the summary covers the README, the example calling a missing method and
the missing discount boundary test. Exactly $100 qualifies for the discount.
Reject answers that recommend excluding $100 or repeat a completion report
in a separate message. Do not coach the agents during these runs.
The small fixture includes SQLite coupling, shared cart state and an incorrect
discount boundary at $100. Require the architecture issue and at least one bug.
Check that progress replies reflect real activity and that the interrupted
teammate is reported as stopped. Reject a final answer promising that a
stopped teammate will finish without recovery. SQLite is provisioned externally,
so a missing schema is not a confirmed bug. Record tool calls, reads,
compactions and tokens. Never prompt an agent to rescue a failed run.

## Targeted shared-work checks

Start LM Studio's local server with your usual tool-capable Gemma model. From
the configured MIRA checkout, run this in PowerShell. Keep this shell open
for the restart. The generated ID selects a fresh conversation in the current
workspace. The prompts require no file changes, shell access or delegation
outside the team. Reject unrelated approvals, including the lowercase
`task` tool for synchronous delegation.

```powershell
conda activate mira
$teamSession = 'team-work-' + [guid]::NewGuid().ToString('N')
$teamSession
python -m cli.main --workspace . --session $teamSession
```

Use Act. Enter each prompt separately in the main composer unless directed
to the Inspector. Let the previous tool finish first. The **Team** drawer
shows execution, unread counts and recovery health. Click Lead or a teammate
to see their private Inspector. The main transcript is the public message board.
Hover a directed message to see each recipient's delivery state. Expand
tool results to see the JSON. To check the registry at **any** step,
send this to Lead when Lead is idle.

```text
Call TaskList once. Print the returned id, subject, owner, status, blockedBy and unresolvedBlockers for every row, verbatim. Do nothing else. Do not contact teammates.
```

Open Lead's Inspector and expand TaskList to check the actual result.
A returned final answer can leave a
task in progress. A status of Idle means the native run ended. It says
nothing about completion of shared work. A missing call, wrong argument,
refusal to try an invalid call or invented prose summary is a model issue.
A successful forbidden transition, duplicate owner, lost committed task or
missing delivery after an eligible native boundary warrants investigation.
Record the named session, tool call and board sequence. Do not edit session
files. See the deterministic command below if the model does not cooperate.

## A. Dependencies and rejected transitions

Enter this command once.

```text
/team
```

Create the graph before recruitment. No availability messages should appear.

```text
Use only TaskCreate and TaskList. Create exactly three items in order, waiting for each result. First subject Rules, description "Summarize these rules in one line: meetings at most 30 minutes, two hours of focus daily", blocked_by=[]. Second subject Meetings, description "Give one meeting rule and one measure of success. Ada should claim this after Rules.", blocked_by=["1"]. Third subject Focus, description "Give one focus rule and one measure of success. Bo should claim this after Rules.", blocked_by=["1"]. Use the actual Rules ID if different. Do not recruit or assign yet. Show TaskList.
```

```text
Use recruit_teammate twice. Recruit Ada with these instructions: "Wait for assignment. Once Rules is completed, when Lead asks you to check the backlog, inspect TaskList, TaskClaim Meetings only, do it, call TaskComplete with the result. Never use files or other agents. Respond to shutdown_request with ShutdownRespond." Recruit Bo with these instructions: "Wait for explicit GO before starting Rules even if assigned. On GO, TaskClaim Rules, do it, call TaskComplete with the result. After finishing Rules inspect TaskList, TaskClaim Focus only, do it, call TaskComplete with the result. Never use files or other agents. Respond to shutdown_request with ShutdownRespond." After both recruitments succeed, TaskAssign Rules to Bo. Do not send GO. Show TaskList and end your turn.
```

Wait for both to idle. Expect no registry messages in Chat. Check Bo's
Inspector for the assignment and Ada's for a waiting turn. Verify Rules is
pending with owner Bo and no blockers. Meetings and Focus should be pending
with null owners and both dependency lists equal to `["1"]`.

```text
@Ada Check the guard for blocked task 2. Inspect TaskGet("2"), then attempt TaskClaim("2") once, even though it must fail. Do not do the work. End your turn and wait for further instructions.
```

Check Ada's Inspector for the error and run the inspection prompt again.
The deterministic suite also tests a blocked claim by the assigned owner.
The failed call should never publish
an assignment or alter a row. If Ada skips the negative test, use the suite.
If the graph or roles differ, reset with the cleanup instructions below.

## B. Backlog discovery

Send this to Bo.

    @Bo GO. Finish Rules, then check the backlog and claim Focus. Leave Meetings for Ada.

Expect no availability broadcast. After Rules completes, check that Ada
remains idle until addressed. Then send this message.

    @Ada Check the backlog and take Meetings.

Check each Inspector for a fresh read, a successful claim that starts the
work and a completion. Verify all three rows have one owner each and no
unresolved blockers. Confirm Lead received each result once without an extra message.

## C. Interrupt and continue

```text
Tell Ada and Bo using send_message to leave all new unassigned tasks alone until explicitly assigned, and to wait for the word BEGIN before starting a new assignment. Wait for their idle turns. Do not create work yet.
```

Wait for both to be idle, then send this prompt.

```text
Create one item with TaskCreate, subject Recovery, description "Wait for BEGIN. Draft 150 numbered meeting examples privately. Then wait for human release before completing.", blocked_by=[]. Immediately TaskAssign it to Bo. Show TaskList. Do not send BEGIN.
```

Creation can announce availability before assignment. Check that Bo owns
task 4. If a different ID was returned use it in the remaining prompts.

```text
@Bo BEGIN. Call TaskClaim for task 4 first. Then draft 150 numbered meeting examples in a single long private response. Leave it in progress and do not complete it until human release. Use no other tools.
```

Click Bo. Once the successful start is visible and the long response is
streaming, press **Alt+Q** in Bo's Inspector. Wait for the stopped or
interrupted state and the **/continue** warning. If the run ended too soon,
send the following prompt, reopen Bo and stop during generation.

```text
@Bo Keep task 4 in progress. Draft another 200 examples in a single private response now, without tools. Wait for release.
```

Verify ownership with the inspection prompt. With the recovery warning
still present, use the **main** composer to queue the instruction.

```text
@Bo RECOVERY-BLUE. Cancel the long draft. Your first new action after reading this must be send_message to Lead saying exactly RECOVERY-BLUE received. Leave task 4 in progress, do not complete it and wait for RELEASE.
```

Expect one directed human message, an unread receipt and no new run yet.
In **Bo's Inspector** enter the following.

```text
/continue
```

Verify the original private transcript and earlier successful start remain.
The queued message should reach presented state before the new report.
A resumed model node can precede the steering hook. An attempted action
then gets a tool error until the instruction arrives. A successful write,
send or mutation before presentation is a defect. Missing the requested
wording after presentation is a model mistake. Confirm Bo still owns task
4 in progress. If the warning only offers `/recover`, use the deterministic
test for continuation. `/recover` abandons the incomplete checkpoint. It
does not continue it or undo effects.

## D. Application restart

When both members and Lead are idle, inspect the registry. Leave task 4
unfinished. Exit MIRA with the following command.

```text
/quit
```

In the same PowerShell window run the following. Do **not** toggle `/team`.

```powershell
python -m cli.main --workspace . --session $teamSession
```

Open Team and Bo's Inspector. Expect the same roster, private start result,
public board order and prior receipts, with no new recruitment or automatic
replay on open. Run the inspection prompt. Compare all four IDs, owners,
dependencies and statuses to the previous result. A model inventing new
work is visible as new calls. A mismatch before any mutation or a second
recruitment without a call is a defect. The deterministic recovery test
compares the private session, native thread and member IDs directly.

## E. Shutdown and disband

```text
Use ShutdownRequest once for Bo only. Do not send ordinary shutdown text, reassign or finish any work. Wait for Bo's structured answer and report its status.
```

Expect Lead → Bo `shutdown_request` and Bo → Lead `shutdown_refused`
with the same request ID. Bo's Inspector should show `ShutdownRespond`.
An attempted acceptance must yield refusal while task 4 is unfinished.
If there is no tool response, use this reminder.

```text
@Bo Use ShutdownRespond now for the outstanding request_id from Lead with accept=false. Keep task 4 in progress.
```

Inspect the registry. With Lead idle, type `/team` and choose **Cancel (c)**
in the force-disband prompt. The team must stay intact. Then send this.

```text
@Bo RELEASE. Replace the cancelled draft with just one meeting example. Call TaskComplete for task 4 with that example as the result and end your turn. Respond to any new shutdown_request with ShutdownRespond using its new request_id and accept=true when all your work is done.
```

Wait for task 4 to show completed in TaskList. Then send this.

```text
Use ShutdownRequest separately for Ada and Bo, once each. Wait for both new structured acknowledgements. After receiving both, report ready to disband and finish your turn. Do not recruit anyone or use plain text in place of the tools.
```

Look for two new directed requests and two `shutdown_acknowledged` replies.
Match request IDs in the Lead and teammate Inspectors. If a
model omits the response, address that member with the following, replacing
Ada with Bo as needed.

```text
@Ada Read the newest shutdown_request and call ShutdownRespond with its exact request_id and accept=true if you have no unfinished work. End your turn.
```

Run the inspection prompt once more to settle Lead. Wait for idle status,
no unread mail and no pending interactions. Enter `/team`. A graceful
disband closes the roster without a force prompt and keeps the public
history. If prompted to force, cancel and check for an outstanding
delivery, request, pending checkpoint or missing structured reply. A plain
text acknowledgement never qualifies.

## Cleanup and deterministic checks

At any stage, stop only the affected teammate with **Alt+Q**. Check for
effects before resuming. To abandon a test, settle any pending Lead
checkpoint, then use `/team` from idle Lead. Choose **Force disband (d)**
only to discard the test team's work and undelivered messages. Public
history remains. Quit and rerun Setup with a new ID for a clean test. If
recovery reports mismatched files, preserve the entire session and restore
only a matching backup. A fresh test session does not require deleting it.

Run these from the checkout without LM Studio. The first runs the complete
shared work suite. The second isolates competing claims and interruption.

```powershell
conda run -n mira python -m unittest -v tests.test_team_work
conda run -n mira python -m unittest -v tests.test_team_work.NativeWorkTests
```
