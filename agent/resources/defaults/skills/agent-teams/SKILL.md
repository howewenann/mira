---
name: agent-teams
description: Coordinate persistent MIRA teammates for parallel implementation, dependent tasks, peer discussions and integration reviews.
---

# Agent Teams

Use an ordinary subagent for an independent one-off question. Use a team when
people need to exchange findings, share tasks or wait for another assignment.
If the team tools are unavailable, tell the user how to enable Team mode with
`/team` or `/team <prompt>`. Only the user enables the mode.

## Divide the work

As Lead, inspect the workspace and agree on shared interfaces before parallel
edits. Give each specialist a distinct scope, owned files, expected results
and the user's constraints. Recruit each named specialist once. Omit
`task_id` for immediate work that does not need tracking.

For example, agree on an API contract so backend and frontend can proceed
independently. For tracked work, create each task once with `team_work_create`.
If a review needs finished files, create the build first and use its returned
ID in the review's `blocked_by`. Pass the returned `task_id` to
`team_work_assign` for an existing teammate or `team_recruit` for a new
specialist. The reviewer starts when all prerequisites are complete.

## Collaborate

Name the other participants when requesting a discussion. Ask one peer to
send a specific claim and another to challenge it directly using
`team_message`. Keep reviews read-only unless edits are requested. Compare
the documented contract with the implementation and cite evidence for both.
Report progress briefly and wait for automatic delivery instead of polling.

## Handle failures and integrate

Inspect blockers and existing changes before retrying. Ask the user to open
the failed teammate's Inspector to continue or abandon an unfinished run.
Continuing can repeat uncheckpointed operations. Abandoning preserves prior
changes. Leave approvals to the user.

For a settled failure, recruit a replacement to inspect the existing work,
then use `team_work_assign` to transfer the original task ID. The replacement
claims it and completes it with findings. Keep dependencies intact. Never
assume an idle worker has completed a task.

Verify the integrated result, run the requested tests when authorized, and
report remaining blockers or unverified work. For decisions, reconcile the
evidence yourself and respect the requested answer length.
