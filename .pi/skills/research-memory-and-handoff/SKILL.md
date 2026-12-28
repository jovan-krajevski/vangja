---
name: research-memory-and-handoff
description: Start, end, pause, or hand off a research or development session. Use when opening a fresh-context session, writing a task brief or ADR, leaving work resumable mid-way, summarising a run for the next agent or human, or making sure the durable record lives in files rather than the conversation. Files are the memory; the conversation is not.
---

# Research memory and handoff

Fresh sessions start with zero context; only files survive. Read this before
writing a handoff, a brief, an ADR, or a decision record.

## What to read first in a fresh session (in this order)

1. `AGENTS.md` — non-negotiables, commands, and codebase gotchas.
2. The task brief or issue (if there is one) — objective, acceptance criteria,
   deliverables, out-of-scope.
3. The relevant files and the skills the work names.
4. Prior reviews, findings, or notes touching the same code or claim.
5. Any recorded decision that constrains the work; if none names a task, do not
   invent one — state the gap and ask.

## Writing rules (what belongs where)

| Artifact | Where | Contains |
|---|---|---|
| Task brief | the issue/task file, from `templates/brief.md` | origin, objective, checkable acceptance criteria, deliverables, evidence, out of scope |
| Handoff | final comment in the PR/task or a `HANDOFF.md`, from `templates/handoff.md` | state, evidence, next action, blockers |
| ADR | a durable decision record/doc, from `templates/adr.md` | context, decision, alternatives, consequences |
| Review | PR review / `review.md` template | decision, evidence commands, findings with `file:line`, required changes, residual risk |
| Finding | audit register | nine-field schema (`scientific-audit-and-adversarial-review`) |
| Durable code fact | one line in `AGENTS.md` | only if it will change future work |

**Numbers never live in prose alone.** A handoff or note that quotes a number
must name the artifact path + manifest SHA (and config/seed). If the artifact
does not exist yet, the number does not exist yet.

## Leaving work resumable mid-way

1. Commit the work in progress on its branch (WIP commits are fine).
2. Write a handoff with: `head_sha`, what is done, what is *proven* (command +
   output), what is not, the next concrete action, and any blocked decision.
3. If blocked on a human, state the smallest decision needed and what you
   already ruled out.
4. Do not delete the worktrees, checkpoints, or scratch outputs the next
   session will need; name their paths explicitly.
5. If a fit/experiment is mid-flight, leave the checkpoint dir and its
   progress file; never "clean up" a partially completed run.

## Session hygiene

- One task per session where possible; when the task changes, write the
  handoff first.
- Re-read the brief after any pause; do not trust the conversation's memory of
  the acceptance criteria.
- Record failed attempts with the error — a later session must not repeat a
  dead end.
- Keep handoffs and status notes bounded; if they grow, link to files instead
  of pasting them.
- Never edit an append-only record in place; append corrections with a date
  and evidence.

## Failure modes

- A handoff that says "continue as discussed" → useless; name the file, the
  command, the expected output.
- A decision made but not recorded → the next session re-litigates it; record
  an ADR with the alternatives you rejected.
- Numbers in a handoff without artifact paths → treated as unverified by the
  next session (and by the audit); re-derive or drop them.
- Edits to a derived or generated view instead of its source → the next
  regeneration overwrites the change; edit the source and regenerate.
