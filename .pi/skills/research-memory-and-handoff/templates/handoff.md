# Handoff — <task/pr> · <date>

- Session/agent role: <role or human>
- Task: <T-###>, brief path: <path>
- Head: `<branch>@<head_sha>` (base `<base_sha>`)
- State at handoff: <in progress | review | waiting on compute | blocked | done>

## Done (proven)

- <change> — evidence: `<command>` → `<observed output>` (artifact: <path + sha>)

## Not done / known gaps

- <what remains>, <why>

## Next concrete action

1. `<exact command or edit>` — expected: `<observable result>`
2. …

## Blockers (smallest decision needed)

- <question> — options: <A/B>; recommendation: <X>

## Artifacts and paths the next session needs

- checkpoints: <path> (progress file: <path>, last completed unit: <id>)
- run dirs / manifests: <path + SHA>
- scratch files that must not be deleted: <path>

## Dead ends (do not repeat)

- <attempt> → <error/observation>

## Numbers quoted here (artifact-backed only)

| Number | Artifact | SHA | Config | Seed |
|---|---|---|---|---|
