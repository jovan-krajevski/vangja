# next_loop task briefs

One Markdown brief per task id in `next_loop/tasks.json`. The driver assigns one task at a time to a fresh pi worker; workers terminalize the task with:

```bash
uv run python -m next_loop.tasks complete <task-id> --summary "..." [--win yes|no]
uv run python -m next_loop.tasks reject <task-id> --reason "..."
uv run python -m next_loop.tasks block <task-id> --reason "..."   # genuine essential blocker only
```

`complete` validates `required_outputs` and syncs `next_loop/STATUS.json`.
