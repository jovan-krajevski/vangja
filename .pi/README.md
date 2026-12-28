# .pi — retained project resources

The automated research loop that previously lived here (orchestrator,
extensions, agents, prompts, ledgers, model-pin config, HPC/audit runners) has
been removed. What remains is the reusable, non-executing part:

| Path | What it is |
|---|---|
| `skills/` | 15 project skills (research methodology, repo engineering, paper writing, auditing). Load the matching `SKILL.md` before that kind of work. |
| `tests/skills/` | Offline `unittest` suite and fixtures for the skill scripts. |
| `rubrics/` | Review/audit rubric trees kept as structured checklists (`SCHEMA.md`). |
| `audit/_templates/` | Audit protocol, per-workstream briefs, verification/report/grade templates. |

Validate and test the retained skills from the repository root:

```bash
bash .pi/skills/validate_skills.sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
  -s .pi/tests/skills -t .pi/tests/skills -v
```

There is no runner, state directory, or automatic pi extension here. Project
skills are discovered by pi from `.pi/skills/` by convention.
