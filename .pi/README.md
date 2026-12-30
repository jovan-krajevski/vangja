# .pi — retained project resources and challenge-loop extension

The earlier research loop was removed, then a self-contained challenge-loop
implementation was added on top of the retained resources.

| Path | What it is |
|---|---|
| `extensions/challenge-loop.js` | Pi extension registering the `/loop/dev/challenge/...` command family (`list`, `show`, `run`, `run_all`, `dataset`, `model`, `record`, `check`, `report`). Never commits or pushes. |
| `skills/` | 15 project skills (research methodology, repo engineering, paper writing, auditing). Load the matching `SKILL.md` before that kind of work. |
| `tests/skills/` | Offline `unittest` suite and fixtures for the skill scripts. |
| `rubrics/` | Review/audit rubric trees kept as structured checklists (`SCHEMA.md`). |
| `audit/_templates/` | Audit protocol, per-workstream briefs, verification/report/grade templates. |

The challenge loop's normative specs, probes, fixtures, transcripts, library and
generated run artifacts live under `loop/dev/challenge/` (see
`loop/02-challenge-loop-guide.md`). `run_all` is the single autonomous development-campaign entry point and runs
the full four-model-family development baseline, structural probes and
hypothesis experiments on the development datasets; isolated dataset/model
reruns remain available with `/loop/dev/challenge/dataset` and
`/loop/dev/challenge/model`. All current metrics are development-only, never
final benchmark test-set results. No challenge command may create a git commit
or push to a remote.

Validate and test the retained skills from the repository root:

```bash
bash .pi/skills/validate_skills.sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
  -s .pi/tests/skills -t .pi/tests/skills -v
```
