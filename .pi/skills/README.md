# Project skills

Skills are loaded on demand by pi (`.pi/skills/<name>/SKILL.md`, discovered as
project resources) and should be read before work of that kind. Validate them
and run their script tests with:

```bash
bash .pi/skills/validate_skills.sh          # all skills under .pi/skills
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
  -s .pi/tests/skills -t .pi/tests/skills -v
```

Each skill is a directory: `SKILL.md` (≤120 lines), `references/`,
`scripts/` and `templates/` (where useful). Scripts take `--help`, exit
non-zero on failure, use no network, and write only under an explicit
`--out`/`--sidecar` (or not at all).

## Research & methodology

| Skill | Triggers when |
|---|---|
| `reproducible-experiments` | any experiment/run/result is produced; manifests, seeds, environments, checkpoints |
| `experiment-protocol-design` | designing or amending a study; frozen configs, splits, origins, metrics, exclusions |
| `bayesian-workflow` | priors, samplers, transfer, MAP/ADVI/NUTS diagnostics, calibration |
| `forecasting-evaluation` | computing/reporting metrics; Relative MAE, bootstrap CIs, CRPS, failure rates |
| `scientific-integrity-and-anti-gaming` | before claiming a result; reviewing test/metric/seed/split changes |
| `data-provenance` | fetching/using datasets; hashes, sidecars, universes, availability |

## Engineering, writing, review, process

| Skill | Triggers when |
|---|---|
| `vangja-codebase` | touching `src/`, tests, or `fixed_case_studies/`; components, pooling, transfer potentials, loaders, PyMC names |
| `hpc-slurm-and-checkpointing` | submitting/monitoring/collecting SLURM work; checkpoints, requeues, `sacct`, container jobs |
| `git-and-pr-workflow` | branching, committing, opening/reviewing a PR; diff scans, test-diff and gaming scans |
| `python-packaging-and-environments` | dependency, lockfile, container, or CI changes; environment fingerprints |
| `scientific-writing-latex` | writing/revising the paper or a report; claims, tables, limitations, AI-use statements |
| `literature-review-and-verification` | related work, positioning, new citations; verifying a source before use |
| `venue-norms-and-reviewing` | venue choice, review criteria, grades, desk-reject triggers, review forms |
| `scientific-audit-and-adversarial-review` | auditing or verifying any work; finding schema, severity, refutation, synthesis |
| `research-memory-and-handoff` | starting, ending, pausing, or handing off a session; briefs, ADRs, handoffs, files-as-memory |

## Conventions

- Project facts beat generic advice: quote real thresholds (`REL_MAE_EPSILON =
  1e-3`, PPC coverage 30–60 %, R̂ < 1.01) and real file:line references.
- Long material lives in `references/`; procedures that remove judgement live
  in `scripts/` with tests in `.pi/tests/skills/`.
- Where a skill restates `AGENTS.md`, it links to the section instead of
  copying it; the skill adds the exact file:line evidence.
- Skills are reviewed like code; they must pass `validate_skills.sh`.
- Scripts that take repository/paths arguments default to the repo root and
  refuse to write outside an explicit output path.
