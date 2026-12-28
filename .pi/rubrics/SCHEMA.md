# Rubric schema (`vangja-rubric/1`)

Rubric trees turn a review decision into a **rule application**, not a
judgement call. Five trees live here:

| File | Kind | Used for |
|---|---|---|
| `pr_review.json` | `rubric` | code review: quality, tests, evidence, protocol compliance, provenance, claims, scope discipline, risk |
| `readiness.json` | `rubric` | readiness audit before a paper or confirmation milestone |
| `paper.json` | `rubric` | manuscript review: structure, claims↔artifacts, baselines honesty, limitations, calibration disclosure, reproducibility statement, AI-use disclosure, venue fit |
| `audit.json` | `rubric` | audit synthesis: one branch per workstream M/S/P/D/I/R/H/E/C/L plus evidence quality, coverage, refutation effort, reproducibility, integrity |
| `decision.json` | `decision` | audit grade → action mapping |

## Tree shape

```json
{
  "schema": "vangja-rubric/1",
  "id": "pr_review",
  "title": "PR review rubric",
  "kind": "rubric",
  "scale": ["0", "0.5", "1"],
  "branches": [
    {
      "id": "tests",
      "title": "Tests",
      "weight": 0.15,
      "children": [
        {
          "id": "tests_added",
          "text": "Every code change adds or updates a test",
          "criterion": "1 only when a failing-before/passing-after test covers the change.",
          "type": "binary",
          "weight": 0.5
        }
      ]
    }
  ]
}
```

## Tree invariants

1. `schema` is `vangja-rubric/1`; `id` and `title` are non-empty.
2. `kind` is `rubric` or `decision`.
3. Branch ids and leaf ids are unique across the tree; every branch has children.
4. Every leaf has `text`, a one-line `criterion` (≤240 chars), a positive
   `weight`, and `type` ∈ `binary | scale | auto`.
5. **Weights sum to 1** inside every branch and across the top-level branches
   (tolerance 1e-9). They are relative importance, not a count.
6. An `auto` leaf names a deterministic check (for example `tests_pass`,
   `hash_ok`, `traceability_ok`, `gaming_scan_clean`) instead of an LLM score.
   The `auto` values in the JSON preserve the original gate names; when no gate
   runner is attached, score them manually and attach the evidence pointer.
7. Every non-auto score carries an evidence pointer (finding id, check, or
   artifact path). A score without evidence is not admissible.
8. A leaf that cannot be resolved is reported as `unresolved`; the total is
   `null` until every leaf has evidence. It is never silently scored 0.

## Leaf types

- `binary` — 0 or 1, with a written criterion that says when 1 holds.
- `scale` — a number in [0, 1]; optional `levels` restricts allowed values.
- `auto` — deterministic check derived from verified evidence rather than an
  LLM judgement; a skipped check is `unresolved`, because a skip proves nothing.

## Grade derivation (audit)

1. Base grade from the rubric total (boundaries 0.90 / 0.80 / 0.68 / 0.55 /
   0.40 / 0.25 → strong accept … strong reject).
2. Cap at `weak reject` for any confirmed S0, any confirmed S1 in M/S/P/C, or
   any failed deterministic check not waived/inapplicable.
3. Cap at `borderline` for an unfixed confirmed S1 outside M/S/P/C.
4. `accept`/`strong accept` additionally require no confirmed S0/S1, all
   deterministic checks green, complete traceability, and limitation
   disclosures.
5. Recall < 0.6 or a confirmed rejected Phase-A lead → `uncalibrated`; the
   audit cannot grade the paper until the affected workstreams are re-run.
6. More than 5 audit cycles → stop for human direction.

Every cap appends a trace line naming the evidence; `GRADE.md` must cite the
failing check(s) that capped the grade.

## `decision.json`

```json
{
  "schema": "vangja-rubric/1",
  "kind": "decision",
  "scale": ["strong reject", "…", "strong accept"],
  "max_cycles": 5,
  "mapping": {
    "weak reject": {"action": "fix-s0-s1", "reaudit": true, "done": false}
  },
  "blocking_rules": {"confirmed_s0": "any confirmed S0 caps at weak reject"}
}
```

The seven grade keys are mandatory; a missing or renamed grade is a validation
error.
