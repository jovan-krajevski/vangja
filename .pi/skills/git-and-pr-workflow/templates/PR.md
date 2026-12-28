# PR-### · {{TITLE}}

## Summary

{{SUMMARY}}

- Task: {{TASK_ID}} — {{TASK_TITLE}}
- Branch: `{{BRANCH}}` → `{{BASE_SHA}}`…`{{HEAD_SHA}}`
- State at open: `{{STATUS}}`

## Acceptance criteria → evidence

| Criterion | Command | Observed |
|---|---|---|
{{ACCEPTANCE_ROWS}}

## Artifacts

{{ARTIFACTS}}

## Claims

{{CLAIMS}}

## Tests run

{{TESTS}}

## HPC jobs

{{HPC_JOBS}}

## Diff scan

```
{{DIFF_SCAN}}
```

## Risks and residual uncertainty

{{RISKS}}

## Reviewer checklist

- [ ] Acceptance criteria each have a command and an observed result.
- [ ] Every number in the body cites an artifact path + manifest SHA.
- [ ] Tests were added/updated, none weakened or deleted.
- [ ] Protected paths: none touched, or an amendment ID is recorded.
- [ ] No force push, no history rewrite, single logical change set.
- [ ] The narrowest named test suite is green (full suite before merge).

<!-- Machine-readable footer: keep with the PR record. -->
<!-- PR_FOOTER_JSON
{{FOOTER_JSON}}
-->
