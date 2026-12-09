# Pre-merge provenance (`pre-merge:provenance`)

The check answers one question: **does every artifact a PR footer declares still
have provenance in the tree the merge would land?** It is a red gate, not a
warning: a PR with an invalid declaration does not merge without a recorded
supervisor waiver.

Reference implementation: `.pi/extensions/orchestrator/gates.ts`
(`checkProvenance`); tests: `.pi/tests/orchestrator/test_gates.test.ts`
("provenance ...").

## Declaring evidence: one committed bundle directory

Declare the committed evidence **directory**, not each file inside it:

```
artifacts: ["fixed_case_studies/mechanism/summary"]
```

The directory carries one manifest. Both names are accepted:

| file | accepted keys |
| --- | --- |
| `<dir>/MANIFEST.json` | `code_head_sha` **or** `commit_sha`, plus `seeds` |
| `<dir>/manifest.json` | same |

A manifest is valid when:

1. `commit_sha` or `code_head_sha` is a full **40-hex** commit id and
   `git cat-file -e <id>^{commit}` succeeds in the repository. A short id, a
   non-hex id, or a commit the repository does not contain is a failure.
2. the `seeds` key is present (an explicit "no RNG was used" record is fine; the
   key must exist).

When both names are present, each is tried and the first valid one is used; the
pass detail names it, e.g. `manifest fixed_case_studies/reaudit/manifest.json`.

No per-file `<file>.manifest.json` sidecar is needed or accepted for a declared
file: coverage comes from a declared ancestor directory.

## Declaring individual files (ancestry rule)

A declared **file** is covered when another declared artifact is a directory
that is a **proper ancestor in the head tree** and that directory has a valid
manifest:

```
artifacts: ["bundle", "bundle/evidence.csv"]   # evidence.csv covered by bundle/
```

Ancestry is computed on resolved paths (`path.relative`), so `here2/` is not a
child of `here/`. Declaring `bundle/evidence.txt` alone, with no manifest beside
it and no declared ancestor, fails.

The results/data rule is unchanged and is checked **before** the local-only
exemption and before coverage: a declared `.csv`, `.h5`, `.nc`, `.parquet`, or
path under `data/` or `results/` fails even when it is absent and gitignored.
The extension match is case-sensitive, as it always has been. Commit the
manifest, not the data.

A declared path or manifest that is a committed **symlink** fails, including a
path that only *passes through* a symlinked component: a symlink lands only the
link, not the evidence, and following one could resolve a manifest outside the
head tree.

## Local-only evidence

A declared path that is **absent from the head tree** is exempt when *both*:

- `git ls-tree -r <head> -- <path>` is empty, and
- `git -C <head checkout> check-ignore -q -- <path>` succeeds.

The pass detail lists it as `<path> (local-only, not merged)`. Such evidence
cannot carry merge provenance, so the gate records the exemption instead of
demanding a manifest for bytes the merge never lands.

The exemption is scoped, not a trust: a file that *is* present at the head is
checked by the normal rules even when a `.gitignore` pattern matches it
(force-added files do not escape), and an absent path that is **not** ignored
fails. Absolute paths and `..` escapes fail.

## Failure remedies

Every failure names the artifact, the reason and one concrete fix. The actions:

| failure | fix |
| --- | --- |
| `not present at head <sha>` | declare the committed bundle directory, or omit local-only evidence from the footer |
| `no manifest` | add `<dir>/MANIFEST.json` with `code_head_sha`/`commit_sha` and `seeds` |
| no commit id / short / unreachable | add the bundle's full 40-hex producing commit id |
| `has no seeds` | add a `seeds` key |
| `no manifest next to the artifact` | declare the committed bundle directory (the ancestor) |
| trailing annotation or quote | declare the bare path exactly as committed |

The red merge message (`preMergeRedMessage` in
`.pi/extensions/orchestrator/execute.ts`) carries every failing check's detail
and the two legal recovery moves: fix the branch and resume, or a supervisor
records a waiver naming `pre-merge:<check>`. The waiver is supervisor-authored;
the message does not ask an actor to call a tool that actor cannot call (D-002).

## Why the head tree, not the base checkout

The gate materializes a clean detached checkout of the recorded PR head and
judges provenance there. The base checkout cannot be the subject: a bundle first
added by the PR does not exist in it (W-018 PR-014, W-022 PR-021, W-030 PR-028,
W-033 PR-030), and a bundle the PR deletes would pass from the stale base. The
`tests` and `integrity` checks have used the same head checkout since T-007;
provenance now matches them and fails closed when no head checkout exists.

## Scope note

Scoping the gate to landed artifacts is not a loosening: every path present in
the merge is still checked as strictly as before (the results/data rule, the
manifest rule, the seed rule and the 40-hex reachability rule), and the pass
detail names every exempt local-only path. See the ADR recorded with this task
(`decision_record`, D-017) for the decision, the alternatives and the evidence
that this removes the class that required human intervention eight times.
