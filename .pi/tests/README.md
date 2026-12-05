# `.pi/tests` — the environment test suite

Runs two offline suites: a Node/TypeScript suite and a Python suite for the
skill scripts. No build step, no dependencies, no network.

```bash
make -C .pi test          # node suite: settings, schemas, guards, ledger, status, child pi
make -C .pi skills-test   # validate .pi/skills + python skill-script tests
make -C .pi env-check     # config/roster/secrets checks with PASS lines
make -C .pi verify-env    # all three
make -C .pi accept        # model-backed acceptance checks (~4 short model turns)
make -C .pi hpc-accept    # S5 mock-cluster acceptance transcript (offline, no cluster)
bash .pi/tests/run.sh [all|node|skills|orchestrator|hpc]
```

| File | What it proves |
|---|---|
| `test_settings.test.ts` | `.pi/settings.json` pins model/thinking/enabledModels/compaction, uses conventional discovery, and every key exists in pi's settings schema. |
| `test_schemas.test.ts` | Every `.pi/config/*.json` validates; budgets equal `plan/02` §6; the agent roster is complete and pinned; HPC stays single-slot. |
| `test_guards_policy.test.ts` | Model-pin drift, protected paths (+ amendments, PAPER, supervisor), secret paths and content, destructive bash, shell write targets, the full role matrix, the 5-line preamble. |
| `test_guards_wiring.test.ts` | The real guard extension registered against a fake `ExtensionAPI`: drift blocks input/tools and exits 3, paths/secrets/bash/roles are refused with the alternative named, bash output is redacted, the preamble section is injected. |
| `test_ledger.test.ts` | Append/read round-trip, append-only projections, brief and experiment gates, lifecycle transitions, role denials, state machine, deterministic views, bounded reads. |
| `test_ledger_concurrency.test.ts` | 200 appends from 4 processes → 200 untorn unique-seq lines; `LOOP_STATE.json` survives 100 concurrent read/writes. |
| `test_status.test.ts` | TUI/headless status lines for uninitialized, working, and paused states. |
| `test_child_pi.test.ts` | Real `pi` children with a drifted model/thinking are blocked before any model turn (offline; exit 3, no stdout, stderr names `model.json`). |
| `test_ci_workflow.test.ts` | The CI workflow's contract: declared triggers, frozen sync/pytest/verify-env steps, and the `update_pymc` alias step executed verbatim in the attached push, detached PR and attached-elsewhere shapes. |
| `check_env.ts` | Environment summary with PASS/FAIL lines; `--status` prints the headless status fallback. |
| `skills/test_*.py` | One unittest module per skill script (manifest, protocol compliance, diagnostics, metrics, bootstrap, gaming scan, hashing, sidecars) plus the skill validator. Fixtures under `skills/fixtures/`. |
| `hpc/test_hpc_*.test.ts` | S5: disabled-HPC no-I/O, the submit gate (single slot, checkpoint metadata, smoke test, remote checkout, uv.lock/container, wall clock), the experiment lifecycle on the mock cluster (happy path, timeout/exit 99 requeue, OOM with doubled memory, no progress, missing output), the retry table, secret hygiene, and TS/Python `sacct` classifier parity. Shims: `hpc/fixtures/mockbin/`. |
| `orchestrator/test_*.test.ts` | S4: pure state machine, budget caps, pre-merge gates (`tests` + `integrity` run at the PR head), pause/resume, sandbox cycle. |
| `fixtures/` | Worker scripts used by the concurrency test. |
| `acceptance/run_acceptance.sh` | Model-backed checks: protected/secret/destructive tool calls refused in a real session, role preamble visible to the model, trusted startup warning-free. |

Scratch roots are created under the system temp directory; the suite never writes
inside the repository (the Python tests use `tempfile` and set
`PYTHONDONTWRITEBYTECODE=1`). The S4/HPC suites create gitignored scratch clones
under `.pi/state/orchestrator-tests/` and `.pi/state/hpc-tests/` and remove them
when the test finishes; the S5 acceptance uses `$TMPDIR`.
