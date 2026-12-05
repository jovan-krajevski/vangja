# Loop preparation — 2026-12-05

This is the handoff note for the machine and the loop. Read it with
`LOOP_BACKLOG.md` (priorities) and `.pi/loop/README.md` (mechanics).

## Machine and environment

| Item | Value |
|---|---|
| Host | WSL2, Ubuntu 26.04, 6 vCPU, 7 GB RAM, ~90 GB disk budget |
| GPU | GTX 1650 4 GB, Windows driver 560.94, CUDA 12.6 passthrough (`nvidia-smi` works) |
| Toolchain | `uv` 0.12.12, Python 3.14.7 (managed), Node 24, `make`, gcc/g++, LaTeX (pdflatex/latexmk/biber), git |
| Python stack | PyMC 6.4.0, PyTensor 3.3.8, NumPy 2.5.5, Numba 0.68.0, JAX 0.12.1, nutpie 0.16.11, NumPyro 0.22.0 (gpu extra), ArviZ 1.3.0, vangja 0.3.0 |
| Env extras | `test`, `datasets`, `reproducibility`, `gpu` (CUDA JAX + NumPyro) |

`make`, gcc and the OpenMP/BLAS headers were installed into **Ubuntu-26.04**
(`wsl.exe -d Ubuntu-26.04 -u root`); the default `Ubuntu` distro is a different
root filesystem and does not affect this checkout.

## Device decision (evidence)

`fixed_case_studies/DEVICE_BENCHMARK.md` records the measurements:

- MAP: CPU 0.87 s vs GPU 1.67 s (source), CPU 7.9 s vs GPU 19.5 s (30-stock target).
- ADVI: CPU-only (PyTensor's JAX linker rejects ADVI's symbolic random sizes).
- NUTS, 300+300 draws / 2 chains: nutpie CPU 11.0 s; NumPyro CPU 47.9 s; NumPyro GPU 280.3 s.

Therefore the default is **CPU**, `JAX_PLATFORMS=cpu`, nutpie for NUTS, and the
`gpu` extra is opt-in. GPU runs must set `XLA_PYTHON_CLIENT_PREALLOCATE=false`.
`blackjax` was removed: PyMC 6.4's wrapper is incompatible with blackjax ≥ 1.5
and it was slower; `nuts_sampler="blackjax"` raises a clear error.

## What changed in the loop

- **Local compute** (`.pi/extensions/local/`): one detached job at a time,
  `progress.json` + CPU-time watchdog, `local_status/tail/cancel/fetch/resume`,
  artifact manifests with seeds, data hash, repro command and checkpoints.
  HPC-disabled experiments now stay in `WAITING_HPC` and are polled by the
  conductor (sleep `compute.pollSeconds`), not by an LLM session. A job with no
  progress and no CPU for `compute.noProgressMinutes` is recorded `failed`,
  cancelled/resumed from its checkpoint, and retried up to `maxAttempts`.
- **One pipeline**: `fixed_case_studies/run_pipeline.py` runs fetch → main/dev →
  baselines → report → leaderboard, is resumable (cell manifests + stage state),
  writes a run manifest with per-stage exit codes and hashes, and separates
  `profile=smoke` into `results_smoke/`.
- **Progress dashboard**: `fixed_case_studies/leaderboard.py` generates
  `PROGRESS.md` — one median Relative MAE per model, per study, with the newest
  pipeline run's stages.
- **Papers**: `paper/main` (methods, Journal of Forecasting) and `paper/jss`
  (software, JSS), plus `paper/reference` for the historical alternates.
  `paper/generate_tables.py` is the only writer of generated tables;
  `paper/claims_check.py` refuses a decimal without a `CLAIMS.json` entry.
  `paper_build`, `claims_add`, `claims_check`, `paper_diff_summary` are the
  loop's paper tools.
- **Prior selection**: `fixed_case_studies/prior_selection/` (protocol + script;
  prior-predictive coverage, PSIS-LOO, NUTS verification, 1-dse rule) — appendix
  evidence, never a test-horizon choice.
- **Branch policy**: `.pi/config/project.json` pins `vangja_loop_20261018`;
  `main` is never a merge target. `update_pymc` exists as a symbolic alias only
  so the historical test fixtures keep testing the merge mechanism.
- **Parallelism**: `dispatch_parallel` is capped at 4 (tested for real
  concurrency); audit finders and independent evidence-area sessions use it with
  disjoint files. The conductor still owns one local job at a time.

## Data state

- Smart home: **fetched** (Kaggle public data + Boston temperature cutoffs),
  SHA-256 sidecars in `fixed_case_studies/smart_home/data_sha256.json`.
- Stocks: **partially fetched** (one development origin in the ticker cache;
  used for smoke and the device benchmark). Run the pipeline `fetch` stage for
  all origins; it is incremental and writes per-origin universes + availability.

## Start the loop

```bash
# 1. Sanity: environment, offline loop tests, end-to-end sandbox
make -C .pi verify-env
make -C .pi smoke

# 2. (Optional) leave the runtime state clean — it starts empty now.

# 3. Start in tmux. The first BOOT pins base=vangja_loop_20261018.
bash .pi/loop/step.sh --forever --max-steps 2000
# or, from pi:  /loop:start
```

The loop reads `LOOP_BACKLOG.md` first. The human gates are `merge` (default),
`confirmation`, `audit`, `submission`; confirmations cannot run before the
approval is recorded.

## Known gaps (the loop must close)

1. Full pipeline run + all origins fetch (B-01, B-07).
2. Prior selection run/freeze (B-02).
3. Historical-findings re-audit and any still-open fixes (B-03).
4. Confirmation run after the human gate (B-04).
5. Paper rewrite: every decimal claimed, limitations/AI-use/reproducibility,
   remove the DRAFT banner (B-05, B-06).
6. Mechanism study and negative-transfer analysis (B-08).
7. Public README/PyPI claims and docs notebooks (B-10).

## Checkpoint / restart

All work is committed on `vangja_loop_20261018` (never `main`). The session
checkpoint outside the repo is `/home/jovan/vangja-prep/CHECKPOINT.md`. If the
machine is restarted, nothing needs reinstalling: `nvidia-smi` is provided by
WSL, and the Python env is in `.venv`; run `uv sync --extra test --extra
datasets --extra reproducibility` (add `--extra gpu` only for a GPU experiment).
