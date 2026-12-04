# Device benchmark — CPU vs GPU for Vangja fits

Status: measured on the run machine, 2026-12-04. Re-run with
`fixed_case_studies/device_benchmark.py` before changing a default.

The question this answers: for the model sizes the case studies actually use,
is it faster to run MAP, ADVI and NUTS on the CPU or on the GPU? The answer is
**CPU for every method**; the GPU is kept as an opt-in extra, not a default.

## Machine and software

| Item | Value |
|---|---|
| Host | WSL2 (Ubuntu 26.04), 6 vCPU, 7 GB RAM |
| GPU | NVIDIA GeForce GTX 1650, 4 GB, driver 560.94, CUDA 12.6 |
| Python | 3.14.7 (`uv`) |
| PyMC / PyTensor | 6.4.0 / 3.3.8 |
| JAX / jaxlib | 0.12.1 (CUDA 12 plugin installed from the `gpu` extra) |
| NumPyro | 0.22.0 |
| nutpie | 0.16.11 |
| NumPy / Numba | 2.5.5 / 0.68.0 |

## Models

* **source** — the S&P 500 context model: 1,100 daily observations,
  25 changepoints, yearly (order 6) + weekly (order 3) Fourier, complete
  pooling. Same model as `fixed_case_studies/stocks/runner.py`.
* **target** — 30 stocks × 91 days, 25 changepoints, yearly (order 6) +
  weekly (order 3), partial pooling with shrinkage 100. Same shape as one
  target cell of the stocks study.

## Results (seconds, best of 2 unless stated)

| Method | Backend | Model | CPU | GPU | GPU / CPU |
|---|---|---|---:|---:|---:|
| MAP (`mapx`) | JAX | source | **0.87** | 1.67 | 1.9× slower |
| MAP (`mapx`) | JAX | target | **7.93** | 19.52 | 2.5× slower |
| ADVI (`advi`, 2,000 iters) | PyTensor | source | **1.22** | not supported | — |
| NUTS (300 draws + 300 tune, 2 chains) | nutpie | source | **10.98** | not supported | — |
| NUTS (300 draws + 300 tune, 2 chains) | numpyro | source | 47.92 | 280.33 | 5.8× slower |

Reading the table:

* **MAP is JAX**, so it can run on the GPU, but the graph is small and the
  per-operation launch latency dominates; CPU is 2–3× faster.
* **ADVI is CPU-only in practice.** PyTensor's JAX linker refuses the symbolic
  `size` argument of ADVI's random variables
  (`JAX random variables require concrete values for the size parameter`), so
  there is no GPU implementation to compare against.
* **NUTS on the GPU is the worst option**: numpyro with 2 chains is ~6× slower
  than nutpie on the CPU. NUTS is inherently sequential; with a 4 GB card and
  small models there is nothing to parallelise. It is also the configuration
  that can hang (see the watchdog in the local runner).
* **nutpie is the fastest correct NUTS backend** and pymc 6.4 selects it by
  default when available. It is CPU-only.

## Decisions

1. **Default to CPU.** The pipeline exports `JAX_PLATFORMS=cpu`; `fit()` also
   defaults MAP to CPU via `os.environ.setdefault("JAX_PLATFORMS", "cpu")`, so
   a machine with a GPU does not silently get the slower path. Set
   `JAX_PLATFORMS=cuda` deliberately to benchmark a larger model.
2. **GPU is an opt-in extra**: `uv sync --extra gpu` installs the CUDA JAX
   plugin and numpyro. Without it the package is plain CPU.
3. **Always export `XLA_PYTHON_CLIENT_PREALLOCATE=false` for GPU runs.** JAX
   otherwise reserves 75 % of the 4 GB card on the first operation and the fit
   can die with `CUDA_ERROR_OUT_OF_MEMORY` before it starts.
4. **No blackjax backend.** PyMC 6.4's blackjax wrapper is incompatible with
   blackjax ≥ 1.5 (`blackjax.progress_bar` became a context manager, and
   `progress_bar` is forwarded into `window_adaptation` where it is rejected),
   and blackjax supplies no speed advantage here. `nuts_sampler="blackjax"`
   now raises a clear `ValueError`; `nutpie` (CPU) and `numpyro` (GPU) are the
   supported external backends.
5. **The watchdog matters more than the device.** GPU NUTS can stall for long
   periods without a progress update. The local experiment runner records a
   heartbeat and a completed-unit counter, and the loop stops a run whose
   progress has not advanced within the configured window (see
   `.pi/config/project.json` → `compute`).

## Reproduction

```bash
# MAP, CPU and GPU (source)
JAX_PLATFORMS=cpu  uv run python fixed_case_studies/device_benchmark.py \
    --case source --method mapx --device cpu --repeats 2
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
    uv run python fixed_case_studies/device_benchmark.py \
    --case source --method mapx --device gpu --repeats 2

# MAP, target (30 stocks x 91 days)
JAX_PLATFORMS=cpu  uv run python fixed_case_studies/device_benchmark.py \
    --case target --method mapx --device cpu --repeats 2

# ADVI (2000 iterations), CPU
JAX_PLATFORMS=cpu uv run python fixed_case_studies/device_benchmark.py \
    --case source --method advi --n 2000 --repeats 2

# NUTS backends (300 draws, 300 tune, 2 chains)
JAX_PLATFORMS=cpu  uv run python fixed_case_studies/device_benchmark.py \
    --case source --method nuts_nutpie --samples 300 --tune 300 --chains 2
JAX_PLATFORMS=cpu  uv run python fixed_case_studies/device_benchmark.py \
    --case source --method nuts_numpyro --samples 300 --tune 300 --chains 2
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
    uv run python fixed_case_studies/device_benchmark.py \
    --case source --method nuts_numpyro --samples 300 --tune 300 --chains 2
```

The script prints one JSON line per run. `--json-out PATH` appends the line to
a file for a machine-readable record.
