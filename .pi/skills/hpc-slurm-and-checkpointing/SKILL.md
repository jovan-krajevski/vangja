---
name: hpc-slurm-and-checkpointing
description: Submit, monitor, requeue, or collect Vangja work on SLURM, or prove a runner resumes from a checkpoint. Use when writing a job script or experiment record, interpreting squeue/sacct output, handling TIMEOUT/OOM/NODE_FAIL, forwarding a git agent to a cluster, or when a job may be killed at the 24-hour wall limit. Encodes the single-active-job rule and the checkpoint-resume smoke test.
---

# HPC, SLURM, and checkpointing

Read `references/slurm-fields.md` before parsing status, and copy
`templates/job.slurm` rather than writing a new one. The scripts here implement
the record and classifier contracts; they do not submit jobs for you.

## Hard rules

1. **One job at a time.** While any experiment is queued, running or waiting to
   be collected, do not submit another. A second concurrent job is a protocol
   violation, not a convenience.
2. **24-hour wall limit.** Every job is submitted with `--time=24:00:00` and
   must behave as if it will be killed at exactly 24h.
   `#SBATCH --signal=B:USR1@300` gives a 5-minute warning.
3. **Checkpoint or it does not run.** Do not submit without a checkpoint dir, a
   progress marker, a `--resume` command, and a passing local smoke test
   (`scripts/checkpoint_smoke.py`).
4. **Exit code 99 = cleanly interrupted.** The USR1 trap flushes a marker and
   exits 99. 0 = complete, 99 = requeue, anything else = failure. Refuse a
   record whose `checkpoints.flushOnSignal` is not `true`.
5. **If no HPC host is configured, stay local.** Never attempt SSH when there
   is no host configuration; run locally with the same checkpoint contract.
6. **Git agent forwarding only.** `ssh -A -o ForwardAgent=yes` with a private
   per-run agent that holds only the git key. If the key cannot be added,
   remote git is skipped and the submission is refused rather than guessed.

## Checkpoint contract

The runner must:

1. Write `progress.json` after **each completed unit**, atomically:
   `{"version": 1, "completed": ["2023-01-01:main", ...]}`.
2. Accept `--resume <checkpoint_dir>` and skip units already completed —
   verify it, do not assume (`fixed_case_studies/stocks/runner.py:307` is the
   checkpoint hit; `runner.py:442-453` caches NUTS source fits as pkl).
3. Write declared `expectedOutputs` incrementally, so a 24h kill leaves
   usable partial results.
4. Write nothing outside the run/scratch directory named by the record.

## Commands

```bash
# 1. Render a job script (placeholders: {{JOB_NAME}} {{EXPERIMENT_ID}} {{ATTEMPT}}
#    {{RUN_DIR}} {{SCRATCH}} {{CHECKPOINT_DIR}} {{LOG_DIR}} {{CPUS}} {{MEM_GB}}
#    {{PARTITION}} {{GRES}} {{CONTAINER_PREFIX}} {{RESUME_COMMAND}})
cp .pi/skills/hpc-slurm-and-checkpointing/templates/job.slurm scratch/E-0007.slurm

# 2. Prove resume works locally BEFORE submitting
python .pi/skills/hpc-slurm-and-checkpointing/scripts/checkpoint_smoke.py \
  --out scratch/smoke-E-0007 --limit 1 -- \
  python fixed_case_studies/stocks/runner.py --units a,b,c {limit} {resume}

# 3. Build the experiment record (refuses without checkpoint metadata)
python .pi/skills/hpc-slurm-and-checkpointing/scripts/make_job_record.py \
  --id E-0007 --task-id T-012 --branch work/T-012-seeds \
  --commit "$(git rev-parse HEAD)" --command "python -m ..." \
  --data-hash "$(sha256sum data/... | cut -d' ' -f1)" \
  --uv-lock-sha "$(sha256sum uv.lock | cut -d' ' -f1)" \
  --checkpoint-dir '$SCRATCH/vangja/E-0007/checkpoints' \
  --progress-file progress.json \
  --resume-command "python ... --resume \$CKPT" \
  --expected-output results/units.csv --seeds 42,20240816 \
  --smoke-ok --out scratch/E-0007

# 4. Submit (collect the job id from --parsable) and record it
sbatch --parsable --job-name=E-0007 --time=24:00:00 ...

# 5. Poll / collect
squeue -u "$USER" -j <jobid> -o '%T %M %R'
sacct --json -j <jobid> | python .pi/skills/hpc-slurm-and-checkpointing/scripts/parse_sacct.py -
```

`checkpoint_smoke.py` understands two placeholders in the command:
`{limit}` (replaced by `--limit N` on the first run, dropped on resume) and
`{resume}` (dropped on the first run, replaced by `--resume <dir>` on
resume). It kills the first run once `--limit` units are recorded, resumes,
and asserts that every recorded unit was skipped and none was refitted.

## Requeue rules

| Situation | Action |
|---|---|
| exit 0, outputs exist | `collect` |
| exit 99 / TIMEOUT / DEADLINE, progress advanced | `requeue`, attempt+1 |
| PREEMPTED / NODE_FAIL, progress advanced | `requeue`, attempt+1 |
| OOM | retry **once** with doubled memory if the partition allows, else failed-final |
| no progress between two consecutive attempts | `failed-final` + stop |
| attempt > 6 | `failed-final` + stop |
| non-zero exit from a code bug | `failed-final`; fix the code before retrying |

Never requeue silently: each transition records the raw `squeue`/`sacct`
evidence. Never "repair" a missing output, never interpret a metric, never edit
code from a collection session.

## Failure modes

- `squeue` empty but `sacct` shows COMPLETED → collect from `sacct`, not
  from a memory of the job.
- Job "vanishes": accounting lag can delay `sacct`; poll, do not requeue on
  the first empty answer.
- Node failure with checkpoints: requeue is safe *only* after fetching
  checkpoints and recording the progress delta.
- Container path changed → `container_sha` mismatch → refuse, do not run with
  a different image than the record names.
- Job exceeds 24h by design (a monolithic NUTS fit): split into stages that
  checkpoint; "resubmit from scratch" is not a retry policy.
