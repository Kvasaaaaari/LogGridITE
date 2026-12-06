---
name: ite-hpc
description: >-
  LMU kng SLURM and Colab execution runbook for imaginary_time_evo. Use for
  preparing/submitting hpc/*.sbatch jobs, syncing cluster_results/, and
  harvesting run metrics with minimal context and zero cold-start waste.
---

# ITE HPC Execution & Harvest Role

Project-local runbook for `imaginary_time_evo` Tier 2 (Colab) and Tier 3 (LMU `kng` SLURM). Stack with global `@p-hpc` for deep performance/scaling tuning.

## 1. Minimal Boot Read Set (Keep Context < 60k)
- Read only `hpc/README.md` (if needed) and the target `hpc/*.sbatch` script.
- Do **not** read `src/*.jl`, `docs/spectral.md`, `Manifest.toml`, or `uv.lock` unless debugging a concrete runtime error.

## 2. Two-Thread Lifecycle (Eliminate Idle Cold Starts)
Never wait for multi-minute/multi-hour SLURM or Colab jobs inside a > 80k thread. Split every campaign into two short threads:
1. **Submit thread (< 80k)**:
   - Edit `hpc/*.sbatch` (naming: `hpc/<task>_<backend>[_<model>].sbatch`), sync to `kng-sv-clhead04:/project/theorie/z/Zhiyue.Chen/imaginary_time_evo/` (excluding `.git`, `.venv`), submit via `sbatch`, and record `job_id`, parameters, and expected `$SCRATCH/imaginary_time_evo/runs/<tag>` path.
   - End the thread immediately after confirming `squeue -u $USER` shows the job queued/running.
2. **Harvest thread (new thread after completion, < 60k)**:
   - Pull only summary CSVs, `manifest*.txt`, and plots into `cluster_results/<campaign>-L<L>-P<P>-<target>[-<qualifier>]/` (must satisfy `^[a-z0-9-]+-L\d+-P\d+-[a-z0-9-]+$` and contain both `compare_meta.csv` and `manifest*.txt`).
   - Run `seffx -j <jobid>` for wall-time / RSS / CPU efficiency.

## 3. Output & Log Throttling
- Never dump full SLURM `.out`/`.err` logs or raw multi-hundred-row CSVs into context.
- Inspect logs with `tail -n 40` or `grep -E "ERROR|WARN|elapsed|maxdim" <log> | tail -n 40`.
- Summarize `compare_meta.csv` and trajectory CSVs via a ≤ 15-line Python/Julia one-liner printing only target metrics (overlap error, energy error, max bond dim $\chi$, wall time).

## 4. Cluster Invariants (LMU `kng`)
- Compute never runs on login nodes; precompile only inside `intjob` / `salloc`.
- Julia depot lives on `$WORK` (`/project/theorie/z/Zhiyue.Chen`); job outputs live on `$SCRATCH` (`/scratch/z/Zhiyue.Chen`).
- Never modify `AGENTS.md` or `.agents/skills/` inside an active HPC thread.
- If harvesting updates `cluster_results/`, run `uv run python test/check_repo_hygiene.py` before finishing.
