# Durables estimation jobs (Gadi)

PBS scripts for the cross-entropy SMM estimation of the durables model,
grouped by purpose:

| Folder | Contents |
|---|---|
| `selfgen/` | Parameter-recovery sweeps: data are generated from the model at known parameters, then re-estimated (γ_c sweep at 5,200 cores; σ_w sweep at 1,040 cores; EGM and NEGM upper envelopes; female and male calibration overlays) |
| `data-estimation/separable/females/` | Estimation on the female moments with the default calibration (`calibration/main.yaml`): xlarge (2,080 samples) and xxl (4,160 samples), EGM and NEGM |
| `data-estimation/separable/males/` | Estimation on the male moments (`spec_factory_males.yaml`): xxl, EGM and NEGM |
| `data-estimation/cobb_douglas/` | Same xlarge and xxl jobs as the separable folders, plus the four-type large EGM job, with `MOD="syntax/cobb_douglas"` |
| `generic/` | `run_estimation.pbs`: one run, configured through `MOD`, `SPEC`, `GRID`, `N_SIM` environment variables |
| `batches/` | Convenience submitters for the usual job sets (run from the repo root) |

Submit any script with `qsub` from anywhere inside the repository, or with
`scripts/run_pbs.sh`, which lists and confirms before submitting and matches
substrings against the path (`scripts/run_pbs.sh selfgen egm`).

## Conventions shared by every script

- **Repo root** is found by walking up from the submission directory to
  `pyproject.toml`, so the scripts may live at any depth.
- **Working directory** is `/scratch/tp66/$USER/durables_est/jobs/<jobid>`,
  not the repository: the repo is imported through `PYTHONPATH`. Core files
  or any other stray output therefore land on scratch, never on the 10 GiB
  home quota. `--local-results none` disables the copy of results into the
  repository for the same reason.
- **Core dumps are disabled on every rank** by launching through
  `bash -c 'ulimit -c 0; exec python3 …'`; a plain `ulimit` in the job script
  does not reach the ranks that OpenMPI's daemons start on other nodes.
- **Collectives**: `OMPI_MCA_coll=^hcoll,ucc`. On 23 Sep 2026 (job 179615514)
  146 ranks died with SIGBUS inside UCC's shared-memory collectives as nodes
  ran out of memory, leaving 134 core files in the repository.
- **Restart loop**: rank memory grows every CE iteration (about 1.8 GB per
  iteration at grid 600, 60 MB at grid 300), so each script runs
  `ITERS_PER_RESTART` iterations per process, exits with code 42 after
  checkpointing, and restarts until the estimator converges or the walltime
  budget (`WALL_SECONDS`, which must equal the `#PBS -l walltime`) is spent.
  Checkpoints live under `--scratch`; results under
  `/g/data/tp66/results/durables/estimation/`.
- **Exit status** is that of the last `mpiexec` segment (42 counts as
  success: budget spent, checkpoint saved). Logs go to
  `/g/data/tp66/logs/durables/<jobid>.gadi-pbs.{OU,ER}`.

## Scripts

| Script | Queue | ncpus | mem | walltime | Spec | Iters/segment | Upper envelope |
|---|---|---|---|---|---|---|---|
| `data-estimation/separable/females/run_xlarge_egm.pbs` | normalsr | 2080 | 9600GB | 5:00:00 | baseline_xlarge_egm.yaml | 3 | FUES (EGM) |
| `data-estimation/separable/females/run_xlarge_negm.pbs` | normalsr | 2080 | 9600GB | 5:00:00 | baseline_xlarge_negm.yaml | 3 | NEGM |
| `data-estimation/separable/females/run_xxl_egm.pbs` | normalsr | 4160 | 19200GB | 5:00:00 | baseline_xlarge_egm.yaml | 3 | FUES (EGM) |
| `data-estimation/separable/females/run_xxl_negm.pbs` | normalsr | 4160 | 19200GB | 6:00:00 | baseline_xlarge_negm.yaml | 3 | NEGM |
| `data-estimation/separable/females/run_large_egm_types.pbs` | normalsr | 4160 | 19200GB | 5:00:00 | baseline_large_egm_types.yaml | 3 | FUES (EGM) |
| `data-estimation/separable/males/run_xxl_egm_males.pbs` | normalsr | 4160 | 19200GB | 6:00:00 | baseline_xlarge_egm_males.yaml | 3 | FUES (EGM) |
| `data-estimation/separable/males/run_xxl_negm_males.pbs` | normalsr | 4160 | 19200GB | 7:00:00 | baseline_xlarge_negm_males.yaml | 3 | NEGM |
| `data-estimation/cobb_douglas/females/run_xlarge_egm.pbs` | normalsr | 2080 | 9600GB | 5:00:00 | baseline_xlarge_egm.yaml | 3 | FUES (EGM) |
| `data-estimation/cobb_douglas/females/run_xlarge_negm.pbs` | normalsr | 2080 | 9600GB | 5:00:00 | baseline_xlarge_negm.yaml | 3 | NEGM |
| `data-estimation/cobb_douglas/females/run_xxl_egm.pbs` | normalsr | 4160 | 19200GB | 5:00:00 | baseline_xlarge_egm.yaml | 3 | FUES (EGM) |
| `data-estimation/cobb_douglas/females/run_xxl_negm.pbs` | normalsr | 4160 | 19200GB | 6:00:00 | baseline_xlarge_negm.yaml | 3 | NEGM |
| `data-estimation/cobb_douglas/females/run_large_egm_types.pbs` | normalsr | 4160 | 19200GB | 5:00:00 | baseline_large_egm_types.yaml | 3 | FUES (EGM) |
| `data-estimation/cobb_douglas/males/run_xxl_egm_males.pbs` | normalsr | 4160 | 19200GB | 6:00:00 | baseline_xlarge_egm_males.yaml | 3 | FUES (EGM) |
| `data-estimation/cobb_douglas/males/run_xxl_negm_males.pbs` | normalsr | 4160 | 19200GB | 7:00:00 | baseline_xlarge_negm_males.yaml | 3 | NEGM |
| `selfgen/run_selfgen_sweep_gamma_c_egm.pbs` | normalsr | 5200 | 24000GB | 5:00:00 | selfgen_sweep_gamma_c_egm.yaml | 10 | FUES (EGM) |
| `selfgen/run_selfgen_sweep_gamma_c_egm_males.pbs` | normalsr | 5200 | 24000GB | 5:00:00 | selfgen_sweep_gamma_c_egm.yaml | 10 | FUES (EGM) |
| `selfgen/run_selfgen_sweep_gamma_c_negm.pbs` | normalsr | 5200 | 24000GB | 5:00:00 | selfgen_sweep_gamma_c_negm.yaml | 10 | NEGM |
| `selfgen/run_selfgen_sweep_gamma_c_negm_males.pbs` | normalsr | 5200 | 24000GB | 5:00:00 | selfgen_sweep_gamma_c_negm.yaml | 10 | NEGM |
| `selfgen/run_selfgen_sweep_sigma_w_egm.pbs` | normalsr | 1040 | 4800GB | 5:00:00 | selfgen_sweep_sigma_w_egm.yaml | 10 | FUES (EGM) |
| `selfgen/run_selfgen_sweep_sigma_w_negm.pbs` | normalsr | 1040 | 4800GB | 5:00:00 | selfgen_sweep_sigma_w_negm.yaml | 10 | NEGM |
| `generic/run_eval_theta.pbs` | normalsr | 104 | 480GB | 1:00:00 | any (`SPEC=`), plan JSON (`PLAN=`) | — | as the estimation (`METHODS=`) |

The NEGM scripts use the same estimation spec as their EGM twin (the
`*_negm*.yaml` files differ only in their title line) and select NEGM with
`--methods-override adjuster_cons.upper_env.upper_envelope=NEGM`; the
separate spec name keeps EGM and NEGM results in separate folders.

## Variants through `qsub -v`

Every active script reads `MOD`, `SPEC`, `SPEC_FACTORY`, `GRID` and `N_SIM`
from the environment before falling back to its defaults, so one script
serves a family of runs:

```bash
qsub -N xxlEGM_s7 -v SPEC=baseline_xlarge_egm_seed7.yaml \
     benchmarks/durables/estimation/data-estimation/separable/females/run_xxl_egm.pbs
```

Results are filed under the spec's name, so a variant needs its own spec
file (a copy with the changed line and a title noting the change):
`baseline_xlarge_*_seed{7,11,99,123,2026}.yaml` change only
`sampling_seed`; `baseline_xlarge_egm*_nsim20k.yaml` are the base specs under
a new name for `N_SIM=20000` runs; `selfgen_sweep_gamma_c_low_{egm,negm}.yaml`
sweep the five lowest γ_c values with 1,040 CE samples per point.
`batches/submit_tier1.sh` and `submit_tier2.sh` are the 28 Sep 2026 run
plan (NEGM at xxl, CE-seed robustness, low-γ_c recovery, N_SIM sensitivity).

## Robustness campaign, 28–30 Sep 2026

Dimensions and where each lives:

| Dimension | Values | How it is set | Spec name carries |
|---|---|---|---|
| CE sampling seed | 42 (base), 7, 123, 2026, 11, 99 | `sampling_seed` inside the spec | `_seed<n>` |
| Upper envelope | EGM (FUES), NEGM | `--methods-override …=NEGM` in the script | `_egm` / `_negm` |
| Sex | females (base calibration), males | script (`spec_factory_males.yaml`, `_14_1` moments) | `_males` |
| Income grid `N_wage` | 4 (base), 6, 8 | `EXTRA_SETTINGS=N_wage=6`; needs 56 ranks/node (`NRANKS=2080,PPR=7`) | `_nwage<n>` |
| Housing ceiling `h_max` | 10 (base), 8, 12.5, 15 | `EXTRA_SETTINGS=h_max=15;w_max=17.5` (`w_max` keeps its 2.5 gap) | `_hmax<x>` |
| Asset ceiling `a_max` (29 Sep) | 7.5 (base), 10, 15, 20 | `EXTRA_SETTINGS=a_max=15;w_max=20` (`w_max = a_max + 5`, the base offset; adjuster wealth is `1.045·a + h + y`) | `_amax<x>` |
| Joint ceiling (29 Sep) | `a_max = 20, h_max = 20` | `EXTRA_SETTINGS=a_max=20;h_max=20;w_max=30` | `_amax20_hmax20` |
| Simulated agents `N_SIM` | 10000 (base), 20000 | `N_SIM=20000` | `_nsim20k` |
| CE samples per point (recovery) | 520 (base), 1,040 | ranks per sweep point | `selfgen_sweep_gamma_c_low_*` |

**Objective at fixed θ (`generic/run_eval_theta.pbs`, `examples/durables/eval_theta.py`).**
A change in a numerical setting moves both the objective surface and the
basin the cross-entropy sampler lands in. To separate the two, a plan JSON
lists (θ, settings) pairs and the job evaluates the objective at each — one
solve and simulation per pair, one MPI rank per evaluation, about 100 s and
1 SU each at grid 600 — writing per-moment weighted contributions that sum to
the loss (`<results>/eval_theta/<OUT>_<jobid>.{json,csv}`). A θ evaluated under
the settings of the run that produced it reproduces that run's objective
exactly, which checks the plan. The plans of 29 Sep are in `batches/eval_theta_*.json`.

**Result of the `a_max` runs (29 Sep 2026).** The seed-42 baselines depend
on the asset ceiling: at the baseline female θ (α .628, γ_c 1.253) the
objective is 27.62 with `a_max = 7.5` and 33–34 once `a_max ≥ 10` (the
asset ceiling alone +5.5, the adjuster wealth ceiling alone +2.5, grid
spacing ≤ 0.25); the male baseline θ goes from 89.4 to 98–103. The ceiling
truncates the over-saving of those θ (βR = 1.035) and redirects it into
housing and consumption, which fits the real-wealth and consumption moments.
With the ceiling lifted the estimate is α ≈ .40–.43, γ_c ≈ 2.1, objective
29.3–29.5, the same for `a_max` 10/15/20 and for EGM and NEGM, and
(`a_max = 20`, `w_max = 25`) is non-binding for every θ tried. Details and
tables: `AI/working/29092026/session_amax_campaign.md`.

Seed, sex and method variants run at the xxl size (4,160 samples); the
settings variants of 28 Sep at the xlarge size (2,080 samples), whose base results are
30.953188 (EGM) and 30.926550 (NEGM) for females. The 2,080-sample runs found
poorer CE basins than the 4,160-sample ones, so the `a_max` variants of 29 Sep
run at the xxl size (`batches/submit_amax_2026-09-29.sh`), against the xxl base
results 27.618884 (EGM females), 89.421628 (EGM males) and 26.708638 (NEGM females).

## Cobb-Douglas runs, 28 Dec 2026

The Cobb-Douglas job scripts are the separable scripts with three lines changed
(job name, title comment, `MOD="syntax/cobb_douglas"`), so they stage the
environment on jobfs, restart in three-iteration segments and accept
`WALL_SECONDS`, `RUN_ID` and `RESUME` in the same way. The free parameters are
`beta`, `alpha`, `rho`, `tau` and `theta`.

The first runs use the grid limits of the separable runs at `a_max = 20`:
`EXTRA_SETTINGS="a_max=20;h_max=10;w_max=25"` (the Cobb-Douglas settings file
has `a_max = 7.5`, `h_max = 7.5`, `w_max = 12`). The specs are
`cobb_douglas/estimation/baseline_xlarge_{egm,negm}[_males]_amax20_hmax10[_seed{7,2026}].yaml`,
each identical to its base spec but for the header line and, for the seed
variants, `sampling_seed`. `batches/submit_cd_2026-12-28.sh` submits the twelve
jobs (women and men, EGM and NEGM, CE seeds 42, 7 and 2026), four for each
seed. Results are filed under `<results>/cobb_douglas/<spec>/est_<run id>/`.

## Separable runs with theta free, 28 Dec 2026

One change against the separable `a_max = 20` runs: the terminal-value scale
`theta`, fixed at 1.3498 in those runs, is a sixth free parameter on
[1, 100000]. At the estimates of the earlier runs, values of `theta` below
about 100 leave the simulated profiles to age 59 unchanged, and the objective
of the female EGM run is lowest near 10,000 among the values tried. The specs
are `separable/estimation/baseline_xlarge_{egm,negm}[_males]_amax20_theta[_seed{7,2026}].yaml`,
each identical to its `amax20` base spec but for the header line, the `theta`
entry and, for the seed variants, `sampling_seed`.
`batches/submit_sep_theta_2026-12-28.sh` submits the twelve jobs with
`EXTRA_SETTINGS="a_max=20;w_max=25"`.

A draw with a large `theta` and a small `gamma_c` gives a degenerate solution
(consumption near zero, assets at the grid limit). Such a draw is scored at a
large objective or, in the EGM runs, raises in the upper-envelope step and is
scored at the penalty loss; it runs no longer than an ordinary draw.

## Cobb-Douglas runs with the housing floor free, 29 Dec 2026

In the Cobb-Douglas runs of 28 Dec the six women's estimates of `tau` lie at
the upper limit 0.25 of its search range, and four of the six estimates of
`theta` lie within 0.04 of its upper limit 3.0. At the estimate of the EGM run
with CE seed 7 the model's mean housing at ages 25 to 29 is 2.9 times the
data. The specs
`cobb_douglas/estimation/baseline_xlarge_{egm,negm}_amax20_hmax10_hfloor[_seed{7,2026}].yaml`
make three changes against the women's specs of 28 Dec. The housing floor
`d_ubar` of the utility function is a sixth free parameter on [0.001, 0.5];
one model unit is AUD 100,000, so the floor is at most AUD 50,000. `theta` is
searched on [0.5, 300] and `tau` on [0.04, 0.5]. The specs with `wide` in
place of `hfloor` make the two range changes only and keep `d_ubar` at 0.001.
`batches/submit_cd_hfloor_2026-12-29.sh` submits either set of six jobs (EGM
and NEGM, CE seeds 42, 7 and 2026) with
`EXTRA_SETTINGS="a_max=20;h_max=10;w_max=25"`.

At extreme values the EGM solution can raise an error (`ValueError: negative
dimensions not allowed`), for example at `alpha = 0.95` or at `rho = 1.2`
with `theta = 300` and `tau = 0.5`; the driver scores such a draw at the
penalty loss. The NEGM objective at those points is 37 or more, against
20 to 23 at the best tested points. Where `rho` is at most 2 and `theta` is at least
200 the EGM and NEGM objectives can differ (by 5.1 at one tested point), so an
estimate is evaluated under the other method before it is read as a fit.

**Recovering a result.** Every job writes
`<results>/<mod>/<spec>/manifest_est_<run id>.json` (job id, git commit,
spec, every override, ranks, walltime, purpose) and appends a line to
`<results>/manifests/runs.csv`; the estimation itself writes `summary.json`
(θ, SE, objective, converged, iterations) into `est_<run id>/`. The PBS log is
`/g/data/tp66/logs/durables/<job id>.gadi-pbs.OU`. `scripts/collect_estimation_results.py`
joins all of these into one CSV/Markdown table with the variant fields as
columns (run it on Gadi, or on the Mac against the sshfs mount with
`--results ~/gadi/g/data/tp66/results/durables/estimation --logs ~/gadi/g/data/tp66/logs/durables`).

## Retired scripts (`old/`)

Kept for reference; `scripts/run_pbs.sh` skips them. Retired on 28 Sep 2026
after reading every job log since 30 Jun 2026:

| Script | Queue | ncpus | mem | walltime | Spec | Iters/segment | Upper envelope |
|---|---|---|---|---|---|---|---|
| `data-estimation/separable/females/old/run_large_egm.pbs` | normalsr | 1040 | 4800GB | 5:00:00 | baseline_large_egm.yaml | 3 | FUES (EGM) |
| `data-estimation/separable/females/old/run_large_egm_hugemem.pbs` | hugemem | 192 | 5000GB | 5:00:00 | baseline_large_egm.yaml | 25 | FUES (EGM) |
| `data-estimation/separable/females/old/run_large_negm.pbs` | normalsr | 1040 | 4800GB | 5:00:00 | baseline_large_negm.yaml | 3 | NEGM |
| `data-estimation/separable/females/old/run_large_negm_hugemem.pbs` | hugemem | 192 | 5000GB | 5:00:00 | baseline_large_negm.yaml | 25 | NEGM |
| `data-estimation/separable/females/old/run_xxl_egm_normal.pbs` | normal | 3840 | 15200GB | 5:00:00 | baseline_xlarge_egm.yaml | 3 | FUES (EGM) |
| `data-estimation/separable/males/old/run_large_egm_males.pbs` | normalsr | 1040 | 4800GB | 10:00:00 | baseline_large_egm_males.yaml | 3 | FUES (EGM) |
| `data-estimation/separable/males/old/run_large_egm_males_hugemem.pbs` | hugemem | 192 | 5000GB | 5:00:00 | baseline_large_egm_males.yaml | 25 | FUES (EGM) |
| `data-estimation/separable/males/old/run_large_negm_males.pbs` | normalsr | 1040 | 4800GB | 5:00:00 | baseline_large_negm_males.yaml | 3 | NEGM |
| `data-estimation/separable/males/old/run_large_negm_males_hugemem.pbs` | hugemem | 192 | 5000GB | 5:00:00 | baseline_large_negm_males.yaml | 25 | NEGM |
| `data-estimation/separable/males/old/run_xxl_egm_males_normal.pbs` | normal | 3840 | 15200GB | 5:00:00 | baseline_xlarge_egm_males.yaml | 3 | FUES (EGM) |
| `generic/old/run_estimation.pbs` | expresssr | 520 | 2400GB | 1:00:00 | `$SPEC` (default baseline.yaml) | none | FUES (EGM) |

- `*/old/run_large_*.pbs` (1,040 normalsr cores or 192 hugemem cores):
  superseded by the xlarge and xxl runs, which sample 2,080 and 4,160 draws
  per iteration against 1,040 and 192. The male variants never converged in
  their 5 h budget (0 of 11 runs); the hugemem ones were the cheapest per
  iteration (27 SU) but hugemem jobs of 144–192 cores are capped at 5 h.
- `*/old/run_xxl_egm*_normal.pbs`: 0 converged in 14 two-hour runs. The
  Cascade Lake nodes fit only 36 grid-600 ranks per 48-core node, so a
  quarter of the charged cores idle, and with `n_samples` equal to the rank
  count they run a 2,880-sample estimator that cannot reproduce the
  4,160-sample xxl results.
- `generic/old/run_estimation.pbs`: no restart loop, so memory growth ends
  it near iteration 44, and `expresssr` charges three times the normalsr rate.

Every converged run since 10 Sep 2026 reproduced the earlier loss to six
decimals (the estimator is seeded), so re-running an unchanged spec only
confirms a result already under `/g/data/tp66/results/durables/estimation/`.

Memory per rank on `normalsr` is at most 4.6 GB (480 GB per 104-core node);
the 5,200-core sweeps therefore use 10-iteration segments and the grid-600
runs 3-iteration segments. The xxl EGM runs converge in 3.4–4.4 h (65 and
72 iterations); the male EGM script has 6 h because one 5-hour run stopped
at 69 of 72 iterations, and the NEGM scripts 6 h and 7 h because NEGM took
26 per cent more iterations than EGM at the xlarge size. Walltime is
charged as used.
