#!/bin/bash
# submit_sep_theta_2026-12-28.sh — separable estimations with the terminal-value scale theta as a sixth free
# parameter (28 Dec 2026): twelve jobs, 599k SU at the walltime limits.
#
# One change against the separable a_max = 20 runs of 29 Sep 2026 and their repeats of December 2026: theta, fixed
# at 1.3498 in those runs, is estimated on the range given in the specs. Everything else is the same: xxl layout
# (4,160 ranks on 40 normalsr nodes, 3-iteration segments, environment staged on jobfs), targets, weights, grid
# limits a_max = 20 and w_max = 25, grid 600, 10,000 simulated households.
#
#   bash benchmarks/durables/estimation/batches/submit_sep_theta_2026-12-28.sh seed42     # women and men, EGM and NEGM, CE seed 42
#   bash benchmarks/durables/estimation/batches/submit_sep_theta_2026-12-28.sh seed7      # the same four at CE seed 7
#   bash benchmarks/durables/estimation/batches/submit_sep_theta_2026-12-28.sh seed2026   # the same four at CE seed 2026
#
# Run from the repository root. No delayed start times (qsub -a). Walltimes are the script defaults (5, 6, 6 and
# 7 hours); a run that reaches its limit stops on its checkpoint and is resumed with RUN_ID=<run id>,RESUME=1.
# Results are filed under /g/data/tp66/results/durables/estimation/separable/<spec>/est_<run id>/.
set -euo pipefail
D=benchmarks/durables/estimation/data-estimation/separable
P=PURPOSE=sep-theta-free-2026-12-28
LIMITS='EXTRA_SETTINGS=a_max=20;w_max=25'

sub() {   # sub <job name> <script> <specification>
    [ -f "examples/durables/syntax/separable/estimation/$3" ] || { echo "ERROR: no specification $3" >&2; exit 1; }
    local id; id=$(qsub -N "$1" -v "SPEC=$3,$LIMITS,$P" "$2")
    printf '  %-15s %-58s %s\n' "$1" "$3" "$id"
}
four() {  # four <seed>: the four jobs of one CE seed
    local s=""; [ "$1" = 42 ] || s="_seed$1"
    sub "thEGM_s$1"   "$D/females/run_xxl_egm.pbs"      "baseline_xlarge_egm_amax20_theta$s.yaml"
    sub "thNEGM_s$1"  "$D/females/run_xxl_negm.pbs"     "baseline_xlarge_negm_amax20_theta$s.yaml"
    sub "thEGMm_s$1"  "$D/males/run_xxl_egm_males.pbs"  "baseline_xlarge_egm_males_amax20_theta$s.yaml"
    sub "thNEGMm_s$1" "$D/males/run_xxl_negm_males.pbs" "baseline_xlarge_negm_males_amax20_theta$s.yaml"
}

[ -f pyproject.toml ] || { echo "ERROR: run from the repository root" >&2; exit 1; }
[ $# -ge 1 ] || { echo "usage: $0 seed42|seed7|seed2026 ..." >&2; exit 1; }
for group in "$@"; do
    case "$group" in
    seed42)   four 42 ;;
    seed7)    four 7 ;;
    seed2026) four 2026 ;;
    *) echo "usage: $0 seed42|seed7|seed2026 ..." >&2; exit 1 ;;
    esac
done
