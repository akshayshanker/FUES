#!/bin/bash
# submit_cd_hfloor_2026-12-29.sh — women's Cobb-Douglas estimations of 29 Dec 2026: the housing floor d_ubar of the
# utility function as a sixth free parameter, with wider search ranges for theta and tau. Two sets of six jobs,
# 274,560 SU each at the walltime limits.
#
# Reason. In the Cobb-Douglas runs of 28 Dec 2026 (submit_cd_2026-12-28.sh) the six women's estimates of tau lie at
# the upper limit 0.25 of its search range, four of the six estimates of theta lie within 0.04 of its upper limit
# 3.0, and the model's mean housing at ages 25 to 29 is 2.9 times the data, the largest single term of the
# objective. With u(c, h) = (c^alpha (h + d_ubar)^(1-alpha))^(1-rho)/(1-rho)
# and d_ubar = 0.001 every household owns housing in proportion to its resources; a larger d_ubar lets a household
# with few resources own little housing. One model unit is AUD 100,000, so the upper limit 0.5 of d_ubar is
# AUD 50,000. Evaluations at the estimate (objective 25.98) gave 24.59 at theta = 100, 24.39 at tau = 0.35, 22.45
# with both, 21.48 at theta = 100 with tau = 0.5, and 20.19 at theta = 100 with tau = 0.5 and d_ubar = 0.5, with
# EGM and NEGM within 0.03 at each of these points.
#
#   bash benchmarks/durables/estimation/batches/submit_cd_hfloor_2026-12-29.sh hfloor   # d_ubar on [0.001, 0.5], theta on [0.5, 300], tau on [0.04, 0.5]
#   bash benchmarks/durables/estimation/batches/submit_cd_hfloor_2026-12-29.sh wide     # theta on [0.5, 300], tau on [0.04, 0.5]; d_ubar at its calibrated value 0.001
#
# Each set: EGM and NEGM at CE seeds 42, 7 and 2026. Everything else equals the women's runs of 28 Dec 2026: the
# other search ranges, the targets and weights, grid 600, 10,000 simulated households, the grid limits a_max = 20,
# h_max = 10 and w_max = 25, and the xxl layout (4,160 ranks on 40 normalsr nodes, 3-iteration segments, Python
# environment staged on jobfs).
#
# Run from the repository root. No delayed start times (qsub -a). Walltimes are the script defaults (5 hours for
# EGM, 6 for NEGM); a run that reaches its limit stops on its checkpoint and is resumed with
# RUN_ID=<run id>,RESUME=1. Results are filed under
# /g/data/tp66/results/durables/estimation/cobb_douglas/<spec>/est_<run id>/; every job writes a manifest.
set -euo pipefail
D=benchmarks/durables/estimation/data-estimation/cobb_douglas
LIMITS='EXTRA_SETTINGS=a_max=20;h_max=10;w_max=25'

sub() {   # sub <job name> <script> <specification> <purpose tag>
    [ -f "examples/durables/syntax/cobb_douglas/estimation/$3" ] || { echo "ERROR: no specification $3" >&2; exit 1; }
    local id; id=$(qsub -N "$1" -v "SPEC=$3,$LIMITS,PURPOSE=$4" "$2")
    printf '  %-15s %-62s %s\n' "$1" "$3" "$id"
}
six() {   # six <letter of the job names> <suffix of the specifications> <purpose tag>
    local seed s
    for seed in 42 7 2026; do
        s=""; [ "$seed" = 42 ] || s="_seed$seed"
        sub "cd${1}EGM_s$seed"  "$D/females/run_xxl_egm.pbs"  "baseline_xlarge_egm_amax20_hmax10_$2$s.yaml"  "$3"
        sub "cd${1}NEGM_s$seed" "$D/females/run_xxl_negm.pbs" "baseline_xlarge_negm_amax20_hmax10_$2$s.yaml" "$3"
    done
}

[ -f pyproject.toml ] || { echo "ERROR: run from the repository root" >&2; exit 1; }
[ $# -ge 1 ] || { echo "usage: $0 hfloor|wide ..." >&2; exit 1; }
for group in "$@"; do
    case "$group" in
    hfloor) six f hfloor cd-hfloor-2026-12-29 ;;
    wide)   six w wide   cd-wide-2026-12-29 ;;
    *) echo "usage: $0 hfloor|wide ..." >&2; exit 1 ;;
    esac
done
