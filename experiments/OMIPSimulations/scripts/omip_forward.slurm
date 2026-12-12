#!/bin/bash
#----------------------------------------------------
# Forward OMIP run on one Vista GH200 (NumericalEarth.jl/experiments/OMIPSimulations).
#
# Usage, from experiments/OMIPSimulations:
#   CONFIG=scripts/configs/<cfg>.json sbatch -p gh-dev -t 02:00:00 scripts/omip_forward.slurm
# Runs in the experiment's own environment (its Manifest is resolved for Julia 1.13), instantiated by the job.
# The container defaults to $WORK/containers/julia_1.13_$TACC_SYSTEM.sif; override with SIF=.
# Output: logs/<job name>.o<jobid>; model output where the config's `output_dir` points.
#----------------------------------------------------
#SBATCH -J OMIPForward
#SBATCH -o logs/%x.o%j
#SBATCH -e logs/%x.e%j
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 08:00:00
#SBATCH -A ADCIRC
#SBATCH --mail-user=ajseth@utexas.edu
#SBATCH --mail-type=ALL

cd "$SLURM_SUBMIT_DIR" || exit 1
[ -f scripts/run_forward.jl ] || { echo "Submit from experiments/OMIPSimulations (no scripts/run_forward.jl in $PWD)" >&2; exit 1; }
source "$HOME/.bashrc"          # JULIA_DEPOT_PATH, ECCO credentials; before `set -u`
module load tacc-apptainer 2>/dev/null || true
command -v apptainer >/dev/null || { echo "apptainer not found (module load tacc-apptainer?)" >&2; exit 1; }
set -uo pipefail

CONFIG=${CONFIG:?set CONFIG=scripts/configs/<cfg>.json}
PROJECT=${PROJECT:-.}
SIF=${SIF:-$WORK/containers/julia_1.13_${TACC_SYSTEM}.sif}
[ -f "$SIF" ] || { echo "Missing container $SIF" >&2; exit 1; }
[ -f "$CONFIG" ] || { echo "Config not found: $CONFIG" >&2; exit 1; }
echo "config: $CONFIG  project: $PROJECT  container: $SIF"; date; hostname
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

BIND=""
for d in /work /work2 /scratch; do [ -d "$d" ] && BIND="${BIND:+$BIND,}$d"; done

RUN="apptainer exec --nv ${BIND:+--bind $BIND} $SIF julia --project=$PROJECT"

echo "=== environment ($(date +%T))"
$RUN -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()' > "logs/env.$SLURM_JOB_ID.log" 2>&1 ||
    { echo "Environment failed; see logs/env.$SLURM_JOB_ID.log" >&2; exit 1; }
echo "=== run ($(date +%T))"

$RUN --check-bounds=no -t 8 scripts/run_forward.jl "$CONFIG"
STATUS=$?
date
exit $STATUS
