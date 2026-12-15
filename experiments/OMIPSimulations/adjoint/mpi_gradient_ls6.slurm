#!/bin/bash
#----------------------------------------------------
# adjoint/mpi_gradient.jl on one LS6 A100 node: two MPI ranks on two of its GPUs and, at the same time, one process on
# the third; then their comparison. From experiments/OMIPSimulations:
#   CONFIG=adjoint/configs/<cfg>.json sbatch -A ADCIRC --mail-user=<address> adjoint/mpi_gradient_ls6.slurm
# The config's "name" must be its file name. Output: adjoint/logs/<job name>.o<jobid> and
# adjoint/logs/<config>_{1,2}ranks.<jobid>.log; results in adjoint/results/.
#----------------------------------------------------
#SBATCH -J MpiGradient
#SBATCH -o adjoint/logs/%x.o%j
#SBATCH -e adjoint/logs/%x.e%j
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH --ntasks-per-node 3
#SBATCH -t 02:00:00
#SBATCH --mail-type=ALL

cd "$SLURM_SUBMIT_DIR" || exit 1
[ -f adjoint/Project.toml ] || { echo "Submit from experiments/OMIPSimulations (no adjoint/Project.toml in $PWD)" >&2; exit 1; }
mkdir -p adjoint/logs adjoint/results
source "$HOME/.bashrc"          # JULIA_DEPOT_PATH; before `set -u`
module load tacc-apptainer 2>/dev/null || true
command -v apptainer >/dev/null || { echo "apptainer not found (module load tacc-apptainer?)" >&2; exit 1; }
set -uo pipefail
export JULIA_NUM_PRECOMPILE_TASKS=16
export MPIR_CVAR_ASYNC_PROGRESS=1
# LS6 sets FI_PROVIDER=mlx on the host, which the container's libfabric does not have (jobs 3659118, 3683188).
export FI_PROVIDER="tcp;ofi_rxm"
# Each rank runs in its own container, between which MPICH's direct copies (of 8 KB and more) fail (job 3662772).
export MPIR_CVAR_CH4_CMA_ENABLE=0

CONFIG=${CONFIG:?set CONFIG to a config of mpi_gradient.jl}
[ -f "$CONFIG" ] || { echo "Config not found: $CONFIG" >&2; exit 1; }
NAME=$(basename "$CONFIG" .json)
SIF=${SIF:-$WORK/containers/julia_1.13_${TACC_SYSTEM}.sif}
[ -f "$SIF" ] || { echo "Missing container $SIF" >&2; exit 1; }
BIND=""
for d in /work /work2 /scratch; do [ -d "$d" ] && BIND="${BIND:+$BIND,}$d"; done
RUN="apptainer exec --nv ${BIND:+--bind $BIND} $SIF julia --project=adjoint"
echo "config: $CONFIG  container: $SIF  node: $SLURM_JOB_NODELIST"; date; nvidia-smi -L

echo "=== environment ($(date +%T))"
$RUN -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()' > "adjoint/logs/env.$SLURM_JOB_ID.log" 2>&1 ||
    { echo "Environment failed; see adjoint/logs/env.$SLURM_JOB_ID.log" >&2; exit 1; }
echo "=== gradients ($(date +%T))"
CUDA_VISIBLE_DEVICES=2 srun --mpi=pmi2 --overlap -n 1 $RUN -O0 adjoint/mpi_gradient.jl "$CONFIG" \
    > "adjoint/logs/${NAME}_1ranks.$SLURM_JOB_ID.log" 2>&1 &
CUDA_VISIBLE_DEVICES=0,1 srun --mpi=pmi2 --overlap -n 2 $RUN -O0 adjoint/mpi_gradient.jl "$CONFIG" \
    > "adjoint/logs/${NAME}_2ranks.$SLURM_JOB_ID.log" 2>&1
STATUS=$?
echo "two ranks: exit $STATUS"; date
wait %1; ONE=$?; echo "one process: exit $ONE"; date
[ $ONE -eq 0 ] || STATUS=$ONE
grep -h '^rank' adjoint/logs/${NAME}_?ranks.$SLURM_JOB_ID.log
[ $STATUS -eq 0 ] && $RUN adjoint/compare_mpi_gradient.jl "$NAME" 2>&1 | grep -v -E 'Warning|└'
exit $STATUS
