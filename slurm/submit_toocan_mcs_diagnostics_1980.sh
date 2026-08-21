#!/usr/bin/env bash
#SBATCH --account=mh1498
#SBATCH --job-name=toocan_mcs_diag_1980
#SBATCH --partition=compute
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --output=/work/mh1498/m301257/code_extreme_event/logs/toocan_mcs_diag_1980_%j.log

set -euo pipefail

project=/work/mh1498/m301257/code_extreme_event
python_bin=/home/m/m301257/.conda/envs/xianpu/bin/python

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
export MPLBACKEND=Agg
export MPLCONFIGDIR=/tmp/mpl-toocan-mcs-${SLURM_JOB_ID}

mkdir -p "${MPLCONFIGDIR}"
cd "${project}"

date
echo "job id : ${SLURM_JOB_ID}"
echo "node   : ${SLURMD_NODENAME:-unknown}"

"${python_bin}" "${project}/scripts/analyze_toocan_mcs_diagnostics.py" \
    --project "${project}" \
    --experiment cntl \
    --year 1980 \
    --lat-min -15 \
    --lat-max 15 \
    --workers 8 \
    --time-chunk 6

date
