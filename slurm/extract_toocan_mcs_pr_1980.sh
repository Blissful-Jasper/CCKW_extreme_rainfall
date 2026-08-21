#!/usr/bin/env bash
#SBATCH --account=mh1498
#SBATCH --job-name=mcs_pr_1980
#SBATCH --partition=compute
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --mail-type=FAIL
#SBATCH --output=/work/mh1498/m301257/code_extreme_event/logs/mcs_pr_1980_%j.log

set -euo pipefail

project=/work/mh1498/m301257/code_extreme_event
python_bin=/home/m/m301257/.conda/envs/xianpu/bin/python
workers=1

# Avoid nested numerical-library threads and HDF5 file-lock probing. The Python
# driver provides parallelism with one independent process per active date.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
export MPLCONFIGDIR=/tmp/mpl-mcs-pr-${SLURM_JOB_ID}

mkdir -p "${MPLCONFIGDIR}"
cd "${project}"

date
echo "job id     : ${SLURM_JOB_ID}"
echo "node       : ${SLURMD_NODENAME:-unknown}"
echo "allocated  : ${SLURM_CPUS_PER_TASK} cpus"
echo "workers    : ${workers} (fixed)"

"${python_bin}" "${project}/scripts/extract_toocan_mcs_pr.py" \
    --experiment cntl \
    --year 1980 \
    --lat-min -15 \
    --lat-max 15 \
    --workers "${workers}" \
    "$@"

date
