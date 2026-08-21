#!/usr/bin/env bash
#SBATCH --account=mh1498
#SBATCH --job-name=repair_mcs_pr_1980
#SBATCH --partition=compute
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --mail-type=FAIL
#SBATCH --output=/work/mh1498/m301257/code_extreme_event/logs/repair_mcs_pr_1980_%j.log

set -euo pipefail

project=/work/mh1498/m301257/code_extreme_event
python_bin=/home/m/m301257/.conda/envs/xianpu/bin/python

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
export MPLCONFIGDIR=/tmp/mpl-repair-mcs-pr-${SLURM_JOB_ID}
mkdir -p "${MPLCONFIGDIR}"

cd "${project}"
for day in 1980-03-10 1980-09-22; do
    "${python_bin}" "${project}/scripts/extract_toocan_mcs_pr.py" \
        --experiment cntl \
        --year 1980 \
        --lat-min -15 \
        --lat-max 15 \
        --start-date "${day}" \
        --end-date "${day}" \
        --workers 1
done
