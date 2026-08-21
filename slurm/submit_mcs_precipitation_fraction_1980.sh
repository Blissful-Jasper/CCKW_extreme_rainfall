#!/usr/bin/env bash
#SBATCH --account=mh1498
#SBATCH --job-name=mcs_pr_frac_1980
#SBATCH --partition=compute
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --output=/work/mh1498/m301257/code_extreme_event/logs/mcs_pr_fraction_1980_%j.log

set -euo pipefail

project=/work/mh1498/m301257/code_extreme_event
python_bin=/home/m/m301257/.conda/envs/xianpu/bin/python
stage=${STAGE:-all}
workers=${WORKERS:-8}
time_chunk=${TIME_CHUNK:-6}

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
export MPLBACKEND=Agg
export MPLCONFIGDIR=/tmp/mpl-mcs-pr-fraction-${SLURM_JOB_ID}
mkdir -p "${MPLCONFIGDIR}"

cd "${project}"
date
echo "job id     : ${SLURM_JOB_ID}"
echo "node       : ${SLURMD_NODENAME:-unknown}"
echo "stage      : ${stage}"
echo "workers    : ${workers}"

"${python_bin}" "${project}/scripts/plot_mcs_precipitation_fraction.py" \
    "${stage}" \
    --experiment cntl \
    --year 1980 \
    --lat-min -15 \
    --lat-max 15 \
    --workers "${workers}" \
    --time-chunk "${time_chunk}" \
    "$@"

date

# Normal submission:
#   sbatch slurm/submit_mcs_precipitation_fraction_1980.sh
# Plot an existing annual result only:
#   sbatch --export=ALL,STAGE=plot slurm/submit_mcs_precipitation_fraction_1980.sh
