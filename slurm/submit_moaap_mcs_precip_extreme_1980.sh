#!/usr/bin/env bash
#SBATCH --account=mh1498
#SBATCH --job-name=moaap_pr_ext_1980
#SBATCH --partition=compute
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --output=/work/mh1498/m301257/code_extreme_event/slurm/log_moaap_pr_ext_1980_%j.log

set -euo pipefail

project=/work/mh1498/m301257/code_extreme_event
python_bin=/home/m/m301257/.conda/envs/xianpu/bin/python
workers=${WORKERS:-12}
time_chunk=${TIME_CHUNK:-6}

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
export MPLCONFIGDIR=/tmp/mpl-moaap-pr-ext-${SLURM_JOB_ID}
mkdir -p "${MPLCONFIGDIR}"

cd "${project}"
"${python_bin}" "${project}/scripts/analyze_precip_extreme_mcs_spatial.py" \
    compute --year 1980 --workers "${workers}" --time-chunk "${time_chunk}" "$@"
"${python_bin}" "${project}/scripts/analyze_precip_extreme_mcs_spatial.py" \
    finalize --year 1980
"${python_bin}" "${project}/scripts/plot_moaap_mcs_precip_extreme.py" \
    --year 1980
