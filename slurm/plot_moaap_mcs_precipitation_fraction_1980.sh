#!/usr/bin/env bash
#SBATCH --account=mh1498
#SBATCH --job-name=plot_moaap_frac
#SBATCH --partition=compute
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --output=/work/mh1498/m301257/code_extreme_event/slurm/log_plot_moaap_fraction_1980_%j.log

set -euo pipefail

project=/work/mh1498/m301257/code_extreme_event
python_bin=/home/m/m301257/.conda/envs/xianpu/bin/python

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
export MPLCONFIGDIR=/tmp/mpl-plot-moaap-fraction-${SLURM_JOB_ID}
mkdir -p "${MPLCONFIGDIR}"

cd "${project}"
"${python_bin}" "${project}/scripts/plot_moaap_mcs_precipitation_fraction.py" \
    --year 1980 \
    "$@"
