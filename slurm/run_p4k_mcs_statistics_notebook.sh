#!/usr/bin/env bash
#SBATCH --account=mh1498
#SBATCH --job-name=p4k_mcs_stats
#SBATCH --partition=compute
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --output=/work/mh1498/m301257/code_extreme_event/slurm/log_p4k_mcs_stats_%j.log

set -euo pipefail

project=/work/mh1498/m301257/code_extreme_event
python_bin=/home/m/m301257/.conda/envs/xianpu/bin/python
notebook=${project}/notebooks/Extreme_pre_20min/03_statistic_average_MCSs_P99_p4k.ipynb

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
export MPLBACKEND=Agg
export MPLCONFIGDIR=/tmp/mpl-p4k-mcs-stats-${SLURM_JOB_ID}
mkdir -p "${MPLCONFIGDIR}"

cd "${project}"
date
echo "job id: ${SLURM_JOB_ID}"
echo "node: ${SLURMD_NODENAME:-unknown}"
"${python_bin}" -m jupyter nbconvert \
    --to notebook \
    --execute \
    --inplace \
    --ExecutePreprocessor.timeout=-1 \
    "${notebook}"
date
