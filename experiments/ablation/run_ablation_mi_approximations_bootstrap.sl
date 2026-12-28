#!/bin/bash -e
#SBATCH --job-name=sicg_abl_boot
#SBATCH --cpus-per-task=5
#SBATCH --mem=8G
#SBATCH --array=1-250
#SBATCH --time=04:00:00
#SBATCH --partition=milan

module purge
module load Python/3.11.3-gimkl-2022a

export PYTHONNOUSERSITE=1
export SICG_NUM_WORKERS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
source "${VIRTUAL_ENV_PATH:-/nesi/nobackup/uoa04264/sird-laplace-venv}/bin/activate"

echo "Job Started. Array Task ID: $SLURM_ARRAY_TASK_ID"

# If it hits the walltime, resubmit: finished replicates are skipped.
PROFILES=("bootstrap")

for CURRENT_TASK in "${PROFILES[@]}"; do
    echo "Running Python simulation for: $CURRENT_TASK"
    python run_ablation.py --profile $CURRENT_TASK --enable_slurm_array
done
