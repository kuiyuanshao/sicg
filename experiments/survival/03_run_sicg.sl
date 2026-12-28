#!/bin/bash -e
#SBATCH --job-name=sicg_boot_survival
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --array=1-500
#SBATCH --time=36:00:00
#SBATCH --partition=milan

module purge
module load Python/3.11.3-gimkl-2022a

export PYTHONNOUSERSITE=1
export SICG_NUM_WORKERS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
source "${VIRTUAL_ENV_PATH:-/nesi/nobackup/uoa04264/sird-laplace-venv}/bin/activate"

ORIGINAL_TASK_ID=$SLURM_ARRAY_TASK_ID
TASKS_PER_TYPE=$((SLURM_ARRAY_TASK_COUNT / 2))

if [ "$ORIGINAL_TASK_ID" -le "$TASKS_PER_TYPE" ]; then
    TYPE="SampleE"
    CHUNK_ID=$ORIGINAL_TASK_ID
else
    TYPE="SampleOE"
    CHUNK_ID=$((ORIGINAL_TASK_ID - TASKS_PER_TYPE))
fi

# The Python script splits replicates by these variables, so make them relative to the type.
export SLURM_ARRAY_TASK_ID=$CHUNK_ID
export SLURM_ARRAY_TASK_MIN=1
export SLURM_ARRAY_TASK_COUNT=$TASKS_PER_TYPE

echo "Job Started. Original Array Task ID: $ORIGINAL_TASK_ID"
echo "Processing Type: $TYPE with Chunk ID: $CHUNK_ID"

PROFILES=("srs" "balance" "neyman")

for CURRENT_PROFILE in "${PROFILES[@]}"; do
    echo "Running SICG Bootstrap for Type: $TYPE, Profile: $CURRENT_PROFILE"
    python 03_run_simulation_sicg.py --type $TYPE --profile $CURRENT_PROFILE --enable_slurm_array > /dev/null
done