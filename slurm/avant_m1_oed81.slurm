#!/bin/bash -l
#SBATCH --job-name=avant_m1_oed81
#SBATCH --output=logs/avant_m1_oed81_%j.out
#SBATCH --error=logs/avant_m1_oed81_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00

set -euo pipefail
source "$HOME/avant_m1_runs/activate_avant_m1.sh"
echo "AVANT M1 LOCAL OED - nine parameters"
echo "Job: $SLURM_JOB_ID"
hostname
python --version
git rev-parse HEAD
echo "FOCUSED NINE-PARAMETER OED TESTS"
python -m pytest -q tests/test_m1_joint_design.py

OUT="results/oed/m1_local_${SLURM_JOB_ID}"
srun python -u scripts/oed/run_m1_oed.py \
  --config configs/pressure_superposition/stage6/stage6_m1_pilot_001.json \
  --map-dir results/inversion/m1_map_palmetto_81_18290828 \
  --design-config configs/pressure_superposition/stage6/m1_oed_001.json \
  --output-dir "$OUT" \
  --derivative-half-step-check

echo "M1 OED saved: $OUT"
date
