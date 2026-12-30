#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=36G
#SBATCH -t 60
#SBATCH -o slurm_%x_%A_%a.out
# One job of a group per array task. `python code/jobs.py list stats` shows how many jobs a group has, e.g. 20:
#   sbatch --array=0-19 -J stats slurm_example.sh stats
# Add your own partition (-p) and activate your own environment here.
python code/jobs.py run "$1" "$SLURM_ARRAY_TASK_ID"
