#!/bin/bash

#SBATCH --job-name=pretain2000epoch
#SBATCH --partition=gpu-A6000
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH -o %j.out
#SBATCH -e %j.err
module load anaconda3-2024.10-1
source activate backfed
cd /seu_share/home/zhouqiang/213221298/backfed-sever
env -u LD_LIBRARY_PATH PYTHONUNBUFFERED=1 \
  bash experiments/pretrain_a3fl_aligned.sh \
  training_mode=parallel num_workers=0 progress_bar=False \
  2>&1 | tee logs/pretrain_2000.log