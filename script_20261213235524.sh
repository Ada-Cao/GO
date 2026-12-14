#!/bin/bash

#SBATCH --job-name=neurotoxin+a3fl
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
env -u LD_LIBRARY_PATH python -u main.py --config-name cifar10 \
  atk_config.data_poison_method=a3fl \
  atk_config.model_poison_method=neurotoxin \
  num_rounds=1100 \
  num_workers=0 \
  progress_bar=False \
  dir_tag=a3fl_neurotoxin_seed0_attack100_recovery1000 \
  2>&1 | tee logs/a3fl_neurotoxin_attack.log