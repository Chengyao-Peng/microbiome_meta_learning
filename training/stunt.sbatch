#!/bin/sh
#SBATCH --partition=general
#SBATCH --qos=short
#SBATCH --time=4:00:00
#SBATCH --mem=5GB
#SBATCH --cpus-per-task=4
#SBATCH --job-name=stunt
#SBATCH -o ./error/slurm-%j.out #STDOUT
#SBATCH -e ./error/slurm-%j.err #STDERR

python main.py --mode protonet --model mlp --dataset gmrepo

