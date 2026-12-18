#!/bin/bash
 

#SBATCH -J train_nerf
#SBATCH --output=slurm_outputs/train.out
#SBATCH --error=slurm_outputs/train.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:rtx_pro_6000_b:1
#SBATCH -p quick
#SBATCH -t 9:00:00


# Verify GPU
echo "==== GPU Check ===="
python3 -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

# Run training
echo "==== Starting NeRF Training ===="


python3 Phase2/Wrapper.py --data_path ./Phase2/Data/lego/ --mode train --max_iters 100000 --n_rays_batch 4096 --save_dir ./Phase2/checkpoint_no_pe/ --logs_path ./logs/newest --n_pos_freq 0 --n_dirc_freq 0
echo "==== Training Done ===="

