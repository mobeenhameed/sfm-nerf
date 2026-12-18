#!/bin/bash
 

#SBATCH -J train_nerf
#SBATCH --output=nerf_test_%j.log
#SBATCH --error=nerf_test_%j.err

#SBATCH -N 1
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:rtx_pro_6000_b:1
#SBATCH -p quick
#SBATCH -t 9:00:00

python3 Phase2/Wrapper.py --mode test --checkpoint_path ./Phase2/checkpoint_new_sigma/lego/model.ckpt --images_path ./Phase2/rendered_output/lego  --n_rays_batch 4096
