#!/bin/bash
#SBATCH --job-name=office_target
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --gpus=1
#SBATCH --time=48:00:00

# Get the directory where the script is located
SCRIPT_DIR="/media02/nnthao15/Cuong/C-SFDA/Office"
echo "Working directory: $SCRIPT_DIR"
cd "$SCRIPT_DIR"

# Activate Environment (auto-detect conda or use local venv)
echo "Running on node: $(hostname)"
source /media02/nnthao15/miniconda3/bin/activate
conda activate ./venv


LOCAL_DATA="/media02/nnthao15/Cuong/C-SFDA/data"

echo "Using data from: $LOCAL_DATA"

# 4. RUN TRAINING
python target_office_csfda.py --dset office --gpu_id 0 --s 0 --da uda --output_src ckpt/source_31/ --output ckpt/target_31/
python target_office_csfda.py --dset office --gpu_id 0 --s 1 --da uda --output_src ckpt/source_31/ --output ckpt/target_31/
python target_office_csfda.py --dset office --gpu_id 0 --s 2 --da uda --output_src ckpt/source_31/ --output ckpt/target_31/



# No cleanup needed
echo "Done!"
