#!/bin/bash
#SBATCH --job-name=office_source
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
python image_source.py --dset office  --gpu_id 0 --s 0 --da uda --max_epoch 100 --output ckpt/source_31/ --trte val

python image_source.py --dset office  --gpu_id 0 --s 1 --da uda --max_epoch 100 --output ckpt/source_31/ --trte val

python image_source.py --dset office  --gpu_id 0 --s 2 --da uda --max_epoch 100 --output ckpt/source_31/ --trte val


# No cleanup needed
echo "Done!"
