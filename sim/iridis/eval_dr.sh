#!/bin/bash -l
#SBATCH -p scavenger_l4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH -c 8
#SBATCH --time=02:00:00

# Sim check of a training run's newest checkpoint on the 30 sim test poses (unrandomised scene),
# the same command as Colab cell 8. Queue it behind training:
#   sbatch --dependency=afterany:<last training job> iridis/eval_dr.sh <run>
# Writes eval/results/<run>_<step>_test.{json,log} and 5 videos in eval/videos/<run>_<step>/.
module load conda/python3
conda activate my-pytorch-env
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd ${VLA:-$HOME/iridis101/vla_dr2}/sim

RUN=$1
CK=outputs/train/$RUN/checkpoints
STEP=$(basename $(readlink -f $CK/last))
echo "evaluating $RUN checkpoint $STEP"
mkdir -p eval/results
python eval_policy.py $CK/$STEP/pretrained_model --poses eval/cube_poses.json --split test \
  --out eval/results/${RUN}_${STEP}_test.json --video-dir eval/videos/${RUN}_${STEP} --videos 5 \
  2>&1 | grep -v Warning | tee eval/results/${RUN}_${STEP}_test.log
