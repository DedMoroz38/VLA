#!/bin/bash -l
#SBATCH -p scavenger_l4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH -c 12
#SBATCH --time=03:00:00

# Randomised re-render (randomise_render.py), the Iridis twin of Colab cell 6. One job renders
# shards FIRST .. FIRST+PROCS-1 of TOTAL in parallel processes sharing the job's GPU (EGL); the
# work is CPU-bound, so give it about one CPU per process. Iridis caps GPUs per user per
# partition (scavenger_l4: 3 GPUs / 36 CPUs), so spread jobs over partitions to go wide, e.g.
#   sbatch -J rdr iridis/render_dr.sh <name> <profile> <copies> <total> <first> <procs> [seed]
# Each episode's randomness is seeded by (seed, copy, demo), so the dataset does not depend on
# the sharding: it is the same one Colab renders. Afterwards: iridis/merge_dr.sh <name> <total>.
# Runs from the unpacked Colab bundle in ~/iridis101/vla_dr2 (override with VLA=...).
module load conda/python3
conda activate my-pytorch-env
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd ${VLA:-$HOME/iridis101/vla_dr2}/sim
mkdir -p logs

NAME=$1; PROFILE=$2; COPIES=$3; TOTAL=$4; FIRST=$5; PROCS=$6; SEED=${7:-0}
nvidia-smi --query-gpu=name --format=csv,noheader
pids=()
for I in $(seq $FIRST $((FIRST + PROCS - 1))); do
  [ $I -ge $TOTAL ] && break
  python randomise_render.py "demos/cube/trimmed/*.npz" --profile $PROFILE --copies $COPIES --seed $SEED \
    --scene mujoco_menagerie/robotstudio_so101/pick_place_scene_real.xml --vcodec h264 --shard $I/$TOTAL \
    --repo-id local/${NAME}_shard$I --root lerobot_dataset/${NAME}_shards/shard$I --overwrite \
    > logs/render_${NAME}_$I.log 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
grep -h "^done" logs/render_${NAME}_*.log | wc -l | xargs echo "shards done in total:"
exit $fail
