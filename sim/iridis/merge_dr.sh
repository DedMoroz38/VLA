#!/bin/bash -l
#SBATCH -p scavenger_l4
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH -c 8
#SBATCH --time=01:00:00

# Merge the shards of iridis/render_dr.sh into lerobot_dataset/<name>, as Colab cell 6 does
# (plus every episode's random settings in meta/randomisation_shards.jsonl).
#   sbatch --dependency=afterok:<array job id> iridis/merge_dr.sh <name> <shards>
module load conda/python3
conda activate my-pytorch-env
cd ${VLA:-$HOME/iridis101/vla_dr2}/sim

NAME=$1; N=${2:-32}
ROOT=$PWD/lerobot_dataset
IDS=""; ROOTS=""
for i in $(seq 0 $((N - 1))); do
  IDS="$IDS'local/${NAME}_shard$i',"; ROOTS="$ROOTS'$ROOT/${NAME}_shards/shard$i',"
done
rm -rf $ROOT/$NAME
lerobot-edit-dataset --new_repo_id local/$NAME --new_root $ROOT/$NAME --operation.type merge \
  --operation.repo_ids "[${IDS%,}]" --operation.roots "[${ROOTS%,}]" || exit 1
python - "$ROOT" "$NAME" "$N" <<'EOF'
import json, sys
root, name, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
with open(f"{root}/{name}/meta/randomisation_shards.jsonl", "w") as out:
    for i in range(n):
        for line in open(f"{root}/{name}_shards/shard{i}/meta/randomisation.jsonl"):
            rec = json.loads(line); rec["shard"] = i; out.write(json.dumps(rec) + "\n")
info = json.load(open(f"{root}/{name}/meta/info.json"))
print(f"{name}: {info['total_episodes']} episodes, {info['total_frames']} frames")
EOF
cp $ROOT/${NAME}_shards/shard0/joint_map.json $ROOT/$NAME/
