# SmolVLA fine-tuning on Iridis

One-off setup on the login node (it has internet; compute nodes run offline):

    module load conda/python3 && conda activate my-pytorch-env
    pip show lerobot | head -2              # needs a version with --rename_map and SmolVLA (>= 0.4)
    pip install "lerobot[smolvla]"          # if SmolVLA's extras are missing
    huggingface-cli download lerobot/smolvla_base
    huggingface-cli download HuggingFaceTB/SmolVLM2-500M-Video-Instruct

Data: the exported dataset is copied to `~/iridis101/sim_assets/lerobot_dataset/<name>`:

    rsync -a sim/lerobot_dataset/so101-cube/ em21g23@loginx002.iridis.soton.ac.uk:iridis101/sim_assets/lerobot_dataset/so101-cube/

Train (SmolVLA docs: batch 64, 20k steps):

    sbatch -J svla_cube iridis/train_smolvla.sh so101-cube smolvla_cube 20000 64

Checkpoints every 1000 steps in `outputs/train/<run>/checkpoints/`; preempted jobs requeue and
resume from the last one. Evaluate a checkpoint locally (eval_policy.py reads the camera
rename from the checkpoint):

    python eval_policy.py <ckpt>/pretrained_model --poses eval/cube_poses.json --split test

## GPUs this account can use (checked 2026-12-02)

`sbatch` refuses jobs without `--nodes=1` ("Unspecified error"; `--test-only` and `--wrap` fail the
same way). Per-user caps are per partition QoS, so jobs on different partitions add up:

| partition | GPU | cap per user | SmolVLA, batch 64 + augmentation |
|---|---|---|---|
| scavenger_l4 | L4 24 GB | 3 GPUs, 36 CPUs, 12 h | ~1.9 s/step |
| scavenger_rtxpro6000 | RTX PRO 6000 96 GB | 2 GPUs, 48 CPUs, 12 h | 0.34 s/step (30k steps ≈ 2.8 h) |
| a100 | A100 80 GB | 2 GPUs, 48 CPUs, 2.5 days | (often all 24 busy) |

Not allowed: swarm_*, scavenger_8h100, h200, l40, ecsstudents_*. Scavenger jobs can be preempted, and
Iridis disables `--requeue`, so chain a resume job with `--dependency=afterany:<job>`.

## Randomised re-render + training from the Colab bundle (2026-12-02, `so101-cube-dr2`)

    scp sim/colab/vla_bundle.zip <login>:iridis101/ && ssh <login> 'cd iridis101 && mkdir vla_dr2 && cd vla_dr2 && unzip -q ../vla_bundle.zip'
    # copy render_dr.sh, merge_dr.sh, train_smolvla.sh to ~/iridis101/vla_dr2/sim/iridis/, then from ~/iridis101/vla_dr2/sim:
    for k in 0 1 2; do sbatch -J rdr_l4_$k iridis/render_dr.sh so101-cube-dr2 real2 4 56 $((k*12)) 12; done
    sbatch -J rdr_rtx -p scavenger_rtxpro6000 -c 22 --mem=96G iridis/render_dr.sh so101-cube-dr2 real2 4 56 36 20
    sbatch --dependency=afterok:<the 4 render jobs> iridis/merge_dr.sh so101-cube-dr2 56
    sbatch -p scavenger_rtxpro6000 -c 24 --mem=128G --dependency=afterok:<merge> --export=ALL,BASE=$PWD \
      iridis/train_smolvla.sh so101-cube-dr2 smolvla_cube_dr2 30000 64 \
      --dataset.image_transforms.enable=true --policy.scheduler_decay_steps=30000

The render runs ~5 fps per process, CPU-bound, so one GPU job hosts one process per CPU. Episode
seeds depend on (seed, copy, demo) only, so the 56-shard dataset equals Colab's 12-shard one.

Checked locally (2026-11-22): a 2-step CPU fine-tune with these exact flags trains (100M of 450M
parameters trainable: the action expert), saves a checkpoint whose preprocessor holds the
camera rename, and eval_policy.py runs it closed-loop on the cube scene.
