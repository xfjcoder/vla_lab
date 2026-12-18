#!/bin/bash
# desktop: Stage 3 scaled retrain. The original data plus every self-collected episode (pilot + the two collections:
# about 1,500 episodes). Only the new frames are written (--extra-only); the npz files are deleted as they are consumed.
cd ~/vla_lab; export HF_HUB_OFFLINE=1
[ -f data/frames128_new.npy ] || ~/ml/bin/python scripts/build_rft_set.py --pilot data/rft_pilot data/rft_big --out-feats data/feats_rft \
  --out-frames data/frames128_new.npy --extra-only --delete-after > logs/build_rft2.log 2>&1 || exit 1
N=273465
run() { name=$1; steps=$2; mkdir -p runs/$name; [ -f runs/$name/DONE ] && return
  ~/ml/bin/python train_e2e.py --feats data/feats_rft --frames data/frames128.npy --frames-extra data/frames128_new.npy \
    --extra-from $N --out runs/$name --enc-lr 1.0 --steps $steps > logs/$name.log 2>&1 && touch runs/$name/DONE || touch runs/$name/FAILED; }
run e2e_rft2_12k 12000
run e2e_rft2_20k 20000
