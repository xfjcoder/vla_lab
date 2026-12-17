#!/bin/bash
# desktop: Stage 3 pilot retrain: the original data plus the 195 self-collected episodes (objects moved +-6 cm), new rows x3
cd ~/vla_lab; export HF_HUB_OFFLINE=1
[ -f data/frames128_rft.npy ] || ~/ml/bin/python scripts/build_rft_set.py --pilot data/rft_pilot --out-feats data/feats_rft --out-frames data/frames128_rft.npy > logs/build_rft.log 2>&1 || exit 1
name=e2e_rft1_12k; mkdir -p runs/$name
~/ml/bin/python train_e2e.py --feats data/feats_rft --frames data/frames128_rft.npy --extra-from 273465 --extra-weight 3 \
  --out runs/$name --enc-lr 1.0 --steps 12000 > logs/$name.log 2>&1 && touch runs/$name/DONE || touch runs/$name/FAILED
