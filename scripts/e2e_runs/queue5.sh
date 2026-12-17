#!/bin/bash
# desktop: agentview at 224 px (wrist stays 128 px), the best config otherwise (12k steps, enc-lr 1, crop 0.9)
cd ~/vla_lab; export HF_HUB_OFFLINE=1
name=e2e_224a_12k; mkdir -p runs/$name
~/ml/bin/python train_e2e.py --out runs/$name --frames-agent data/frames224_agent.npy --enc-lr 1.0 --steps 12000 > logs/$name.log 2>&1 && touch runs/$name/DONE || touch runs/$name/FAILED
