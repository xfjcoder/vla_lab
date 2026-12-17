#!/bin/bash
# desktop, overnight: the three runs that tell us most about the encoder (all 12k steps, enc-lr 1, crop 0.9 unless stated)
cd ~/vla_lab; export HF_HUB_OFFLINE=1
run() { name=$1; shift
  [ -f runs/$name/DONE ] && return
  mkdir -p runs/$name
  ~/ml/bin/python train_e2e.py --out runs/$name --enc-lr 1.0 "$@" > logs/$name.log 2>&1 && touch runs/$name/DONE || touch runs/$name/FAILED; }
run e2e_20k_x1 --steps 20000
run e2e_scratch_12k --steps 12000 --no-pretrain
run e2e_r34_12k --steps 12000 --arch resnet34
echo all done > logs/queue6.done
