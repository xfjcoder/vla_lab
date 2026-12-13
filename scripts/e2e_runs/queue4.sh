#!/bin/bash
# desktop: two more seeds of the best config (12k steps, enc-lr 1), then a wider crop at 12k
cd ~/vla_lab; export HF_HUB_OFFLINE=1
run() { name=$1; shift
  [ -f runs/$name/DONE ] && return
  mkdir -p runs/$name
  ~/ml/bin/python train_e2e.py --out runs/$name "$@" > logs/$name.log 2>&1 && touch runs/$name/DONE || touch runs/$name/FAILED; }
run e2e_12k_s1 --enc-lr 1.0 --steps 12000 --seed 1
run e2e_12k_s2 --enc-lr 1.0 --steps 12000 --seed 2
run e2e_12k_crop70 --enc-lr 1.0 --steps 12000 --crop-frac 0.7
echo all done > logs/queue4.done
