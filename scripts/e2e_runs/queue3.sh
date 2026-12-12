#!/bin/bash
cd ~/vla_lab; export HF_HUB_OFFLINE=1
run() { name=$1; shift
  [ -f runs/$name/DONE ] && return
  mkdir -p runs/$name
  ~/ml/bin/python train_e2e.py --out runs/$name "$@" > logs/$name.log 2>&1 && touch runs/$name/DONE || touch runs/$name/FAILED; }
run e2e_aug --enc-lr 1.0 --photo-aug
run e2e_enclr1_s1 --enc-lr 1.0 --seed 1
run e2e_enclr1_12k --enc-lr 1.0 --steps 12000
echo all done > logs/queue3.done
