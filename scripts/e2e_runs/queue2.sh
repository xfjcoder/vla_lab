#!/bin/bash
cd ~/vla_lab; export HF_HUB_OFFLINE=1
while [ ! -f logs/queue.done ]; do sleep 60; done
run() { name=$1; shift
  [ -f runs/$name/DONE ] && return
  mkdir -p runs/$name
  ~/ml/bin/python train_e2e.py --out runs/$name "$@" > logs/$name.log 2>&1 && touch runs/$name/DONE || touch runs/$name/FAILED; }
run e2e_enclr1 --enc-lr 1.0
run e2e_crop80 --crop-frac 0.8
echo all done > logs/queue2.done
