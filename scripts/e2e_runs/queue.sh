#!/bin/bash
# overnight queue: one run after another; runs/NAME/DONE marks a finished run
cd ~/vla_lab; export HF_HUB_OFFLINE=1
run() { name=$1; shift
  [ -f runs/$name/DONE ] && return
  ~/ml/bin/python train_e2e.py --out runs/$name "$@" > logs/$name.log 2>&1 && touch runs/$name/DONE || touch runs/$name/FAILED; }
run e2e_frozen --enc-lr 0
run e2e_nocrop --crop-frac 1.0
run e2e_20k --steps 20000
run e2e_s1 --seed 1
echo all done > logs/queue.done
