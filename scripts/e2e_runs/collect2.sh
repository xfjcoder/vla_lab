#!/bin/bash
# laptop, low priority: the scaled self-collection. e2e_enclr1_12k, every object moved by up to +-6 cm, layouts 25-49 (blocks 5-9:
# none of the evaluation layouts 0-24), seeds 5000 then 6000 (different perturbations and sampling); successes to data/rft_big.
cd /home/cstu/robo/vla_lab; L=logs/e2e/collect2.log
quiet() { a=$(free -g | awk '/Mem:/{print $7}'); [ "$a" -ge 14 ]; }
for seed in 5000 6000; do for b in 5 6 7 8 9; do for s in libero_object libero_goal libero_spatial libero_10; do
  tag=${s#libero_}_b${b}_s$seed; [ -f logs/e2e/big_$tag.json ] && continue
  until quiet; do sleep 120; done
  env -u PYTHONPATH MUJOCO_GL=egl nice -n 19 .venv/bin/python eval_small.py --run runs/e2e_enclr1_12k --suite $s --probe objects --level 0.06 --seed $seed --layout-block $b --record data/rft_big --out logs/e2e/big_$tag.json > logs/e2e/big_$tag.log 2>&1
  echo "$tag exit $? $(ls data/rft_big | wc -l) episodes saved" >> $L
done; done; done
echo finished >> $L
