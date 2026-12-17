#!/bin/bash
# laptop, low priority: pilot of the self-generated data. e2e_enclr1_12k in scenes with every object moved by up to
# +-6 cm (the objects probe, seed 5000, not the probe's 1000), layout blocks 1 and 2 (layouts 5-14), 100 episodes per suite;
# successful episodes are saved to data/rft_pilot.
cd /home/cstu/robo/vla_lab; L=logs/e2e/pilot_collect.log
quiet() { a=$(free -g | awk '/Mem:/{print $7}'); [ "$a" -ge 14 ]; }
for s in libero_object libero_goal libero_spatial libero_10; do for b in 1 2; do
  tag=${s#libero_}_b$b; [ -f logs/e2e/pilot_$tag.json ] && continue
  until quiet; do sleep 120; done
  env -u PYTHONPATH MUJOCO_GL=egl nice -n 19 .venv/bin/python eval_small.py --run runs/e2e_enclr1_12k --suite $s --probe objects --level 0.06 --seed 5000 --layout-block $b --record data/rft_pilot --out logs/e2e/pilot_$tag.json > logs/e2e/pilot_$tag.log 2>&1
  echo "$tag exit $? $(ls data/rft_pilot | wc -l) episodes saved" >> $L
done; done
echo finished >> $L
