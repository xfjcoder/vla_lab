#!/bin/bash
cd /home/cstu/robo/vla_lab
for b in 1 2 3 4; do for suite in libero_object libero_goal libero_spatial libero_10; do
  s=${suite#libero_}
  env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python eval_small.py --run runs/e2e_20k --suite $suite --layout-block $b --out logs/e2e/e2e_20k_${s}_b$b.json > logs/e2e/e2e_20k_${s}_b$b.log 2>&1
  echo "e2e_20k $suite block $b exit $?" >> logs/e2e/heldout.log
done; done
echo finished >> logs/e2e/heldout.log
