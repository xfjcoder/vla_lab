#!/bin/bash
cd /home/cstu/robo/vla_lab
while pgrep -f "^.venv/bin/python eval_small" > /dev/null; do sleep 30; done
ev() { name=$1; suite=$2; s=${suite#libero_}
  env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python eval_small.py --run runs/$name --suite $suite --out logs/e2e/${name}_$s.json > logs/e2e/${name}_$s.log 2>&1
  echo "$name $suite exit $?" >> logs/e2e/overnight.log; }
ev e2e_128 libero_goal
for n in e2e_20k e2e_enclr1; do for s in libero_spatial libero_10; do ev $n $s; done; done
echo finished3 >> logs/e2e/overnight.log
