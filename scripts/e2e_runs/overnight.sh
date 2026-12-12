#!/bin/bash
# laptop side: wait for each desktop run, fetch it, evaluate on Object and Goal (after any eval already running)
cd /home/cstu/robo/vla_lab; R=xfjlinux@192.168.50.2
while pgrep -f "eval_small.py --run runs/e2e_128" > /dev/null; do sleep 30; done
for name in e2e_frozen e2e_nocrop e2e_20k e2e_s1; do
  until ssh -o BatchMode=yes -o ConnectTimeout=10 $R "test -f vla_lab/runs/$name/DONE || test -f vla_lab/runs/$name/FAILED"; do sleep 60; done
  ssh -o BatchMode=yes $R "test -f vla_lab/runs/$name/DONE" || { echo "$name failed" >> logs/e2e/overnight.log; continue; }
  rsync -a $R:vla_lab/runs/$name runs/ && cp logs/e2e/.keep /dev/null 2>&1
  rsync -a $R:vla_lab/logs/$name.log logs/e2e/ 
  for suite in libero_object libero_goal; do
    env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python eval_small.py --run runs/$name --suite $suite --out logs/e2e/${name}_${suite#libero_}.json > logs/e2e/${name}_${suite#libero_}.log 2>&1
    echo "$name $suite exit $?" >> logs/e2e/overnight.log
  done
done
echo finished >> logs/e2e/overnight.log
