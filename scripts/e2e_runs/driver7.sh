#!/bin/bash
# laptop, low priority: fetch the three queue6 runs and evaluate each on the four suites, only while the machine is quiet
cd /home/cstu/robo/vla_lab; R=xfjlinux@192.168.50.2; L=logs/e2e/driver7.log
quiet() { a=$(free -g | awk '/Mem:/{print $7}'); [ "$a" -ge 14 ]; }
for name in e2e_20k_x1 e2e_scratch_12k e2e_r34_12k; do
  rsync -a $R:vla_lab/runs/$name runs/ && rsync -a $R:vla_lab/logs/$name.log logs/e2e/
  for suite in libero_object libero_goal libero_spatial libero_10; do
    tag=${suite#libero_}; [ -f logs/e2e/${name}_$tag.json ] && continue
    until quiet; do sleep 120; done
    env -u PYTHONPATH MUJOCO_GL=egl nice -n 19 .venv/bin/python eval_small.py --run runs/$name --suite $suite --out logs/e2e/${name}_$tag.json > logs/e2e/${name}_$tag.log 2>&1
    echo "$name $tag exit $?" >> $L
  done
done
echo finished >> $L
