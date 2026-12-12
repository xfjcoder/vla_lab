#!/bin/bash
# laptop: after the held-out evals, probes on e2e_enclr1; then fetch + evaluate each new desktop run
cd /home/cstu/robo/vla_lab; R=xfjlinux@192.168.50.2; L=logs/e2e/driver3.log
ev() { name=$1; suite=$2; probe=$3; level=$4; tag=${suite#libero_}; [ "$probe" != none ] && tag=${tag}_${probe}$level
  env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python eval_small.py --run runs/$name --suite $suite --probe $probe --level $level --out logs/e2e/${name}_$tag.json > logs/e2e/${name}_$tag.log 2>&1
  echo "$name $tag exit $?" >> $L; }
probes() { name=$1; for suite in libero_goal libero_spatial; do
  ev $name $suite light 1.0; ev $name $suite light 0.3; ev $name $suite camera 0.2; ev $name $suite objects 0.06; ev $name $suite noise 0.1; done; }
fetch() { name=$1
  until ssh -o BatchMode=yes -o ConnectTimeout=10 $R "test -f vla_lab/runs/$name/DONE || test -f vla_lab/runs/$name/FAILED"; do sleep 60; done
  ssh -o BatchMode=yes $R "test -f vla_lab/runs/$name/DONE" || { echo "$name failed" >> $L; return 1; }
  rsync -a $R:vla_lab/runs/$name runs/ && rsync -a $R:vla_lab/logs/$name.log logs/e2e/; }
basic() { name=$1; for s in libero_object libero_goal libero_spatial libero_10; do ev $name $s none 0; done; }
until grep -q "^finished" logs/e2e/heldout.log 2>/dev/null; do sleep 60; done
probes e2e_enclr1
fetch e2e_aug && { basic e2e_aug; probes e2e_aug; }
fetch e2e_enclr1_s1 && basic e2e_enclr1_s1
fetch e2e_enclr1_12k && basic e2e_enclr1_12k
echo finished >> $L
