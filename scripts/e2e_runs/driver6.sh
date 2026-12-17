#!/bin/bash
# laptop, low priority: fetch e2e_224a_12k when done; four suites, then the object (6 cm) and camera (20 cm) probes on Goal and Spatial
cd /home/cstu/robo/vla_lab; R=xfjlinux@192.168.50.2; L=logs/e2e/driver6.log; name=e2e_224a_12k
quiet() { l=$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1); a=$(free -g | awk '/Mem:/{print $7}'); [ "$l" -lt 4 ] && [ "$a" -ge 16 ]; }
until ssh -o BatchMode=yes -o ConnectTimeout=10 $R "test -f vla_lab/runs/$name/DONE || test -f vla_lab/runs/$name/FAILED"; do sleep 120; done
ssh -o BatchMode=yes $R "test -f vla_lab/runs/$name/DONE" || { echo "$name failed" >> $L; exit 1; }
rsync -a $R:vla_lab/runs/$name runs/ && rsync -a $R:vla_lab/logs/$name.log logs/e2e/
ev() { suite=$1; probe=$2; level=$3; tag=${suite#libero_}; [ "$probe" != none ] && tag=${tag}_${probe}$level
  [ -f logs/e2e/${name}_$tag.json ] && return
  until quiet; do sleep 120; done
  env -u PYTHONPATH MUJOCO_GL=egl nice -n 19 .venv/bin/python eval_small.py --run runs/$name --suite $suite --probe $probe --level $level --out logs/e2e/${name}_$tag.json > logs/e2e/${name}_$tag.log 2>&1
  echo "$name $tag exit $?" >> $L; }
for s in libero_object libero_goal libero_spatial libero_10; do ev $s none 0; done
for s in libero_goal libero_spatial; do ev $s objects 0.06; ev $s camera 0.2; done
echo finished >> $L
