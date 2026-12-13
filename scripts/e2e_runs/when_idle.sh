#!/bin/bash
# laptop, low priority: wait until the machine is quiet (>= 24 GB available, load < 4, for 5 checks in a row),
# then render the layouts one suite at a time and compare them with the demo start frames.
cd /home/cstu/robo/vla_lab; S=/tmp/claude-1000/s/484742061807/scratchpad; L=logs/e2e/layout_overlap.log
quiet() { for i in 1 2 3 4 5; do
  a=$(free -g | awk '/Mem:/{print $7}'); l=$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)
  [ "$a" -ge 24 ] && [ "$l" -lt 4 ] || return 1; sleep 60; done; }
for s in libero_object libero_goal libero_spatial libero_10; do
  [ -f $S/sim_$s.npy ] && [ "$(grep -c "^$s 9 " $S/ov_$s.log 2>/dev/null)" = 1 ] && continue
  :
  MUJOCO_GL=egl nice -n 19 .venv/bin/python scripts/e2e_runs/layout_render.py $S $s > $S/ov_$s.log 2>&1
  echo "$s rendered" >> $L
done
.venv/bin/python scripts/e2e_runs/layout_overlap.py $S >> $L 2>&1
echo finished >> $L
