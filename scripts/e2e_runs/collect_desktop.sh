#!/bin/bash
# desktop: second half of the scaled self-collection (seed 6000, layouts 25-49), two lanes of suites in parallel.
# usage: collect_desktop.sh "libero_object libero_goal"
cd ~/vla_lab; export HF_HUB_OFFLINE=0 MUJOCO_GL=egl
for b in 5 6 7 8 9; do for s in $1; do
  tag=${s#libero_}_b${b}_s6000; [ -f logs/big_$tag.json ] && continue
  ~/sim/bin/python eval_small.py --run runs/e2e_enclr1_12k --suite $s --probe objects --level 0.06 --seed 6000 --layout-block $b --threads 3 --record data/rft_big --out logs/big_$tag.json > logs/big_$tag.log 2>&1
  echo "$tag exit $? $(ls data/rft_big | wc -l) episodes saved" >> logs/collect_desktop.log
done; done
echo "finished $1" >> logs/collect_desktop.log
