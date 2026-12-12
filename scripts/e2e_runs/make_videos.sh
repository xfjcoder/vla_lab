#!/bin/bash
cd /home/cstu/robo/vla_lab; V=media_full/rollouts/e2e12k; L=logs/e2e/videos.log; M=runs/e2e_enclr1_12k
ev() { tag=$1; shift
  env -u PYTHONPATH MUJOCO_GL=egl .venv/bin/python eval_small.py --run $M --video $V/$tag --out logs/e2e/vid_$tag.json "$@" > logs/e2e/vid_$tag.log 2>&1
  echo "$tag exit $?" >> $L; }
for s in object goal spatial 10; do ev $s --suite libero_$s; done
ev probe_objects --suite libero_goal --probe objects --level 0.06
ev probe_camera --suite libero_spatial --probe camera --level 0.2
ev instr_stove --suite libero_goal --tasks 1 --instruction "turn on the stove"
echo finished >> $L
