#!/bin/bash
# laptop: the object (6 cm) and camera (20 cm) probes on e2e_enclr1_12k, the 128 px baseline of the 224 px run
cd /home/cstu/robo/vla_lab; name=e2e_enclr1_12k; L=logs/e2e/probes12k.log
for s in libero_goal libero_spatial; do for pr in "objects 0.06" "camera 0.2"; do set -- $pr
  tag=${s#libero_}_$1$2
  [ -f logs/e2e/${name}_$tag.json ] && continue
  env -u PYTHONPATH MUJOCO_GL=egl nice -n 19 .venv/bin/python eval_small.py --run runs/$name --suite $s --probe $1 --level $2 --out logs/e2e/${name}_$tag.json > logs/e2e/${name}_$tag.log 2>&1
  echo "$tag exit $?" >> $L; done; done
echo finished >> $L
