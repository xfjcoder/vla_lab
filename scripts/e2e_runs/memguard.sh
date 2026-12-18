#!/bin/bash
# laptop: stop my own evaluations (SIGSTOP) while available memory < 6 GB, resume (SIGCONT) above 9 GB
st=0
while pgrep -f "driver7.sh|probes12k.sh|when_idle.sh|pilot_collect.sh|driver8.sh|collect2.sh|driver9" >/dev/null; do
  a=$(free -m | awk '/Mem:/{print $7}')
  if [ $st = 0 ] && [ "$a" -lt 6000 ]; then pkill -STOP -f "eval_small.py|layout_render.py"; st=1; echo "paused at ${a} MB avail"; fi
  if [ $st = 1 ] && [ "$a" -gt 9000 ]; then pkill -CONT -f "eval_small.py|layout_render.py"; st=0; echo "resumed at ${a} MB avail"; fi
  sleep 10
done
echo "no evaluation running; guard exits"
