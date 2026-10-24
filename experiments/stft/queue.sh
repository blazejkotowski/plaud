#!/bin/zsh
# Start an experiments/stft/run.sh run (PLANC left as it is) once no training process matches a config name:
#   queue.sh DELAY_S WAIT_CONFIG RUN
sleep $1
while ps -eo args | grep -v grep | grep -q -- "-cn $2\$"; do sleep 15; done
sleep 10
echo "$(date) $2 done, starting $3"
cd /home/btadeusz/code/plaud && NO_HOLD=1 experiments/stft/run.sh $3
