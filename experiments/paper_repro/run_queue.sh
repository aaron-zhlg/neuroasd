#!/bin/zsh
# Queue used for the release: GPU methods one after another; Heinsfeld on the CPU in parallel.
cd ${0:A:h}/../..
( STAGES="random institution locked" REPRO_THREADS=2 experiments/paper_repro/run_method.sh asddiagnet 1 mps > experiments/paper_repro/asddiagnet.log 2>&1
  STAGES="institution locked" REPRO_THREADS=2 experiments/paper_repro/run_method.sh brainnettf 1 mps > experiments/paper_repro/brainnettf.log 2>&1 ) &
( while pgrep -f "run_method.sh abraham" >/dev/null; do sleep 30; done
  STAGES="institution locked" REPRO_THREADS=6 experiments/paper_repro/run_method.sh heinsfeld 1 cpu > experiments/paper_repro/heinsfeld.log 2>&1 ) &
wait
echo QUEUE_DONE
