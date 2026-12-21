#!/bin/zsh
# Score one re-implemented paper method. Run from the repository root:
#   STAGES="random site institution locked" experiments/paper_repro/run_method.sh <method> [workers] [device]
# method: abraham | asddiagnet | heinsfeld | brainnettf; device: cpu | mps
set -e
M=$1
W=${2:-1}
export REPRO_METHOD=$M REPRO_DEVICE=${3:-cpu} PYTHONPATH=$PWD PYTHONWARNINGS=ignore
export REPRO_THREADS=${REPRO_THREADS:-4}
STAGES=${STAGES:-"random site institution locked"}
PY=.venv/bin/python
OUT=experiments/paper_repro/$M
mkdir -p $OUT
for st in ${=STAGES}; do
  case $st in
    random) $PY -m autoresearch.loop.paper_protocols --data dev --protocols random-10fold --out-dir $OUT --workers $W ;;
    site) $PY -m autoresearch.loop.all_splits --name repro-$M --out-dir $OUT/loso_site --schemes loso-site --workers $W ;;
    institution) $PY -m autoresearch.loop.all_splits --name repro-$M --out-dir $OUT/loso_institution --schemes loso-institution --workers $W ;;
    locked) $PY -m autoresearch.loop.final_holdout --name repro-$M --note "re-implemented $M (paper reproduction, Markov atlas)" ;;
  esac
done
echo "DONE $M"
