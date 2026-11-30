#!/bin/zsh
# Full evaluation of the chosen pure-GNN config. Run from the repo root.
set -e
export PYTHONPATH=$PWD PYTHONWARNINGS=ignore
PY=.venv/bin/python
GNN_THREADS=2 $PY -m autoresearch.loop.paper_protocols --data dev --protocols random-10fold brainnettf brainmass \
  --out-dir experiments/gnn_tangent/paper_protocols_dev --workers 4
GNN_THREADS=2 $PY -m autoresearch.loop.all_splits --name gnn-tangent --out-dir experiments/gnn_tangent/loso \
  --schemes loso-site loso-institution --workers 4
GNN_THREADS=8 $PY -m autoresearch.loop.final_holdout --name gnn-tangent --note "pure GNN (tangent input, SAGE, 4 atlases x 5 seeds, floor 0.70); eighth look"
echo ALL_DONE
