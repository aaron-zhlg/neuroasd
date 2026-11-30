#!/bin/zsh
# Rest of the evaluation after run_all.sh stopped during loso-institution.
set -e
export PYTHONPATH=$PWD PYTHONWARNINGS=ignore
PY=.venv/bin/python
GNN_THREADS=2 $PY -m autoresearch.loop.all_splits --name gnn-tangent --out-dir experiments/gnn_tangent/loso_institution \
  --schemes loso-institution --workers 3
GNN_THREADS=8 $PY -m autoresearch.loop.final_holdout --name gnn-tangent --note "pure GNN (tangent input, SAGE, 4 atlases x 5 seeds, floor 0.70); eighth look"
echo ALL_DONE
