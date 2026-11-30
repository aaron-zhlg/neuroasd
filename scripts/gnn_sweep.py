"""Screen pure-GNN configurations with random 10-fold on the 1,120 development subjects.

Each config is a JSON dict passed to `neuroasd.gnn_model` through GNN_CONFIG.
Results (fold means) are appended to `<out>` as JSON lines. The locked 323
subjects are never touched.

    PYTHONPATH=$PWD uv run python -m scripts.gnn_sweep --out experiments/gnn_tangent/sweep.jsonl \
        --configs '{"arch":"gcn"}' '{"arch":"transformer"}'
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from autoresearch.trial import Source, Split, check_prediction, fold_metrics

KEYS = ("auc", "sensitivity", "specificity", "balanced_accuracy")


def run(cfg: dict, source, workers: int, folds: int) -> dict:
    os.environ["GNN_CONFIG"] = json.dumps(cfg)
    from neuroasd.gnn_model import fit_predict

    splits = list(StratifiedKFold(10, shuffle=True, random_state=0).split(np.zeros(len(source.y)), source.y))[:folds]

    def one(fold):
        tr, te = fold
        s, p = fit_predict(Split(source, tr, source.sites, True), Split(source, te, source.sites, False))
        s, p = check_prediction(s, p, len(te))
        return fold_metrics(source.y[te], s, p)

    t = time.time()
    with ThreadPoolExecutor(workers) as pool:
        recs = list(pool.map(one, splits))
    return {"config": cfg, "folds": len(recs), "minutes": round((time.time() - t) / 60, 1),
            **{k: round(float(np.mean([r[k] for r in recs])), 4) for k in KEYS}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--folds", type=int, default=10)
    args = ap.parse_args()
    source = Source()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for text in args.configs:
        r = run(json.loads(text), source, args.workers, args.folds)
        print(json.dumps(r), flush=True)
        with args.out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
