"""Pure graph neural network on tangent-space connectivity (no linear or tree members).

The inputs are prepared the way the linear model's are, because that is what
made the linear model work:

1. Each subject's connectivity matrix is Ledoit-Wolf shrunk (its own matrix only).
2. It is mapped to tangent space at the log-Euclidean mean of the TRAINING subjects.
3. Each matrix entry is standardized with the training subjects' mean and SD.

Each brain region is a graph node. A node's input is its row of the tangent
matrix (its connections to every region). The classifier is a graph network,
one of:

- ``gcn``: two graph-convolution layers. Edges are each subject's own strongest
  connections (top ``knn`` per region of the shrunk |correlation|).
- ``transformer``: a graph transformer (every region attends to every region,
  as in BrainNetTF), with a learned per-region embedding.

Several networks with different seeds are trained and their probabilities
averaged (still a pure graph network). Age and sex can be appended to the pooled
graph embedding. A subject is called ASD when the averaged P(ASD) > 0.5; the
loss is class-balanced, so no cut is tuned.

The configuration is a dict; ``GNN_CONFIG`` (JSON in the environment) overrides
keys for experiments. Every statistic comes from the training rows only, and
each test subject is scored on its own.
"""

from __future__ import annotations

import json
import os

import numpy as np

from neuroasd.linear_baseline import _apply_eig, ledoit_wolf_correlation

DEFAULT_CONFIG = {
    # Chosen on random 10-fold of the 1,120 development subjects (experiments/gnn_tangent/sweep.jsonl).
    "atlases": ["power", "markov", "gordon", "hcp"],  # one network per atlas and seed, probabilities averaged
    "arch": "sage",             # "gcn", "sage" (own + neighbour-mean transforms) or "transformer"
    "hidden": 8,
    "layers": 1,
    "heads": 4,
    "knn": 10,                  # graph edges: each subject's own top-10 |correlation| per region
    "dropout": 0.5,
    "epochs": 40,
    "batch": 32,
    "lr": 1e-3,
    "weight_decay": 0.0,
    "seeds": 5,
    "covariates": True,
    "input": "tangent",         # "tangent" or "pearson" (Fisher z of the raw FC)
    "input_dropout": 0.3,       # dropout on the input connections
    "l2": 1e-2,                 # explicit L2 penalty on all weight matrices (added to the loss)
    "val_share": 0.15,          # share of TRAINING rows held out to pick the epoch and the cut
    "cut": "val",               # "half": ASD if P(ASD) > 0.5; "val": cut from the held-out training rows
    "control_floor": 0.70,      # with cut="val": control recall kept on the held-out training rows
    "norm": False,              # LayerNorm after each graph layer
    "act": "relu",              # "relu" or "none"
    "readout": "flatten",       # "pool": mean+max over regions; "flatten": keep every region
}
LAST_CONFIG: dict = {}


def config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(json.loads(os.environ.get("GNN_CONFIG", "{}") or "{}"))
    return cfg


# ---------------------------------------------------------------- inputs

def _tangent_mats(fcs: np.ndarray, n_train: int, block: int = 64) -> np.ndarray:
    """Tangent matrices (n, p, p) at the training rows' log-Euclidean mean."""
    fcs = ledoit_wolf_correlation(np.asarray(fcs, dtype=np.float64), inplace=False)
    fcs = (fcs + np.swapaxes(fcs, -1, -2)) / 2.0
    p = fcs.shape[1]
    log_sum = np.zeros((p, p))
    for s in range(0, n_train, block):
        log_sum += _apply_eig(fcs[s:min(s + block, n_train)], np.log).sum(axis=0)
    ref = _apply_eig((log_sum / n_train)[None], np.exp)[0]
    whiten = _apply_eig(ref[None], lambda v: 1.0 / np.sqrt(v))[0]
    out = np.empty(fcs.shape, dtype=np.float32)
    for s in range(0, len(fcs), block):
        out[s:s + block] = _apply_eig(whiten @ fcs[s:s + block] @ whiten, np.log)
    return out, fcs.astype(np.float32)


def _inputs(train, test, atlas: str, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Node features (n, p, p) standardized on training rows, and adjacency (n, p, p)."""
    n_train = len(train.y)
    fcs = np.concatenate([train.fc(atlas), test.fc(atlas)]).astype(np.float64)
    if cfg["input"] == "tangent":
        feats, shrunk = _tangent_mats(fcs, n_train)
    else:
        feats = np.arctanh(np.clip(fcs, -0.999, 0.999)).astype(np.float32)
        shrunk = fcs.astype(np.float32)
    mu = feats[:n_train].mean(axis=0)
    sd = feats[:n_train].std(axis=0)
    sd[sd < 1e-6] = 1.0
    feats = (feats - mu) / sd
    # Adjacency: each subject's own top-k |correlation| per region, symmetrized.
    a = np.abs(shrunk)
    p = a.shape[1]
    a[:, np.arange(p), np.arange(p)] = 0.0
    k = int(cfg["knn"])
    thresh = -np.partition(-a, k - 1, axis=2)[:, :, k - 1:k]
    adj = (a >= thresh).astype(np.float32)
    adj = np.maximum(adj, np.swapaxes(adj, 1, 2))
    return feats.astype(np.float32), adj


def _covariates(train, test) -> np.ndarray:
    n_train = len(train.y)
    age = np.concatenate([np.asarray(train.age, float), np.asarray(test.age, float)])
    sex = np.concatenate([np.asarray(train.sex, float), np.asarray(test.sex, float)])
    m = np.nanmean(age[:n_train])
    age = np.where(np.isfinite(age), age, m)
    s = np.nanstd(age[:n_train]) or 1.0
    female = np.nanmax(sex[:n_train])
    return np.column_stack([(age - m) / s, (sex == female).astype(float)]).astype(np.float32)


# ---------------------------------------------------------------- networks

def _build(cfg: dict, p: int, n_cov: int):
    import torch
    import torch.nn as nn

    hidden, drop = int(cfg["hidden"]), float(cfg["dropout"])

    class GCN(nn.Module):
        def __init__(self):
            super().__init__()
            dims = [p] + [hidden] * int(cfg["layers"])
            self.convs = nn.ModuleList(nn.Linear(a, b, bias=False) for a, b in zip(dims[:-1], dims[1:]))
            # "sage": each region keeps its own transform beside the neighbour average
            self.selfs = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
            self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in self.convs)
            width = p * hidden if cfg["readout"] == "flatten" else 2 * hidden
            self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(width + n_cov, 2))

        def forward(self, x, adj, cov):
            if cfg["arch"] == "sage":
                a = adj / adj.sum(-1, keepdim=True).clamp(min=1e-6)  # neighbour mean, no self-loop
            else:
                eye = torch.eye(adj.shape[1], device=adj.device).unsqueeze(0)
                a = adj + eye
                d = a.sum(-1).clamp(min=1e-6).pow(-0.5)
                a = d.unsqueeze(-1) * a * d.unsqueeze(-2)
            h = nn.functional.dropout(x, float(cfg["input_dropout"]), self.training)
            for conv, own, norm in zip(self.convs, self.selfs, self.norms):
                h = torch.bmm(a, conv(h)) + (own(h) if cfg["arch"] == "sage" else 0.0)
                if cfg["norm"]:
                    h = norm(h)
                if cfg["act"] == "relu":
                    h = torch.relu(h)
                h = nn.functional.dropout(h, drop, self.training)
            pooled = h.flatten(1) if cfg["readout"] == "flatten" else torch.cat([h.mean(1), h.max(1).values], 1)
            g = torch.cat([pooled, cov], dim=1)
            return self.head(g)

    class GraphTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(p, hidden)
            self.node = nn.Parameter(torch.zeros(1, p, hidden))
            layer = nn.TransformerEncoderLayer(hidden, int(cfg["heads"]), 2 * hidden, drop, batch_first=True)
            self.enc = nn.TransformerEncoder(layer, int(cfg["layers"]))
            width = p * hidden if cfg["readout"] == "flatten" else 2 * hidden
            self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(width + n_cov, 2))

        def forward(self, x, adj, cov):
            x = nn.functional.dropout(x, float(cfg["input_dropout"]), self.training)
            h = self.enc(self.inp(x) + self.node)
            pooled = h.flatten(1) if cfg["readout"] == "flatten" else torch.cat([h.mean(1), h.max(1).values], 1)
            g = torch.cat([pooled, cov], dim=1)
            return self.head(g)

    return GraphTransformer() if cfg["arch"] == "transformer" else GCN()


def _val_cut(p_val: np.ndarray, y_val: np.ndarray, floor: float) -> float:
    """Lowest P(ASD) cut whose held-out-training control recall is >= floor (max ASD recall)."""
    ctl = np.sort(p_val[y_val != 0])
    if len(ctl) == 0:
        return 0.5
    k = int(np.ceil(floor * len(ctl))) - 1  # controls at or below the cut are called control
    return float(ctl[min(max(k, 0), len(ctl) - 1)])


def _train_predict(feats, adj, cov, y, n_train, cfg, seed) -> tuple[np.ndarray, float]:
    """(P(ASD) for the test rows, cut) from one network trained on the training rows only."""
    import copy

    import torch
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    rows = np.arange(n_train)
    val = np.array([], dtype=int)
    if float(cfg["val_share"]) > 0:
        rows, val = train_test_split(rows, test_size=float(cfg["val_share"]), stratify=y, random_state=seed)
    net = _build(cfg, feats.shape[1], cov.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    epochs = int(cfg["epochs"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    x, a, c = torch.from_numpy(feats), torch.from_numpy(adj), torch.from_numpy(cov)
    target = torch.from_numpy((y == 0).astype(np.int64))  # 1 = ASD
    counts = np.bincount(target.numpy()[rows], minlength=2).astype(np.float64)
    weight = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1.0)), dtype=torch.float32)
    lossf = torch.nn.CrossEntropyLoss(weight=weight)
    l2 = float(cfg["l2"])
    rows_t = torch.from_numpy(rows)
    bs = int(cfg["batch"])

    def prob(idx) -> np.ndarray:
        net.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(idx), 256):  # each subject is scored on its own
                i = torch.as_tensor(idx[s:s + 256])
                out.append(torch.softmax(net(x[i], a[i], c[i]), dim=1)[:, 1].numpy())
        return np.concatenate(out)

    best = (-1.0, None)
    for _ in range(epochs):
        net.train()
        order = rows_t[torch.randperm(len(rows), generator=gen)]
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            loss = lossf(net(x[idx], a[idx], c[idx]), target[idx])
            if l2 > 0:
                loss = loss + l2 * sum((w ** 2).sum() for n_, w in net.named_parameters() if w.dim() > 1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if len(val):
            auc = roc_auc_score(y[val] == 0, prob(val))
            if auc > best[0]:
                best = (auc, copy.deepcopy(net.state_dict()))
    if best[1] is not None:
        net.load_state_dict(best[1])
    cut = 0.5
    if cfg["cut"] == "val" and len(val):
        cut = _val_cut(prob(val), y[val], float(cfg["control_floor"]))
    return prob(np.arange(n_train, len(feats))), cut


def fit_predict(train, test) -> tuple[np.ndarray, np.ndarray]:
    global LAST_CONFIG
    import torch

    torch.set_num_threads(max(1, int(os.environ.get("GNN_THREADS", "2"))))
    cfg = config()
    LAST_CONFIG = cfg
    y = np.asarray(train.y).ravel()
    n_train = len(y)
    cov = _covariates(train, test) if cfg["covariates"] else np.zeros((n_train + len(test), 0), np.float32)
    probs, cuts = [], []
    for atlas in cfg["atlases"]:
        feats, adj = _inputs(train, test, atlas, cfg)
        for seed in range(int(cfg["seeds"])):
            p, cut = _train_predict(feats, adj, cov, y, n_train, cfg, seed)
            probs.append(p)
            cuts.append(cut)
    p_asd = np.clip(np.mean(probs, axis=0), 1e-6, 1 - 1e-6)
    cut = float(np.mean(cuts))
    score = np.log((1 - p_asd) / p_asd)  # high = control
    pred = (p_asd <= cut).astype(int)    # 1 = control, 0 = ASD
    return score, pred
