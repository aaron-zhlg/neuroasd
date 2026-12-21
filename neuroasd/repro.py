"""Re-implementations of published ABIDE classifiers, scored with this repository's harness.

The method is chosen with the environment variable ``REPRO_METHOD``:

- ``abraham``     Abraham et al. 2017: tangent-space connectivity (Ledoit-Wolf), L2 logistic regression,
                  C chosen by nested cross-validation inside the training subjects.
- ``asddiagnet``  Eslami et al. 2019 (ASD-DiagNet): mean-based feature selection (top and bottom quarter),
                  tied-weight autoencoder with a single-layer classifier on its code, EROS augmentation,
                  25 epochs (20 joint, 5 classifier only), SGD lr 1e-4 momentum 0.9, batch 8.
- ``heinsfeld``   Heinsfeld et al. 2018: two denoising autoencoders (1000, 600; tanh) pre-trained,
                  then a 1000-600-2 MLP fine-tuned with dropout, as in the acerta-abide code.
- ``brainnettf``  Kan et al. 2022 (Brain Network Transformer): the official model (two MHSA layers, the second
                  with orthonormal clustering readout to 100 clusters), Adam lr 1e-4 with cosine decay,
                  weight decay 1e-4, batch 16, continuous mixup, 200 epochs.

All four use the same input as the papers: Pearson connectivity, here from the Markov atlas
(205 regions, close to the papers' CC200). Every statistic (feature means, scalers, tangent reference,
EROS neighbours, chosen epoch) comes from the training subjects only, and each test subject is
scored on its own. The final label follows each paper's rule (argmax or probability 0.5); no cut is
tuned. Where a model picks its epoch on a validation set, 10% of the training subjects are held out.
"""

from __future__ import annotations

import copy
import os

import numpy as np

ATLAS = os.environ.get("REPRO_ATLAS", "markov")
ASD = 0  # harness label for ASD; 1 = control


def _upper(fcs: np.ndarray) -> np.ndarray:
    iu = np.triu_indices(fcs.shape[1], 1)
    return fcs[:, iu[0], iu[1]].astype(np.float32)


def _torch():
    import torch

    torch.set_num_threads(max(1, int(os.environ.get("REPRO_THREADS", "2"))))
    return torch


def _dev():
    """REPRO_DEVICE=mps runs the networks on the Apple GPU; default CPU."""
    import torch

    return torch.device(os.environ.get("REPRO_DEVICE", "cpu"))


def _val_split(y: np.ndarray, share: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(y))
    return train_test_split(idx, test_size=share, stratify=y, random_state=seed)


def _out(p_asd: np.ndarray, cut: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    p = np.clip(np.asarray(p_asd, float), 1e-7, 1 - 1e-7)
    score = np.log((1 - p) / p)            # high = control
    pred = np.where(p >= cut, ASD, 1)      # the paper's own rule
    return score, pred.astype(int)


# --------------------------------------------------------------------------- Abraham 2017

def _abraham(train, test):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    from neuroasd.linear_baseline import ledoit_wolf_correlation, tangent_features

    y = np.asarray(train.y)
    fcs = np.concatenate([train.fc(ATLAS), test.fc(ATLAS)]).astype(np.float64)
    fcs = ledoit_wolf_correlation(fcs, inplace=True)
    x = tangent_features(fcs, np.arange(len(y)), shrinkage=None)
    mu, sd = x[:len(y)].mean(0), x[:len(y)].std(0)
    sd[sd == 0] = 1
    x = (x - mu) / sd
    xtr, xte = x[:len(y)], x[len(y):]
    grid = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    inner = StratifiedKFold(5, shuffle=True, random_state=0)
    scores = [cross_val_score(LogisticRegression(C=c, max_iter=3000), xtr, y, cv=inner, scoring="roc_auc").mean()
              for c in grid]
    clf = LogisticRegression(C=grid[int(np.argmax(scores))], max_iter=3000).fit(xtr, y)
    p_control = clf.predict_proba(xte)[:, list(clf.classes_).index(1)]
    return _out(1 - p_control)


# --------------------------------------------------------------------------- ASD-DiagNet 2019

def _eros_neighbours(mats: np.ndarray, y: np.ndarray, k: int = 5, top: int = 2) -> list[np.ndarray]:
    vals, vecs = np.linalg.eigh(mats)
    vals, vecs = vals[:, ::-1][:, :top], vecs[:, :, ::-1][:, :, :top]
    w = np.abs(vals) / np.abs(vals).sum(1, keepdims=True)
    w = w.mean(0)
    sim = np.zeros((len(y), len(y)))
    for i in range(top):
        v = vecs[:, :, i]
        sim += w[i] * np.abs(v @ v.T)
    out = []
    for i in range(len(y)):
        same = np.flatnonzero((y == y[i]) & (np.arange(len(y)) != i))
        out.append(same[np.argsort(-sim[i, same])[:k]])
    return out


def _asddiagnet(train, test):
    torch = _torch()
    import torch.nn.functional as F

    y = np.asarray(train.y)
    target = (y == ASD).astype(np.float32)  # their code: ASD = 1
    mtr, mte = train.fc(ATLAS).astype(np.float32), test.fc(ATLAS).astype(np.float32)
    xtr, xte = _upper(mtr), _upper(mte)
    means = xtr.mean(0)
    q = xtr.shape[1] // 4
    order = np.argsort(means)
    keep = np.concatenate([order[:q], order[-q:]])
    xtr, xte = xtr[:, keep], xte[:, keep]
    neigh = _eros_neighbours(mtr.astype(np.float64), y)
    n_in, n_lat = xtr.shape[1], xtr.shape[1] // 2
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    dev = _dev()
    w0 = torch.empty(n_lat, n_in)
    torch.nn.init.xavier_uniform_(w0)
    w = torch.nn.Parameter(w0.to(dev))
    b = torch.nn.Parameter(torch.zeros(n_lat, device=dev))
    clf = torch.nn.Linear(n_lat, 1).to(dev)
    opt = torch.optim.SGD([w, b, *clf.parameters()], lr=1e-4, momentum=0.9)
    X, T = torch.from_numpy(xtr).to(dev), torch.from_numpy(target).to(dev)
    for epoch in range(25):
        # EROS augmentation, aug_factor 2: one mixed sample per subject with a same-label neighbour
        partner = np.array([rng.choice(nb) for nb in neigh])
        r = torch.from_numpy(rng.uniform(0, 1, (len(y), 1)).astype(np.float32)).to(dev)
        xa = torch.cat([X, r * X + (1 - r) * X[partner]])
        ta = torch.cat([T, T])
        perm = torch.randperm(len(xa)).to(dev)
        for s in range(0, len(xa), 8):
            i = perm[s:s + 8]
            h = torch.tanh(F.linear(xa[i], w, b))
            logit = clf(h).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(logit, ta[i])
            if epoch < 20:
                rec = F.linear(h, w.t())
                loss = loss + F.mse_loss(rec, xa[i], reduction="sum") / len(i)
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        p = torch.sigmoid(clf(torch.tanh(F.linear(torch.from_numpy(xte).to(dev), w, b))).squeeze(1)).cpu().numpy()
    return _out(p)


# --------------------------------------------------------------------------- Heinsfeld 2018

def _heinsfeld(train, test):
    torch = _torch()
    nn = torch.nn

    y = np.asarray(train.y)
    xtr_all, xte = _upper(train.fc(ATLAS)), _upper(test.fc(ATLAS))
    tr, va = _val_split(y, 0.1, 0)
    torch.manual_seed(0)
    dev = _dev()

    def pretrain(x_tr, x_va, n_out, corruption, epochs, batch, lr=1e-4):
        enc, dec = nn.Linear(x_tr.shape[1], n_out).to(dev), nn.Linear(n_out, x_tr.shape[1]).to(dev)
        opt = torch.optim.SGD([*enc.parameters(), *dec.parameters()], lr=lr)
        Xt, Xv = torch.from_numpy(x_tr).to(dev), torch.from_numpy(x_va).to(dev)
        best = (np.inf, None)

        def cost(x, noisy):
            h = torch.tanh(enc(noisy))
            rho = (h.mean(0) + 1) / 2  # sparsity on tanh activations mapped to (0, 1)
            rho = rho.clamp(1e-4, 1 - 1e-4)
            kl = (0.2 * torch.log(0.2 / rho) + 0.8 * torch.log(0.8 / (1 - rho))).sum()
            return torch.sqrt(((dec(h) - x) ** 2).mean()) + 0.5 * kl

        for _ in range(epochs):
            perm = torch.randperm(len(Xt)).to(dev)
            for s in range(0, len(Xt), batch):
                xb = Xt[perm[s:s + batch]]
                mask = (torch.rand_like(xb) >= corruption).float()  # masking noise
                loss = cost(xb, xb * mask)
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                v = float(cost(Xv, Xv))
            if v < best[0]:
                best = (v, copy.deepcopy(enc.state_dict()))
        enc.load_state_dict(best[1])
        return enc

    x_tr, x_va = xtr_all[tr], xtr_all[va]
    e1 = pretrain(x_tr, x_va, 1000, 0.7, int(os.environ.get("HEINSFELD_AE1_EPOCHS", 700)), 100)
    with torch.no_grad():
        h_tr = torch.tanh(e1(torch.from_numpy(x_tr).to(dev))).cpu().numpy()
        h_va = torch.tanh(e1(torch.from_numpy(x_va).to(dev))).cpu().numpy()
    e2 = pretrain(h_tr, h_va, 600, 0.9, int(os.environ.get("HEINSFELD_AE2_EPOCHS", 2000)), 10)

    out = nn.Linear(600, 2)
    bound = 3 / np.sqrt(600 + 2)
    nn.init.uniform_(out.weight, -bound, bound)
    nn.init.zeros_(out.bias)
    out = out.to(dev)
    params = [*e1.parameters(), *e2.parameters(), *out.parameters()]
    opt = torch.optim.SGD(params, lr=5e-4, momentum=0.1)

    def forward(x, train_mode):
        h = torch.tanh(e1(x))
        h = nn.functional.dropout(h, 0.4, train_mode)   # keep 0.6
        h = torch.tanh(e2(h))
        h = nn.functional.dropout(h, 0.2, train_mode)   # keep 0.8
        return out(h)

    Xt, Xv = torch.from_numpy(x_tr).to(dev), torch.from_numpy(x_va).to(dev)
    Yt = torch.from_numpy((y[tr] == ASD).astype(np.int64)).to(dev)
    yv = (y[va] == ASD).astype(int)
    epochs = 100
    best = (-1.0, None)
    for ep in range(epochs):
        for g in opt.param_groups:
            g["momentum"] = 0.1 + 0.8 * ep / (epochs - 1)
        perm = torch.randperm(len(Xt)).to(dev)
        for s in range(0, len(Xt), 10):
            i = perm[s:s + 10]
            loss = nn.functional.cross_entropy(forward(Xt[i], True), Yt[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep >= 20:
            with torch.no_grad():
                acc = float((forward(Xv, False).argmax(1).cpu().numpy() == yv).mean())
            if acc > best[0]:
                best = (acc, [copy.deepcopy(m.state_dict()) for m in (e1, e2, out)])
    for m, st in zip((e1, e2, out), best[1]):
        m.load_state_dict(st)
    with torch.no_grad():
        p = torch.softmax(forward(torch.from_numpy(xte).to(dev), False), 1)[:, 1].cpu().numpy()
    return _out(p)  # argmax of two classes = P(ASD) >= 0.5


# --------------------------------------------------------------------------- Brain Network Transformer 2022

def _bnt_model(node: int, clusters: int = 100):
    torch = _torch()
    nn = torch.nn
    heads = 4 if node % 4 == 0 else 5  # nn.MultiheadAttention needs node % heads == 0 (205 = 5 x 41)

    class ClusterAssignment(nn.Module):
        def __init__(self):
            super().__init__()
            init = torch.zeros(clusters, node)
            nn.init.xavier_uniform_(init)
            ortho = torch.zeros(clusters, node)
            ortho[0] = init[0]
            for i in range(1, clusters):
                proj = sum((torch.dot(init[j], init[i]) / torch.dot(init[j], init[j])) * init[j] for j in range(i))
                init[i] -= proj
                ortho[i] = init[i] / torch.norm(init[i], p=2)
            self.centers = nn.Parameter(ortho, requires_grad=False)  # freeze_center: true

        def forward(self, z):
            a = torch.pow(z @ self.centers.T, 2) / torch.norm(self.centers, p=2, dim=-1)
            return torch.softmax(a, dim=-1)

    class Layer(nn.Module):
        def __init__(self, pooling):
            super().__init__()
            self.tf = nn.TransformerEncoderLayer(node, heads, 1024, 0.1, batch_first=True)
            self.pooling = pooling
            if pooling:
                self.enc = nn.Sequential(nn.Linear(node * node, 32), nn.LeakyReLU(), nn.Linear(32, 32),
                                         nn.LeakyReLU(), nn.Linear(32, node * node))
                self.assign = ClusterAssignment()

        def forward(self, x):
            x = self.tf(x)
            if not self.pooling:
                return x
            b = x.shape[0]
            e = self.enc(x.reshape(b, -1)).reshape(b * node, -1)
            a = self.assign(e).reshape(b, node, -1)
            return torch.bmm(a.transpose(1, 2), e.reshape(b, node, -1))

    class BNT(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Layer(False), Layer(True)])
            self.red = nn.Sequential(nn.Linear(node, 8), nn.LeakyReLU())
            self.fc = nn.Sequential(nn.Linear(8 * clusters, 256), nn.LeakyReLU(), nn.Linear(256, 32),
                                    nn.LeakyReLU(), nn.Linear(32, 2))

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return self.fc(self.red(x).reshape(x.shape[0], -1))

    return BNT()


def _brainnettf(train, test):
    torch = _torch()
    from sklearn.metrics import roc_auc_score

    y = np.asarray(train.y)
    mtr, mte = train.fc(ATLAS).astype(np.float32), test.fc(ATLAS).astype(np.float32)
    tr, va = _val_split(y, 0.1, 0)
    torch.manual_seed(0)
    np.random.seed(0)
    dev = _dev()
    net = _bnt_model(mtr.shape[1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4, weight_decay=1e-4)
    epochs = int(os.environ.get("BNT_EPOCHS", 200))
    steps = epochs * (len(tr) // 16)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (1e-5 + 0.5 * (1e-4 - 1e-5) * (1 + np.cos(np.pi * min(s, steps) / steps))) / 1e-4)
    X, Xv = torch.from_numpy(mtr[tr]).to(dev), torch.from_numpy(mtr[va]).to(dev)
    onehot = np.eye(2, dtype=np.float32)[(y == ASD).astype(int)]  # column 1 = ASD
    Y = torch.from_numpy(onehot[tr]).to(dev)
    lossf = torch.nn.CrossEntropyLoss(reduction="sum")
    best = (-1.0, None)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(X)).to(dev)
        for s in range(0, len(X) - 15, 16):  # drop_last
            i = perm[s:s + 16]
            xb, yb = X[i], Y[i]
            lam = np.random.beta(1.0, 1.0)  # continuous mixup
            j = torch.randperm(len(i)).to(dev)
            xb, yb = lam * xb + (1 - lam) * xb[j], lam * yb + (1 - lam) * yb[j]
            loss = lossf(net(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            pv = torch.softmax(net(Xv), 1)[:, 1].cpu().numpy()
        auc = roc_auc_score(y[va] == ASD, pv)
        if auc > best[0]:
            best = (auc, copy.deepcopy(net.state_dict()))
    net.load_state_dict(best[1])
    net.eval()
    with torch.no_grad():
        p = np.concatenate([torch.softmax(net(torch.from_numpy(mte[s:s + 64]).to(dev)), 1)[:, 1].cpu().numpy()
                            for s in range(0, len(mte), 64)])
    return _out(p)


METHODS = {"abraham": _abraham, "asddiagnet": _asddiagnet, "heinsfeld": _heinsfeld, "brainnettf": _brainnettf}


def fit_predict(train, test):
    return METHODS[os.environ["REPRO_METHOD"]](train, test)
