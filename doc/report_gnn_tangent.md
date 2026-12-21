# Pure GNN on tangent-space connectivity: comparison with published papers and strict tests

Branch `experiment/gnn-tangent`. The classifier is a **pure graph neural network**: no linear or tree
members. Each subject's connectivity is shrunk and mapped to tangent space before it enters the network.

## Summary

Scores below use the same random splits as each paper, and each subject is scored with the model's own decision cut
(set on training data only). Values are ASD recall / control recall.

| Split | Pure GNN | Paper |
|---|---|---|
| Random 10-fold | **73.9 / 73.5** (AUC 0.811) | ASD-DiagNet 67.8 / 72.8; Heinsfeld 69.3 / 61.0 |
| 70/10/20, 5 repeats | **75.4** / 68.7 (AUC 0.792) | BrainNetTF 72.5 / **69.3** (AUC **0.802**) |
| 70/15/15, 10 repeats | 70.9 / **72.8** (AUC 0.797) | BrainMass **74.3** / 71.9 |

- **Random 10-fold:** both recalls are above ASD-DiagNet and Heinsfeld.
- **BrainNetTF split:**
  - ASD recall and accuracy are higher;
  - control recall (by 0.6) and AUC (by 0.010) are lower.
- **BrainMass split:**
  - control recall is higher;
  - ASD recall (by 3.4) and accuracy (by 0.8) are lower.
- **All of these papers use random splits.** Test subjects come from scanner sites seen in training.
- **Stricter test, sites never seen in training (leave one site out): ASD recall 70.5%, control recall 71.7%, AUC 0.794.**
- **Stricter tests, institutions never seen in training:**
  - leave one institution out: ASD recall 70.4%, control recall 70.9%, AUC 0.783;
  - locked 323 subjects (never used to choose any setting): ASD recall 71.5%, control recall 64.6%, AUC 0.747;
  - four published methods, re-implemented by us, on the same locked subjects: ASD recall 33.6–51.5%, control recall 63.8–90.3%, AUC 0.654–0.703 (section 2).

## Data

- ABIDE I + II, DCAN preprocessing, 1,443 subjects.
  - 323 subjects (7 institutions) are locked away for the final test.
  - Every other test uses the remaining 1,120 subjects (475 ASD).
- Each test subject is scored on its own, with no per-site calibration, as in the papers.

## Model

| Step | What it does | Fitted on |
|---|---|---|
| Inputs | For each of 4 atlases (Power 94 regions, Markov 205, Gordon 352, HCP 379; with subcortical regions): each subject's connectivity matrix is Ledoit-Wolf shrunk, then mapped to tangent space at the log-Euclidean mean | mean from training subjects only |
| Standardization | Each matrix entry is standardized | training subjects' mean and SD |
| Graph | One node per brain region. A node's features are its row of the tangent matrix. Edges are each subject's own 10 strongest connections per region | each subject's own matrix |
| Layer | One GraphSAGE-style layer: each region keeps its own linear transform and adds a transform of its neighbours' mean (hidden size 8, ReLU) | |
| Readout | The 8 values of every region are kept (no pooling), plus age and sex, then one linear layer | |
| Regularization | Input dropout 0.3, dropout 0.5, L2 penalty 1e-2, 40 epochs | |
| Epoch and cut | 15% of the training subjects are held out. They pick the best epoch and the cut, which keeps 70% control recall on them and maximizes ASD recall | training subjects only |
| Averaging | 5 seeds × 4 atlases = 20 networks; P(ASD) is averaged and the cuts are averaged | |

What made the difference (all screened on random 10-fold of the 1,120 subjects; log in
`experiments/gnn_tangent/sweep.jsonl`):

1. **A plain GCN on these inputs overfits badly.**
   - Training AUC reaches 1.0 within 10 epochs, while test AUC stays at about 0.60.
   - This happened with tangent or Pearson inputs, with GCN or graph transformer, and with fewer epochs.
2. **Keeping each region's own information is what fixes it.**
   - GCN averaging mixes a region's row with its neighbours' rows and blurs the connection values.
   - A GraphSAGE-style layer (separate self transform) with a per-region readout raised AUC to about 0.70 for a single network.
3. **Averaging over seeds and atlases** raised AUC further:
   - 0.70 for one network;
   - 0.765 with 5 seeds;
   - 0.79 with Power + Markov;
   - 0.81 with all 4 atlases.
4. **The control-recall level for the cut was then lowered from 73% to 70%** on the held-out training subjects:
   - ASD recall went from 67.6 to 72.4;
   - control recall went from 78.3 to 73.8.

## 1. Fair comparison: the same random splits as the papers

The papers' split protocols (checked against the papers):

| Paper | Data | Split |
|---|---|---|
| ASD-DiagNet 2019 | ABIDE I, 1,035 subjects | random 10-fold |
| Heinsfeld 2018 | ABIDE I, 1,035 subjects | random 10-fold (numbers from ASD-DiagNet's re-run) |
| BrainNetTF 2022 | ABIDE, 1,009 subjects | random 70 / 10 / 20, site-stratified, 5 repeats |
| BrainMass 2024 | ABIDE I, 1,084 subjects; pre-trained on 47k subjects | random 70 / 15 / 15, site-stratified, 10 repeats |

We use the same splits and repeats, and train on the 70% only.
Each subject is scored with the model's own cut, set on training data only, as the papers do.
Mean ± SD over test folds; bold marks the higher of ours and the paper's.

| Split | Who | ASD recall (sensitivity) | Control recall (specificity) | Accuracy | AUC |
|---|---|---|---|---|---|
| Random 10-fold | Pure GNN | **73.9 ± 4.8** | **73.5 ± 5.3** | **73.7** | 0.811 |
| | ASD-DiagNet | 67.8 | 72.8 | 70.1 | not reported |
| | Heinsfeld | 69.3 | 61.0 | 65.4 | not reported |
| 70/10/20, 5 repeats | Pure GNN | **75.4 ± 2.4** | 68.7 ± 4.2 | **71.5** | 0.792 |
| | BrainNetTF | 72.5 | **69.3** | 71.0 | **0.802** |
| 70/15/15, 10 repeats | Pure GNN | 70.9 ± 5.7 | **72.8 ± 6.7** | 72.0 | 0.797 |
| | BrainMass | **74.3** | 71.9 | **72.8** | not reported |

## 2. Strict tests: test sites never seen in training

| Test | ASD recall | Control recall | AUC |
|---|---|---|---|
| Random 10-fold (sites seen in training, for reference) | 73.9 | 73.5 | 0.811 |
| Leave one site out (24 sites) | 70.5 | 71.7 | 0.794 |
| Leave one institution out (16 institutions) | 70.4 | 70.9 | 0.783 |
| **Locked 323 subjects** (7 institutions, train once on the 1,120; mean over the 7) | **71.5** | **64.6** | **0.747** |

- On unseen sites, compared with random 10-fold:
  - ASD recall drops 3.4 points;
  - AUC drops 0.017.
- On the locked 323 subjects pooled together (not averaged per institution): ASD recall 64.7%, control recall 68.3%.
- Up to this model, the locked set had been scored 8 times in total, each run logged (`experiments/gnn_tangent/holdout_log.jsonl`).
  - This GNN is the 8th run.
  - No setting was chosen after it.
  - The re-implemented papers' methods below were scored on it later, once each.

### The papers' methods under the same strict tests (our re-implementation)

The papers do not report these two tests, so we re-implemented four of the methods and ran them on the same subjects and splits.
**These are our re-runs, not numbers from the papers.**

Leave one institution out (1,120 subjects, 16 institutions):

| Method | ASD recall | Control recall | Balanced accuracy | AUC |
|---|---|---|---|---|
| Pure GNN | 70.4 | 70.9 | 70.6 | 0.783 |
| Abraham 2017 | 52.5 | 81.6 | 67.0 | 0.759 |
| ASD-DiagNet 2019 | 51.6 | 79.8 | 65.7 | 0.729 |
| Heinsfeld 2018 | 49.9 | 80.9 | 65.4 | 0.718 |
| BrainNetTF 2022 | 48.2 | 78.5 | 63.4 | 0.705 |

Locked 323 subjects (train once on the 1,120; mean over the 7 institutions):

| Method | ASD recall | Control recall | Balanced accuracy | AUC |
|---|---|---|---|---|
| Pure GNN | 71.5 | 64.6 | 68.1 | 0.747 |
| Abraham 2017 | 48.4 | 76.1 | 62.2 | 0.703 |
| ASD-DiagNet 2019 | 45.7 | 77.6 | 61.7 | 0.655 |
| Heinsfeld 2018 | 33.6 | 90.3 | 62.0 | 0.668 |
| BrainNetTF 2022 | 51.5 | 63.8 | 57.7 | 0.654 |

- **ASD recall, balanced accuracy and AUC are higher for the Pure GNN in both tests.** Control recall is lower than all four methods in leave-one-institution-out, and lower than all but BrainNetTF on the locked set.
- **Part of the ASD-recall gap comes from the decision cut.**
  - The re-implemented methods use their papers' rule (probability 0.5). With 42% ASD in the training data, that rule favours controls.
  - Our cut is set for 70% control recall on held-out training subjects.
  - AUC does not depend on the cut, so it is the better column for comparing the methods themselves.
- **How close the re-implementations are:**
  - ASD-DiagNet reaches 70.2% accuracy on random 10-fold here; its paper reports 70.1%. Its recalls differ, though: 55.8 / 80.8 here, 67.8 / 72.8 in the paper.
  - Abraham reaches 70.4% accuracy in leave-one-site-out here (ASD recall 52.5, control recall 85.1); its paper reports 66.8% (61.0 / 72.3) on ABIDE I.
  - Heinsfeld and BrainNetTF were not checked on a random split, so their rows are less certain.
- **What differs from the papers, mostly to their disadvantage:**
  - They use one atlas (Markov, 205 regions) with DCAN preprocessing, not the papers' atlases and pipelines. Our model uses four atlases.
  - They use the published settings with one random seed and no tuning on this data (Abraham's penalty is picked inside the training subjects). Our settings were chosen on the 1,120 subjects.
  - BrainNetTF has 5 attention heads instead of 4, because 205 is not divisible by 4. Heinsfeld's input noise is implemented as masking.
- No significance test was run. The locked set has 323 subjects, so gaps of a few points can be chance.
- BrainMass is not included, because it depends on a model pre-trained on 47k subjects.

Code: [`neuroasd/repro.py`](https://github.com/aaron-zhlg/neuroasd/blob/e9fce2b/neuroasd/repro.py). Results and logs: [`experiments/paper_repro/`](https://github.com/aaron-zhlg/neuroasd/tree/e9fce2b/experiments/paper_repro).

## 3. Which connections the model relies on (chord diagrams)

Method:
- **Scores.** Out-of-fold scores from random 10-fold, so each subject is scored by networks that never saw them.
- **Pattern.** Each Gordon connection's strength is correlated with the score.
- **Site differences removed.** Both are centred within each site first.
- **Colours.** Red means stronger in subjects scored as ASD; blue means weaker.

![Top 100 connections](https://raw.githubusercontent.com/aaron-zhlg/neuroasd/experiment/gnn-tangent/experiments/gnn_tangent/chord/chord_rois.png)

![Network pairs among the top 1% of connections (618)](https://raw.githubusercontent.com/aaron-zhlg/neuroasd/experiment/gnn-tangent/experiments/gnn_tangent/chord/chord_networks.png)

| Network pair | Edges in top 1% | Weaker / stronger in ASD | Enrichment |
|---|---|---|---|
| Somatomotor hand – within | 127 | 127 / 0 | 18.1× |
| Somatomotor mouth – somatomotor hand | 75 | 75 / 0 | 24.7× |
| Default mode – within | 61 | 61 / 0 | 7.4× |
| Somatomotor hand – subcortical | 55 | 0 / 55 | 7.6× |
| Cingulo-opercular – somatomotor hand | 29 | 0 / 29 | 1.9× |
| Auditory – somatomotor hand | 27 | 27 / 0 | 3.0× |
| Default mode – dorsal attention | 18 | 0 / 18 | 1.4× |

- **Strongest effect: connections within the somatomotor network (hand and mouth regions) are weaker in subjects scored as ASD.**
- **Connections within the default mode network are weaker.**
- **Subcortical regions are more strongly connected with somatomotor regions.**
- These are correlations with the model's score, not causes. Head motion can also affect somatomotor connectivity.

### Chord diagram files

Release downloads (attachments of `gnn-tangent-v1`):

| File | What it holds |
|---|---|
| [chord_rois.png](https://github.com/aaron-zhlg/neuroasd/releases/download/gnn-tangent-v1/chord_rois.png) | Top 100 connections |
| [chord_networks.png](https://github.com/aaron-zhlg/neuroasd/releases/download/gnn-tangent-v1/chord_networks.png) | Network pairs among the top 1% of connections |
| [edges.csv](https://github.com/aaron-zhlg/neuroasd/releases/download/gnn-tangent-v1/edges.csv) | The top 100 connections: regions, networks, pattern value |
| [networks.json](https://github.com/aaron-zhlg/neuroasd/releases/download/gnn-tangent-v1/networks.json) | Counts per network pair, ASD direction, enrichment |
| [oof_scores.json](https://github.com/aaron-zhlg/neuroasd/releases/download/gnn-tangent-v1/oof_scores.json) | Out-of-fold score of every subject (the input to the pattern) |

The same files are in the repository at [`experiments/gnn_tangent/chord/`](https://github.com/aaron-zhlg/neuroasd/blob/gnn-tangent-v1/experiments/gnn_tangent/chord).
The scripts are [`scripts/plot_chord_oof.py`](https://github.com/aaron-zhlg/neuroasd/blob/gnn-tangent-v1/scripts/plot_chord_oof.py) and [`scripts/chord_common.py`](https://github.com/aaron-zhlg/neuroasd/blob/gnn-tangent-v1/scripts/chord_common.py).
The raw connectivity matrices come from ABIDE and are not redistributed here.

## 4. Limitations

- The GNN settings were chosen on random 10-fold of the same 1,120 subjects, as published models are developed on ABIDE itself, so random-split scores are somewhat optimistic. The locked 323 is the cleanest number.
- Training uses several CPU threads, so reruns differ by about ±1 point.
  - Example: the screen run gave 72.4 / 73.8 and the final run gave 73.9 / 73.5 on the same folds.
- Preprocessing differs: we use DCAN, and most papers use CPAC.
- Paper numbers come from the arXiv versions. The Heinsfeld paper itself could not be opened.
- The pipeline run that included leave-one-site-out stopped during leave-one-institution-out.
  - Leave-one-site-out had finished; its numbers come from that run's log (`experiments/gnn_tangent/run_all.log`).
  - Leave-one-institution-out and the locked set were rerun (`run_rest.sh`); results in `experiments/gnn_tangent/loso_institution/`.

## Getting the data

The models use ABIDE I + II as preprocessed by the DCAN (ABCD-HCP) pipeline.
The data are not stored in this repository.
[`build_dcan_dataset.py`](https://github.com/aaron-zhlg/neuroasd/blob/gnn-tangent-v1/data/abide_dcan/scripts/build_dcan_dataset.py) downloads them from the public FCP-INDI S3 bucket (no login needed) and builds the connectivity matrices.
Run it once per atlas from the repository root:

```bash
uv run data/abide_dcan/scripts/build_dcan_dataset.py
uv run data/abide_dcan/scripts/build_dcan_dataset.py --atlas HCP2016FreeSurferSubcortical --out-dir data/abide_dcan_hcp
uv run data/abide_dcan/scripts/build_dcan_dataset.py --atlas Power2011FreeSurferSubcortical --out-dir data/abide_dcan_power
uv run data/abide_dcan/scripts/build_dcan_dataset.py --atlas Markov2012FreeSurferSubcortical --out-dir data/abide_dcan_markov
```

- **Atlases.** The first line builds Gordon into `data/abide_dcan/`. The other three build HCP, Power and Markov into their own folders.
- **What it does for each subject:**
  - downloads one parcellated time series and the DCAN motion mask;
  - drops frames with FD > 0.2 mm;
  - keeps subjects with at least 180 s of data;
  - computes Pearson connectivity;
  - deletes the time series.
- **Output.** Each atlas gets a `processed/` folder:
  - `manifest.csv` lists the 1,443 subjects;
  - `fc/` holds one `.npy` matrix per subject;
  - `labels.npy` holds the labels (0 = ASD, 1 = control).
- **Size and time.** Each atlas takes a few minutes and up to about 1 GB. Power is about 70 MB.
- **Smoke test.** Add `--sites CALTECH` to build one site only.
- **More detail.** See [`data/abide_dcan/README.md`](https://github.com/aaron-zhlg/neuroasd/blob/gnn-tangent-v1/data/abide_dcan/README.md).

Data terms: ABIDE is shared under the Creative Commons BY-NC-SA 3.0 license, for non-commercial research use.
When using it, name the datasets used, acknowledge their funding sources, and cite:
- Di Martino A. et al., *Molecular Psychiatry* 19, 659–667 (2014), for ABIDE I;
- Di Martino A. et al., *Scientific Data* 4, 170010 (2017), for ABIDE II.

## Reproduce

```bash
export PYTHONPATH=$PWD   # use this checkout's neuroasd/
# The papers' random splits (1,120 subjects)
uv run python -m autoresearch.loop.paper_protocols --data dev --protocols random-10fold brainnettf brainmass \
    --out-dir experiments/gnn_tangent/paper_protocols_dev
uv run python -m scripts.paper_compare experiments/gnn_tangent/paper_protocols_dev/paper_protocols.json "Pure GNN"
# Leave one site / institution out
uv run python -m autoresearch.loop.all_splits --name gnn-tangent --out-dir experiments/gnn_tangent/loso_institution \
    --schemes loso-site loso-institution
# Locked 323 subjects
uv run python -m autoresearch.loop.final_holdout --name gnn-tangent --note "..."
# Chord diagrams (reuse the random 10-fold scores in experiments/gnn_tangent/chord/oof_scores.json)
uv run python -m scripts.plot_chord_oof --out-dir experiments/gnn_tangent/chord --name "Pure GNN"
```

The configuration is `DEFAULT_CONFIG` in `neuroasd/gnn_model.py`. On this branch `neuroasd/model.py` routes `fit_predict` to it.
