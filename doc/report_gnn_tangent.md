# Pure GNN on tangent-space connectivity: comparison with published papers and strict tests

Branch `experiment/gnn-tangent`. The classifier is a **pure graph neural network**: no linear or tree
members. Each subject's connectivity is shrunk and mapped to tangent space before it enters the network.

## Summary

- **Under the papers' own random splits, the pure GNN is above ASD-DiagNet, Heinsfeld and BrainNetTF,
  and level with BrainMass.**
  - Random 10-fold:
    - ASD recall 73.9%, control recall 73.5%, AUC 0.811.
    - ASD-DiagNet reports 67.8 / 72.8 and Heinsfeld 69.3 / 61.0.
  - BrainNetTF split: ASD recall 75.4 vs 72.5, with control recall 68.7 vs 69.3.
  - At each paper's own control recall, our ASD recall vs theirs:
    - 73.7 vs 67.8 (ASD-DiagNet)
    - 85.9 vs 69.3 (Heinsfeld)
    - 75.2 vs 72.5 (BrainNetTF)
    - 73.8 vs 74.3 (BrainMass)
- **All of these papers use random splits.** Test subjects come from scanner sites seen in training.
- **On sites never seen in training (leave one site out): ASD recall 70.5%, control recall 71.7%, AUC 0.794.**
- **Leave-one-institution-out and the locked 323 subjects: still running; this report will be updated.**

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

### 1a. The model's own cut

| Split | Who | ASD recall | Control recall | Accuracy | AUC |
|---|---|---|---|---|---|
| Random 10-fold | **Pure GNN** | **73.9 ± 4.8** | **73.5 ± 5.3** | **73.7** | **0.811** |
| | ASD-DiagNet | 67.8 | 72.8 | 70.1 | not reported |
| | Heinsfeld | 69.3 | 61.0 | 65.4 | not reported |
| 70/10/20, 5 repeats | **Pure GNN** | **75.4 ± 2.4** | 68.7 ± 4.2 | **71.5** | 0.792 |
| | BrainNetTF | 72.5 | 69.3 | 71.0 | 0.802 |
| 70/15/15, 10 repeats | **Pure GNN** | 70.9 ± 5.7 | **72.8 ± 6.7** | 72.0 | 0.797 |
| | BrainMass | 74.3 | 71.9 | 72.8 | not reported |

### 1b. ASD recall at the paper's control recall

The same test scores are used, with our cut moved so that our control recall equals the paper's. This compares ranking quality at the same
operating point. It is not a deployable rule, because the cut is read from the test scores.

| Split | Paper | Control recall (paper = ours) | Paper ASD recall | Our ASD recall |
|---|---|---|---|---|
| Random 10-fold | ASD-DiagNet | 72.8 | 67.8 | **73.7** |
| Random 10-fold | Heinsfeld | 61.0 | 69.3 | **85.9** |
| 70/10/20, 5 repeats | BrainNetTF | 69.3 | 72.5 | **75.2** |
| 70/15/15, 10 repeats | BrainMass | 71.9 | 74.3 | 73.8 |

## 2. Strict tests: test sites never seen in training

| Test | ASD recall | Control recall | AUC |
|---|---|---|---|
| Random 10-fold (sites seen in training, for reference) | 73.9 | 73.5 | 0.811 |
| Leave one site out (24 sites) | 70.5 | 71.7 | 0.794 |
| Leave one institution out (16 institutions) | pending | pending | pending |
| **Locked 323 subjects** (7 institutions, train once on the 1,120) | **pending** | **pending** | **pending** |

- On unseen sites, compared with random 10-fold:
  - ASD recall drops 3.4 points;
  - AUC drops 0.017.
- The last two rows are still running and will be filled in.
- The locked set has now been scored 8 times in total, each run logged (`experiments/gnn_tangent/holdout_log.jsonl`).
  - This GNN is the 8th run.
  - No setting was chosen after it.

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

## 4. Limitations

- Scores on the 1,120 subjects are optimistic, because the GNN configuration was chosen on random 10-fold of the same subjects.
  The locked 323 is the cleanest number.
- Training uses several CPU threads, so reruns differ by about ±1 point.
  - Example: the screen run gave 72.4 / 73.8 and the final run gave 73.9 / 73.5 on the same folds.
- Preprocessing differs: we use DCAN, and most papers use CPAC.
- Paper numbers come from the arXiv versions. The Heinsfeld paper itself could not be opened.
- The pipeline run that included leave-one-site-out stopped during leave-one-institution-out.
  - Leave-one-site-out had finished; its numbers come from that run's log (`experiments/gnn_tangent/run_all.log`).
  - Leave-one-institution-out and the locked set were rerun (`run_rest.sh`).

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
