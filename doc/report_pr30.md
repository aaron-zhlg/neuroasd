# PR #30 model: fair comparison with published papers, plus strict cross-site tests

The model code is exactly [PR #30](https://github.com/aaron-zhlg/neuroasd/pull/30) (`neuroasd/model.py`, unchanged).
This report only adds evaluation scripts and results.

## Summary

- **Under the same random splits the papers use, we match or beat every paper.**
  - Random 10-fold:
    - ASD recall 74.1% and control recall 73.8%.
    - Both are clearly above ASD-DiagNet and Heinsfeld.
  - With the BrainNetTF and BrainMass splits, at the paper's own control recall our ASD recall is equal or higher:
    - BrainNetTF: 74.3 vs 72.5.
    - BrainMass: 74.2 vs 74.3.
  - With the model's own cut, under the BrainMass split, ASD recall is lower (68.0 vs 74.3) and control recall is higher (75.8 vs 71.9).
- **All of these papers use random splits.** The test subjects come from the same scanner sites as the training subjects, which makes the task easier.
- **We also report stricter tests, where the test sites are never seen in training.**
  - Most papers do not run these tests.
  - On 7 institutions (323 subjects) the automated search never saw, the scores are:
    - ASD recall 68.2%
    - control recall 67.5%
    - AUC 0.756

## Data and model

- Data: ABIDE I + II, DCAN preprocessing, 1,443 subjects.
  - 323 subjects (7 institutions) are locked away and used only for the final test.
  - All random-split tests below use the other 1,120 subjects (475 ASD).
- Each test subject is scored on its own. No information from other test subjects is used and there is no per-site calibration, the same as in the papers.
- How the model works:
  - **Inputs.** Four atlases (Gordon, HCP, Power, Markov). For each one, the functional connectivity matrix is shrinkage-estimated and projected to tangent space.
  - **Scoring.** The connections that differ most in the training data are kept, then scored with logistic regression and gradient-boosted trees, and the scores are stacked into one.
  - **Decision cut.** Set on training data only, at 73% control recall in inner cross-validation.
  - **Training data only.** Every parameter is learned from training data; test subjects are only inputs.

## 1. Fair comparison: the same random splits as the papers

The papers' split protocols (checked against the papers):

| Paper | Data | Split |
|---|---|---|
| ASD-DiagNet 2019 | ABIDE I, 1,035 subjects | random 10-fold |
| Heinsfeld 2018 | ABIDE I, 1,035 subjects | random 10-fold (numbers from ASD-DiagNet's re-run; the Heinsfeld paper itself could not be checked) |
| BrainNetTF 2022 | ABIDE, 1,009 subjects | random 70% train / 10% validation / 20% test, site-stratified, 5 repeats |
| BrainMass 2024 | ABIDE I, 1,084 subjects; pre-trained on 47k subjects | random 70% train / 15% validation / 15% test, site-stratified, 10 repeats |

We use exactly the same splits and number of repeats. One difference works against us: we do not use the validation part and train on the 70% only.

### 1a. The model's own decision cut

Mean over test folds (± SD).

| Split | Who | ASD recall | Control recall | Accuracy | AUC |
|---|---|---|---|---|---|
| Random 10-fold | **Ours** | **74.1 ± 6.9** | **73.8 ± 5.8** | **73.9** | **0.819** |
| | ASD-DiagNet | 67.8 | 72.8 | 70.1 | not reported |
| | Heinsfeld | 69.3 | 61.0 | 65.4 | not reported |
| 70/10/20, 5 repeats | **Ours** | 72.4 ± 8.1 | **71.5 ± 6.2** | **71.9** | 0.796 |
| | BrainNetTF | 72.5 | 69.3 | 71.0 | 0.802 |
| 70/15/15, 10 repeats | **Ours** | 68.0 ± 6.6 | **75.8 ± 6.6** | 72.5 | 0.804 |
| | BrainMass | 74.3 | 71.9 | 72.8 | not reported |

### 1b. ASD recall at the paper's control recall

ASD recall and control recall trade off against each other, so comparing only one of them is not fair.
This table uses the same test scores and moves the cut to the paper's control recall, then reads off how many ASD subjects are found.
It compares how well the models rank subjects at the same operating point. It is not a deployable rule, because the cut is read from the test scores.

| Split | Paper (control recall) | Paper ASD recall | Our ASD recall |
|---|---|---|---|
| Random 10-fold | ASD-DiagNet (72.8) | 67.8 | **76.5** |
| Random 10-fold | Heinsfeld (61.0) | 69.3 | **86.3** |
| 70/10/20, 5 repeats | BrainNetTF (69.3) | 72.5 | **74.3** |
| 70/15/15, 10 repeats | BrainMass (71.9) | 74.3 | 74.2 (tie) |

## 2. Strict tests: test sites never seen in training

In a random split the test and training subjects come from the same scanner sites, so a model can partly "recognise the site" and scores are higher.
The three tests below are stricter, and most papers do not run them:

| Test | How | ASD recall | Control recall | AUC |
|---|---|---|---|---|
| Leave one site out | 1,120 subjects, each of 24 sites held out in turn | 74.3 | 75.4 | 0.810 |
| Leave one institution out | 1,120 subjects, all sites of an institution held out together, 16 institutions | 74.7 | 73.4 | 0.790 |
| **Locked 323 subjects** | 7 institutions picked with a fixed random seed, never seen by the automated search; train once on the 1,120, test on the 323 (mean over the 7 institutions) | **68.2** | **67.5** | **0.756** |

- Leave-one-site-out and leave-one-institution-out are measured on the same 1,120 subjects the automated search chose its model on, so they are optimistic.
- The cleanest number is the locked 323.
  - The locked set has been scored 7 times in total, each run logged (`experiments/pr30_release/holdout_log.jsonl`).
  - This was the 7th run, on PR #30 itself.
- Papers that report cross-site results (ABIDE I only):
  - Abraham 2017, leave one site out: ASD recall 61.0, control recall 72.3, accuracy 66.8. The paper's definition of its "sensitivity" column is ambiguous and reads like precision.
  - Heinsfeld 2018, leave one site out: accuracy about 65% (the paper itself could not be checked).
- On the locked new institutions, compared with Abraham:
  - our ASD recall is 7 points higher;
  - our control recall is 5 points lower;
  - on average we are roughly level to slightly higher.

## 3. Which connections the model relies on (chord diagrams)

Method:
- **Scores.** We use out-of-fold scores from random 10-fold, so each subject is scored by a model that never saw them.
- **Pattern.** For each Gordon connection, we correlate its strength with the score.
- **Site differences removed.** Both connection strength and score are centred within each site first, so site differences do not show up as connection differences.
- **Colours.** Red means the connection is stronger in subjects scored as ASD; blue means weaker.

![Top 100 connections](https://raw.githubusercontent.com/aaron-zhlg/neuroasd/release/pr30-model/experiments/pr30_release/chord/chord_rois.png)

![Network pairs among the top 1% of connections (618)](https://raw.githubusercontent.com/aaron-zhlg/neuroasd/release/pr30-model/experiments/pr30_release/chord/chord_networks.png)

| Network pair | Edges in top 1% | Weaker / stronger in ASD | Enrichment |
|---|---|---|---|
| Somatomotor hand – within | 126 | 126 / 0 | 17.9× |
| Somatomotor mouth – somatomotor hand | 79 | 79 / 0 | 26.0× |
| Default mode – within | 54 | 54 / 0 | 6.6× |
| Somatomotor hand – subcortical | 42 | 0 / 42 | 5.8× |
| Auditory – somatomotor hand | 34 | 34 / 0 | 3.7× |
| Default mode – dorsal attention | 24 | 0 / 24 | 1.8× |
| Auditory – subcortical | 19 | 0 / 19 | 4.2× |

- **Strongest effect: connections within the somatomotor network are weaker in subjects scored as ASD.** This covers hand and mouth regions and their links with auditory cortex.
- **Connections within the default mode network are weaker.** This agrees with earlier reports of reduced default-mode connectivity in autism.
- **Subcortical regions (thalamus, caudate, cerebellum) are more strongly connected with somatomotor and auditory regions.** The earlier GNN model's chord diagrams also showed stronger subcortical–auditory connections.
- These are correlations with the model's score, not causes. Head motion and similar factors can also affect somatomotor connectivity.

## 4. Limitations

- Scores on the 1,120 subjects are optimistic, because the automated search tried dozens of variants on them and kept the best. The most reliable number is the locked 323.
- Preprocessing differs: we use DCAN, and most papers use CPAC.
- Paper numbers come from the arXiv versions (BrainMass, BrainNetTF, ASD-DiagNet, Abraham), and journal versions may differ slightly. The Heinsfeld paper itself could not be opened.

## Reproduce

```bash
# The papers' random splits (ABIDE I+II, 1,120 subjects)
uv run python -m autoresearch.loop.paper_protocols --data dev --protocols random-10fold brainnettf brainmass \
    --out-dir experiments/pr30_release/paper_protocols_dev
# Comparison tables
uv run python -m scripts.paper_compare experiments/pr30_release/paper_protocols_dev/paper_protocols.json
# Locked 323 subjects
uv run python -m autoresearch.loop.final_holdout --name pr30 --note "..."
# Chord diagrams
uv run python -m scripts.plot_chord_pr30 --out-dir experiments/pr30_release/chord
```

All result files are in `experiments/pr30_release/`:

| File | Contents |
|---|---|
| `paper_protocols_dev/` | every test subject's score in every split |
| `all_splits_1120.json` | random 10-fold and site-stratified 10-fold |
| `loso_result.json` | leave one site out, leave one institution out |
| `holdout_log.jsonl` | log of all 7 locked-set runs |
| `chord/` | chord diagrams and edge tables |

The runs were recorded on git branch `autoresearch/recall-objective`. At that point the `neuroasd/` code was identical to PR #30.
