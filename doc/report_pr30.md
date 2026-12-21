# PR #30 model: fair comparison with published papers, plus strict cross-site tests

The model code is exactly [PR #30](https://github.com/aaron-zhlg/neuroasd/pull/30) (`neuroasd/model.py`, unchanged).
This report only adds evaluation scripts and results.

## Summary

Scores below use the same random splits as each paper, and each subject is scored with the model's own decision cut
(set on training data only). Values are ASD recall / control recall.

| Split | PR #30 model | Paper |
|---|---|---|
| Random 10-fold | **74.1 / 73.8** (AUC 0.819) | ASD-DiagNet 67.8 / 72.8; Heinsfeld 69.3 / 61.0 |
| 70/10/20, 5 repeats | 72.4 / **71.5** (AUC 0.796) | BrainNetTF **72.5** / 69.3 (AUC **0.802**) |
| 70/15/15, 10 repeats | 68.0 / **75.8** (AUC 0.804) | BrainMass **74.3** / 71.9 |

- **Random 10-fold:** both recalls are above ASD-DiagNet and Heinsfeld.
- **BrainNetTF split:**
  - control recall and accuracy are higher;
  - ASD recall (by 0.1) and AUC (by 0.006) are lower.
- **BrainMass split:**
  - control recall is higher;
  - ASD recall (by 6.3) and accuracy (by 0.3) are lower.
- **All of these papers use random splits.** The test subjects come from the same scanner sites as the training subjects, which makes the task easier.
- **We also report stricter tests, where the test sites are never seen in training.**
  - Most papers do not run these tests, so we re-implemented four of their methods and ran them ourselves (section 2).
  - On 7 institutions (323 subjects) the automated search never saw:
    - ASD recall 68.2%
    - control recall 67.5%
    - AUC 0.756
    - the four re-implemented methods: ASD recall 33.6–51.5%, control recall 63.8–90.3%, AUC 0.654–0.703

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
Each subject is scored with the model's own cut, set on training data only, as the papers do.
Mean ± SD over test folds; bold marks the higher of ours and the paper's.

| Split | Who | ASD recall (sensitivity) | Control recall (specificity) | Accuracy | AUC |
|---|---|---|---|---|---|
| Random 10-fold | Ours | **74.1 ± 6.9** | **73.8 ± 5.8** | **73.9** | 0.819 |
| | ASD-DiagNet | 67.8 | 72.8 | 70.1 | not reported |
| | Heinsfeld | 69.3 | 61.0 | 65.4 | not reported |
| 70/10/20, 5 repeats | Ours | 72.4 ± 8.1 | **71.5 ± 6.2** | **71.9** | 0.796 |
| | BrainNetTF | **72.5** | 69.3 | 71.0 | **0.802** |
| 70/15/15, 10 repeats | Ours | 68.0 ± 6.6 | **75.8 ± 6.6** | 72.5 | 0.804 |
| | BrainMass | **74.3** | 71.9 | **72.8** | not reported |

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
  - The re-implemented papers' methods below were scored on it later, once each.
- Papers that report cross-site results (ABIDE I only):
  - Abraham 2017, leave one site out: ASD recall 61.0, control recall 72.3, accuracy 66.8. The paper's definition of its "sensitivity" column is ambiguous and reads like precision.
  - Heinsfeld 2018, leave one site out: accuracy about 65% (the paper itself could not be checked).

### The papers' methods under the same strict tests (our re-implementation)

The papers do not report these two tests, so we re-implemented four of the methods and ran them on the same subjects and splits.
**These are our re-runs, not numbers from the papers.**

Leave one institution out (1,120 subjects, 16 institutions):

| Method | ASD recall | Control recall | Balanced accuracy | AUC |
|---|---|---|---|---|
| PR #30 model | 74.7 | 73.4 | 74.0 | 0.790 |
| Abraham 2017 | 52.5 | 81.6 | 67.0 | 0.759 |
| ASD-DiagNet 2019 | 51.6 | 79.8 | 65.7 | 0.729 |
| Heinsfeld 2018 | 49.9 | 80.9 | 65.4 | 0.718 |
| BrainNetTF 2022 | 48.2 | 78.5 | 63.4 | 0.705 |

Locked 323 subjects (train once on the 1,120; mean over the 7 institutions):

| Method | ASD recall | Control recall | Balanced accuracy | AUC |
|---|---|---|---|---|
| PR #30 model | 68.2 | 67.5 | 67.8 | 0.756 |
| Abraham 2017 | 48.4 | 76.1 | 62.2 | 0.703 |
| ASD-DiagNet 2019 | 45.7 | 77.6 | 61.7 | 0.655 |
| Heinsfeld 2018 | 33.6 | 90.3 | 62.0 | 0.668 |
| BrainNetTF 2022 | 51.5 | 63.8 | 57.7 | 0.654 |

- **ASD recall, balanced accuracy and AUC are higher for the PR #30 model in both tests.** Control recall is lower than all four methods in leave-one-institution-out, and lower than all but BrainNetTF on the locked set.
- **Part of the ASD-recall gap comes from the decision cut.**
  - The re-implemented methods use their papers' rule (probability 0.5). With 42% ASD in the training data, that rule favours controls.
  - Our cut is set for 73% control recall in inner cross-validation.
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
- **Subcortical regions (thalamus, caudate, cerebellum) are more strongly connected with somatomotor and auditory regions.**
- These are correlations with the model's score, not causes. Head motion and similar factors can also affect somatomotor connectivity.

### Chord diagram files

Release downloads (attachments of `pr30-model-v1`):

| File | What it holds |
|---|---|
| [chord_rois.png](https://github.com/aaron-zhlg/neuroasd/releases/download/pr30-model-v1/chord_rois.png) | Top 100 connections |
| [chord_networks.png](https://github.com/aaron-zhlg/neuroasd/releases/download/pr30-model-v1/chord_networks.png) | Network pairs among the top 1% of connections |
| [edges.csv](https://github.com/aaron-zhlg/neuroasd/releases/download/pr30-model-v1/edges.csv) | The top 100 connections: regions, networks, pattern value |
| [networks.json](https://github.com/aaron-zhlg/neuroasd/releases/download/pr30-model-v1/networks.json) | Counts per network pair, ASD direction, enrichment |
| [oof_scores.json](https://github.com/aaron-zhlg/neuroasd/releases/download/pr30-model-v1/oof_scores.json) | Out-of-fold score of every subject (the input to the pattern) |

The same files are in the repository at [`experiments/pr30_release/chord/`](https://github.com/aaron-zhlg/neuroasd/blob/pr30-model-v1/experiments/pr30_release/chord).
The scripts are [`scripts/plot_chord_pr30.py`](https://github.com/aaron-zhlg/neuroasd/blob/pr30-model-v1/scripts/plot_chord_pr30.py) and [`scripts/chord_common.py`](https://github.com/aaron-zhlg/neuroasd/blob/pr30-model-v1/scripts/chord_common.py).
The raw connectivity matrices come from ABIDE and are not redistributed here.

## 4. Limitations

- Scores on the 1,120 subjects are optimistic, because the automated search tried dozens of variants on them and kept the best. The most reliable number is the locked 323.
- Preprocessing differs: we use DCAN, and most papers use CPAC.
- Paper numbers come from the arXiv versions (BrainMass, BrainNetTF, ASD-DiagNet, Abraham), and journal versions may differ slightly. The Heinsfeld paper itself could not be opened.

## Getting the data

The models use ABIDE I + II as preprocessed by the DCAN (ABCD-HCP) pipeline.
The data are not stored in this repository.
[`build_dcan_dataset.py`](https://github.com/aaron-zhlg/neuroasd/blob/pr30-model-v1/data/abide_dcan/scripts/build_dcan_dataset.py) downloads them from the public FCP-INDI S3 bucket (no login needed) and builds the connectivity matrices.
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
- **More detail.** See [`data/abide_dcan/README.md`](https://github.com/aaron-zhlg/neuroasd/blob/pr30-model-v1/data/abide_dcan/README.md).

Data terms: ABIDE is shared under the Creative Commons BY-NC-SA 3.0 license, for non-commercial research use.
When using it, name the datasets used, acknowledge their funding sources, and cite:
- Di Martino A. et al., *Molecular Psychiatry* 19, 659–667 (2014), for ABIDE I;
- Di Martino A. et al., *Scientific Data* 4, 170010 (2017), for ABIDE II.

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
