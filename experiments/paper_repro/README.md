# Published methods re-implemented and scored on unseen institutions

Four published ABIDE classifiers, re-implemented in `neuroasd/repro.py` and scored with this repository's harness on ABIDE I + II (DCAN preprocessing).
Values are ASD recall / control recall / balanced accuracy / AUC.

| Method | Leave one institution out (1,120 subjects) | Locked 323 subjects (mean over 7 institutions) |
|---|---|---|
| Abraham 2017 | 52.5 / 81.6 / 67.0 / 0.759 | 48.4 / 76.1 / 62.2 / 0.703 |
| ASD-DiagNet 2019 | 51.6 / 79.8 / 65.7 / 0.729 | 45.7 / 77.6 / 61.7 / 0.655 |
| Heinsfeld 2018 | 49.9 / 80.9 / 65.4 / 0.718 | 33.6 / 90.3 / 62.0 / 0.668 |
| BrainNetTF 2022 | 48.2 / 78.5 / 63.4 / 0.705 | 51.5 / 63.8 / 57.7 / 0.654 |

Random 10-fold (sites seen in training): Abraham 53.5 / 85.6, accuracy 72.0, AUC 0.796; ASD-DiagNet 55.8 / 80.8, accuracy 70.2, AUC 0.761 (its paper reports accuracy 70.1).
Heinsfeld and BrainNetTF were not checked on a random split.

Differences from the papers:
- Input is the Markov atlas (205 regions) from DCAN data, not CC200 / CC400 / MSDL from CPAC or the authors' own preprocessing.
- BrainNetTF uses 5 attention heads, not 4, because 205 is not divisible by 4.
- Heinsfeld: the corruption is implemented as masking noise, and 10% of training subjects are held out to pick the epoch.
- Settings are the published ones and were not tuned on this data. One random seed.
- The label is each paper's own rule (probability 0.5 or argmax). With 42% ASD in training, this rule favours control recall.

BrainMass is not included: it depends on a model pre-trained on 47k subjects.

Run one method with `run_method.sh`; the queue that produced these files is `run_queue.sh`.
`holdout_log.jsonl` holds the four locked-set runs.
