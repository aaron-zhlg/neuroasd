1120 subjects (475 ASD), git {'branch': 'experiment/gnn-tangent', 'commit': '8765f07'}

| Protocol | Who | ASD recall | Control recall | Accuracy | AUC |
|---|---|---|---|---|---|
| Random 10-fold | **Pure GNN** | 73.9 ± 4.8 | 73.5 ± 5.3 | 73.7 | 0.811 ± 0.030 |
| | ASD-DiagNet 2019 (arXiv 1904.07577, Table II) | 67.8 | 72.8 | 70.1 |  |
| | Heinsfeld 2018 (as re-run by ASD-DiagNet, Table II) | 69.3 | 61.0 | 65.4 |  |
| 70/10/20 x5, site-stratified | **Pure GNN** | 75.4 ± 2.4 | 68.7 ± 4.2 | 71.5 | 0.792 ± 0.030 |
| | BrainNetTF 2022 (NeurIPS, Table 1) | 72.5 | 69.3 | 71.0 | 0.802 |
| 70/15/15 x10, site-stratified | **Pure GNN** | 70.9 ± 5.7 | 72.8 ± 6.7 | 72.0 | 0.797 ± 0.024 |
| | BrainMass 2024 (arXiv 2403.01433, Table II) | 74.26 | 71.89 | 72.75 |  |
