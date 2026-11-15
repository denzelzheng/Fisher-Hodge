| Method | gradient steps | training time (h) | final training loss | substeps per sampling step (mean) | largest substeps per sampling step |
|---|---|---|---|---|---|
| Neural Chart | 500 | 0.02 | 2.7e-08 | 8.012 | 16 |
| Neural Chart, virial excess free energy | 500 | 0.01 | 1.2e-07 | 8.012 | 16 |
| Neural Chart, virial excess free energy, constant mobility per class | 500 | 0.01 | 1.4e-09 | 8.012 | 16 |
| CRNN (mass action) | 4000 | 0.04 | 5.7e-05 | 8.015 | 26 |
| CRNN (condition features) | 4000 | 0.04 | 4.9e-05 | 8.034 | 49 |
| UDE closure | 4000 | 0.15 | 1.9e-03 | 8.001 | 9 |
| BSMS-GNN | 4000 | 0.03 | 0.042 | 1 (one-step map) | 1 |
| FNO | 4000 | 0.09 | 2.6e-05 | 1 (one-step map) | 1 |
| GENERIC-FNO | 4000 | 0.05 | 4.0e-04 | 1 (one-step map) | 1 |
| Persistence (u(t) = u(0)) | 0 (not trained) | – | – | – | – |
