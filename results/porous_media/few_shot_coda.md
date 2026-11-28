| Method | adaptation trajectories | training conditions | temperature ×0.25 | temperature ×4 | drive ×4 | drive ×8 | unseen low-porosity media | 32×32 grid | trajectories with a negative density (of 64) | parameters |
|---|---|---|---|---|---|---|---|---|---|---|
| CoDA | 0 | 0.404 | 0.798 | 0.388 | 0.782 | 0.884 | 0.689 | 0.405 | 59 | 911,437 |
| CoDA | 1 | – | 0.765 | 0.211 | 0.868 | 0.998 | – | – | 64 | 911,437 |
| CoDA | 4 | – | 0.800 | 0.207 | 0.851 | 0.932 | – | – | 63 | 911,437 |
| CoDA | 16 | – | 0.795 | 0.226 | 0.853 | 0.932 | – | – | 63 | 911,437 |
| CoDA with T and amp as features | 0 | 0.396 | 0.754 | 0.380 | 0.966 | 2.673 | 0.698 | 0.406 | 64 | 911,629 |
| CoDA with T and amp as features | 1 | – | 0.994 | 0.239 | 1.410 | 3.127 | – | – | 64 | 911,629 |
| CoDA with T and amp as features | 4 | – | 1.301 | 0.193 | 1.260 | 3.026 | – | – | 64 | 911,629 |
| CoDA with T and amp as features | 16 | – | 1.111 | 0.313 | 1.215 | 2.595 | – | – | 64 | 911,629 |
| FNO on the same five conditions, T and amp as features | 0 | 0.394 | 0.754 | 0.335 | 0.927 | 2.319 | 0.646 | 0.400 | 64 | 303,873 |
| CoDA, 1000 adaptation steps at learning rate 0.01 | 4 | – | 1.164 | 0.303 | 1.092 | 1.035 | – | – | 64 | 911,437 |
| CoDA, 1000 adaptation steps at learning rate 0.01 | 16 | – | 1.083 | 0.237 | 0.933 | 0.998 | – | – | 64 | 911,437 |
