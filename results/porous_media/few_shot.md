| Method | data beyond the 32 training trajectories | training conditions | temperature ×0.25 | temperature ×4 | drive ×4 | drive ×8 | unseen low-porosity media | 32×32 grid | trajectories with a negative density (of 64) | parameters |
|---|---|---|---|---|---|---|---|---|---|---|
| Neural Chart | none | 0.030 | 0.070 | 0.011 | 0.096 | 0.183 | 0.094 | 0.037 | 0 | 6,340 |
| PINN, 1 trajectory per test medium | 1 trajectory on every test medium, at the training conditions | 0.393 | 0.721 | 0.145 | 0.786 | 0.875 | 0.527 | not run | 33 | 54,017 per trajectory and 10,050 per medium |
| PINN, 4 trajectories per test medium | 4 trajectories on every test medium, at the training conditions | 0.374 | 0.738 | 0.126 | 0.758 | 0.874 | 0.532 | not run | 29 | 54,017 per trajectory and 10,050 per medium |
| CoDA, no adaptation | 128 training trajectories under four more conditions | 0.404 | 0.798 | 0.388 | 0.782 | 0.884 | 0.689 | 0.405 | 59 | 911,437 |
| CoDA, adapted on 1 trajectory | 128 training trajectories under four more conditions, 1 trajectory under the test condition | – | 0.765 | 0.211 | 0.868 | 0.998 | – | – | 64 | 911,437 |
| CoDA, adapted on 4 trajectories | 128 training trajectories under four more conditions, 4 trajectories under the test condition | – | 0.800 | 0.207 | 0.851 | 0.932 | – | – | 63 | 911,437 |
| CoDA, adapted on 16 trajectories | 128 training trajectories under four more conditions, 16 trajectories under the test condition | – | 0.795 | 0.226 | 0.853 | 0.932 | – | – | 63 | 911,437 |
| Persistence (u(t) = u(0)) | none | 0.839 | 0.949 | 0.856 | 0.936 | 0.955 | 0.465 | 0.844 | 0 | 0 |
