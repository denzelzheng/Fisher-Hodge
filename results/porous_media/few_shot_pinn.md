| Method | quantity | training conditions | temperature ×0.25 | temperature ×4 | drive ×4 | drive ×8 | unseen low-porosity media |
|---|---|---|---|---|---|---|---|
| PINN, 1 trajectory per test medium | error | 0.393 | 0.721 | 0.145 | 0.786 | 0.875 | 0.527 |
| PINN, 4 trajectories per test medium | error | 0.374 | 0.738 | 0.126 | 0.758 | 0.874 | 0.532 |
| Finite volumes with the identified mobility, 1 trajectory per test medium | error | 0.381 | 0.720 | 0.116 | 0.806 | 0.871 | 0.537 |
| Finite volumes with the identified mobility, 4 trajectories per test medium | error | 0.360 | 0.669 | 0.113 | 0.758 | 0.873 | 0.552 |
| Finite volumes with the true mobility | error | 0.031 | 0.082 | 0.011 | 0.098 | 0.161 | 0.033 |
| PINN, 1 trajectory per test medium | distance from the finite volumes with the same mobility | 0.052 | 0.195 | 0.039 | 0.054 | 0.083 | 0.079 |
| PINN, 4 trajectories per test medium | distance from the finite volumes with the same mobility | 0.049 | 0.226 | 0.027 | 0.047 | 0.078 | 0.078 |
| PINN, 1 trajectory per test medium | trajectories with a negative density (of 64) | 11 | 33 | 32 | 10 | 11 | 22 |
| PINN, 4 trajectories per test medium | trajectories with a negative density (of 64) | 6 | 29 | 28 | 9 | 11 | 18 |
