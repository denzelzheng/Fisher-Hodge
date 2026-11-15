# Held-out training systems (design choices)

Systems held out from training (the last 16 training systems); median over systems and their 4 test trajectories per set.

| model | run | refinement lr | context | 10T error, train conditions | 10T error, strong drive | 10T error, strong potential | σ error, train conditions | σ error, strong drive | σ error, strong potential | systems |
|---|---|---|---|---|---|---|---|---|---|---|
| functional chart, MLP decoder, 0 steps | constk_mlp | – | 1 | 0.024 | 0.0224 | 0.0529 | 0.168 | 0.156 | 0.151 | 4 |
| functional chart, MLP decoder, 0 steps | constk_mlp | – | 4 | 0.0222 | 0.0227 | 0.0532 | 0.111 | 0.0996 | 0.0917 | 4 |
| functional chart, MLP decoder, 0 steps | constk_mlp | – | 16 | 0.0163 | 0.0162 | 0.0498 | 0.0591 | 0.0513 | 0.0512 | 4 |
| functional chart, MLP decoder, 50 steps | constk_mlp | 0.001 | 1 | 0.0109 | 0.0138 | 0.0272 | 0.138 | 0.127 | 0.151 | 4 |
| functional chart, MLP decoder, 50 steps | constk_mlp | 0.001 | 4 | 0.00763 | 0.00916 | 0.0189 | 0.0791 | 0.0773 | 0.0736 | 4 |
| functional chart, MLP decoder, 50 steps | constk_mlp | 0.001 | 16 | 0.00596 | 0.00662 | 0.017 | 0.0449 | 0.0436 | 0.0406 | 4 |
| functional chart, MLP decoder, 0 steps | long_mlp | – | 1 | 0.016 | 0.0231 | 0.0436 | 0.282 | 0.385 | 0.478 | 4 |
| functional chart, MLP decoder, 0 steps | long_mlp | – | 4 | 0.00939 | 0.0135 | 0.0433 | 0.274 | 0.39 | 0.473 | 4 |
| functional chart, MLP decoder, 0 steps | long_mlp | – | 16 | 0.0109 | 0.0155 | 0.037 | 0.284 | 0.39 | 0.479 | 4 |
| functional chart, MLP decoder, 50 steps | long_mlp | 0.0001 | 1 | 0.0106 | 0.0179 | 0.0373 | 0.266 | 0.367 | 0.471 | 4 |
| functional chart, MLP decoder, 50 steps | long_mlp | 0.0001 | 4 | 0.00768 | 0.0103 | 0.0397 | 0.246 | 0.357 | 0.458 | 4 |
| functional chart, MLP decoder, 50 steps | long_mlp | 0.0001 | 16 | 0.00544 | 0.00835 | 0.0301 | 0.251 | 0.364 | 0.465 | 4 |
| functional chart, MLP decoder, 50 steps | long_mlp | 0.001 | 1 | 0.00738 | 0.012 | 0.0372 | 0.25 | 0.32 | 0.461 | 4 |
| functional chart, MLP decoder, 50 steps | long_mlp | 0.001 | 4 | 0.00627 | 0.01 | 0.031 | 0.192 | 0.272 | 0.447 | 4 |
| functional chart, MLP decoder, 50 steps | long_mlp | 0.001 | 16 | 0.00405 | 0.00592 | 0.0291 | 0.195 | 0.28 | 0.446 | 4 |
| functional chart, virial decoder, 0 steps | constk_virial | – | 1 | 0.0255 | 0.0262 | 0.0481 | 0.26 | 0.204 | 0.239 | 4 |
| functional chart, virial decoder, 0 steps | constk_virial | – | 4 | 0.0179 | 0.0163 | 0.0314 | 0.137 | 0.129 | 0.139 | 4 |
| functional chart, virial decoder, 0 steps | constk_virial | – | 16 | 0.0091 | 0.00924 | 0.0161 | 0.0969 | 0.0902 | 0.103 | 4 |
| functional chart, virial decoder, 50 steps | constk_virial | 0.001 | 1 | 0.0178 | 0.0244 | 0.0205 | 0.202 | 0.166 | 0.197 | 4 |
| functional chart, virial decoder, 50 steps | constk_virial | 0.001 | 4 | 0.00595 | 0.00636 | 0.00912 | 0.136 | 0.124 | 0.134 | 4 |
| functional chart, virial decoder, 50 steps | constk_virial | 0.001 | 16 | 0.00363 | 0.00466 | 0.00476 | 0.0857 | 0.0821 | 0.0879 | 4 |
| functional chart, virial decoder, 0 steps | long_virial | – | 1 | 0.0161 | 0.0213 | 0.0506 | 0.33 | 0.426 | 0.522 | 4 |
| functional chart, virial decoder, 0 steps | long_virial | – | 4 | 0.014 | 0.0202 | 0.045 | 0.29 | 0.398 | 0.495 | 4 |
| functional chart, virial decoder, 0 steps | long_virial | – | 16 | 0.0107 | 0.0178 | 0.0427 | 0.3 | 0.404 | 0.5 | 4 |
| functional chart, virial decoder, 50 steps | long_virial | 0.0001 | 1 | 0.00921 | 0.014 | 0.0444 | 0.32 | 0.398 | 0.511 | 4 |
| functional chart, virial decoder, 50 steps | long_virial | 0.0001 | 4 | 0.00903 | 0.0116 | 0.0334 | 0.26 | 0.375 | 0.477 | 4 |
| functional chart, virial decoder, 50 steps | long_virial | 0.001 | 1 | 0.00854 | 0.0107 | 0.0432 | 0.315 | 0.373 | 0.509 | 4 |
| functional chart, virial decoder, 50 steps | long_virial | 0.001 | 4 | 0.00518 | 0.00846 | 0.0297 | 0.197 | 0.274 | 0.462 | 4 |
| same encoder, Flux-GNN decoder | long_flux_gnn | – | 1 | 0.704 | 0.576 | 0.864 | 0.764 | 0.677 | 0.666 | 16 |
| same encoder, Flux-GNN decoder | long_flux_gnn | – | 4 | 0.675 | 0.62 | 0.891 | 0.784 | 0.68 | 0.658 | 16 |
| same encoder, Flux-GNN decoder | long_flux_gnn | – | 16 | 0.671 | 0.626 | 0.891 | 0.764 | 0.672 | 0.638 | 16 |
