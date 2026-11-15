# Held-out training systems (design choices)

Systems held out from training (the last 16 training systems); median over systems and their 4 test trajectories per set.

| model | run | refinement lr | context | 10T error, train conditions | 10T error, strong drive | 10T error, strong potential | σ error, train conditions | σ error, strong drive | σ error, strong potential | systems |
|---|---|---|---|---|---|---|---|---|---|---|
| functional chart, MLP decoder, 0 steps | res_mlp | – | short | 0.0133 | 0.0108 | 0.0191 | 0.0708 | 0.0672 | 0.0621 | 4 |
| functional chart, MLP decoder, 0 steps | res_mlp | – | 1 | 0.00667 | 0.0056 | 0.0112 | 0.0215 | 0.0183 | 0.0269 | 4 |
| functional chart, MLP decoder, 0 steps | res_mlp | – | 4 | 0.00925 | 0.00953 | 0.0142 | 0.0426 | 0.0434 | 0.0311 | 4 |
| functional chart, MLP decoder, 0 steps | res_mlp | – | 16 | 0.0104 | 0.00926 | 0.0151 | 0.032 | 0.0325 | 0.0319 | 4 |
| functional chart, MLP decoder, 50 steps | res_mlp | 0.001 | short | 0.00413 | 0.00385 | 0.00453 | 0.0836 | 0.088 | 0.0975 | 4 |
| functional chart, MLP decoder, 50 steps | res_mlp | 0.001 | 1 | 0.00229 | 0.00236 | 0.00297 | 0.0214 | 0.0222 | 0.0227 | 4 |
| functional chart, MLP decoder, 50 steps | res_mlp | 0.001 | 4 | 0.00126 | 0.00134 | 0.00218 | 0.0851 | 0.0827 | 0.0852 | 4 |
| functional chart, MLP decoder, 50 steps | res_mlp | 0.001 | 16 | 9.68e-04 | 0.00122 | 0.00259 | 0.0803 | 0.0817 | 0.0843 | 4 |
| functional chart, virial decoder, 0 steps | lin_virial | – | short | 0.00313 | 0.00223 | 0.00399 | 0.0174 | 0.0171 | 0.0165 | 4 |
| functional chart, virial decoder, 0 steps | lin_virial | – | 1 | 0.00261 | 0.00261 | 0.00441 | 0.0122 | 0.0121 | 0.0124 | 4 |
| functional chart, virial decoder, 0 steps | lin_virial | – | 4 | 0.00141 | 0.00166 | 0.00285 | 0.00883 | 0.00896 | 0.0103 | 4 |
| functional chart, virial decoder, 0 steps | lin_virial | – | 16 | 0.00193 | 0.00191 | 0.00306 | 0.0106 | 0.0105 | 0.0117 | 4 |
| functional chart, virial decoder, 50 steps | lin_virial | 0.001 | short | 0.00118 | 6.21e-04 | 0.0013 | 0.0186 | 0.0175 | 0.0172 | 4 |
| functional chart, virial decoder, 50 steps | lin_virial | 0.001 | 1 | 8.57e-04 | 4.22e-04 | 0.00125 | 0.011 | 0.0104 | 0.0102 | 4 |
| functional chart, virial decoder, 50 steps | lin_virial | 0.001 | 4 | 3.53e-04 | 3.63e-04 | 5.27e-04 | 0.0102 | 0.0104 | 0.0107 | 4 |
| functional chart, virial decoder, 50 steps | lin_virial | 0.001 | 16 | 5.03e-04 | 4.23e-04 | 6.71e-04 | 0.00785 | 0.00792 | 0.00917 | 4 |
| functional chart, virial decoder, 0 steps | nores_virial | – | short | 0.0144 | 0.0134 | 0.0197 | 0.0426 | 0.0411 | 0.0457 | 4 |
| functional chart, virial decoder, 0 steps | nores_virial | – | 1 | 0.00745 | 0.00801 | 0.0104 | 0.0476 | 0.0461 | 0.0649 | 4 |
| functional chart, virial decoder, 0 steps | nores_virial | – | 4 | 0.00742 | 0.00711 | 0.00847 | 0.0221 | 0.0216 | 0.0148 | 4 |
| functional chart, virial decoder, 0 steps | nores_virial | – | 16 | 0.00661 | 0.00627 | 0.00747 | 0.0145 | 0.0154 | 0.015 | 4 |
| functional chart, virial decoder, 50 steps | nores_virial | 0.001 | short | 0.00592 | 0.00605 | 0.0109 | 0.0891 | 0.0836 | 0.0838 | 4 |
| functional chart, virial decoder, 50 steps | nores_virial | 0.001 | 1 | 0.00459 | 0.00406 | 0.00543 | 0.0267 | 0.0256 | 0.0319 | 4 |
| functional chart, virial decoder, 50 steps | nores_virial | 0.001 | 4 | 0.002 | 0.002 | 0.00267 | 0.0363 | 0.0358 | 0.0329 | 4 |
| functional chart, virial decoder, 50 steps | nores_virial | 0.001 | 16 | 0.00132 | 0.0015 | 0.00169 | 0.0391 | 0.0388 | 0.0361 | 4 |
| functional chart, virial decoder, 0 steps | res_virial | – | short | 0.00957 | 0.00815 | 0.0158 | 0.0367 | 0.0407 | 0.0332 | 4 |
| functional chart, virial decoder, 0 steps | res_virial | – | 1 | 0.00959 | 0.0077 | 0.0178 | 0.0497 | 0.042 | 0.0486 | 4 |
| functional chart, virial decoder, 0 steps | res_virial | – | 4 | 0.00954 | 0.00968 | 0.0155 | 0.0403 | 0.0373 | 0.0157 | 4 |
| functional chart, virial decoder, 0 steps | res_virial | – | 16 | 0.0102 | 0.0099 | 0.0143 | 0.0342 | 0.0341 | 0.0109 | 4 |
| functional chart, virial decoder, 50 steps | res_virial | 0.001 | short | 0.00329 | 0.00351 | 0.00442 | 0.0689 | 0.0694 | 0.0628 | 4 |
| functional chart, virial decoder, 50 steps | res_virial | 0.001 | 1 | 0.0033 | 0.00305 | 0.0033 | 0.0499 | 0.0533 | 0.051 | 4 |
| functional chart, virial decoder, 50 steps | res_virial | 0.001 | 4 | 0.00142 | 0.00108 | 0.00228 | 0.071 | 0.0694 | 0.0718 | 4 |
| functional chart, virial decoder, 50 steps | res_virial | 0.001 | 16 | 0.00105 | 0.00117 | 0.00159 | 0.078 | 0.0778 | 0.0771 | 4 |
| same encoder, Flux-GNN decoder | res_flux | – | short | 0.485 | 0.485 | 0.313 | 0.989 | 0.99 | 0.883 | 16 |
| same encoder, Flux-GNN decoder | res_flux | – | 1 | 0.512 | 0.511 | 0.317 | 0.989 | 0.989 | 0.885 | 16 |
| same encoder, Flux-GNN decoder | res_flux | – | 4 | 0.494 | 0.497 | 0.317 | 0.988 | 0.99 | 0.885 | 16 |
| same encoder, Flux-GNN decoder | res_flux | – | 16 | 0.513 | 0.497 | 0.321 | 0.989 | 0.99 | 0.891 | 16 |
