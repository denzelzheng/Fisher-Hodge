# Family of interacting phosphorylation cycles

Test systems with parameters not seen in training.  Context: the first 1, 4 or 16 of the 16 context trajectories of a system (100 steps each, ΔG 1–3).

### Trained models

176 training systems, 16 held out.  Held-out residual: median projected derivative residual of the held-out systems with 4 context trajectories (for the Flux-GNN decoder, its derivative residual).

| run | decoder | mobility network | code dimension | neighbour tokens | loss | steps | minutes | held-out residual |
|---|---|---|---|---|---|---|---|---|
| constk_mlp | mlp | none (one constant per class) | 8 | yes | log | 1460 | 26 | 0.0194 |
| constk_virial | virial | none (one constant per class) | 8 | yes | log | 1058 | 26 | 0.0211 |
| long_flux_gnn | flux_gnn | g_θ | 8 | yes | log | 10000 | 15 | 0.0565 |
| long_mlp | mlp | g_θ | 8 | yes | log | 3689 | 26 | 0.00538 |
| long_virial | virial | g_θ | 8 | yes | log | 3189 | 26 | 0.00494 |

### All models on the 8 test systems of the single-system fits

Median over systems and their 4 test trajectories per set (state error of X and Xp at 10T = 200 steps; entropy production error on t > 0 on the reference states).  Flux against the true force: fraction of hyperedges, pooled over the three sets, every 10th state of the rollouts.  σ < 0: entropy production with the true force on the rollout states.  Wall time: inference plus refinement for the functional models, the whole fit for the single-system models.

| model | context | 10T error, train conditions | 10T error, strong drive | 10T error, strong potential | σ error, train conditions | σ error, strong drive | σ error, strong potential | flux against true force | samples with σ < 0 | trajectories with c < 0 or non-finite | wall time per new system (s) | systems |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| functional chart, MLP decoder, 0 steps | 1 | 0.0401 | 0.0409 | 0.0633 | 0.285 | 0.254 | 0.28 | 0.103 | 0/2016 | 0/96 | 0.882 | 8 |
| functional chart, MLP decoder, 0 steps | 4 | 0.0261 | 0.0286 | 0.0532 | 0.126 | 0.125 | 0.134 | 0.0939 | 0/2016 | 0/96 | 0.361 | 8 |
| functional chart, MLP decoder, 0 steps | 16 | 0.0235 | 0.0219 | 0.048 | 0.121 | 0.117 | 0.121 | 0.0889 | 0/2016 | 0/96 | 0.397 | 8 |
| functional chart, MLP decoder, 50 steps | 1 | 0.0269 | 0.0225 | 0.0494 | 0.239 | 0.213 | 0.244 | 0.0534 | 0/2016 | 0/96 | 23.6 | 8 |
| functional chart, MLP decoder, 50 steps | 4 | 0.00949 | 0.011 | 0.0199 | 0.131 | 0.114 | 0.119 | 0.0555 | 0/2016 | 0/96 | 27.6 | 8 |
| functional chart, MLP decoder, 50 steps | 16 | 0.0076 | 0.00966 | 0.0165 | 0.116 | 0.102 | 0.102 | 0.0499 | 0/2016 | 0/96 | 29 | 8 |
| functional chart, MLP decoder, with g_θ, 0 steps | 1 | 0.0208 | 0.0172 | 0.0639 | 0.18 | 0.312 | 0.404 | 0.0396 | 0/2016 | 0/96 | 1.03 | 8 |
| functional chart, MLP decoder, with g_θ, 0 steps | 4 | 0.0121 | 0.0152 | 0.0459 | 0.183 | 0.318 | 0.391 | 0.0325 | 0/2016 | 0/96 | 0.353 | 8 |
| functional chart, MLP decoder, with g_θ, 0 steps | 16 | 0.0114 | 0.0157 | 0.0496 | 0.196 | 0.332 | 0.407 | 0.0301 | 0/2016 | 0/96 | 0.406 | 8 |
| functional chart, MLP decoder, with g_θ, 50 steps | 1 | 0.0124 | 0.0118 | 0.0591 | 0.18 | 0.265 | 0.377 | 0.0236 | 0/2016 | 0/96 | 27.5 | 8 |
| functional chart, MLP decoder, with g_θ, 50 steps | 4 | 0.00519 | 0.00877 | 0.0304 | 0.103 | 0.225 | 0.336 | 0.0196 | 0/2016 | 0/96 | 29.8 | 8 |
| functional chart, MLP decoder, with g_θ, 50 steps | 16 | 0.00414 | 0.0077 | 0.0272 | 0.0959 | 0.198 | 0.343 | 0.0185 | 0/2016 | 0/96 | 32.8 | 8 |
| functional chart, virial decoder, 0 steps | 1 | 0.0315 | 0.0308 | 0.0417 | 0.225 | 0.208 | 0.237 | 0.0626 | 0/2016 | 0/96 | 0.667 | 8 |
| functional chart, virial decoder, 0 steps | 4 | 0.016 | 0.0141 | 0.021 | 0.105 | 0.0941 | 0.122 | 0.0481 | 0/2016 | 0/96 | 0.14 | 8 |
| functional chart, virial decoder, 0 steps | 16 | 0.0127 | 0.0138 | 0.0187 | 0.095 | 0.0857 | 0.0985 | 0.044 | 0/2016 | 0/96 | 0.128 | 8 |
| functional chart, virial decoder, 50 steps | 1 | 0.0198 | 0.0184 | 0.0239 | 0.191 | 0.174 | 0.2 | 0.0396 | 0/2016 | 0/96 | 46.4 | 8 |
| functional chart, virial decoder, 50 steps | 4 | 0.0044 | 0.00451 | 0.00574 | 0.0829 | 0.0722 | 0.0823 | 0.0131 | 0/2016 | 0/96 | 45.8 | 8 |
| functional chart, virial decoder, 50 steps | 16 | 0.00259 | 0.00337 | 0.00366 | 0.0775 | 0.0697 | 0.0785 | 0.00894 | 0/2016 | 0/96 | 48.2 | 8 |
| functional chart, virial decoder, with g_θ, 0 steps | 1 | 0.0194 | 0.0169 | 0.0537 | 0.201 | 0.314 | 0.441 | 0.0321 | 0/2016 | 0/96 | 1.15 | 8 |
| functional chart, virial decoder, with g_θ, 0 steps | 4 | 0.0109 | 0.016 | 0.0509 | 0.196 | 0.333 | 0.42 | 0.0243 | 0/2016 | 0/96 | 0.179 | 8 |
| functional chart, virial decoder, with g_θ, 0 steps | 16 | 0.0113 | 0.0148 | 0.0507 | 0.207 | 0.349 | 0.432 | 0.0229 | 0/2016 | 0/96 | 0.17 | 8 |
| functional chart, virial decoder, with g_θ, 50 steps | 1 | 0.0137 | 0.0134 | 0.0623 | 0.178 | 0.262 | 0.415 | 0.0206 | 0/2016 | 0/96 | 55.6 | 8 |
| functional chart, virial decoder, with g_θ, 50 steps | 4 | 0.00536 | 0.00984 | 0.0382 | 0.132 | 0.23 | 0.388 | 0.0131 | 0/2016 | 0/96 | 58.1 | 8 |
| functional chart, virial decoder, with g_θ, 50 steps | 16 | 0.00432 | 0.00816 | 0.0322 | 0.126 | 0.216 | 0.375 | 0.0137 | 0/2016 | 0/96 | 60.3 | 8 |
| same encoder, Flux-GNN decoder | 1 | 0.632 | 0.607 | 0.9 | 0.919 | 0.692 | 0.753 | 0.377 | 17/2016 | 0/96 | 0.00284 | 8 |
| same encoder, Flux-GNN decoder | 4 | 0.514 | 0.615 | 0.86 | 0.81 | 0.662 | 0.751 | 0.374 | 29/2016 | 0/96 | 0.00364 | 8 |
| same encoder, Flux-GNN decoder | 16 | 0.516 | 0.584 | 0.917 | 0.801 | 0.662 | 0.732 | 0.375 | 20/2016 | 0/96 | 0.00399 | 8 |
| single-system chart | 1 | 0.0109 | 0.0168 | 0.0233 | 0.147 | 0.159 | 0.142 | 0.0216 | 0/2016 | 0/96 | 764 | 8 |
| single-system chart | 4 | 0.00101 | 0.0015 | 0.00465 | 0.0307 | 0.0245 | 0.032 | 0.00745 | 0/2016 | 0/96 | 965 | 8 |
| single-system chart | 16 | 6.63e-04 | 8.48e-04 | 0.00435 | 0.0292 | 0.0243 | 0.0362 | 0.00662 | 0/2016 | 0/96 | 1.19e+03 | 8 |
| single-system chart-virial | 1 | 0.0317 | 0.0425 | 0.044 | 0.629 | 0.535 | 0.57 | 0.0861 | 100/2016 | 0/96 | 856 | 8 |
| single-system chart-virial | 4 | 0.00318 | 0.00583 | 0.00996 | 0.185 | 0.183 | 0.138 | 0.0328 | 0/2016 | 0/96 | 854 | 8 |
| single-system chart-virial | 16 | 0.00185 | 0.0042 | 0.00484 | 0.0692 | 0.0734 | 0.0593 | 0.0188 | 0/2016 | 0/96 | 598 | 8 |
| single-system chart-virial, constant mobility | 1 | 0.0179 | 0.0205 | 0.0189 | 0.11 | 0.0988 | 0.118 | 0.0317 | 0/2016 | 0/96 | 246 | 8 |
| single-system chart-virial, constant mobility | 4 | 0.00111 | 0.00149 | 0.00162 | 0.0373 | 0.0353 | 0.0372 | 0.00531 | 0/2016 | 0/96 | 250 | 8 |
| single-system chart-virial, constant mobility | 16 | 4.37e-04 | 4.88e-04 | 9.41e-04 | 0.0206 | 0.02 | 0.02 | 0.00363 | 0/2016 | 0/96 | 246 | 8 |
| single-system CRNN (mass action) | 1 | 0.114 | 0.102 | 0.156 | 0.527 | 0.402 | 0.509 | 0.262 | 101/2016 | 0/96 | 427 | 8 |
| single-system CRNN (mass action) | 4 | 0.0815 | 0.0783 | 0.115 | 0.476 | 0.478 | 0.611 | 0.251 | 160/2016 | 0/96 | 472 | 8 |
| single-system CRNN (mass action) | 16 | 0.0801 | 0.0836 | 0.105 | 0.419 | 0.419 | 0.55 | 0.229 | 140/2016 | 0/96 | 446 | 8 |

### Functional models on all test systems

Median over systems and their 4 test trajectories per set (state error of X and Xp at 10T = 200 steps; entropy production error on t > 0 on the reference states).  Flux against the true force: fraction of hyperedges, pooled over the three sets, every 10th state of the rollouts.  σ < 0: entropy production with the true force on the rollout states.  Wall time: inference plus refinement for the functional models, the whole fit for the single-system models.

| model | context | 10T error, train conditions | 10T error, strong drive | 10T error, strong potential | σ error, train conditions | σ error, strong drive | σ error, strong potential | flux against true force | samples with σ < 0 | trajectories with c < 0 or non-finite | wall time per new system (s) | systems |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| functional chart, MLP decoder, 0 steps | 1 | 0.0305 | 0.0234 | 0.0577 | 0.177 | 0.153 | 0.166 | 0.0901 | 0/8064 | 0/384 | 1.08 | 32 |
| functional chart, MLP decoder, 0 steps | 4 | 0.0225 | 0.0202 | 0.0479 | 0.0886 | 0.0799 | 0.0985 | 0.0871 | 0/8064 | 0/384 | 0.372 | 32 |
| functional chart, MLP decoder, 0 steps | 16 | 0.0215 | 0.0195 | 0.0476 | 0.0584 | 0.0573 | 0.0648 | 0.0849 | 0/8064 | 0/384 | 0.404 | 32 |
| functional chart, MLP decoder, 50 steps | 1 | 0.013 | 0.0151 | 0.0385 | 0.125 | 0.111 | 0.117 | 0.0482 | 0/8064 | 0/384 | 27 | 32 |
| functional chart, MLP decoder, 50 steps | 4 | 0.00695 | 0.00757 | 0.0262 | 0.0809 | 0.0725 | 0.0882 | 0.048 | 0/8064 | 0/384 | 28.8 | 32 |
| functional chart, MLP decoder, 50 steps | 16 | 0.00608 | 0.00635 | 0.0205 | 0.0657 | 0.0598 | 0.0702 | 0.0463 | 0/8064 | 0/384 | 29.2 | 32 |
| functional chart, virial decoder, 0 steps | 1 | 0.0176 | 0.0142 | 0.0312 | 0.169 | 0.158 | 0.169 | 0.0519 | 0/8064 | 0/384 | 0.679 | 32 |
| functional chart, virial decoder, 0 steps | 4 | 0.0121 | 0.00961 | 0.0187 | 0.0816 | 0.0749 | 0.082 | 0.0432 | 0/8064 | 0/384 | 0.135 | 32 |
| functional chart, virial decoder, 0 steps | 16 | 0.0113 | 0.0102 | 0.0195 | 0.0817 | 0.0762 | 0.0827 | 0.0415 | 0/8064 | 0/384 | 0.137 | 32 |
| functional chart, virial decoder, 50 steps | 1 | 0.00835 | 0.0105 | 0.0123 | 0.148 | 0.135 | 0.145 | 0.0266 | 0/8064 | 0/384 | 46.4 | 32 |
| functional chart, virial decoder, 50 steps | 4 | 0.00341 | 0.00376 | 0.00455 | 0.0687 | 0.0641 | 0.0698 | 0.0136 | 0/8064 | 0/384 | 47.8 | 32 |
| functional chart, virial decoder, 50 steps | 16 | 0.00275 | 0.00346 | 0.00361 | 0.0703 | 0.062 | 0.0699 | 0.0114 | 0/8064 | 0/384 | 48.9 | 32 |
| same encoder, Flux-GNN decoder | 1 | 0.698 | 0.657 | 0.833 | 0.815 | 0.669 | 0.684 | 0.383 | 52/8064 | 0/384 | 0.00408 | 32 |
| same encoder, Flux-GNN decoder | 4 | 0.692 | 0.654 | 0.827 | 0.797 | 0.667 | 0.685 | 0.383 | 62/8064 | 0/384 | 0.00395 | 32 |
| same encoder, Flux-GNN decoder | 16 | 0.673 | 0.595 | 0.851 | 0.798 | 0.669 | 0.676 | 0.384 | 59/8064 | 0/384 | 0.00412 | 32 |

### Excess free energy, all test systems with a chart decoder

Virial coefficients against the true χ1 (B_X,Xp) and χ2 (B_Xp,E) over the systems: Pearson r, RMSE and the slope of the regression of the predicted on the true value (1 = recovered at full size).  Excess potential of X and Xp on the reference states of the training-condition test set, pooled over systems: slope of learned on true, Pearson r, RMSE relative to the spread of the true.

| model | context | χ1 r | χ1 RMSE | χ1 slope | χ2 r | χ2 RMSE | χ2 slope | excess slope | excess r | excess RMSE / std | systems |
|---|---|---|---|---|---|---|---|---|---|---|---|
| functional chart, MLP decoder, 0 steps | 1 | – | – | – | – | – | – | 0.751 | 0.984 | 0.565 | 32 |
| functional chart, MLP decoder, 0 steps | 4 | – | – | – | – | – | – | 0.716 | 0.983 | 0.475 | 32 |
| functional chart, MLP decoder, 0 steps | 16 | – | – | – | – | – | – | 0.729 | 0.984 | 0.513 | 32 |
| functional chart, MLP decoder, 50 steps | 1 | – | – | – | – | – | – | 0.849 | 0.99 | 0.414 | 32 |
| functional chart, MLP decoder, 50 steps | 4 | – | – | – | – | – | – | 0.819 | 0.989 | 0.411 | 32 |
| functional chart, MLP decoder, 50 steps | 16 | – | – | – | – | – | – | 0.814 | 0.988 | 0.455 | 32 |
| functional chart, virial decoder, 0 steps | 1 | 0.961 | 0.0496 | 0.882 | 0.948 | 0.06 | 0.87 | 0.891 | 0.991 | 0.298 | 32 |
| functional chart, virial decoder, 0 steps | 4 | 0.98 | 0.0387 | 0.884 | 0.982 | 0.0424 | 0.866 | 0.911 | 0.99 | 0.241 | 32 |
| functional chart, virial decoder, 0 steps | 16 | 0.983 | 0.0344 | 0.905 | 0.994 | 0.0341 | 0.877 | 0.886 | 0.991 | 0.251 | 32 |
| functional chart, virial decoder, 50 steps | 1 | 0.994 | 0.0196 | 0.958 | 0.974 | 0.0438 | 0.932 | 0.965 | 0.994 | 0.2 | 32 |
| functional chart, virial decoder, 50 steps | 4 | 0.999 | 0.00829 | 0.989 | 0.993 | 0.0278 | 0.942 | 0.955 | 0.994 | 0.193 | 32 |
| functional chart, virial decoder, 50 steps | 16 | 0.999 | 0.00851 | 0.994 | 0.998 | 0.0218 | 0.951 | 0.914 | 0.992 | 0.205 | 32 |

### Excess free energy on the 8 test systems of the single-system fits

Virial coefficients against the true χ1 (B_X,Xp) and χ2 (B_Xp,E) over the systems: Pearson r, RMSE and the slope of the regression of the predicted on the true value (1 = recovered at full size).  Excess potential of X and Xp on the reference states of the training-condition test set, pooled over systems: slope of learned on true, Pearson r, RMSE relative to the spread of the true.

| model | context | χ1 r | χ1 RMSE | χ1 slope | χ2 r | χ2 RMSE | χ2 slope | excess slope | excess r | excess RMSE / std | systems |
|---|---|---|---|---|---|---|---|---|---|---|---|
| functional chart, MLP decoder, 0 steps | 1 | – | – | – | – | – | – | 0.561 | 0.98 | 0.683 | 8 |
| functional chart, MLP decoder, 0 steps | 4 | – | – | – | – | – | – | 0.643 | 0.993 | 0.634 | 8 |
| functional chart, MLP decoder, 0 steps | 16 | – | – | – | – | – | – | 0.663 | 0.992 | 0.601 | 8 |
| functional chart, MLP decoder, 50 steps | 1 | – | – | – | – | – | – | 0.673 | 0.989 | 0.481 | 8 |
| functional chart, MLP decoder, 50 steps | 4 | – | – | – | – | – | – | 0.687 | 0.988 | 0.512 | 8 |
| functional chart, MLP decoder, 50 steps | 16 | – | – | – | – | – | – | 0.703 | 0.987 | 0.512 | 8 |
| functional chart, MLP decoder, with g_θ, 0 steps | 1 | – | – | – | – | – | – | 0.801 | 0.98 | 0.299 | 8 |
| functional chart, MLP decoder, with g_θ, 0 steps | 4 | – | – | – | – | – | – | 0.779 | 0.989 | 0.273 | 8 |
| functional chart, MLP decoder, with g_θ, 0 steps | 16 | – | – | – | – | – | – | 0.772 | 0.986 | 0.276 | 8 |
| functional chart, MLP decoder, with g_θ, 50 steps | 1 | – | – | – | – | – | – | 0.823 | 0.988 | 0.236 | 8 |
| functional chart, MLP decoder, with g_θ, 50 steps | 4 | – | – | – | – | – | – | 0.768 | 0.983 | 0.284 | 8 |
| functional chart, MLP decoder, with g_θ, 50 steps | 16 | – | – | – | – | – | – | 0.778 | 0.987 | 0.286 | 8 |
| functional chart, virial decoder, 0 steps | 1 | 0.914 | 0.0685 | 0.804 | 0.892 | 0.101 | 0.752 | 0.807 | 0.992 | 0.343 | 8 |
| functional chart, virial decoder, 0 steps | 4 | 0.978 | 0.0523 | 0.77 | 0.974 | 0.0667 | 0.775 | 0.803 | 0.99 | 0.263 | 8 |
| functional chart, virial decoder, 0 steps | 16 | 0.988 | 0.0439 | 0.799 | 0.995 | 0.0479 | 0.823 | 0.809 | 0.993 | 0.23 | 8 |
| functional chart, virial decoder, 50 steps | 1 | 0.986 | 0.0294 | 0.919 | 0.942 | 0.0768 | 0.851 | 0.872 | 0.992 | 0.29 | 8 |
| functional chart, virial decoder, 50 steps | 4 | 0.999 | 0.00979 | 1.03 | 0.988 | 0.0453 | 0.915 | 0.889 | 0.995 | 0.205 | 8 |
| functional chart, virial decoder, 50 steps | 16 | 1 | 0.00813 | 1.03 | 0.998 | 0.0306 | 0.939 | 0.831 | 0.993 | 0.2 | 8 |
| functional chart, virial decoder, with g_θ, 0 steps | 1 | 0.977 | 0.0376 | 0.906 | 0.985 | 0.0439 | 0.865 | 0.874 | 0.993 | 0.231 | 8 |
| functional chart, virial decoder, with g_θ, 0 steps | 4 | 0.992 | 0.0263 | 0.896 | 0.995 | 0.0319 | 0.888 | 0.909 | 0.996 | 0.199 | 8 |
| functional chart, virial decoder, with g_θ, 0 steps | 16 | 0.995 | 0.0201 | 0.928 | 0.997 | 0.0266 | 0.904 | 0.899 | 0.997 | 0.205 | 8 |
| functional chart, virial decoder, with g_θ, 50 steps | 1 | 0.996 | 0.0169 | 0.978 | 0.99 | 0.0337 | 0.913 | 0.928 | 0.994 | 0.156 | 8 |
| functional chart, virial decoder, with g_θ, 50 steps | 4 | 1 | 0.0072 | 1.02 | 0.999 | 0.0128 | 0.964 | 0.927 | 0.996 | 0.138 | 8 |
| functional chart, virial decoder, with g_θ, 50 steps | 16 | 1 | 0.00451 | 1.02 | 0.999 | 0.0119 | 0.965 | 0.934 | 0.997 | 0.137 | 8 |
| single-system chart | 1 | – | – | – | – | – | – | 0.743 | 0.974 | 0.307 | 8 |
| single-system chart | 4 | – | – | – | – | – | – | 0.897 | 0.998 | 0.121 | 8 |
| single-system chart | 16 | – | – | – | – | – | – | 0.894 | 0.998 | 0.121 | 8 |
| single-system chart-virial | 1 | 0.972 | 0.0844 | 0.515 | 0.972 | 0.102 | 0.654 | 0.336 | 0.702 | 0.776 | 8 |
| single-system chart-virial | 4 | 0.994 | 0.0416 | 0.766 | 0.978 | 0.069 | 0.822 | 0.825 | 0.993 | 0.203 | 8 |
| single-system chart-virial | 16 | 0.995 | 0.0306 | 0.838 | 0.982 | 0.0608 | 0.853 | 0.925 | 0.996 | 0.106 | 8 |
| single-system chart-virial, constant mobility | 1 | 0.988 | 0.0419 | 0.814 | 0.988 | 0.0599 | 0.825 | 0.753 | 0.966 | 0.328 | 8 |
| single-system chart-virial, constant mobility | 4 | 1 | 0.00384 | 0.986 | 0.999 | 0.0149 | 0.957 | 0.963 | 1 | 0.0457 | 8 |
| single-system chart-virial, constant mobility | 16 | 1 | 0.00355 | 0.99 | 0.999 | 0.0136 | 0.967 | 0.978 | 1 | 0.027 | 8 |

### Wall time per new system on an otherwise idle GPU (test system 0)

The wall times in the tables above were measured while up to twelve jobs shared the GPU.  Here one process ran alone.

| model | context | inference (s) | 50 refinement steps (s) | fit from scratch (s) |
|---|---|---|---|---|
| constk_virial | 1 | 0.0134 | 10.1 | – |
| constk_virial | 4 | 0.012 | 9.99 | – |
| constk_virial | 16 | 0.0121 | 9.97 | – |
| constk_mlp | 1 | 0.0141 | 3.63 | – |
| constk_mlp | 4 | 0.0134 | 4.41 | – |
| constk_mlp | 16 | 0.0147 | 4.64 | – |
| chart | 4 | – | – | 169 |
| crnn_mass_action | 4 | – | – | 113 |

