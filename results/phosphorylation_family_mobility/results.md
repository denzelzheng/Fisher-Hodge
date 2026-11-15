# Family of phosphorylation cycles with latent excess free energies and a shared mobility law

As the latent family, and every rate constant is multiplied by m_h(c) = 1 / (1 + s_h / K), s_h the total local density, the same law in every system (benchmarks.families.phosphorylation_mobility).  Context: short = the first 25 steps of one trajectory; 1, 4 or 16 = that many trajectories of 100 steps.

### Trained models

176 training systems, 16 held out.  Held-out residual: median projected derivative residual of the held-out systems with 4 context trajectories (for the Flux-GNN decoder, its derivative residual).

| run | decoder | mobility network | code dimension | neighbour tokens | loss | steps | minutes | held-out residual |
|---|---|---|---|---|---|---|---|---|
| family_g | family_mobility | g_θ | 8 | no | log | 951 | 26 | 3.28e-06 |

### All models on the 8 test systems of the single-system fits

Median over systems and their 4 test trajectories per set (state error of X and Xp at 10T = 200 steps; entropy production error on t > 0 on the reference states).  Flux against the true force: fraction of hyperedges, pooled over the three sets, every 10th state of the rollouts.  σ < 0: entropy production with the true force on the rollout states.  Wall time: inference plus refinement for the functional models, the whole fit for the single-system models.

| model | context | 10T error, train conditions | 10T error, strong drive | 10T error, strong potential | σ error, train conditions | σ error, strong drive | σ error, strong potential | flux against true force | samples with σ < 0 | trajectories with c < 0 or non-finite | wall time per new system (s) | systems |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| family model: shared g_θ, Gauss-Newton B, closed-form constants | short | 5.98e-04 | 5.23e-04 | 8.23e-04 | 0.00887 | 0.0121 | 0.012 | 0.00132 | 0/2016 | 0/96 | 5.01 | 8 |
| family model: shared g_θ, Gauss-Newton B, closed-form constants | 1 | 3.07e-04 | 4.15e-04 | 5.19e-04 | 0.00723 | 0.00938 | 0.0108 | 5.99e-04 | 0/2016 | 0/96 | 5.08 | 8 |
| family model: shared g_θ, Gauss-Newton B, closed-form constants | 4 | 1.64e-04 | 2.01e-04 | 2.84e-04 | 0.00588 | 0.00777 | 0.00901 | 3.88e-04 | 0/2016 | 0/96 | 5.31 | 8 |
| family model: shared g_θ, Gauss-Newton B, closed-form constants | 16 | 1.30e-04 | 1.93e-04 | 2.61e-04 | 0.00602 | 0.00783 | 0.00862 | 2.79e-04 | 0/2016 | 0/96 | 6.65 | 8 |
| oracle (true B and true mobility law) | short | 1.31e-06 | 1.30e-06 | 1.92e-06 | 6.57e-06 | 6.16e-06 | 6.27e-06 | 0 | 0/2016 | 0/96 | 0.847 | 8 |
| oracle (true B and true mobility law) | 1 | 1.17e-06 | 1.23e-06 | 1.78e-06 | 1.98e-06 | 1.94e-06 | 1.86e-06 | 0 | 0/2016 | 0/96 | 0.837 | 8 |
| oracle (true B and true mobility law) | 4 | 1.25e-06 | 1.27e-06 | 1.84e-06 | 3.90e-06 | 3.90e-06 | 3.69e-06 | 0 | 0/2016 | 0/96 | 0.868 | 8 |
| oracle (true B and true mobility law) | 16 | 1.19e-06 | 1.26e-06 | 1.82e-06 | 4.61e-06 | 4.62e-06 | 4.28e-06 | 0 | 0/2016 | 0/96 | 0.858 | 8 |
| single-system chart | short | 0.0106 | 0.00788 | 0.0152 | 0.195 | 0.187 | 0.232 | 0.0151 | 0/1008 | 0/48 | 1.24e+03 | 4 |
| single-system chart | 1 | 0.00348 | 0.00406 | 0.00815 | 0.119 | 0.0928 | 0.133 | 0.0103 | 0/1512 | 0/72 | 1.1e+03 | 6 |
| single-system chart | 4 | 0.00125 | 0.00152 | 0.00371 | 0.0332 | 0.0215 | 0.0346 | 0.00746 | 0/1512 | 0/72 | 1.14e+03 | 6 |
| single-system chart | 16 | 9.64e-04 | 0.00226 | 0.00336 | 0.0142 | 0.0135 | 0.0172 | 0.00473 | 0/1008 | 0/48 | 896 | 4 |
| single-system chart-virial | short | 0.0139 | 0.022 | 0.035 | 0.342 | 0.234 | 0.399 | 0.0593 | 0/2016 | 0/96 | 476 | 8 |
| single-system chart-virial | 1 | 0.0112 | 0.0159 | 0.024 | 0.297 | 0.12 | 0.269 | 0.0412 | 0/2016 | 0/96 | 672 | 8 |
| single-system chart-virial | 4 | 0.00248 | 0.0054 | 0.0058 | 0.0776 | 0.0577 | 0.0725 | 0.0271 | 0/2016 | 0/96 | 727 | 8 |
| single-system chart-virial | 16 | 0.00215 | 0.00343 | 0.00379 | 0.0788 | 0.0619 | 0.0918 | 0.019 | 0/2016 | 0/96 | 985 | 8 |
| single-system virial, Gauss-Newton on the derivative residual (no training) | short | 0.0771 | 0.0676 | 0.162 | 0.302 | 0.271 | 0.306 | 0.126 | 1/2016 | 0/96 | 2.84 | 8 |
| single-system virial, Gauss-Newton on the derivative residual (no training) | 1 | 0.0247 | 0.0247 | 0.0566 | 0.215 | 0.165 | 0.369 | 0.0601 | 0/2016 | 0/96 | 2.97 | 8 |
| single-system virial, Gauss-Newton on the derivative residual (no training) | 4 | 0.0227 | 0.0238 | 0.0588 | 0.141 | 0.135 | 0.269 | 0.0687 | 0/2016 | 0/96 | 2.6 | 8 |
| single-system virial, Gauss-Newton on the derivative residual (no training) | 16 | 0.0256 | 0.0205 | 0.0616 | 0.149 | 0.142 | 0.258 | 0.0693 | 0/2016 | 0/96 | 2.75 | 8 |
| single-system CRNN (mass action) | short | 0.175 | 0.184 | 0.179 | 0.398 | 0.697 | 0.421 | 0.278 | 0/1008 | 0/48 | 1.14e+03 | 4 |
| single-system CRNN (mass action) | 1 | 0.131 | 0.138 | 0.134 | 0.278 | 0.614 | 0.246 | 0.273 | 0/1008 | 0/48 | 1.14e+03 | 4 |
| single-system CRNN (mass action) | 4 | 0.116 | 0.107 | 0.108 | 0.284 | 0.261 | 0.125 | 0.245 | 0/1008 | 0/48 | 1.01e+03 | 4 |
| single-system CRNN (mass action) | 16 | 0.112 | 0.112 | 0.115 | 0.307 | 0.439 | 0.194 | 0.22 | 0/1008 | 0/48 | 1e+03 | 4 |

### Functional models on all test systems

Median over systems and their 4 test trajectories per set (state error of X and Xp at 10T = 200 steps; entropy production error on t > 0 on the reference states).  Flux against the true force: fraction of hyperedges, pooled over the three sets, every 10th state of the rollouts.  σ < 0: entropy production with the true force on the rollout states.  Wall time: inference plus refinement for the functional models, the whole fit for the single-system models.

| model | context | 10T error, train conditions | 10T error, strong drive | 10T error, strong potential | σ error, train conditions | σ error, strong drive | σ error, strong potential | flux against true force | samples with σ < 0 | trajectories with c < 0 or non-finite | wall time per new system (s) | systems |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| family model: shared g_θ, Gauss-Newton B, closed-form constants | short | 7.70e-04 | 7.63e-04 | 0.00114 | 0.00644 | 0.00901 | 0.00813 | 0.00142 | 0/8064 | 0/384 | 4.79 | 32 |
| family model: shared g_θ, Gauss-Newton B, closed-form constants | 1 | 3.43e-04 | 3.24e-04 | 5.24e-04 | 0.00454 | 0.00817 | 0.00731 | 9.71e-04 | 0/8064 | 0/384 | 5.15 | 32 |
| family model: shared g_θ, Gauss-Newton B, closed-form constants | 4 | 1.70e-04 | 2.04e-04 | 2.93e-04 | 0.00449 | 0.00747 | 0.00633 | 3.57e-04 | 0/8064 | 0/384 | 5.57 | 32 |
| family model: shared g_θ, Gauss-Newton B, closed-form constants | 16 | 1.28e-04 | 1.86e-04 | 2.65e-04 | 0.00455 | 0.00748 | 0.00618 | 2.54e-04 | 0/8064 | 0/384 | 6.6 | 32 |

### Excess free energy, all test systems with a chart decoder

Virial coefficients against the true χ1 (B_X,Xp) and χ2 (B_Xp,E) over the systems: Pearson r, RMSE and the slope of the regression of the predicted on the true value (1 = recovered at full size).  Excess potential of X and Xp on the reference states of the training-condition test set, pooled over systems: slope of learned on true, Pearson r, RMSE relative to the spread of the true.

| model | context | χ1 r | χ1 RMSE | χ1 slope | χ2 r | χ2 RMSE | χ2 slope | excess slope | excess r | excess RMSE / std | systems |
|---|---|---|---|---|---|---|---|---|---|---|---|

### Excess free energy on the 8 test systems of the single-system fits

Virial coefficients against the true χ1 (B_X,Xp) and χ2 (B_Xp,E) over the systems: Pearson r, RMSE and the slope of the regression of the predicted on the true value (1 = recovered at full size).  Excess potential of X and Xp on the reference states of the training-condition test set, pooled over systems: slope of learned on true, Pearson r, RMSE relative to the spread of the true.

| model | context | χ1 r | χ1 RMSE | χ1 slope | χ2 r | χ2 RMSE | χ2 slope | excess slope | excess r | excess RMSE / std | systems |
|---|---|---|---|---|---|---|---|---|---|---|---|
| family model: shared g_θ, Gauss-Newton B, closed-form constants | short | – | – | – | – | – | – | 1 | 1 | 0.0246 | 8 |
| family model: shared g_θ, Gauss-Newton B, closed-form constants | 1 | – | – | – | – | – | – | 1 | 1 | 0.0142 | 8 |
| family model: shared g_θ, Gauss-Newton B, closed-form constants | 4 | – | – | – | – | – | – | 1 | 1 | 0.00762 | 8 |
| family model: shared g_θ, Gauss-Newton B, closed-form constants | 16 | – | – | – | – | – | – | 1 | 1 | 0.00603 | 8 |
| oracle (true B and true mobility law) | short | – | – | – | – | – | – | 1 | 1 | 0 | 8 |
| oracle (true B and true mobility law) | 1 | – | – | – | – | – | – | 1 | 1 | 0 | 8 |
| oracle (true B and true mobility law) | 4 | – | – | – | – | – | – | 1 | 1 | 0 | 8 |
| oracle (true B and true mobility law) | 16 | – | – | – | – | – | – | 1 | 1 | 0 | 8 |
| single-system chart | short | – | – | – | – | – | – | 1.08 | 0.964 | 0.443 | 4 |
| single-system chart | 1 | – | – | – | – | – | – | 1.03 | 0.988 | 0.341 | 6 |
| single-system chart | 4 | – | – | – | – | – | – | 1 | 0.996 | 0.229 | 6 |
| single-system chart | 16 | – | – | – | – | – | – | 1.01 | 0.996 | 0.114 | 4 |
| single-system chart-virial | short | – | – | – | – | – | – | 0.919 | 0.968 | 0.481 | 8 |
| single-system chart-virial | 1 | – | – | – | – | – | – | 0.966 | 0.947 | 0.439 | 8 |
| single-system chart-virial | 4 | – | – | – | – | – | – | 0.985 | 0.983 | 0.284 | 8 |
| single-system chart-virial | 16 | – | – | – | – | – | – | 1 | 0.99 | 0.169 | 8 |
| single-system virial, Gauss-Newton on the derivative residual (no training) | short | – | – | – | – | – | – | 0.654 | 0.347 | 4.03 | 8 |
| single-system virial, Gauss-Newton on the derivative residual (no training) | 1 | – | – | – | – | – | – | 0.805 | 0.691 | 0.914 | 8 |
| single-system virial, Gauss-Newton on the derivative residual (no training) | 4 | – | – | – | – | – | – | 0.817 | 0.916 | 1.34 | 8 |
| single-system virial, Gauss-Newton on the derivative residual (no training) | 16 | – | – | – | – | – | – | 0.774 | 0.898 | 1.23 | 8 |

### Wall time per new system on an otherwise idle GPU (test system 0)

The wall times in the tables above were measured while up to twelve jobs shared the GPU.  Here one process ran alone.

| model | context | inference (s) | 50 refinement steps (s) | fit from scratch (s) |
|---|---|---|---|---|
| family_g | short | 0.116 | – | – |
| family_g | 1 | 0.131 | – | – |
| family_g | 4 | 0.161 | – | – |
| family_g | 16 | 0.342 | – | – |
| oracle | short | – | – | 0.0144 |
| virial-gauss-newton | short | – | – | 0.13 |
| chart-virial | short | – | – | 54.2 |
| chart | short | – | – | 84.3 |
| crnn_mass_action | short | – | – | 102 |

### Virial coefficients, all test systems

Every coefficient B_ij of the virial form against the true one, over the systems: Pearson r / RMSE / slope of the regression of the predicted on the true value / its intercept; pooled over all pairs, then per pair.

| model | context | pooled | X–X | X–Xp | X–E | Xp–Xp | Xp–E | E–E | systems |
|---|---|---|---|---|---|---|---|---|---|
| family model: shared g_θ, Gauss-Newton B, closed-form constants | short | 0.997 / 0.0103 / 0.965 / -2.83e-04 | 0.988 / 0.00318 / 0.968 / 0.00171 | 0.999 / 0.00175 / 0.991 / 0.00106 | 0.997 / 0.00345 / 1.02 / -0.0019 | 1 / 0.00179 / 0.995 / 0.00168 | 1 / 7.86e-04 / 0.999 / 1.43e-04 | 0.999 / 0.0247 / 0.996 / -0.0235 | 32 |
| family model: shared g_θ, Gauss-Newton B, closed-form constants | 1 | 0.994 / 0.0129 / 0.962 / -1.95e-04 | 0.908 / 0.0093 / 1.01 / -0.00138 | 0.993 / 0.00401 / 0.99 / 0.00114 | 0.95 / 0.0135 / 1.03 / -0.00306 | 1 / 7.18e-04 / 0.998 / 5.00e-04 | 0.994 / 0.00567 / 0.986 / 7.59e-04 | 0.998 / 0.026 / 1 / -0.0255 | 32 |
| family model: shared g_θ, Gauss-Newton B, closed-form constants | 4 | 0.996 / 0.0107 / 0.961 / -1.11e-04 | 0.998 / 0.00227 / 1.01 / -0.00291 | 1 / 7.41e-04 / 0.998 / 8.03e-04 | 1 / 6.70e-04 / 0.995 / 3.99e-04 | 1 / 1.98e-04 / 0.999 / 1.72e-04 | 1 / 3.78e-04 / 1 / -1.50e-04 | 1 / 0.0261 / 1.01 / -0.0272 | 32 |
| family model: shared g_θ, Gauss-Newton B, closed-form constants | 16 | 0.996 / 0.0106 / 0.962 / -9.49e-05 | 0.999 / 0.00209 / 1.01 / -0.00251 | 1 / 7.08e-04 / 0.999 / 7.76e-04 | 1 / 4.49e-04 / 0.995 / 3.07e-04 | 1 / 2.04e-04 / 0.999 / 3.31e-04 | 1 / 3.21e-04 / 1 / -1.70e-04 | 1 / 0.0259 / 1 / -0.0265 | 32 |
| oracle (true B and true mobility law) | short | 1 / 0 / 1 / -5.87e-18 | 1 / 0 / 1 / -7.65e-18 | 1 / 0 / 1 / 2.19e-17 | 1 / 0 / 1 / -2.16e-18 | 1 / 0 / 1 / 5.25e-17 | 1 / 0 / 1 / -3.33e-18 | 1 / 0 / 1 / 1.22e-17 | 8 |
| oracle (true B and true mobility law) | 1 | 1 / 0 / 1 / -5.87e-18 | 1 / 0 / 1 / -7.65e-18 | 1 / 0 / 1 / 2.19e-17 | 1 / 0 / 1 / -2.16e-18 | 1 / 0 / 1 / 5.25e-17 | 1 / 0 / 1 / -3.33e-18 | 1 / 0 / 1 / 1.22e-17 | 8 |
| oracle (true B and true mobility law) | 4 | 1 / 0 / 1 / -5.87e-18 | 1 / 0 / 1 / -7.65e-18 | 1 / 0 / 1 / 2.19e-17 | 1 / 0 / 1 / -2.16e-18 | 1 / 0 / 1 / 5.25e-17 | 1 / 0 / 1 / -3.33e-18 | 1 / 0 / 1 / 1.22e-17 | 8 |
| oracle (true B and true mobility law) | 16 | 1 / 0 / 1 / -5.87e-18 | 1 / 0 / 1 / -7.65e-18 | 1 / 0 / 1 / 2.19e-17 | 1 / 0 / 1 / -2.16e-18 | 1 / 0 / 1 / 5.25e-17 | 1 / 0 / 1 / -3.33e-18 | 1 / 0 / 1 / 1.22e-17 | 8 |
| single-system chart-virial | short | 0.663 / 0.088 / 0.508 / 0.00762 | -0.222 / 0.0819 / -0.328 / 0.0232 | 0.368 / 0.032 / 0.385 / 0.0842 | 0.884 / 0.0271 / 1.09 / -0.0114 | 0.854 / 0.0613 / 0.627 / 0.0278 | 0.919 / 0.0283 / 0.95 / 0.0144 | 0.755 / 0.183 / 0.333 / -0.0266 | 8 |
| single-system chart-virial | 1 | 0.643 / 0.0889 / 0.557 / 0.00687 | -0.577 / 0.0827 / -0.565 / 0.0392 | 0.0924 / 0.0708 / 0.193 / 0.138 | 0.93 / 0.0329 / 1.39 / -0.0289 | 0.694 / 0.0654 / 0.521 / 0.0529 | 0.969 / 0.0177 / 0.885 / 0.00976 | 0.754 / 0.173 / 0.403 / -0.0326 | 8 |
| single-system chart-virial | 4 | 0.686 / 0.0803 / 0.571 / 0.0134 | -0.0799 / 0.0589 / -0.0334 / 0.0212 | 0.701 / 0.0474 / 1.15 / 0.0166 | 0.983 / 0.00968 / 0.865 / 0.00791 | 0.958 / 0.0338 / 0.714 / 0.035 | 0.986 / 0.01 / 0.948 / 0.00128 | 0.667 / 0.178 / 0.226 / 0.00452 | 8 |
| single-system chart-virial | 16 | 0.712 / 0.0769 / 0.597 / 0.0125 | 0.684 / 0.0513 / 0.449 / -0.00873 | 0.868 / 0.039 / 1.32 / -0.0073 | 0.987 / 0.00725 / 0.949 / 8.27e-04 | 0.949 / 0.0288 / 0.762 / 0.0304 | 0.992 / 0.00829 / 0.934 / 0.00222 | 0.453 / 0.174 / 0.184 / 0.0196 | 8 |
| single-system virial, Gauss-Newton on the derivative residual (no training) | short | 0.556 / 0.182 / 0.921 / -0.114 | 0.34 / 0.156 / 2.82 / -0.238 | -0.446 / 0.183 / -1.67 / 0.19 | 0.56 / 0.256 / 2.49 / -0.244 | 0.536 / 0.132 / 0.978 / -0.0964 | 0.698 / 0.0958 / 0.987 / -0.0742 | 0.00715 / 0.221 / 0.0164 / 0.0832 | 8 |
| single-system virial, Gauss-Newton on the derivative residual (no training) | 1 | 0.195 / 0.195 / 0.313 / -0.0211 | 0.243 / 0.231 / 1.19 / -0.235 | 0.538 / 0.0656 / 0.898 / 0.0662 | 0.368 / 0.0719 / 0.505 / 0.058 | 0.977 / 0.0477 / 1.18 / -0.0831 | 0.774 / 0.0564 / 0.755 / -0.0389 | 0.439 / 0.398 / 0.7 / -0.318 | 8 |
| single-system virial, Gauss-Newton on the derivative residual (no training) | 4 | 0.645 / 0.131 / 0.701 / -0.0646 | 0.557 / 0.135 / 0.943 / -0.129 | 0.802 / 0.042 / 1.62 / -0.098 | 0.604 / 0.0724 / 0.503 / -0.0425 | 0.895 / 0.0619 / 1.14 / -0.0827 | 0.819 / 0.0756 / 0.824 / -0.0656 | 0.889 / 0.26 / 1.1 / -0.281 | 8 |
| single-system virial, Gauss-Newton on the derivative residual (no training) | 16 | 0.639 / 0.133 / 0.697 / -0.0665 | 0.744 / 0.139 / 1.49 / -0.175 | 0.782 / 0.0477 / 1.62 / -0.105 | 0.531 / 0.0701 / 0.415 / -0.0347 | 0.866 / 0.0679 / 1.18 / -0.0943 | 0.824 / 0.0753 / 0.83 / -0.0656 | 0.946 / 0.263 / 1.24 / -0.316 | 8 |

### Projected derivative residual on the 16 held-out systems (median)

| coefficients | context | residual |
|---|---|---|
| oracle | 4 | 8.84e-12 |
| virial-gauss-newton | 4 | 0.00779 |
| oracle | short | 2.10e-12 |
| virial-gauss-newton | short | 0.0034 |
| functional run family_g (last logged held-out value) | 4 | 3.28e-06 |

### Gate on held-out systems (before any family training)

Median over 4 held-out systems of the median 10T error and of the entropy production error over the three test sets; virial coefficients pooled over the six pairs and the systems: Pearson r / RMSE / slope / intercept; median slope of the learned on the true mobility law (see the mobility table).

| model | context | 10T error | σ error | B r / RMSE / slope / intercept | mobility slope |
|---|---|---|---|---|---|
| single-system chart-virial | short | 0.0218 | 0.246 | 0.745 / 0.101 / 0.552 / 0.00177 | 0.842 |
| single-system chart-virial | 1 | 0.0284 | 0.209 | 0.663 / 0.112 / 0.53 / 0.00113 | 0.842 |
| single-system chart-virial | 4 | 0.0109 | 0.169 | 0.692 / 0.098 / 0.564 / 0.0183 | 0.876 |
| single-system chart-virial | 16 | 0.00854 | 0.132 | 0.711 / 0.0948 / 0.59 / 0.0168 | 0.887 |
| oracle (true B and true mobility law) | short | 1.45e-06 | 8.51e-06 | 1 / 0 / 1 / 3.25e-17 | 1 |
| oracle (true B and true mobility law) | 1 | 1.22e-06 | 2.47e-06 | 1 / 0 / 1 / 3.25e-17 | 1 |
| oracle (true B and true mobility law) | 4 | 1.23e-06 | 3.46e-06 | 1 / 0 / 1 / 3.25e-17 | 1 |
| oracle (true B and true mobility law) | 16 | 1.26e-06 | 2.96e-06 | 1 / 0 / 1 / 3.25e-17 | 1 |
| single-system virial, Gauss-Newton on the derivative residual (no training) | short | 0.0822 | 0.232 | 0.343 / 0.232 / 0.455 / -0.0878 | 5.93e-31 |
| single-system virial, Gauss-Newton on the derivative residual (no training) | 1 | 0.0389 | 0.234 | 0.355 / 0.215 / 0.55 / -0.05 | -7.32e-32 |
| single-system virial, Gauss-Newton on the derivative residual (no training) | 4 | 0.0222 | 0.193 | 0.712 / 0.133 / 0.725 / -0.0571 | 7.42e-31 |
| single-system virial, Gauss-Newton on the derivative residual (no training) | 16 | 0.0234 | 0.193 | 0.692 / 0.141 / 0.713 / -0.0636 | -2.56e-31 |

### Learned against true mobility law, test systems

log k of the model against the log of the true law m_h(c), on the reference states of the training-condition test set; per hyperedge class the mean over states and hyperedges is removed from both (the class constants absorb it).  Median over systems of: Pearson r, slope of learned on true, RMSE, and the spread of the true and the learned values.

| model | context | r | slope | RMSE | std true | std learned | systems |
|---|---|---|---|---|---|---|---|
| family model: shared g_θ, Gauss-Newton B, closed-form constants | short | 1 | 0.991 | 0.0067 | 0.221 | 0.22 | 32 |
| family model: shared g_θ, Gauss-Newton B, closed-form constants | 1 | 1 | 0.991 | 0.0067 | 0.221 | 0.22 | 32 |
| family model: shared g_θ, Gauss-Newton B, closed-form constants | 4 | 1 | 0.991 | 0.0067 | 0.221 | 0.22 | 32 |
| family model: shared g_θ, Gauss-Newton B, closed-form constants | 16 | 1 | 0.991 | 0.0067 | 0.221 | 0.22 | 32 |
| oracle (true B and true mobility law) | short | 1 | 1 | 2.24e-16 | 0.214 | 0.214 | 8 |
| oracle (true B and true mobility law) | 1 | 1 | 1 | 2.99e-16 | 0.214 | 0.214 | 8 |
| oracle (true B and true mobility law) | 4 | 1 | 1 | 2.71e-16 | 0.214 | 0.214 | 8 |
| oracle (true B and true mobility law) | 16 | 1 | 1 | 2.63e-16 | 0.214 | 0.214 | 8 |
| single-system chart | short | 0.976 | 0.912 | 0.0411 | 0.202 | 0.191 | 4 |
| single-system chart | 1 | 0.984 | 0.906 | 0.0348 | 0.214 | 0.198 | 6 |
| single-system chart | 4 | 0.992 | 0.964 | 0.0243 | 0.214 | 0.208 | 6 |
| single-system chart | 16 | 0.99 | 0.964 | 0.0262 | 0.202 | 0.197 | 4 |
| single-system chart-virial | short | 0.946 | 0.817 | 0.0759 | 0.214 | 0.193 | 8 |
| single-system chart-virial | 1 | 0.913 | 0.862 | 0.0927 | 0.214 | 0.216 | 8 |
| single-system chart-virial | 4 | 0.967 | 0.938 | 0.0564 | 0.214 | 0.202 | 8 |
| single-system chart-virial | 16 | 0.973 | 0.947 | 0.0468 | 0.214 | 0.203 | 8 |
| single-system virial, Gauss-Newton on the derivative residual (no training) | short | – | 2.47e-31 | 0.214 | 0.214 | 3.26e-16 | 8 |
| single-system virial, Gauss-Newton on the derivative residual (no training) | 1 | – | -2.87e-31 | 0.214 | 0.214 | 3.89e-16 | 8 |
| single-system virial, Gauss-Newton on the derivative residual (no training) | 4 | – | 8.59e-32 | 0.214 | 0.214 | 4.99e-16 | 8 |
| single-system virial, Gauss-Newton on the derivative residual (no training) | 16 | – | -1.46e-33 | 0.214 | 0.214 | 4.78e-16 | 8 |

