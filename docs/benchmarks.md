# Benchmarks under new conditions

One system is trained under its training conditions and evaluated under new ones without retraining.
This page holds the tables and animations of every benchmark.
The summary is in the [README](../README.md).

## The benchmarks

Each benchmark is one hypergraph with its conditions and its data, and the model and the fit are the same on all of them.
The truth differs in what it asks of the chart.

| Benchmark | Hypergraph | What the truth adds to one constant rate per class of steps | New conditions in the tests |
|---|---|---|---|
| Porous media | transport on a 16×16 mesh | a mobility from a hidden pore map, seen through 12 descriptors | temperature, drive, low-porosity media, finer grid, point cloud |
| Porous media with crowding | the same | a mobility that also falls with the local density | the same |
| Non-ideal Schlögl model | $A+2X\rightleftharpoons3X$, $X\rightleftharpoons B$, diffusing $X$ | an excess free energy of $X$ | higher concentrations, larger grid |
| Non-ideal Schlögl model, strong crowding | the same | the same excess free energy over a wider range | higher chemostat levels, larger grid |
| Phosphorylation cycle | $X+E+\mathrm{ATP}\rightleftharpoons X_p+E+\mathrm{ADP}$, $X_p\rightleftharpoons X$, diffusion in a potential | nothing | drive, potential, larger grid |
| Phosphorylation cycle on heterogeneous media | the same | mobilities from a hidden medium, seen through 3 descriptors | the same, on unseen media |
| Phosphorylation cycle with interactions | the same | a cross-species excess free energy | drive, potential, higher concentrations, larger grid |
| Phosphorylation cycle with a saturating rate | the same | a mobility that falls with the local density | drive, potential, higher concentrations, larger grid |
| Crowded MAPK cascade | 22 species, 20 reactions | reaction mobilities that fall with the local density | ATP level, initial state |

The code is the same on all of them: `NeuralChart(hypergraph, chemostats=...)` and `chart.fit(trajectories)`.

## Results at a glance

Every model is trained once, with one seed, under the training conditions, and is then evaluated on every test set without retraining.
The error is the relative L2 error of the state at 10T (200 sampling steps), median over the test trajectories.
The hardest new condition is the test set on which the Neural Chart has its largest error.
The best baseline is the most accurate baseline in that column.
The Neural Chart trains for 500 rollout steps after variable projection, or for 4000 steps on the constants alone where the start check keeps the networks at zero. Every baseline trains for 4000 steps.

| Benchmark | training conditions: Neural Chart | best baseline | hardest new condition | Neural Chart | best baseline |
|---|---|---|---|---|---|
| Porous media | **0.030** | 0.031 (UDE closure) | drive ×8 | **0.183** | 0.649 (UDE closure) |
| Porous media with crowding | 0.035 | **0.029** (UDE closure) | drive ×8 | **0.228** | 0.759 (UDE closure) |
| Non-ideal Schlögl model | **6.7e-04** | 2.6e-03 (FNO) | a 3.5–4.0, b 2.0–3.5 | **0.011** | 0.033 (FNO) |
| Non-ideal Schlögl, strong crowding | **8.6e-04** | 0.015 (BSMS-GNN) | a 4.6–5.0, b 2.0–3.5 | **1.1e-03** | 7.0e-03 (BSMS-GNN) |
| Phosphorylation cycle | **2.9e-06** | 5.2e-03 (CRNN, condition features) | 16×16 grid | **3.0e-06** | 7.6e-03 (CRNN, condition features) |
| Phosphorylation, heterogeneous media | **0.015** | 0.029 (CRNN, condition features) | stronger, finer potential U | **0.021** | 0.049 (CRNN, condition features) |
| Phosphorylation, interactions | **4.4e-04** | 0.022 (UDE closure) | stronger, finer potential U | **0.019** | 0.149 (CRNN, condition features) |
| Phosphorylation, saturating rate | **9.9e-04** | 0.019 (FNO) | X and Xp at the start × 3 | **0.013** | 0.090 (UDE closure) |
| Crowded MAPK cascade | **3.0e-03** | 0.021 (CRNN, mass action) | phosphorylated initial states | 0.054 | **0.050** (CRNN, mass action) |

On every benchmark and every test set no sample of the Neural Chart has negative entropy production, and no concentration becomes negative.

The Neural Chart is the most accurate model on 40 of the 44 test sets. The sets where a baseline is more accurate are these.

| Benchmark | test set | Neural Chart | most accurate baseline |
|---|---|---|---|
| Porous media | 32×32 grid | 0.037 | 0.035 (UDE closure) |
| Porous media with crowding | training conditions | 0.035 | 0.029 (UDE closure) |
| Porous media with crowding | 32×32 grid | 0.041 | 0.031 (UDE closure) |
| Crowded MAPK cascade | phosphorylated initial states | 0.054 | 0.050 (CRNN, mass action) |

On porous media the three sets are under the training conditions, where the UDE closure, a free flux on the same graph with the same descriptors, trains for eight times as many steps.
On the crowded MAPK cascade the phosphorylated initial states are states that training never visited, and both models are at 0.05 there.
Under every changed temperature, drive, potential and chemostat level the Neural Chart is ahead.

The baselines are:
- the UDE closure, a free neural flux on the same graph
- CRNN with mass action, which is given the same graph and fits free forward and backward rate constants
- CRNN with the conditions as features
- BSMS-GNN, FNO, GENERIC-FNO, and HelmFluid on porous media only
- a PINN and CoDA on porous media only, each with data that the other models do not receive
- persistence, $u(t)=u(0)$

The physics tables count, for every model with its own edge flux, the steps whose flux runs against the true physical force, $J_hf_h<-10^{-6}(a_h+b_h)|f_h|$, and the samples with $\sigma<0$.
Models that return only a state update have N/A there.
Full tables, including training times, are in `results/<benchmark>/`.
In the animations negative values are magenta, and the panel title counts the negative cells.
Each benchmark also has a tracer animation.
Tracers move with the probability velocity $v=J/\rho$ of one diffusing species, computed from each model's own flux.
A tracer turns magenta in a cell with negative local entropy production, or in a cell touched by a step whose flux runs against the true force.

## Learned constitutive laws under new conditions

### Porous media

A density moves by diffusion and a divergence-free drive through random porous media.
The true mobility comes from an effective-medium rule on a 64×64 pore map that the models never see.
The models see 12 local porosity and connectivity descriptors per edge.
They are trained on 32 media at temperature 1 and drive amplitude 1 on a 16×16 grid.
The tests use 16 unseen media, other temperatures and drives, unseen low-porosity media (porosity 0.15–0.3, training 0.3–0.7), a 32×32 grid and a point cloud of 256 Voronoi cells.

| Drive ×8 on an unseen medium | Point cloud (training conditions) |
|---|---|
| ![porous media, drive x8](../assets/porous_media_drive_x8.gif) | ![porous media, point cloud](../assets/porous_media_point_cloud.gif) |

| Method | training conditions | temperature ×0.25 | temperature ×4 | drive ×4 | drive ×8 | unseen low-porosity media | 32×32 grid | point cloud | parameters |
|---|---|---|---|---|---|---|---|---|---|
| **Neural Chart** | **0.030** | **0.070** | **0.011** | **0.096** | **0.183** | **0.094** | 0.037 | **0.058** | 6,340 |
| UDE closure | 0.031 | 0.623 | 0.160 | 0.377 | 0.649 | 0.095 | **0.035** | 0.097 | 5,441 |
| BSMS-GNN | 0.699 | 0.812 | 1.716 | 1.539 | 2.482 | 1.064 | 0.688 | 0.730 | 1,724,417 |
| FNO | 0.422 | 0.796 | 1.083 | 1.093 | 1.432 | 0.788 | 0.427 | N/A | 303,873 |
| GENERIC-FNO | 2.136 | 1.246 | 2.353 | 1.713 | 1.456 | 1.825 | 1.184 | N/A | 1,002,388 |
| HelmFluid | 0.708 | 0.886 | 0.656 | 0.891 | 0.948 | 0.794 | N/A | N/A | 9,930,381 |
| Persistence (u(t) = u(0)) | 0.839 | 0.949 | 0.856 | 0.936 | 0.955 | 0.465 | 0.844 | 0.845 | 0 |

| Method | edges with flux against the true force | samples with σ < 0 | negative values |
|---|---|---|---|
| Neural Chart | 1.8e-03 | 0 | 0 |
| UDE closure | 0.800 | 0.916 | 0.129 |
| BSMS-GNN | N/A | N/A | 0.055 |
| FNO | N/A | N/A | 0.149 |
| GENERIC-FNO | N/A | N/A | 0.266 |
| HelmFluid | N/A | N/A | 0.011 |

Under the training conditions the UDE closure is close to the Neural Chart (0.031 against 0.030).
Under changed temperature and drive its error grows to 0.16 to 0.65, and the Neural Chart stays between 0.011 and 0.18.

**The learned law.** The descriptors are local, so the same functional applies to the point cloud without retraining.

![Learned and true mobility](../assets/medium_and_law.png)

**Flows.** The animations below follow one test trajectory in an unseen medium.
Tracer particles move with the probability velocity $v=J/\rho$ of each model's own edge flux, so only models with an edge flux appear.
A particle turns magenta in a cell where the local entropy production is negative or where an edge carries flux against the physical force.

![Tracers, drive x8](../assets/porous_media_track_drive_x8.gif)

![Local entropy production, drive x8](../assets/porous_media_entropy_drive_x8.gif)

The local entropy production of the same scene stays non-negative everywhere for the Neural Chart.

![Tracers, point cloud](../assets/porous_media_track_point_cloud.gif)

The last animation uses a random point cloud of 256 cells, with the parameters trained on the 16×16 grid.
More animations are in the [gallery](../results/porous_media/gallery/).

#### A PINN and CoDA with additional data

The PINN and CoDA baselines each receive data that the other models do not have.
The PINN receives trajectories on the test media at the training conditions (1 or 4 per medium).
CoDA trains on four additional conditions and adapts on trajectories recorded under the test condition (1, 4 or 16).
Neural Chart receives the numerical value of the new condition and the local descriptors of the new medium, with no trajectories beyond the original 32.

| Method | data beyond the 32 training trajectories | training conditions | temperature ×0.25 | temperature ×4 | drive ×4 | drive ×8 | unseen low-porosity media | 32×32 grid | trajectories with a negative density (of 64) | parameters |
|---|---|---|---|---|---|---|---|---|---|---|
| **Neural Chart** | none | **0.030** | **0.070** | **0.011** | **0.096** | **0.183** | **0.094** | **0.037** | 0 | 6,340 |
| PINN, 1 trajectory per test medium | 1 trajectory on every test medium, at the training conditions | 0.393 | 0.721 | 0.145 | 0.786 | 0.875 | 0.527 | not run | 33 | 54,017 per trajectory and 10,050 per medium |
| PINN, 4 trajectories per test medium | 4 trajectories on every test medium, at the training conditions | 0.374 | 0.738 | 0.126 | 0.758 | 0.874 | 0.532 | not run | 29 | 54,017 per trajectory and 10,050 per medium |
| CoDA, no adaptation | 128 training trajectories under four more conditions | 0.404 | 0.798 | 0.388 | 0.782 | 0.884 | 0.689 | 0.405 | 59 | 911,437 |
| CoDA, adapted on 1 trajectory | 128 training trajectories under four more conditions, 1 trajectory under the test condition | – | 0.765 | 0.211 | 0.868 | 0.998 | – | – | 64 | 911,437 |
| CoDA, adapted on 4 trajectories | 128 training trajectories under four more conditions, 4 trajectories under the test condition | – | 0.800 | 0.207 | 0.851 | 0.932 | – | – | 63 | 911,437 |
| CoDA, adapted on 16 trajectories | 128 training trajectories under four more conditions, 16 trajectories under the test condition | – | 0.795 | 0.226 | 0.853 | 0.932 | – | – | 63 | 911,437 |
| Persistence (u(t) = u(0)) | none | 0.839 | 0.949 | 0.856 | 0.936 | 0.955 | 0.465 | 0.844 | 0 | 0 |

A "–" means that the test set is at the training conditions, so there is no new condition to adapt to (the context is from (1, 1), and the numbers match the "no adaptation" row).
The PINN was not run on the 32×32 grid or the point cloud.
CoDA has an FNO backbone, which needs a grid, so it has no result on the point cloud.

**PINN.**
The equation of the porous-medium benchmark is known.
The unknown is the mobility field of each medium, so the PINN identifies the mobility of each test medium separately.
The identification jointly trains a density network per trajectory and a mobility network per medium, with a data term and the equation residual as the loss.
The identified mobility network is then frozen, and a forward PINN solves the prediction from the initial condition under the new temperature and drive.
The identification does not recover the mobility field.
With 4 trajectories per medium, the Pearson correlation between the identified and the true log mobility on the unseen media is 0.033 (median over the media) and 0.311 over all media together.
The relative L2 error of the identified mobility is 0.932 to 0.975 over both groups of media and both numbers of trajectories.
Feeding the identified mobility to the finite-volume solver gives errors close to those of the PINN itself (4 trajectories: training conditions 0.360, drive ×8 0.873, compared to 0.374 and 0.874 for the PINN), so the error comes from the identification step.
The finite-volume solver with the true mobility gives 0.031 under training conditions and 0.161 at eight times the drive.
The PINN produces negative density on 6 to 29 of 64 test trajectories depending on the test set (4 trajectories per medium).
The forward PINN's equation residual does not converge in later time windows: the median ratio of the residual norm to the norm of the time derivative is 0.42 to 1.63 in the windows up to $t=2$ and 1.45 to 5.80 in the last window, where the time derivative itself is small.

**CoDA.**
CoDA (Kirchmeyer et al. 2022) parametrizes the weights of each environment as a shared component plus a low-rank shift, with a 2-dimensional context vector per environment.
At test time the shared weights and the decoder are frozen and a new context is fitted on 1, 4 or 16 trajectories recorded under the test condition.
The backbone is the same FNO architecture as in the main table, trained with rollout loss on five conditions: (T, drive) = (1, 1), (0.5, 1), (2, 1), (1, 0.5), (1, 2).
The adaptation learning rate and step count (1e-3, 100 steps) were chosen on a held-out training environment (1, 2), where adaptation reduces the error from 0.265 to 0.183.
Adaptation helps at four times the temperature, where the error drops from 0.388 to 0.207 with 4 trajectories.
At eight times the drive it does not help: the error is 0.884 without adaptation and 0.932 after adaptation on 16 trajectories.
At four times the drive the error is 0.782 without adaptation and 0.851 to 0.868 after it.
At one quarter of the temperature it is 0.798 without adaptation and 0.765 to 0.800 after it.
Longer adaptation (1,000 steps at learning rate 1e-2) does not improve the results: drive ×8 gives 0.998 to 1.035.
During this longer adaptation the error on the adaptation trajectories themselves stays at 0.91 to 1.02 at drive ×8 and 0.77 to 0.86 at drive ×4, so the context space learned from the five training conditions does not cover these conditions.
An FNO trained on the same five conditions with temperature and drive as input features gives 0.394 under training conditions and 2.319 at eight times the drive.
Giving temperature and drive as input features to CoDA gives 2.595 to 3.127 at eight times the drive.
The regularization coefficients were set to those in the authors' code repository (λ_ξ = 1e-4, λ_Ω = 1e-6), because the values in Appendix F.2 of the paper (λ_ξ = 1e-3, λ_Ω = 2e-3) shrink every row of the low-rank matrix below 1e-5 and the model degenerates into a single shared FNO.

The full results are in `results/porous_media/few_shot.md`, `few_shot_pinn.md`, `few_shot_mobility.md` and `few_shot_coda.md`.
The experiments are reproduced by `benchmarks/porous_media/few_shot_pinn.py` and `few_shot_coda.py`, with extra training data generated by `extra_data.py`.

### Porous media with crowding

The same task with a crowded mobility $M(x)/(1+\bar\rho_e/2)$, where $\bar\rho_e$ is the mean density of the two cells of the edge.
The model is not given the crowding form.
Its network $g_\theta$ reads the local density.

| Drive ×8 on an unseen medium | Point cloud (training conditions) |
|---|---|
| ![porous media with crowding, drive x8](../assets/porous_media_crowding_drive_x8.gif) | ![porous media with crowding, point cloud](../assets/porous_media_crowding_point_cloud.gif) |

| Method | training conditions | temperature ×0.25 | temperature ×4 | drive ×4 | drive ×8 | unseen low-porosity media | 32×32 grid | point cloud | parameters |
|---|---|---|---|---|---|---|---|---|---|
| **Neural Chart** | 0.035 | **0.056** | **0.018** | **0.119** | **0.228** | **0.078** | 0.041 | **0.058** | 6,340 |
| UDE closure | **0.029** | 0.596 | 0.263 | 0.425 | 0.759 | 0.085 | **0.031** | 0.089 | 5,441 |
| BSMS-GNN | 0.560 | 0.917 | 0.640 | 1.293 | 1.433 | 1.019 | 0.681 | 0.703 | 1,724,417 |
| FNO | 0.440 | 0.790 | 1.084 | 1.308 | 2.356 | 0.738 | 0.447 | N/A | 303,873 |
| GENERIC-FNO | 1.256 | 1.033 | 1.442 | 1.227 | 1.180 | 1.227 | 0.930 | N/A | 1,002,388 |
| HelmFluid | 0.737 | 0.903 | 0.815 | 0.845 | 1.009 | 0.850 | N/A | N/A | 9,930,381 |
| Persistence (u(t) = u(0)) | 0.837 | 0.913 | 0.834 | 0.935 | 0.964 | 0.379 | 0.842 | 0.836 | 0 |

| Method | edges with flux against the true force | samples with σ < 0 | negative values |
|---|---|---|---|
| Neural Chart | 1.7e-03 | 0 | 0 |
| UDE closure | 0.819 | 0.908 | 0.089 |
| BSMS-GNN | N/A | N/A | 0.063 |
| FNO | N/A | N/A | 0.234 |
| GENERIC-FNO | N/A | N/A | 0.226 |
| HelmFluid | N/A | N/A | 0.055 |

Under the training conditions the UDE closure is more accurate (0.029 against 0.035), and on the 32×32 grid too.
Under changed temperature and drive the Neural Chart is 3.3 to 15 times more accurate than the best baseline of each column.

### Non-ideal Schlögl model

The Schlögl model $A+2X\rightleftharpoons3X$, $X\rightleftharpoons B$ on an 8×8 periodic grid, with mass action in the activity $y=x\gamma(x)$, $\ln\gamma(x)=\Phi x/(1-\Phi x)$, $\Phi=0.25$.
The Neural Chart learns the excess potential $\nabla G_\theta$, the mobility and the standard potentials.
The closed-form start assumes $G_\theta=0$, and the rollouts fit the rest.

![Non-ideal Schlögl model, a stripe of high concentration, a scene outside the test sets](../assets/schlogl_nonideal_stripe.gif)

| Method | training conditions | a 3.5–4.0, b 2.0–3.5 | 16×16 grid | parameters |
|---|---|---|---|---|
| **Neural Chart** | **6.7e-04** | **0.011** | **7.7e-04** | 5,702 |
| CRNN (mass action) | 0.060 | 0.726 | 0.062 | 6 |
| CRNN (condition features) | 0.026 | 0.340 | 0.035 | 4,674 |
| UDE closure | 0.046 | 0.645 | 0.046 | 4,737 |
| FNO | 2.6e-03 | 0.033 | 2.4e-03 | 172,545 |
| BSMS-GNN | 0.011 | 0.411 | 0.054 | 1,392,001 |
| GENERIC-FNO | 1.117 | 0.565 | 1.060 | 1,002,004 |
| Persistence (u(t) = u(0)) | 1.117 | 0.565 | 1.060 | 0 |

| Method | hyperedges with flux against the true force | samples with σ < 0 | negative values |
|---|---|---|---|
| Neural Chart | 6.7e-05 | 0 | 0 |
| CRNN (mass action) | 0.254 | 0 | 0 |
| CRNN (condition features) | 0.396 | 0.604 | 0 |
| UDE closure | 0.195 | 0.292 | 0 |
| FNO | N/A | N/A | 9.5e-05 |
| BSMS-GNN | N/A | N/A | 0 |
| GENERIC-FNO | N/A | N/A | 0 |

The Neural Chart is the most accurate model on all three test sets, and FNO is the closest baseline (2.6e-3, 0.033 and 2.4e-3 against 6.7e-4, 0.011 and 7.7e-4).
CRNN with mass action has the right graph but no excess free energy, and it reaches 0.73 at the higher concentrations.
The learned activity coefficient has an RMSE of 8.2e-3 over the training range and 0.032 over the extension to the higher concentrations, with a slope of 1.01 against the truth.
Without variable projection the same model reaches 0.077 under the training conditions and 1.5 at the higher concentrations ([How each part contributes](#how-each-part-contributes)).
The animations show a scene outside the test sets, a stripe of high concentration at $a=3$ and $b=2$ on a 16×16 grid, chosen from the reference data alone.

![Tracers, non-ideal Schlögl model, the same stripe](../assets/schlogl_nonideal_track_scene_stripe.gif)

The tracers follow the transport flux of $X$ at higher concentrations, ten times faster than the clock in every panel.

### Non-ideal Schlögl model with strong crowding

The same model with the chemostat $a$ over 1.5–4.5 in place of 2.85–3.10.
Concentrations reach 2.23 in training, where the true $\ln\gamma$ is 1.26.

![Non-ideal Schlögl model with strong crowding, the same stripe](../assets/schlogl_nonideal_strong_stripe.gif)

| Method | training conditions | a 4.6–5.0, b 2.0–3.5 | 16×16 grid | parameters |
|---|---|---|---|---|
| **Neural Chart** | **8.6e-04** | **1.1e-03** | **4.7e-04** | 5,702 |
| CRNN (mass action) | 0.325 | 2.210 | 0.284 | 6 |
| CRNN (condition features) | 0.039 | 0.098 | 0.031 | 4,674 |
| UDE closure | 0.030 | 0.239 | 0.098 | 4,737 |
| FNO | 0.018 | 0.080 | 0.019 | 172,545 |
| BSMS-GNN | 0.015 | 7.0e-03 | 0.060 | 1,392,001 |
| GENERIC-FNO | 1.040 | 0.567 | 0.870 | 1,002,004 |
| Persistence (u(t) = u(0)) | 1.040 | 0.567 | 0.870 | 0 |

| Method | hyperedges with flux against the true force | samples with σ < 0 | negative values |
|---|---|---|---|
| Neural Chart | 1.8e-04 | 0 | 0 |
| CRNN (mass action) | 0.186 | 0.021 | 0 |
| CRNN (condition features) | 0.107 | 0.060 | 0 |
| UDE closure | 0.404 | 0.631 | 0 |
| FNO | N/A | N/A | 2.9e-04 |
| BSMS-GNN | N/A | N/A | 0 |
| GENERIC-FNO | N/A | N/A | 0 |

The Neural Chart is the most accurate model on all three test sets (8.6e-4, 1.1e-3 and 4.7e-4).
BSMS-GNN is the closest baseline at the highest chemostat levels (7.0e-3), and CRNN with mass action reaches 2.2 there.
The learned activity coefficient has an RMSE of 8.8e-3 over the training range and 3.7e-3 over the extension, with a slope of 0.99 against the truth.

![Tracers, non-ideal Schlögl model with strong crowding](../assets/schlogl_nonideal_strong_track_scene_stripe.gif)

### Driven phosphorylation cycle

A substrate $X$ is phosphorylated by an immobile enzyme, $X+E+\mathrm{ATP}\rightleftharpoons X_p+E+\mathrm{ADP}$, and dephosphorylated, $X_p\rightleftharpoons X$, on an 8×8 periodic grid.
$X$ and $X_p$ diffuse in a smooth potential $U$.
The free energy of ATP hydrolysis $\Delta G$ drives a net current around the cycle.
The test sets change the drive, the potential and the grid.
All three enter the Neural Chart only through the force.

![Phosphorylation cycle, strong drive](../assets/phosphorylation_cycle_strong_drive.gif)

The animation shows the phosphorylated fraction $X_p/(X+X_p)$.

| Method | training conditions (ΔG 1–3) | drive ΔG 3–4 | stronger, finer potential U | 16×16 grid | parameters |
|---|---|---|---|---|---|
| **Neural Chart** | **2.9e-06** | **2.6e-06** | **2.5e-06** | **3.0e-06** | 5,961 |
| CRNN (mass action) | 0.017 | 0.018 | 0.021 | 0.025 | 10 |
| CRNN (condition features) | 5.2e-03 | 0.045 | 0.011 | 7.6e-03 | 4,866 |
| UDE closure | 0.018 | 0.057 | 0.130 | 0.026 | 5,121 |
| FNO | 0.022 | 0.050 | 0.600 | 0.534 | 172,867 |
| BSMS-GNN | 0.180 | 0.189 | 0.449 | 0.350 | 1,392,515 |
| GENERIC-FNO | 1.049 | 0.967 | 1.034 | 0.904 | 1,005,172 |
| Persistence (u(t) = u(0)) | 0.836 | 0.909 | 0.917 | 0.795 | 0 |

| Method | hyperedges with flux against the true force | samples with σ < 0 | negative values |
|---|---|---|---|
| Neural Chart | 0 | 0 | 0 |
| CRNN (mass action) | 0.068 | 0 | 0 |
| CRNN (condition features) | 0.222 | 0 | 0 |
| UDE closure | 0.405 | 0 | 0.032 |
| FNO | N/A | N/A | 0.037 |
| BSMS-GNN | N/A | N/A | 0.191 |
| GENERIC-FNO | N/A | N/A | 0.109 |

The Neural Chart stays between 2.5e-6 and 3.0e-6 on every test set, including the stronger drive and the new potential, close to the integration floor of about 2e-6.
The start check keeps both networks at zero on this task, so only the constants train.
The best baseline, CRNN with condition features, is at 5.2e-3 under the training conditions and at 0.011 in the new potential.
CRNN with mass action has the right graph but one rate constant per class of steps, so it cannot represent the spatial potential, and it stays near 0.02.

![Tracers, phosphorylation cycle](../assets/phosphorylation_cycle_track_strong_drive.gif)

The tracers follow the transport flux of $X$ under the stronger drive, four times faster than the clock.

### Phosphorylation cycle on heterogeneous media

The same network on hidden periodic media.
The rate constant of every hyperedge is multiplied by a function of a hidden map $H(x)$ with 8 pixels per site, and this function does not read the conditions.
The models see 3 descriptors per hyperedge, and all tests use unseen media.

![Phosphorylation cycle on heterogeneous media, strong drive](../assets/phosphorylation_heterogeneous_strong_drive.gif)

| Method | training conditions (ΔG 1–3) | drive ΔG 3–4 | stronger, finer potential U | 16×16 grid | parameters |
|---|---|---|---|---|---|
| **Neural Chart** | **0.015** | **0.020** | **0.021** | **0.020** | 6,153 |
| CRNN (mass action) | 0.154 | 0.119 | 0.141 | 0.170 | 10 |
| CRNN (condition features) | 0.029 | 0.059 | 0.049 | 0.033 | 5,058 |
| UDE closure | 0.034 | 0.049 | 0.139 | 0.042 | 5,313 |
| FNO | 0.064 | 0.074 | 0.449 | 0.417 | 172,963 |
| BSMS-GNN | 0.983 | 0.753 | 0.963 | 5.009 | 1,392,899 |
| GENERIC-FNO | 0.942 | 1.002 | 0.967 | 0.864 | 1,005,316 |
| Persistence (u(t) = u(0)) | 0.840 | 0.888 | 0.930 | 0.858 | 0 |

| Method | hyperedges with flux against the true force | samples with σ < 0 | negative values |
|---|---|---|---|
| Neural Chart | 0.046 | 0 | 0 |
| CRNN (mass action) | 0.137 | 0 | 0 |
| CRNN (condition features) | 0.148 | 0 | 0 |
| UDE closure | 0.411 | 0.900 | 0.031 |
| FNO | N/A | N/A | 0.036 |
| BSMS-GNN | N/A | N/A | 0.199 |
| GENERIC-FNO | N/A | N/A | 0.097 |

The error of the Neural Chart stays at 0.015 to 0.021 across the unseen media, the drive, the potential and the grid, against 0.029 to 0.059 for the best baseline, CRNN with condition features.
Its $\log k$ has a Pearson r of 0.94 to 0.96 against the truth on unseen media.

![Tracers, phosphorylation cycle on heterogeneous media](../assets/phosphorylation_heterogeneous_track_strong_drive.gif)

### Phosphorylation cycle with interactions

The same network with a true excess free energy that couples species, $G=\chi_1c_Xc_{X_p}+\chi_2c_{X_p}c_E$ per site, with $\chi_1=-0.15$ and $\chi_2=0.15$.

![Phosphorylation cycle with interactions, higher concentrations](../assets/phosphorylation_interacting_high_concentration.gif)

| Method | training conditions (ΔG 1–3) | drive ΔG 3–4 | stronger, finer potential U | X and Xp at the start × 1.5 | 16×16 grid | parameters |
|---|---|---|---|---|---|---|
| **Neural Chart** | **4.4e-04** | **7.2e-04** | **0.019** | **1.9e-03** | **5.0e-04** | 5,961 |
| CRNN (mass action) | 0.062 | 0.086 | 0.172 | 0.098 | 0.072 | 10 |
| CRNN (condition features) | 0.048 | 0.067 | 0.149 | 0.080 | 0.050 | 4,866 |
| UDE closure | 0.022 | 0.054 | 0.230 | 0.049 | 0.023 | 5,121 |
| FNO | 0.029 | 0.052 | 0.668 | 0.233 | 0.572 | 172,867 |
| BSMS-GNN | 0.306 | 0.284 | 0.410 | 0.555 | 0.615 | 1,392,515 |
| GENERIC-FNO | 0.868 | 0.932 | 0.945 | 0.770 | 0.860 | 1,005,172 |
| Persistence (u(t) = u(0)) | 0.862 | 0.884 | 0.935 | 0.880 | 0.842 | 0 |

| Method | hyperedges with flux against the true force | samples with σ < 0 | negative values |
|---|---|---|---|
| Neural Chart | 3.7e-03 | 0 | 0 |
| CRNN (mass action) | 0.158 | 0 | 0 |
| CRNN (condition features) | 0.210 | 0 | 0 |
| UDE closure | 0.311 | 0.339 | 0.022 |
| FNO | N/A | N/A | 0.037 |
| BSMS-GNN | N/A | N/A | 0.104 |
| GENERIC-FNO | N/A | N/A | 0.099 |

The Neural Chart is 46 to 75 times more accurate than the best baseline under the training conditions, the drive and the grid (4.4e-4, 7.2e-4 and 5.0e-4 against 0.022, 0.054 and 0.023).
The stronger and finer potential is its hardest test set (0.019 against 0.149).
The learned $\log k$ has a Pearson r of 0.9999 against the truth.

![Tracers, phosphorylation cycle with interactions](../assets/phosphorylation_interacting_track_high_concentration.gif)

### Phosphorylation cycle with a saturating rate

The same network with the symmetric rate constant of the phosphorylation step multiplied by $1/(1+(c_X+c_{X_p}+c_E)/2)$.
This factor depends on the local state and does not read the conditions.

![Phosphorylation cycle with a saturating rate, higher concentrations](../assets/phosphorylation_saturating_high_concentration.gif)

| Method | training conditions (ΔG 1–3) | drive ΔG 3–4 | stronger, finer potential U | X and Xp at the start × 3 | 16×16 grid | parameters |
|---|---|---|---|---|---|---|
| **Neural Chart** | **9.9e-04** | **4.4e-03** | **5.6e-03** | **0.013** | **1.4e-03** | 5,961 |
| CRNN (mass action) | 0.046 | 0.037 | 0.146 | 0.215 | 0.054 | 10 |
| CRNN (condition features) | 0.028 | 0.052 | 0.093 | 0.210 | 0.043 | 4,866 |
| UDE closure | 0.020 | 0.053 | 0.110 | 0.090 | 0.028 | 5,121 |
| FNO | 0.019 | 0.049 | 0.580 | 0.381 | 0.509 | 172,867 |
| BSMS-GNN | 0.484 | 0.333 | 0.455 | 0.648 | 0.311 | 1,392,515 |
| GENERIC-FNO | 0.712 | 0.808 | 0.876 | 0.590 | 0.799 | 1,005,172 |
| Persistence (u(t) = u(0)) | 0.767 | 0.877 | 0.857 | 0.760 | 0.763 | 0 |

| Method | hyperedges with flux against the true force | samples with σ < 0 | negative values |
|---|---|---|---|
| Neural Chart | 6.9e-03 | 0 | 0 |
| CRNN (mass action) | 0.033 | 0 | 0 |
| CRNN (condition features) | 0.362 | 0 | 0 |
| UDE closure | 0.235 | 0 | 0.023 |
| FNO | N/A | N/A | 0.014 |
| BSMS-GNN | N/A | N/A | 0.239 |
| GENERIC-FNO | N/A | N/A | 0.068 |

The Neural Chart is the most accurate model on all five test sets (9.9e-4 to 0.013, against 0.019 to 0.090 for the best baseline of each column).
The learned $\log k$ has a Pearson r of 0.998 to 0.999 against the truth, including at three times the starting concentration.

![Tracers, phosphorylation cycle with a saturating rate](../assets/phosphorylation_saturating_track_high_concentration.gif)

### Crowded MAPK cascade

The Huang–Ferrell MAPK cascade with 22 species and 20 reactions (binding and catalysis of every enzymatic step) on a 4×4 grid.
ATP, ADP and $P_i$ are chemostatted, and the kinase MAPK diffuses.
The truth divides the mobility of every reaction at a site by $1+\rho/K$, where $\rho$ is the total concentration of the 22 species at that site and $K=1$.
The test sets change the ATP level and the initial state.

![Crowded MAPK cascade, low ATP](../assets/mapk_crowded_low_atp.gif)

The animation shows all 22 species at the 16 sites.

| Method | training conditions (ATP 0.5–2) | ATP 3–5 | ATP 0.15–0.3 | phosphorylated initial states | parameters |
|---|---|---|---|---|---|
| **Neural Chart** | **3.0e-03** | **8.6e-03** | **1.0e-03** | 0.054 | 9,039 |
| CRNN (mass action) | 0.021 | 0.014 | 6.3e-03 | **0.050** | 46 |
| CRNN (condition features) | 0.029 | 0.217 | 0.041 | 0.092 | 5,890 |
| UDE closure | 0.359 | 1.338 | 0.206 | 2.310 | 8,641 |
| FNO | 0.697 | 57.549 | 0.167 | 471338.086 | 61,206 |
| BSMS-GNN | 0.378 | 1.122 | 0.397 | 2.140 | 1,066,006 |
| GENERIC-FNO | 1.051 | 1.192 | 0.813 | 1.329 | 1,035,220 |
| Persistence (u(t) = u(0)) | 0.666 | 0.951 | 0.358 | 0.893 | 0 |

| Method | hyperedges with flux against the true force | samples with σ < 0 | negative values |
|---|---|---|---|
| Neural Chart | 6.8e-03 | 0 | 0 |
| CRNN (mass action) | 0.016 | 0 | 0 |
| CRNN (condition features) | 0.125 | 0 | 0 |
| UDE closure | 0.832 | 1.000 | 0.267 |
| FNO | N/A | N/A | 0.416 |
| BSMS-GNN | N/A | N/A | 0.313 |
| GENERIC-FNO | N/A | N/A | 0.308 |

The Neural Chart is more accurate than every baseline under the training conditions and at both new ATP levels (3.0e-3, 8.6e-3 and 1.0e-3 against 0.021, 0.014 and 6.3e-3 for CRNN with mass action).
From the phosphorylated initial states its error grows to 0.054, the same level as CRNN with mass action (0.050).
The material network reads the local densities of all 22 species, and the phosphorylated starts are states that training never visited.
Its $\log k$ has a Pearson r of 0.987 to 0.994 against the true crowded rate constants on the test states.
CRNN with mass action has the right graph but one constant per reaction, so it cannot follow the crowding, and its entropy production is off by 17 to 26 % where the Neural Chart is within 1 to 4 % under the training conditions and the new ATP levels.
Without $G_\theta$ the same model reaches 8.6e-3 under the training conditions and 0.094 from the phosphorylated starts (`results/mapk_crowded/ablations.md`).

![Tracers, crowded MAPK cascade](../assets/mapk_crowded_track_low_atp.gif)

The tracers follow phosphorylated MAPK ($K_p+K_{pp}$) at low ATP.

## Ideal reaction networks

The repository also holds two networks whose truth is mass action with constant rates: the MAPK cascade without crowding (`mapk_cascade`) and the Brusselator (`brusselator`), four reactions with diffusing $X$ and $Y$ on a 16×16 grid, with limit cycles and Turing patterns.
There the start check keeps both networks of the Neural Chart at zero, and CRNN with mass action has exactly the right model class.
On the MAPK cascade the Neural Chart is ahead of CRNN with mass action on three of the four test sets and within a factor of 1.4 on the fourth.
On the Brusselator CRNN with mass action is ahead on all six test sets, by a factor of 2.3 to 12, and both stay below 2e-3.
In the Neural Chart the forward and backward rates of a step are tied by the standard potentials, which the data of a nearly irreversible step leave weakly determined, and this makes its rollout training slower than that of free rate constants.
The tables are in `results/mapk_cascade/` and `results/brusselator/`.

## How each part contributes

Every variant is the Neural Chart with one change (`neuralchart/chart.py`, `VARIANTS`), on the non-ideal Schlögl model.
In the variant without the chart a message-passing network on the same hypergraph emits the forward and backward rate of every step from the state, the conditions and the descriptors, with the same mass-action factors and the same integrator (we call it Flux-GNN).
It has no split into driving and material coordinates, so none of the properties above apply to it.
The last column is the largest fraction, over the test sets, of hyperedges whose flux runs against the true force.

| Variant | training conditions | a 3.5–4.0, b 2.0–3.5 | 16×16 grid | hyperedges against the true force | parameters |
|---|---|---|---|---|---|
| **Neural Chart** | 6.7e-04 | 0.011 | 7.7e-04 | 6.7e-05 | 5,702 |
| Neural Chart, given standard potentials of the internal species | 7.9e-04 | 0.015 | 6.5e-04 | 1.7e-04 | 5,701 |
| Neural Chart, learned chemostat standard free energies | 1.7e-03 | 0.017 | 9.4e-04 | 3.0e-04 | 5,704 |
| Neural Chart, constant mobility per class | 0.111 | 1.187 | 0.042 | 0.255 | 1,157 |
| Neural Chart, no excess free energy | 0.012 | 0.018 | 4.3e-03 | 3.2e-03 | 4,549 |
| Neural Chart, no variable projection | 0.077 | 1.500 | 0.058 | 0.514 | 5,702 |
| Neural Chart, reversible (no drive) | 0.614 | 0.880 | 0.569 | 0.534 | 5,702 |
| No chart (Flux-GNN) | 1.8e-03 | 0.265 | 2.7e-03 | 0.517 | 150,850 |

Removing the drive, the material network or variable projection costs more than a factor of 100 under the training conditions.
Removing the excess free energy costs a factor of 18 there and leaves the error at 0.018 at the higher concentrations, where the true excess free energy is strongest.
Given standard potentials of the internal species change little, and learned chemostat values cost a factor of 2.5.
The variant without the chart is at 1.8e-3 under the training conditions and at 0.265 at the higher concentrations, with 52 % of its hyperedges against the true force.

## Composing manifolds

The statements are in [gluing.md](gluing.md).


Each module is fitted on its own data, and the composite is tested on data neither module saw.
The design was fixed before any result (`benchmarks/composition/__init__.py`).

**Reaction and transport.** A well-mixed phosphorylation cycle on one site is glued to transport of $X$ and $X_p$ in a potential on an 8×8 grid, which creates 63 new cycles.
The tests are the sets of the phosphorylation cycle.
Every species of the transport module is also in the reaction module, so no cross term exists to refine.

| Method | training conditions | stronger drive | stronger, finer potential U | 16×16 grid | affinity error |
|---|---|---|---|---|---|
| **Glued chart, no retraining** | 1.9e-06 | 1.6e-06 | 1.8e-06 | 2.1e-06 | 4.5e-16 |
| Chart fitted on composite data | 2.9e-06 | 2.6e-06 | 2.5e-06 | 3.0e-06 | 0 |

**Two cycles.** Two phosphorylation cycles share $X_p$ as the kinase input of the second and share ATP and ADP. This gluing creates no new cycle.
The tests are a coupled cascade under the training conditions, under a stronger drive, and from a start at 1.5 times the concentrations.

| Method | training conditions | stronger drive | start × 1.5 |
|---|---|---|---|
| **Glued chart, no retraining** | 1.1e-06 | 7.1e-07 | 1.1e-06 |
| Glued chart, refined on 8 | 4.0e-06 | 1.7e-06 | 6.3e-06 |
| Chart fitted on composite data | 8.3e-07 | 5.0e-07 | 7.4e-07 |

The affinity error is the mean absolute error of the affinity around the cycles under the training conditions.
For the Neural Chart it is zero by construction, because the internal potentials cancel around a cycle and the chemostat values are inputs.
With no composite data the glued chart is as accurate as a chart fitted from scratch on composite data, which needs those data: 1.9e-6 against 2.9e-6 on reaction and transport, and 1.1e-6 against 8.3e-7 on the two cycles.
The largest spurious affinity is zero to rounding, and the force changes by less than 1e-15.

**With cross terms.** Two further cases were fixed in advance to fail without refinement, and they do.
With a cross term in $G$ the glued chart reaches 6.0e-3 to 0.050, and with an inhibition of one step by a species of the other module it reaches 0.096 to 0.20.
Refinement on 8 coupled trajectories of 20 steps brings these errors to 2.4e-3 to 4.3e-3 and to 6.5e-3 to 0.020.
The tables are in [docs/gluing.md](gluing.md#appendix-cases-with-cross-terms).
