# Neural Chart

Structured dynamics models for reaction and transport networks learn two functions from trajectories: a potential (the free energy) and a positive rate coefficient (the mobility).
These two enter every observed rate as a product.
The trajectories of one system determine the product and leave the split between the two factors weakly constrained.
A model can then predict the trajectories well while its free energy, its mobility and the entropy production computed from them are wrong.
It also has to be trained again for every new system.

This library shares the mobility law across a family of systems with different free energies.
The shared law is learned once.
The coefficients of a new system then follow from a Gauss-Newton and closed-form least-squares solve on a short trajectory, in 0.12 seconds and with no training.
On held-out systems the prediction error is 5.2 to 17.6 times lower than that of the best model trained on one system alone, and the interaction coefficients are recovered at full size.

A common view holds that building physical structure into a dynamics model ties it to one class of systems.
The results here show the opposite.
The same code covers transport through porous media, reaction-diffusion, phosphorylation cycles and a MAPK cascade with 22 species and 20 reactions, and the learned laws transfer to new conditions, new geometries and new systems without retraining.

![The hypergraph fixes the thermodynamic manifold](assets/fig_manifold.svg)

**Contents**

- [The problem](#the-problem)
- [Two kinds of structure](#two-kinds-of-structure)
- [The idea](#the-idea)
- [Results at a glance](#results-at-a-glance)
- [The library](#the-library)
- [One law across a family of systems](#one-law-across-a-family-of-systems)
- [One law across media](#one-law-across-media)
- [One law across conditions](#one-law-across-conditions)
- [Composing manifolds](#composing-manifolds)
- [Related work](#related-work)
- [Scope and limits](#scope-and-limits)
- [Reproduce](#reproduce)
- [Repository layout](#repository-layout)
- [Licence](#licence)

## The problem

The flux of each step in a reaction or transport network is a product of two terms: a thermodynamic driving force (from the free energy) and a mobility (from the material).
Both are unknown and both depend on the state.

**The decomposition is not identifiable.**
The data of one system constrain the product of force and mobility.
A state-dependent mobility can absorb part of the free energy with almost no change in the trajectories.
On a benchmark family of reaction networks, a model fitted to one system with 16 trajectories recovers the interaction coefficients at a slope of 0.59 against the truth.

This coupling is known in the literature.
Zhao, Braatz and Bazant (2021) report that kinetics and thermodynamics are strongly coupled when the data come from a single reaction rate.
Huang et al. (2022) give an example in which the free energy and the dissipation potential cannot both be recovered from concentration and flux data.
Existing remedies require additional measurements.
Stat-PINNs (Huang et al. 2025) and Chen et al. (2026) use fluctuation data.
Zhao, Braatz and Bazant (2021) use data sets of the same system at different reaction rates and in both directions.
Hu, Ji and Li (2026) take the mobility as known.

**Each new system requires retraining.**
A model fitted to one system cannot transfer to another whose interaction strengths or rate constants differ.

**Accuracy hides the problem.**
The trajectory error can be small while the per-step fluxes and the entropy production, computed from the learned decomposition, are wrong.

## Two kinds of structure

A common view in machine learning is that the more physical structure a model carries, the less general it is.
This holds for one kind of structure and fails for another.

A dynamics model built around one system's equations encodes the physics of that system.
A model written for the Navier-Stokes equations does not transfer to a reaction network, and a model written for Michaelis-Menten kinetics does not transfer to a different enzyme mechanism.
When the system changes, the equations change and the model must be rebuilt.

The structure in this library is a *grammar*. It describes the form that rate laws on a network take.
Every system on a reaction or transport network is a set of steps on a hypergraph.
Each step has a driving force from the free energy and a mobility from the material, satisfying local detailed balance.
Two neural networks learn the excess free energy $G_\theta$ and the mobility law $g_\theta$, the parts the grammar leaves open.
Which system the model describes comes from the hypergraph, the conditions and the data.
The systems covered include transport, reactions and their combinations, on grids and on unstructured meshes.
Gradient-energy terms, long-range interactions and inertial effects are outside the grammar ([Scope and limits](#scope-and-limits)).

Every single-system benchmark here uses the same constructor and the same fit, `NeuralChart(hypergraph)` and `chart.fit(trajectories)`, with no task-specific model code. The benchmarks are simulated.
The tasks span three disciplines. They include driven transport through porous media (physics), non-ideal reaction-diffusion (chemistry) and the crowded MAPK signaling cascade with 22 species and 20 reactions (systems biology).
A model trained on a 16×16 grid transfers to a 32×32 grid and to a point cloud with no retraining.
On the point cloud the Neural Chart reaches an error of 0.058.
FNO, GENERIC-FNO and HelmFluid cannot run on the point cloud, and BSMS-GNN reaches 0.730.

A universal function approximator such as FNO or BSMS-GNN can in principle fit any mapping from input to output.
Its generality is in its capacity, with up to 1.7 million parameters across the benchmarks.
Nothing in such a model says which part of the mapping stays fixed when the conditions change, so outside the training range it has nothing to rely on.

The generality of the Neural Chart is in its coordinate system.
The conditions enter the driving coordinate through known formulas, and the medium enters through local descriptors.
The two learned laws read the local state and these descriptors, and they read neither the conditions nor the global geometry.
When the conditions move outside the training range, their effect goes through the known formulas and the learned laws stay as they are.
The networks also have less to learn. Both start at zero, which is ideal mass action with one constant per class of steps, the constants come from a closed-form least-squares solve, and the networks learn the departure from the ideal case.
The Neural Chart has 5,702 to 9,039 parameters.
On the non-ideal Schlögl benchmark, a message-passing network on the same hypergraph without the coordinate decomposition reaches a new-condition error of 0.265 with 150,850 parameters.
The Neural Chart reaches 0.011 with 5,702 parameters, and 52% of the unstructured model's step fluxes run against the true force.
The full ablation tables are in [docs/benchmarks.md](docs/benchmarks.md#how-each-part-contributes).
The table shows the same contrast on transport through porous media.

| Model | training conditions | temperature ×4 | drive ×8 | trajectories with negative density (of 64) |
|---|---|---|---|---|
| Neural Chart | 0.030 | 0.011 | 0.183 | 0 |
| FNO | 0.422 | 1.083 | 1.432 | 64 |
| BSMS-GNN | 0.699 | 1.716 | 2.482 | 61 |
| GENERIC-FNO | 2.136 | 2.353 | 1.456 | 64 |
| Persistence | 0.839 | 0.856 | 0.955 | 0 |

With the drive scaled by 8, FNO and BSMS-GNN exceed the persistence baseline.
On the MAPK cascade at ATP levels above the training range (3 to 5), the Neural Chart reaches 8.6e-3, FNO reaches 57.5 and BSMS-GNN reaches 1.12.
The Neural Chart produces no negative concentration and no negative entropy production sample on any benchmark.

The two animations show the same model on transport through porous media, each next to the reference and the baselines.
On the left the drive is eight times the training drive on a medium not seen in training. On the right the mesh is replaced by a point cloud.
Negative values are magenta, and the panel title counts the negative cells.

| Drive ×8 on an unseen medium | Point cloud (training conditions) |
|---|---|
| ![porous media, drive x8](assets/porous_media_drive_x8.gif) | ![porous media, point cloud](assets/porous_media_point_cloud.gif) |

Tracers that move with each model's own flux show where a model breaks the second law.
A tracer turns magenta in a cell where the local entropy production is negative or where a step carries flux against the true force.

![Tracers, drive x8](assets/porous_media_track_drive_x8.gif)

The structure generalizes across systems, across geometries and across conditions.

## The idea

### The thermodynamic manifold

A fixed hypergraph (species, steps and their stoichiometry) determines a manifold of rate laws satisfying local detailed balance.
A *hypergraph* is a reaction and transport network: each step converts a set of reactant species to a set of product species, weighted by stoichiometric coefficients.
Ordinary diffusion on a mesh is a special case where each step moves one molecule between two cells.

Each step $h$ on the manifold has two coordinates.
The driving coordinate $f_h$ is the thermodynamic force, set by the free energy and the external drive.
The material coordinate $k_h$ is the mobility, set by the material and its local state.
The flux of a step is

$$J_h = k_h \, \varepsilon_h \, \Psi(f_h),$$

where $\varepsilon_h$ is a known mass-action scaling factor and $\Psi(f) = 2\sinh(f/2)$.
Two functions are learned: the excess free energy $G_\theta(c)$ and the mobility law $g_\theta$.
Neither reads the external conditions (temperature, potential, drive, chemostat levels).
Changes of the conditions enter through known formulas only, so the model extrapolates without retraining.

The entropy production of each step is non-negative with respect to the model's own force, by construction.

### The blind direction

When both $G_\theta$ and $g_\theta$ read the local concentration, the data of one system determine one combination of the two.
Along the other direction the fit can move with almost no change in the trajectories.
More network capacity or more trajectories of the same system do not remove this direction. With 16 trajectories the recovered slope is still 0.59.

### Three levels of sharing

The library learns the parts that are shared and solves the parts that are specific to each system.

1. **Across conditions.** The free energy and the mobility stay fixed under a new drive, temperature or chemostat level. The conditions change only the known coordinates, so the model extrapolates to conditions outside the training range.

2. **Across media.** The laws read local descriptors of the medium. The mobility reads descriptors of each step, and the excess free energy reads descriptors of each site. A medium the model has not seen requires no retraining.

3. **Across systems.** A family of systems shares the mobility law. Each system has its own free energy with a small number of coefficients. The shared law is constrained by the entire family, breaking the coupling that one system cannot resolve. A new system provides a short trajectory, and its coefficients come from Gauss-Newton and closed-form non-negative least squares.

The two coordinates and what follows from keeping the laws fixed are worked out in [docs/chart.md](docs/chart.md). The model and the fit are in [docs/method.md](docs/method.md), and the statements and proofs are in [docs/theory.md](docs/theory.md).

## Results at a glance

The main result is on a family of 176 phosphorylation cycles with different interaction strengths and rate constants.
A *phosphorylation cycle* is a reaction network in which a kinase enzyme phosphorylates a substrate, with ATP hydrolysis as the thermodynamic drive.
Each system has its own six interaction coefficients and its own rate constants.
All systems follow one mobility law that falls with the local density, and the model is never given this law.
The model is trained once on the family.
A new system provides a short trajectory, and its coefficients are solved in 0.12 seconds.

| | One model per system | One shared mobility law |
|---|---|---|
| Time for a new system | 84 s of training | **0.12 s**, no training |
| Rollout error, 25 time steps of the new system | 7.7e-03 | **6.0e-04** |
| Rollout error, 16 trajectories of the new system | 8.5e-04 | **1.3e-04** |
| Interaction coefficients, slope against the truth (16 trajectories) | 0.59 | **1.00** |
| Entropy production error, 25 time steps | 0.16 | **8.9e-03** |

The left column is the Neural Chart trained on one system alone, with an MLP free energy in the error rows and with a virial free energy in the coefficient row.
This slope is computed over five of the six coefficients. The sixth recovers up to a family-wide constant ([details](#coefficient-recovery-and-the-learned-mobility-law)).

![Interaction coefficients of new systems, the learned mobility law and the rollout error on new systems](assets/fig_family.png)

Left: recovered against true interaction coefficients of test systems. A model fitted to one system with 16 trajectories (orange) misses them. With the shared law, 25 time steps of one trajectory are enough (blue). The open markers are the one coefficient that is fixed up to a family-wide constant.
Middle: the learned mobility law against the true one on test systems.
Right: rollout error on new systems against the amount of data from the new system.

## The library

The user provides a hypergraph, the conditions and the trajectories.

```python
from neuralchart import Hypergraph, Conditions, Trajectories, NeuralChart, ChartFamily

net = Hypergraph.from_strings(['A + X <-> 2 X', 'X <-> Y', 'Y <-> B'], chemostats=['A', 'B'])

# one system: fit under the training conditions, roll out under new ones
chart = NeuralChart(net, chemostats=[mu0_A, mu0_B])     # looked-up standard free energies
chart.fit(Trajectories(c, Conditions(chem_logc=log_ab), dt=dt))
chart.rollout(c0, Conditions(chem_logc=log_ab_new), nsteps=200)

# a family of systems: learn the shared mobility law once
family = ChartFamily(net, chemostats=[mu0_A, mu0_B])
family.fit(systems)                                     # a list of Trajectories, one per system
chart = family.infer(Trajectories(c_new, conditions, dt=dt))   # the NeuralChart of a new system, no training
chart.rollout(c0, conditions, nsteps=200)
chart.entropy_production(c, conditions)
```

| Input | What it is | Constructors |
|---|---|---|
| Hypergraph | the species and the steps | `Hypergraph.from_strings`, `from_stoichiometry`, `from_grid`, `from_mesh`, `from_points` |
| Conditions | temperature, potential, drive, chemostat levels, and the standard free energies of the chemostats | `Conditions` |
| Trajectories | the state over time, at one or more conditions | `Trajectories` |

Descriptors of the material are optional. `chart.fit` runs the closed-form start and the rollouts, with one set of numerical settings on every task.

A fitted chart reads out what the theory says the data determine.

| Readout | Method |
|---|---|
| prediction at a new condition | `chart.rollout` |
| flux, force and mobility of every step | `chart.flux`, `chart.force`, `chart.mobility` |
| excess potential | `chart.excess_potential` |
| entropy production and cycle affinity | `chart.entropy_production`, `chart.cycle_affinity` |
| larger systems | `compose(chart_a, chart_b, glue=...)`, `chart.refine` |

The cycle basis and the conservation laws come from the hypergraph, and `chart.save` and `NeuralChart.load` store the weights.
A worked example of about thirty lines is in [examples/driven_network.py](examples/driven_network.py).

Every benchmark uses these constructors and these fits.

## One law across a family of systems

### The task

A family of phosphorylation cycles on a 4$\times$4 spatial grid, with 176 training systems and 32 test systems.
The excess free energy of a system is a second-virial form $G=x^\top Bx/2$ over the three species X, Xp and E, with six interaction coefficients.
The coefficients of each system come from two hidden variables, a crowding fraction and an ionic strength, and each system also has its own four kinetic factors.
In the truth every rate is multiplied by a factor $1/(1+s/K)$ that falls with the total local density $s$. This law is the same in every system and is never given to the model.
The model shares one mobility network $g_\theta$ across the family. The interaction coefficients, the rate constants and the standard potentials are per-system.

Training is bilevel.
The inner loop solves each system's coefficients. Gauss-Newton determines the interaction strengths, and closed-form non-negative least-squares determines the rate constants and standard potentials.
The outer loop updates the shared mobility network by gradient descent.
There is no encoder and no task embedding.

This training mechanism descends from variable projection (Golub and Pereyra 2003) and closed-form meta-learning heads (Bertinetto et al. 2019, O'Connell et al. 2022, Blanke and Lelarge 2024).

### One system alone

A model of the same class, with a virial free energy and its own mobility network, is fitted to each system separately.
With 16 trajectories its rollout error is 2e-3 to 4e-3, and the recovered interaction coefficients have a combined slope of 0.59 against the truth.
The prediction is accurate and the split into free energy and mobility is wrong.

### Results

The family model is evaluated on test systems whose parameters were not seen in training.
A new system takes 0.12 seconds.
Training a model on the same data of that system alone takes 84 seconds.

The single-system models were fitted on 8 of the test systems.
On these, in all 12 cells (4 amounts of data $\times$ 3 test sets), the rollout error of the family model is 5.2 to 17.6 times lower than that of the best single-system model.
The best single-system model in every cell is the Neural Chart with an MLP free energy.
The error is the relative L2 error of the state after 10 training horizons (200 sampling steps), median over systems and test trajectories.

| Model | 25 time steps | 1 trajectory | 4 trajectories | 16 trajectories |
|---|---|---|---|---|
| **Shared mobility law** | **6.0e-04 / 5.2e-04 / 8.2e-04** | **3.1e-04 / 4.2e-04 / 5.2e-04** | **1.6e-04 / 2.0e-04 / 2.8e-04** | **1.3e-04 / 1.9e-04 / 2.6e-04** |
| One system alone, Neural Chart with an MLP free energy | 7.7e-03 / 7.9e-03 / 0.014 | 3.2e-03 / 4.1e-03 / 6.6e-03 | 1.3e-03 / 1.4e-03 / 3.7e-03 | 8.5e-04 / 1.0e-03 / 3.4e-03 |
| One system alone, Neural Chart with a virial free energy | 0.014 / 0.022 / 0.035 | 0.011 / 0.016 / 0.024 | 2.5e-03 / 5.4e-03 / 5.8e-03 | 2.2e-03 / 3.4e-03 / 3.8e-03 |
| One system alone, virial free energy and constant mobility | 0.077 / 0.068 / 0.162 | 0.025 / 0.025 / 0.057 | 0.023 / 0.024 / 0.059 | 0.026 / 0.021 / 0.062 |
| One system alone, CRNN with mass action | 0.175 / 0.184 / 0.179 | 0.131 / 0.138 / 0.134 | 0.116 / 0.107 / 0.108 | 0.112 / 0.112 / 0.115 |

The columns give the data from the new system. The three numbers in a cell are the three test sets: training conditions, stronger drive, stronger potential.
No sample of the family model has negative entropy production, and no concentration becomes negative.
The full tables are in [results/phosphorylation_family_mobility/](results/phosphorylation_family_mobility/results.md).

### Coefficient recovery and the learned mobility law

On the 32 test systems the family model recovers each of the six interaction coefficients at a slope between 0.97 and 1.02 from 25 time steps, and between 0.995 and 1.01 from 16 trajectories.
One coefficient, the E-E term, carries the same offset of about $-0.025$ in every system.
This is a remaining gauge freedom. A constant in the E-E coefficient and the shared mobility network can trade a uniform shift.
The offset lowers the combined slope over all six coefficients to 0.96. Over the other five it is 1.00.

A model fitted to one system with 16 trajectories reaches a combined slope of 0.59.

The learned mobility law has slope 0.991 against the true law.

The error of the entropy production is 2.0 to 18.0 times lower than that of the best single-system model.

### The boundary

When the mobility is constant within each system, the data of one system already determine its interaction coefficients.
On the same family with a constant mobility in the truth, the Gauss-Newton and closed-form solve applied to one system alone is the most accurate model in all 12 cells.
It uses one mobility constant per class of steps and takes 0.12 seconds.
Sharing across the family brings no accuracy gain there.

This boundary is informative.
The gain from sharing appears where one system cannot separate the free energy from the mobility, and it is absent where one system can.
A larger amount of data alone does not explain it.

### Limitations of the family task

- The ground truth is in the model class. The true mobility reads the same local input as $g_\theta$, and the true free energy is a virial form.
- Results are from one seed, one family and one form of the mobility law.
- One pair of interaction coefficients (E-E) recovers only up to a family-wide constant offset.
- The CRNN baseline was fitted on 4 of the test systems. The other single-system models were fitted on 8.

## One law across media

The laws read local descriptors of the medium, so a medium the model has not seen requires no retraining.
In [porous media](docs/benchmarks.md#porous-media) and in the [phosphorylation cycle on heterogeneous media](docs/benchmarks.md#phosphorylation-cycle-on-heterogeneous-media) a hidden medium sets the mobility of every step.
In the task below it sets the interactions.

A phosphorylation cycle on an 8$\times$8 grid lies in a hidden medium that sets the strength of two interactions site by site.
The model does not see the medium. It sees three descriptors per site and three per step.
It is trained on a set of media and evaluated on unseen media, under stronger drives, stronger potentials and on a 16$\times$16 grid.

| Model | training conditions | stronger drive | stronger, finer potential | 16×16 grid |
|---|---|---|---|---|
| **Neural Chart** | 5.6e-03 | 5.2e-03 | 0.073 | 0.034 |
| **Neural Chart, virial excess free energy** | **5.0e-03** | **3.6e-03** | **0.013** | **5.8e-03** |
| Neural Chart, excess free energy without site descriptors | 0.090 | 0.047 | 0.232 | 0.135 |
| Neural Chart, no excess free energy | 0.141 | 0.086 | 0.407 | 0.256 |
| CRNN (mass action) | 0.090 | 0.112 | 0.258 | 0.178 |
| CRNN (condition features) | 0.078 | 0.102 | 0.150 | 0.142 |
| UDE closure | 0.035 | 0.045 | 0.221 | 0.112 |
| FNO | 0.059 | 0.058 | 0.548 | 0.486 |

All four test sets are on media that were not seen in training.

The animation is the phosphorylation cycle on heterogeneous media, where the hidden medium sets the mobility of every step, under a stronger drive on an unseen medium.

![Phosphorylation cycle on heterogeneous media, strong drive](assets/phosphorylation_heterogeneous_strong_drive.gif)
The full tables are in [results/phosphorylation_medium_interacting/](results/phosphorylation_medium_interacting/main.md).

The virial coefficient field recovered on unseen media has Pearson $r$ of 0.999 and slope 0.99 to 1.01 against the ground truth.

The MLP excess free energy is less accurate than the virial form on test sets where concentrations exceed the training range.
On the strong-potential set the MLP error is 0.073 against 0.013 for the virial form.
On the 16$\times$16 grid the MLP error is 0.034 against 5.8e-3.
The virial form matches the true functional class on this task.

## One law across conditions

The free energy and the mobility do not read the external conditions.
A new drive, temperature, potential or chemostat level changes only the known coordinates of the manifold.

Each of 9 benchmarks trains one model under its training conditions and tests it under new ones without retraining.
The Neural Chart is the most accurate model on 40 of the 44 test sets.
On the other 4 a baseline is ahead by a small margin.
On porous media with crowding, under the training conditions and on a 32$\times$32 grid, the UDE closure reaches 0.029 and 0.031 against 0.035 and 0.041.
On porous media without crowding on the 32$\times$32 grid it reaches 0.035 against 0.037.
On the crowded MAPK cascade from phosphorylated initial states, CRNN reaches 0.050 against 0.054.
Under every changed temperature, drive, potential and chemostat level the Neural Chart is ahead.
No sample of the Neural Chart has negative entropy production on any test set, and no concentration becomes negative.

The table gives the relative L2 error of the state after 10 training horizons, under the training conditions and on the test set where the Neural Chart has its largest error.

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

Three of the benchmarks under a new condition, each next to the reference and the baselines.

The non-ideal Schlögl model with a stripe of high concentration, a scene outside the test sets.

![Non-ideal Schlögl model, a stripe of high concentration, a scene outside the test sets](assets/schlogl_nonideal_stripe.gif)

The phosphorylation cycle with interactions at higher concentrations.

![Phosphorylation cycle with interactions, higher concentrations](assets/phosphorylation_interacting_high_concentration.gif)

The crowded MAPK cascade at a low ATP level.

![Crowded MAPK cascade, low ATP](assets/mapk_crowded_low_atp.gif)

The tables and animations of every benchmark, the tracer animations, the baselines and the ablations are in [docs/benchmarks.md](docs/benchmarks.md).

## Composing manifolds

Two modules that share species can be glued into the manifold of a larger system.
When no cross-module interaction exists, the glued chart gives the true rates with no retraining.
When a cross term is present, the chart refines only that term on composite data.
The theory states what the gluing needs and what it cannot know.
Statements and proofs are in [docs/gluing.md](docs/gluing.md), and the results are in [docs/benchmarks.md](docs/benchmarks.md#composing-manifolds).

## Related work

**The force-mobility coupling.**
Zhao, Braatz and Bazant (J. Comput. Phys. 2021) and Zhao et al. (Nature 2023) established the coupling of kinetics and thermodynamics in pattern-forming systems and in battery particles.
Huang et al. (VONNs, J. Mech. Phys. Solids 2022) learn a free energy and a dissipation potential with the second law built into the network, and discuss why the two cannot be recovered uniquely.
The rate form used here follows Bazant (Acc. Chem. Res. 2013).

**Resolving the coupling with additional observations.**
Stat-PINNs (Huang et al. 2025) use fluctuation covariances.
Chen et al. (arXiv 2610.01432, 2026) add anchors from fluctuation-dissipation relations and equilibrium structure factors.
This library shares the mobility law across systems, which needs only deterministic trajectories.

**Shared structure with per-task closed-form solve.**
Variable projection (Golub and Pereyra 2003) separates linear from nonlinear parameters.
Bertinetto et al. (ICLR 2019) introduced closed-form heads for few-shot learning.
Neural-Fly (O'Connell et al. 2022) trains shared basis functions with per-condition coefficients solved in a loop.
CAMEL (Blanke and Lelarge, ICLR 2024) recovers physical parameters up to a linear transform with closed-form least squares.
MetaPhysiCa (Mouli et al., ICLR 2024) uses bilevel optimization on derivative residuals.

**Cross-environment dynamics.**
LEADS (Yin et al. 2021), CoDA (Kirchmeyer et al. 2022) and GEPS (Koupaï et al., NeurIPS 2024) share structure across environments with per-environment adaptation by gradient steps.

**Thermodynamic structure.**
OnsagerNet (Yu, Tian, E and Li 2021), GFINNs (Zhang, Shin and Karniadakis 2022), the thermodynamics-informed networks of Hernández et al. (2021, 2022) and the bracket-based networks of Gruber, Lee and Trask (2023) build non-negative dissipation into the architecture.
OnsagerNet also shares one model across values of a driving parameter and extrapolates in it.
The Neural Chart assumes a known network and a known rate form. In return it reads out the flux, the force and the entropy production of every step.

**Composition.**
Baez and Pollard (2017) give a compositional framework for known reaction networks.
Neary and Topcu (2023) train port-Hamiltonian networks on subsystems and compose them, and Hernández et al. (2023) learn complex systems by parts.
In those models subsystems meet at ports. Here modules meet at shared species of a hypergraph.

**Reaction network learning.**
CRNN (Ji and Deng 2021) learns mass-action rate constants from trajectories.
Thermodynamically constrained versions (Kircher, Döppel and Votsmeier 2024, and Döppel, Bracconi and Maestri 2025) take the equilibrium constants from tabulated free energies.
Here the equilibrium constants follow from the learned standard potentials and the learned excess free energy.

## Scope and limits

The following are assumptions of the model. They are given and are not learned.

- **The hypergraph is given**, with the stoichiometry of every step. Local detailed balance holds on it. Learning which reactions exist is not part of this release.
- **Mass-action form** with an excess free energy and a mobility. The rate of each step is linear in its mobility.
- **Local excess free energy.** $G_\theta$ depends only on the local concentrations. Gradient energy terms (as in Cahn-Hilliard models) and long-range interactions are outside the scope.

The family results come from one seed, one family and one form of the mobility law.
The ground truth is in the model class.
The CRNN baseline on the family task was evaluated on 4 of the 32 test systems.

One pair of interaction coefficients (E-E) recovers only up to a family-wide constant.
This residual gauge freedom lets the constant and the shared mobility network trade a uniform shift.

The entropy production is non-negative with respect to the model's own force.
Whether the model's force equals the true force depends on whether the learned free energy is correct.

On the medium task, the MLP excess free energy loses accuracy when concentrations exceed the training range.

Of the 44 cross-condition test sets, the Neural Chart loses on 4.

## Reproduce

**Environment.** Python 3.10 or later, PyTorch 2.4 or later, NumPy and SciPy.
The reported runs used PyTorch 2.14 with CUDA 13.0.

```bash
pip install -e ".[bench]"
pytest                      # unit tests, under a minute on a CPU
pytest -m slow              # regression tests on the benchmark data (needs data/, see below)
```

**One command for every task and model.**

```bash
python -m neuralchart.run --task schlogl_nonideal --cmd generate                  # reference data
python -m neuralchart.run --task schlogl_nonideal --model chart                   # train and evaluate
python -m neuralchart.run --task schlogl_nonideal --model chart --cmd evaluate    # evaluate stored weights
python -m neuralchart.run --task schlogl_nonideal --cmd tables                    # results/<task>/
python -m neuralchart.run --task schlogl_nonideal --cmd gifs                      # assets/
```

**The family benchmarks.**

```bash
export NC_FAMILY_DATA=data/family NC_FAMILY_OUT=out/family
python -m benchmarks.families.run --family phosphorylation_mobility generate --n 4
python -m benchmarks.families.run --family phosphorylation_mobility train --decoder family_mobility --tag family --steps 20000 --budget_min 26
python -m benchmarks.families.run --family phosphorylation_mobility evaluate --tag family --contexts s 1 4 16
python -m benchmarks.families.run --family phosphorylation_mobility single --kind chart --context 16 --systems 0:8
python -m benchmarks.families.run --family phosphorylation_mobility tables --main family
```

The stored family is `checkpoints/phosphorylation_family_mobility/family.pt`, loaded with `ChartFamily.load`.

The data go to `data/<task>/`, or to `$NEURALCHART_DATA/<task>` when that variable is set.
The trained charts of every benchmark are in `checkpoints/`.

Tasks: `porous_media`, `porous_media_crowding`, `schlogl_nonideal`, `schlogl_nonideal_strong`, `phosphorylation_cycle`, `phosphorylation_heterogeneous`, `phosphorylation_interacting`, `phosphorylation_saturating`, `mapk_crowded`, `mapk_cascade`, `brusselator`, `compose_reaction_transport`, `compose_cycle_cycle`, `compose_thermo_cross`, `compose_kinetic_cross`.

Models: `chart` and its ablations (`chart-const-k`, `chart-no-excess`, `chart-zero-init`, `chart-no-projection`, `chart-reversible`, `chart-learned-chem-mu0`, `chart-given-mu0`, `flux_gnn`), and the baselines `ude`, `crnn_mass_action`, `crnn_features`, `fno`, `bsms`, `generic_fno`, `helmfluid` (porous media only) and `persistence`.
HelmFluid needs its upstream code (see [THIRD_PARTY.md](THIRD_PARTY.md)).

## Repository layout

```
neuralchart/            the library
  chart.py              NeuralChart: fit, rollout, readouts, save, load; ablations
  model.py              master equation: free energy, mobility, drive, rates
  graphs.py             hypergraphs of reaction and transport networks
  data.py               Conditions, Trajectories
  fit.py                closed-form start, variable projection and rollout training
  compose.py            composition of hypergraphs and of fitted charts
  family.py             ChartFamily: one mobility law shared by a family of systems
  functional.py         closed-form and Gauss-Newton solves per system, and an encoder variant of the family
  fast.py               fast integrator with error control (GPU and CPU)
  integrators.py        positive SSP-RK2
  diagnostics.py        local detailed balance rule, entropy production error
  run.py                one dispatch for every task and model
  baselines/            the ablation without the chart (Flux-GNN), CRNN, BSMS-GNN, GENERIC-FNO, HelmFluid wrapper
benchmarks/<family>/    data, test sets, evaluation, tables and animations of each benchmark family
examples/               a fit on a small driven network
results/<task>/         tables (markdown and csv)
checkpoints/<task>/     trained Neural Chart checkpoints
assets/                 figures and animations of this page
docs/                   the chart in detail, method and protocol, theory, gluing, benchmarks, information geometry appendix
tests/                  unit and regression tests
```

## Licence

MIT (see [LICENSE](LICENSE)). Third-party code and methods are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
