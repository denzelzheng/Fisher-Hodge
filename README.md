# Neural Chart

A model that learns dynamics from trajectories can predict accurately while the physical quantities it recovers are wrong, and it fails when driving conditions change. Both problems have one cause: the model learns *how the system is driven* and *what the material is* as one entangled mapping. Neural Chart factorizes each step's rate into three modules: the network topology, the thermodynamic driving force, and the mobility. Driving conditions enter through known formulas, and the neural networks learn only the material law. Each type of distribution shift acts on one module and leaves the others in distribution. The same code, with a few thousand parameters, covers porous-medium transport, non-ideal chemical reactions, and a signaling cascade with 22 species, generalizing to 8× stronger drive (error 0.183, best baseline 0.649), unseen discretizations, and new systems (0.12 s, no gradient steps). Interaction coefficients that a single system recovers at a slope of 0.59 reach 1.00 with the shared model, and every flux follows the thermodynamic force by construction.

![The hypergraph fixes the thermodynamic manifold](assets/fig_manifold.svg)

**Figure 1.** The hypergraph fixes the set of rate laws that satisfy local detailed balance. Each step has a driving coordinate $f$, given by the state and the conditions through known formulas, and a material coordinate $k$, which is learned and follows the same law under every condition. A new condition moves the system along the driving coordinate with the same learned parameters.

### The core equation

$$\dot c = S\,\mathrm{diag}\big(\varphi(c;\theta)\big)\,k$$

$S$ is the stoichiometric matrix of the hypergraph, which is given. $\varphi$ is set by the state and the conditions $\theta$ through known formulas. $k$ is the vector of learned mobilities. Read left to right, this is prediction: a new condition changes $\varphi$ by a known formula. Read right to left, this is identification: $\dot c$ is observed, $k$ is unknown, and each new condition adds rows to the design matrix. The prediction operator and the identification design matrix are the same matrix. Proposition 0.1 ([docs/theory.md](docs/theory.md)) gives the converse: if the learned part does not read the conditions, and if fitting on training conditions implies fitting on all conditions, then the fluxes must take this factorized form. In work on learning dynamics, out-of-distribution generalization and identifiability are usually studied separately. For a shift in conditions they are two readings of this equation.

**Contents**

- [Introduction](#introduction)
- [Related work](#related-work)
- [Background](#background)
- [Method](#method)
- [Results](#results)
- [Conclusion and limitations](#conclusion-and-limitations)
- [Reproduce](#reproduce)
- [Repository layout](#repository-layout)
- [Licence](#licence)

## Introduction

A neural network fitted to trajectories of one reaction or transport system predicts those trajectories accurately. The same model often fails when the driving conditions change: a different temperature, a stronger applied field, a shifted boundary concentration. At the same time, the physical quantities recoverable from the model, such as the free energy and the transport coefficients, do not match their true values. These two failures have one cause. The model learns *how the system is driven* and *what the material is* as one mapping. When the driving changes, the mapping is out of distribution. Because nothing separates the two, the data cannot determine them individually. In work on learning dynamics, the first failure is studied as out-of-distribution generalization and the second as identifiability, usually with different methods, baselines and metrics. We show that one change to the model addresses both.

Predicting outside the training range of the driving conditions, with no data from the new conditions, is difficult for models that learn dynamics. The difficulty depends on how the conditions enter the model.

**Neural operators and graph networks** (Li et al. 2021, Brandstetter et al. 2022, Pfaff et al. 2021) receive the conditions as input features, as the baselines in this repository do. Outside the training range, these inputs are out of distribution. On the porous-medium benchmark, FNO reaches 0.422 under training conditions and 1.432 at eight times the drive, above the persistence baseline of 0.955, with negative density on all 64 test trajectories (BSMS-GNN: 61 of 64). Models with equally low training error can diverge under distribution shift (D'Amour et al. 2020).

**Physics-informed methods** embed a specific system's equations into the architecture or the loss (Raissi, Perdikaris and Karniadakis 2019). A standard PINN is trained for one instance of the equation. A model written for the Navier-Stokes equations does not transfer to a reaction network, and one written for a Michaelis-Menten mechanism does not transfer to a different enzyme. On the porous-medium benchmark the equation is known and each medium's mobility field is not. A PINN identifies the mobility of each test medium separately from 4 trajectories at the training conditions, data the other models do not receive. The error is 0.374 under training conditions and 0.874 at eight times the drive. The identification does not recover the mobility (Pearson correlation between identified and true log mobility at most 0.311). The finite-volume solver with the true mobility gives 0.031 and 0.161.

**Cross-environment and meta-learning methods** (LEADS: Yin et al. 2021, CoDA: Kirchmeyer et al. 2022, GEPS: Koupaï et al. 2024, MetaPhysiCa: Mouli et al. 2024) share neural structure across training environments and adapt to a new environment using trajectories recorded under the new conditions. Neural Chart needs the numerical value of the condition (temperature, drive, chemostat level) and no trajectories: the force changes by a known formula. These methods can handle environments whose parameters are not known numerically, and Neural Chart cannot. For new systems in the family task, Neural Chart uses a short trajectory (25 time steps, 0.12 s, no gradient steps) for closed-form adaptation. On the porous-medium benchmark, CoDA trains on five conditions (Neural Chart uses one) and adapts on 1, 4 or 16 trajectories recorded under the test condition, data Neural Chart does not receive. Adaptation helps at four times the temperature, where the error drops from 0.388 to 0.207 with 4 trajectories. At eight times the drive the error is 0.884 without adaptation and 0.932 after adaptation on 16 trajectories.

**Structure-preserving networks** guarantee formal properties such as energy conservation or non-negative entropy production (OnsagerNet: Yu et al. 2021, GFINNs: Zhang, Shin and Karniadakis 2022, SymODEN: Zhong, Dey and Chakraborty 2020, Desai et al. 2021). What matters for condition extrapolation is how the conditions enter. SymODEN lets the control input enter through a learned input matrix, apart from the Hamiltonian. In OnsagerNet the potential and the dissipation do not depend on the Rayleigh number, the forcing is affine in it, and one model is tested on held-out values. The UDE closure baseline in this repository uses the same graph and conservation structure as Neural Chart, with a free neural flux that reads the conditions as input features. Their training errors match (0.031 and 0.030). At eight times the drive the UDE closure reaches 0.649 and Neural Chart 0.183.

**Neural Chart.** Local detailed balance gives the formulas by which every type of exchange with the environment (temperature, chemical potential, applied fields) enters the driving force. The networks read only local concentrations and local descriptors and never read the conditions. Extrapolation in the conditions becomes interpolation in the local state, as long as the new conditions do not push the system to states outside the training range. At four times the temperature the error is 0.011 (UDE closure: 0.160).

| Approach | How conditions enter | At a new condition | Porous medium: training → drive ×8 |
|---|---|---|---|
| Neural operators, graph networks | Input features of the network | Out-of-distribution input | FNO 0.422 → 1.432, BSMS-GNN 0.699 → 2.482 |
| Equations of one system (PINN) | Parameters of the written equation | A new medium or system needs its own identification | PINN 0.374 → 0.874 (4 trajectories per test medium) |
| Cross-environment, meta-learning | Context fitted to data from that environment | Needs trajectories under the new condition | CoDA 0.404 → 0.884, 0.932 after adaptation on 16 trajectories |
| Structure-preserving networks | Input features, or a designed channel (SymODEN, OnsagerNet) | Depends on the channel | GENERIC-FNO 2.136 → 1.456 |
| Free flux on the same graph (UDE closure) | Input features of the flux network (mass is conserved by construction) | Out-of-distribution input for the flux network | 0.031 → 0.649 |
| Neural Chart | The force, by the formulas of local detailed balance. The networks do not read them | Needs the value of the condition, no trajectories | 0.030 → 0.183 |

Persistence (predicts no change) has an error of 0.839 at training conditions and 0.955 at eight times the drive. GENERIC-FNO has an error of 2.136 under training conditions, above persistence. The PINN receives 4 trajectories per test medium at the training conditions, data the other models do not have. CoDA trains on four additional conditions and adapts on up to 16 trajectories recorded under the test condition. Protocols and ablations are in [docs/benchmarks.md](docs/benchmarks.md) and `results/porous_media/few_shot*.md`.

Two senses of generality are often conflated: the ability to represent any mapping (expressivity), and the ability to work under new conditions (out-of-distribution generalization). These can be in tension. A model that can represent any mapping has learned one that depends on everything it was trained on. Outside that range, nothing constrains it.

One kind of physical knowledge is the equations of a particular system. A model built for one system does not transfer to another. A different kind is the structure that every system in a class obeys. This kind does not specify any one system. It removes behaviors that no system in the class can have. For reaction and transport systems that exchange with equilibrated reservoirs, each step's rate splits into two parts under time reversal (Kaiser, Jack and Zimmer 2018, Maes 2020). One part is the driving force, set by the external conditions through known formulas. The other is the mobility, set by the material. We assume that the mobility does not read the conditions. Writing this factorization into the model does not restrict it to any particular system. It restricts the hypothesis class to physically admissible rate laws and ensures that a shift in conditions acts on the driving force and leaves the learned material law in distribution. The factorization routes everything that changes with the situation through known formulas and leaves the networks to learn only what does not change. A situation-independent quantity, once learned, works in every situation.

Among all possible vector fields on the state space, most are physically impossible: concentrations go negative, mass is not conserved, fluxes run against the thermodynamic force. A black-box model searches over this entire space. A message-passing network without the factorization has 52% of its step fluxes running against the true force under new conditions. The factorization removes these behaviors by construction and excludes no system of the class. The unknown shrinks from an operator on state, conditions and geometry to two local functions of the concentrations. Neural Chart has 5,702 to 9,039 parameters across the benchmarks. The baselines reach up to 1.7 million (BSMS-GNN) or 9.9 million (HelmFluid).

Neural Chart takes the hypergraph as input. The hypergraph specifies the steps and their stoichiometry. It does not give the rate laws. In many applications, the steps are known and the difficulty is in the rate laws under non-ideal conditions. Transport through porous media is defined on a mesh or pore network, and the difficulty is concentration-dependent diffusion in non-ideal mixtures (Krishna and Wesselingh 1997). Cell signaling pathways have curated stoichiometries in Reactome (Milacic et al. 2024) and BioModels (Malik-Sheriff et al. 2020), and rates measured in dilute solution change when macromolecules occupy 20 to 30 percent of the intracellular volume (Ellis 2001, Zhou, Rivas and Minton 2008). In a battery electrode the intercalation reaction and the transport mesh are known, and the non-ideal free energy and the reaction kinetics have to be learned (Bazant 2013, Zhao et al. 2023). Further examples are in [docs/chart.md](docs/chart.md#where-the-hypergraph-is-known). In exchange for the steps and the stoichiometry, the user gets extrapolation in the conditions, a model with a few thousand parameters, and non-negative concentrations, mass conservation and non-negative entropy production by construction. All benchmarks in this repository use simulated data, and none of these domains has been tested with experimental data. An incorrect hypergraph cannot be corrected by fitting, and the model does not discover reaction mechanisms from data.

The factorization also makes the learned components identifiable. When data include variation along one type of shift, they separate the module that shift acts on from the modules it does not. What the model can transfer to, and what the data can identify, follow from the same structure. In causal learning, invariance across environments supports both generalization and identification (Peters, Bühlmann and Meinshausen 2016, Schölkopf et al. 2021). Here the physics gives the factorization directly.

We evaluate Neural Chart on simulated benchmarks from three fields: transport through porous media, non-ideal reaction-diffusion (the Schlögl model), phosphorylation cycles with interactions and saturating kinetics, and a MAPK cascade with 22 species and 20 reactions. The same constructors and the same `fit` cover all of them. We study four types of distribution shift: conditions, discretization, system identity and composition. For the first three we measure both the prediction error and the recovery of physical quantities. The pattern is the same: the module that the shift does not touch carries over, and data that contain the shift identify the module that it does touch. When the factorization is removed, both generalization and physical consistency degrade together. On a family of 176 phosphorylation cycles, a new system is fitted in 0.12 seconds with no gradient steps, and the prediction error is 5.2 to 17.6 times lower than the best model trained on one system. The recovered interaction coefficients improve from a slope of 0.59 (one system) to 1.00 (shared mobility law). No sample of Neural Chart on any benchmark has a negative concentration or negative entropy production.

Our contributions are:

- A structure-preserving model for reaction and transport dynamics in which each type of distribution shift acts on one module. Out-of-distribution generalization and identifiability improve together across four types of shift: conditions, discretization, system identity, and composition. For the shift in conditions this is a theorem: the operator used for prediction is the design matrix of the identification.
- Evidence from nine benchmarks and ablations that the gains come from the factorization:
  - When the factorization is removed, a message-passing network with 26× more parameters has 24× larger error on unseen conditions, with 52% of fluxes opposite to the thermodynamic force.
  - When the mobility is constant and already identifiable from one system, sharing across systems brings no accuracy gain. The gain appears exactly where one system cannot separate force from mobility.
  - When a cross-module interaction exists, composition fails at that component. The same coupled data that enable transfer also identify the interaction.
  - No sample of Neural Chart on any benchmark has a negative concentration or negative entropy production.

## Related work

**Constitutive law inversion and the force-mobility coupling.** Zhao, Braatz and Bazant (J. Comput. Phys. 2021) established that kinetics and thermodynamics are strongly coupled when data come from a single reaction condition, and showed that multiple conditions with different directions of drive reduce the coupling. Zhao et al. (Nature 2023) share a free energy and an exchange current across 39 battery particles, with per-particle spatial factors solved by trust-region optimization. Huang et al. (VONNs, J. Mech. Phys. Solids 2022) learn a free energy and a dissipation potential with non-negative entropy production by construction, and give an example in which the two cannot both be recovered from concentration and flux data. Stat-PINNs (Huang et al. 2025) and Chen et al. (2026) resolve the coupling using fluctuation data. Hu, Ji and Li (2026) take the mobility as known. Neural Chart resolves the coupling without fluctuation data: it shares the mobility law across a family of systems with different free energies, so that the variation in free energy identifies both components from deterministic trajectories.

**Cross-environment dynamics learning and identifiability.** LEADS (Yin et al. 2021), CoDA (Kirchmeyer et al. 2022), and GEPS (Koupaï et al. 2024) share neural structure across environments and evaluate generalization to unseen ones. CAMEL (Blanke and Lelarge, ICLR 2024) learns shared features with per-task coefficients solved in closed form, and proves that the coefficients recover physical parameters up to a linear transform. MetaPhysiCa (Mouli et al., ICLR 2024) uses bilevel optimization on derivative residuals for test-time adaptation. Neural-Fly (O'Connell et al. 2022) trains shared basis functions with per-condition coefficients solved in a loop. The training mechanism of Neural Chart, variable projection with a closed-form inner solve (Golub and Pereyra 2003, Bertinetto et al. 2019), is shared with these methods. The difference is that the factorization here comes from thermodynamics and the per-system coefficients carry physical units (interaction strengths, rate constants, standard potentials) without post-hoc calibration. In causal representation learning, invariance across environments provides both out-of-distribution generalization and identifiability (Peters, Bühlmann and Meinshausen 2016, Schölkopf et al. 2021). In work on learning dynamics the two are usually separate objectives. Here the physics gives the factorization directly.

**Thermodynamic structure and composition.** OnsagerNet (Yu et al. 2021), GFINNs (Zhang, Shin and Karniadakis 2022), Hernández et al. (2021, 2022, 2023), and Gruber, Lee and Trask (2023) build non-negative entropy production into the architecture. OnsagerNet separates the potential and the dissipation matrix from the external forcing parameter, with the forcing entering affinely, and shares one model across held-out values of the Rayleigh number. Hamiltonian and port-Hamiltonian networks with input ports (SymODEN: Zhong, Dey and Chakraborty 2020, Desai et al., Phys. Rev. E 104, 034312, 2021) represent the external input through a port that is architecturally separated from the system's internal dynamics. Baez and Pollard (2017) give a compositional framework for known reaction networks. Neary and Topcu (2023) train port-Hamiltonian subsystems and compose them, and Hernández et al. (2023) learn complex systems by parts, with subsystems meeting at ports. In Neural Chart, modules meet at shared species of a hypergraph, and each module's rate law transfers without retraining when no cross-module interaction exists.

**Underspecification and independent mechanisms.** D'Amour et al. (2020) characterize underspecification: models with equally good training performance can have different mechanisms and diverge under distribution shift. This is the phenomenon we observe on the family benchmark, where single-system models predict accurately but recover interaction coefficients at a slope of only 0.59. Schölkopf et al. (2021) discuss independent mechanisms: a generating process consists of autonomous modules, and a distribution shift tends to change few of them. The thermodynamic factorization has this structure, with each type of shift acting on one of three modules. Here it comes from physics, namely time reversal and local detailed balance, and does not need to be discovered from data.

**Reaction network learning.** CRNN (Ji and Deng 2021) learns reaction pathways and mass-action rate constants from trajectory data, and is one of our baselines. Thermodynamically constrained versions (Kircher, Döppel and Votsmeier 2024, and Döppel, Bracconi and Maestri 2025) take the equilibrium constants from tabulated free energies. In Neural Chart the equilibrium constants follow from the learned standard potentials and the learned excess free energy, so the cycle conditions hold for the learned thermodynamics by the same local detailed balance structure that gives transfer across conditions.

## Background

We review the rate structure of reaction and transport networks, the decomposition of a rate under time reversal, and local detailed balance. These are established results of non-equilibrium thermodynamics, and this section fixes the notation of Method and Results.

**Rates on a hypergraph.** A reaction and transport network is a hypergraph: each step $h$ converts a set of reactant species to a set of product species, with stoichiometric coefficients collected in a matrix $S$. The state $c$ is the vector of concentrations. The rate of change is

$$\dot c = S\,J,$$

where $J_h$ is the net flux of step $h$. Ordinary diffusion on a mesh is a special case in which each step moves one molecule between two cells. A MAPK signaling cascade is another: each step is a phosphorylation or dephosphorylation reaction.

**Time-reversal decomposition.** Each step has a forward rate $a_h$ and a reverse rate $b_h$, with net flux $J_h = a_h - b_h$. Define the force $f_h = \log(a_h/b_h)$ and the activity $g_h = \sqrt{a_h\,b_h}$, so that $a_h = g_h\,e^{f_h/2}$ and $b_h = g_h\,e^{-f_h/2}$. Under time reversal, forward and reverse rates exchange: $f$ changes sign and $g$ does not. The force is the odd part of the rate under time reversal. The activity is the even part. This is a change of variables intrinsic to the rates (Kaiser, Jack and Zimmer 2018). The activity $g$ is the frenesy of Maes (2020). The flux

$$J_h = 2\,g_h\,\sinh(f_h/2)$$

is the kinetic relation of cosh-type gradient systems (Mielke, Peletier and Renger 2014). The rate form follows Bazant (Acc. Chem. Res. 2013).

**Local detailed balance.** Local detailed balance is a physical law: the ratio of forward and reverse rates of each step equals the entropy released to the environment by that step. All exchanges between the system and its environment (temperature, chemical potential levels, applied fields) enter through this ratio, that is, through the force $f_h$, by known formulas:

$$f_h = -\langle S_h,\,\mu(c;\theta)\rangle + A_h(\theta),$$

where $\mu$ is the chemical potential, given by the concentrations and the free energy, and $A_h(\theta)$ is the work that the environment does on step $h$, in units of the temperature. This half of the decomposition is a law and needs no learning: it describes *how the system is driven*. Local detailed balance says nothing about the activity $g_h$, which describes how fast a step runs in both directions. This is where *what the material is* enters, and where the model makes its one assumption (Method).

With the material fixed, a change of conditions is a known translation in the coordinates $(f,\log g)$: the conditions enter both coordinates by known formulas, and the learned part of $\log g$ does not move (IG2 of [docs/theory.md](docs/theory.md)). The name *chart* refers to this coordinate system. The *thermodynamic manifold* of a hypergraph is the set of all rate laws on it that satisfy local detailed balance.

## Method

Neural Chart parametrizes the thermodynamic manifold of a hypergraph (Figure 1). The flux of each step is a learned mobility times a factor fixed by the force. The force carries all dependence on the external conditions through known formulas. Two small neural networks learn the excess free energy $G_\theta(c)$, the departure of the free energy from the ideal dilute case, and the mobility law $g_\theta$. Neither reads the external conditions. The statements and proofs are in [docs/theory.md](docs/theory.md).

### The model

The model takes three inputs: a hypergraph, the external conditions and trajectories. It is not given the rate law. The hypergraph and the conditions are given, and the material law is learned.

The only assumption beyond local detailed balance is that the activity decomposes as $g_h = k_h\,\varepsilon_h$, where $\varepsilon_h$ is a known mass-action factor and $k_h$ is a material law that reads local concentrations and local descriptors but not the external conditions. This is the assumption that the material law is a property of the material, independent of how the system is driven. Real materials can violate it (for example when the mobility itself depends on temperature), and this is noted in the limitations.

The model learns two functions. The excess free energy $G_\theta(c)$ enters the chemical potential and thereby the force. The mobility law $g_\theta$ sets how fast each step proceeds in both directions. Both are represented by small neural networks. Both start at zero, which corresponds to ideal mass-action kinetics with one rate constant per class of steps. The rate constants come from a closed-form least-squares solve, and the networks learn the departure from the ideal case. Neural Chart has 5,702 to 9,039 parameters across the benchmarks, compared with up to 1.7 million for BSMS-GNN and 9.9 million for HelmFluid.

By construction, the model guarantees three properties for any parameter values, any state, and any conditions, including conditions it has never seen:

1. **Non-negative concentrations.** The SSP-RK2 integrator preserves positivity.
2. **Mass conservation.** The stoichiometric matrix $S$ encodes conservation laws, and the integrator respects them exactly.
3. **Non-negative entropy production.** $J_h\,f_h = 2g_h\sinh(f_h/2)\,f_h \ge 0$ (Theorem 0(iii)(a) of [docs/theory.md](docs/theory.md)). Every flux runs along the model's own force. Whether this force equals the true one depends on the learned free energy, and the results measure it against the true force.

Proposition 0.1 of [docs/theory.md](docs/theory.md) establishes that this factorization is forced by the requirement of cross-condition transfer: a model in which the learned part does not read conditions and fitting on training conditions implies fitting on all conditions must have fluxes of the form $\rho(\lambda)\,\varphi_h(c;\theta)$, which is exactly the form above.

### Each shift acts on one module

The factorization ensures that each type of distribution shift acts on one of the three modules and leaves the others unchanged.

| What changes | Which module is affected | What stays the same |
|---|---|---|
| Conditions (drive, temperature, potential, chemostat level) | The force $f$, by known formulas | The topology, the mobility law, the excess free energy |
| Discretization and medium (grid, mesh type, material descriptors) | The topology $S$ and the local descriptors | The mobility law, which reads local state |
| System identity (interaction strengths, rate constants) | The free-energy coefficients | The topology, the shared mobility law |
| Composition (modules sharing species) | The topology $S$ (the union of two hypergraphs) | Each module's mobility law and free energy |

Each row has two consequences. The module that does not change carries over to the new setting without retraining: this is out-of-distribution generalization. At the same time, data that include this type of variation add constraints that separate the affected module from the unaffected ones: this is identifiability.

Consider the first row (conditions). When the drive doubles, the force changes by a known amount. The mobility networks see the same local concentrations and return the same values. As long as the visited states stay in the training range, nothing in the learned part is out of distribution, and the model transfers.

Consider the third row (system identity). A new system has different interaction strengths, which are coefficients of the free energy, and different rate constants. The shared mobility law does not change. It carries over without retraining. At the same time, the variation in free-energy coefficients across systems separates the mobility from the free energy, because the mobility must explain all systems at once.

Now consider the first row again, read from the identifiability side. Without any variation in conditions, the data constrain only the product of the force and the mobility. The two can compensate each other along a direction that leaves the trajectories almost unchanged. This is underspecification (D'Amour et al. 2020): different internal mechanisms, same training loss. When a second condition is added, the force changes by a known vector and the mobility does not. The compensation no longer works. The added condition both enables transfer (the force changes are known) and resolves the ambiguity (the mobility must stay the same).

The same structure also says what is *not* underspecified. A direction in parameter space that the data cannot see and that no distribution shift will ever reach is a gauge freedom: it does not affect any prediction. The E-E interaction coefficient in the family task is an example. It is determined only up to a family-wide constant, because a constant offset in the coefficient can be absorbed by a uniform shift in the shared mobility network. Within the family this direction does not change the rates. Underspecification is a direction that the data cannot see and that some shift will reach. The distinction matters when reading the recovery of parameters.

### Transfer and identifiability from one equation

For the shift in conditions, the connection between generalization and identifiability is a theorem. The state equation is

$$\dot c = S\,\mathrm{diag}\big(\varphi(c;\theta)\big)\,k,$$

where $\varphi$ is determined by the state and conditions through known formulas, and $k$ is the vector of learned mobilities.

Read left to right, this is a prediction. Given $k$, a new condition $\theta'$ changes $\varphi$ by a known formula. The right-hand side gives the dynamics under the new conditions. The model and the truth differ by the same quantity at every condition (IG2(c) of [docs/theory.md](docs/theory.md)).

Read right to left, this is an identification. The left-hand side is observed, and $k$ is the unknown. Each condition adds rows to the design matrix $S\,\mathrm{diag}(\varphi(c;\theta))$. The mobility $k$ is determined when no nonzero $v$ satisfies $\mathrm{diag}(\varphi^i)v \in \ker S$ for all data points (Theorem 0(iii)(d)).

The operator used for prediction and the design matrix of the identification are the same matrix. Proposition 0.1 also establishes the converse: requiring transfer forces the factorized form, and in this form the learned parameters correspond to unique material constants.

For the other three types of shift, discretization, system identity and composition, we have measurements and no theorem (Q2 to Q4 below). The shift across systems (Q3) has the strongest evidence, because both sides are measured in one experiment. Composition (Q4) has the weakest: the systems are small and no separate recovery of parameters is measured.

### Fitting a single system

The fit has three stages, with the same settings on every task ([docs/method.md](docs/method.md)).

1. **Closed-form start.** With both networks at zero the rates are linear in one constant per class of steps, and fitting the change of the state over a sampling interval is a non-negative least-squares problem. It is convex and its optimum is global.
2. **Variable projection.** $G_\theta$ and $g_\theta$ are trained on the same derivative residual for 500 steps. At every step the class constants are solved again in closed form for the current networks, so only the two networks receive gradients.
3. **Rollouts.** All parameters are then trained on rollouts of 4 to 20 sampling steps for 500 steps.

Integration uses a positivity-preserving adaptive SSP-RK2 scheme. Networks and integration run in FP32, and the least-squares problems in float64.

### Fitting a family of systems

A family of systems shares one mobility network $g_\theta$. Each system has its own free energy with a few coefficients, the symmetric matrix of interaction coefficients, and its own rate constants and standard potentials. Training is bilevel. For a batch of systems, the inner solve finds the coefficients of each system given the current shared law: Gauss-Newton steps for the interaction coefficients and closed-form non-negative least squares for the rate constants and standard potentials. The loss of a system is the logarithm of its derivative residual at these coefficients, and its gradient reaches the shared network only. There is no encoder and no task embedding. This mechanism descends from variable projection (Golub and Pereyra 2003) and closed-form heads in meta-learning (Bertinetto et al. 2019, Blanke and Lelarge 2024).

At test time a new system provides a short trajectory, as little as 25 time steps of one trajectory. The same inner solve gives its coefficients in 0.12 seconds with no gradient steps. Training a model on the same data of that system alone takes 84 seconds.

### Using the library

```python
from neuralchart import Hypergraph, Conditions, Trajectories, NeuralChart, ChartFamily

net = Hypergraph.from_strings(['A + X <-> 2 X', 'X <-> Y', 'Y <-> B'], chemostats=['A', 'B'])

# one system: fit under training conditions, roll out under new ones
chart = NeuralChart(net, chemostats=[mu0_A, mu0_B])
chart.fit(Trajectories(c, Conditions(chem_logc=log_ab), dt=dt))
chart.rollout(c0, Conditions(chem_logc=log_ab_new), nsteps=200)

# a family: learn the shared mobility law once
family = ChartFamily(net, chemostats=[mu0_A, mu0_B])
family.fit(systems)
chart = family.infer(Trajectories(c_new, conditions, dt=dt))
chart.rollout(c0, conditions, nsteps=200)
chart.entropy_production(c, conditions)
```

The user provides a hypergraph (`from_strings`, `from_stoichiometry`, `from_grid`, `from_mesh`, `from_points`), the conditions and the trajectories. Descriptors of the medium are optional. A fitted chart reads out `rollout`, `flux`, `force`, `mobility`, `excess_potential`, `entropy_production` and `cycle_affinity` under any conditions. `compose` glues two charts at shared species, `chart.on` moves a chart to another grid or mesh, and `chart.refine` continues the fit on new data. A worked example is in [examples/driven_network.py](examples/driven_network.py). Every single-system benchmark on this page uses this constructor and this `fit`.

## Results

We evaluate Neural Chart on nine simulated benchmarks spanning three fields:

- **Transport.** Driven transport through porous media on a 16×16 mesh, with and without crowding.
- **Chemistry.** Non-ideal reaction-diffusion: the Schlögl model with an excess free energy, at two strengths of crowding.
- **Biology.** Phosphorylation cycles with interactions, with a saturating rate and on heterogeneous media, and a crowded MAPK signaling cascade with 22 species and 20 reactions.

All of them use the same constructor and the same `fit`. Each task changes only the hypergraph, the conditions and the data, and no task-specific model code is written. The baselines are FNO (61 thousand to 304 thousand parameters), BSMS-GNN (1.07 to 1.72 million), GENERIC-FNO (about 1 million), HelmFluid (9.9 million, porous media only), CRNN with mass action and with condition features, a UDE closure with a free neural flux on the same graph, and persistence, which predicts no change. Neural Chart has 5,702 to 9,039 parameters, because what it learns is two local functions.

We organize the results around five questions. The first four correspond to the four rows of the shift table in Method. The fifth asks whether the gains come from the factorization or from the architecture and data.

### Q1. Does the model generalize to unseen conditions?

**Question.** The two learned laws do not read the external conditions. A new drive, temperature, potential or chemostat level changes only the force, through known formulas. Does a model trained under one range of conditions hold outside it?

**Setup.** Each of the nine benchmarks trains one model under its training conditions and tests it on new conditions without retraining, 44 test sets in all. The error is the relative L2 error of the state after 10 training horizons (200 sampling steps), median over the test trajectories. One seed.

**Results.** Neural Chart is the most accurate model on 40 of the 44 test sets, and on every test set with a changed temperature, drive, potential or chemostat level. No sample has negative entropy production, and no concentration becomes negative. The table gives the error under the training conditions and on the test set where Neural Chart has its largest error.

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

A baseline is ahead on 4 test sets, by a small margin: porous media on a 32×32 grid (0.035 against 0.037), porous media with crowding under the training conditions and on a 32×32 grid (0.029 and 0.031 against 0.035 and 0.041), and the crowded MAPK cascade from phosphorylated initial states (0.050 against 0.054).

| Drive ×8 on an unseen medium | Point cloud (training conditions) |
|---|---|
| ![porous media, drive x8](assets/porous_media_drive_x8.gif) | ![porous media, point cloud](assets/porous_media_point_cloud.gif) |

Transport through porous media: the reference, Neural Chart and the baselines. Left: the drive is eight times the training drive, on a medium not seen in training. Right: the mesh is replaced by a point cloud. Negative values are magenta, and each panel title counts the negative cells.

![Tracers, drive x8](assets/porous_media_track_drive_x8.gif)

Tracers that move with each model's own flux, at eight times the training drive. A tracer turns magenta in a cell where the local entropy production is negative or where a step carries flux against the true force.

![Non-ideal Schlögl model, a stripe of high concentration, a scene outside the test sets](assets/schlogl_nonideal_stripe.gif)

The non-ideal Schlögl model started from a stripe of high concentration, a scene outside the test sets.

![Phosphorylation cycle with interactions, higher concentrations](assets/phosphorylation_interacting_high_concentration.gif)

The phosphorylation cycle with interactions at concentrations above the training range.

![Crowded MAPK cascade, low ATP](assets/mapk_crowded_low_atp.gif)

The crowded MAPK cascade at an ATP level below the training range.

**Interpretation.** The shift in conditions is absorbed by the known part of the model. The networks never read the conditions, so a drive eight times larger is not an out-of-distribution input for them: they are queried at local states, and the rest is the evaluation of a known formula. Extrapolation in the conditions becomes interpolation in the state.

The same data also constrain the split between force and mobility. Trajectories recorded under different conditions add equations for the same mobility, and new conditions shrink the set of decompositions that fit the data (Theorem 0(iii)(d) of [docs/theory.md](docs/theory.md)). The learned log mobility has a Pearson r of 0.9999 against the truth on the phosphorylation cycle with interactions, 0.998 to 0.999 with a saturating rate, and 0.94 to 0.96 on heterogeneous media.

**Qualification.** A new condition can drive the system to states that training did not visit. There the networks extrapolate and the error can grow. The numbers above hold for the tested ranges. The tables and animations of every benchmark are in [docs/benchmarks.md](docs/benchmarks.md).

### Q2. Does the model generalize to unseen discretizations and media?

**Question.** The learned laws are local: at each site and each step they read the local state and local descriptors of the medium, and the same weights are used everywhere. They do not depend on the grid. Does a fitted model hold on another discretization and in a medium it has not seen?

**Setup and results, discretization.** The porous-medium model is trained on a 16×16 mesh and moved to a 32×32 mesh and to a point cloud of 256 cells with `chart.on`, with the same weights and no retraining.

| Discretization | Neural Chart | UDE closure | FNO | BSMS-GNN | GENERIC-FNO | HelmFluid |
|---|---|---|---|---|---|---|
| 16×16 mesh (training) | **0.030** | 0.031 | 0.422 | 0.699 | 2.136 | 0.708 |
| 32×32 mesh | 0.037 | **0.035** | 0.427 | 0.688 | 1.184 | N/A |
| Point cloud | **0.058** | 0.097 | N/A | 0.730 | N/A | N/A |

Relative L2 error under the training conditions. N/A: the model cannot run on this discretization. The UDE closure uses the same graph and the same descriptors with a free neural flux, and it is slightly ahead on the finer mesh.

**Setup and results, media.** In the porous-medium and the heterogeneous phosphorylation benchmarks of Q1, a hidden medium sets the mobility of every step, and all their test sets use media not seen in training. In a further task the medium sets the free energy. A phosphorylation cycle on an 8×8 grid lies in a hidden medium that sets the strength of two interactions site by site. The model does not see the medium. It sees three descriptors per site and three per step. It is trained on a set of media and tested on unseen media, also under a stronger drive, a stronger potential and on a 16×16 grid.

| Model | training conditions | stronger drive | stronger, finer potential | 16×16 grid |
|---|---|---|---|---|
| **Neural Chart, virial excess free energy** | **5.0e-03** | **3.6e-03** | **0.013** | **5.8e-03** |
| Neural Chart, MLP excess free energy | 5.6e-03 | 5.2e-03 | 0.073 | 0.034 |
| Neural Chart, excess free energy without site descriptors | 0.090 | 0.047 | 0.232 | 0.135 |
| UDE closure | 0.035 | 0.045 | 0.221 | 0.112 |
| FNO | 0.059 | 0.058 | 0.548 | 0.486 |
| CRNN (condition features) | 0.078 | 0.102 | 0.150 | 0.142 |

Relative L2 error on unseen media. The full tables are in [results/phosphorylation_medium_interacting/](results/phosphorylation_medium_interacting/main.md).

![Phosphorylation cycle on heterogeneous media, strong drive](assets/phosphorylation_heterogeneous_strong_drive.gif)

The phosphorylation cycle on heterogeneous media, where the hidden medium sets the mobility of every step, under a stronger drive on an unseen medium.

**Interpretation.** The laws are shared across all sites and all steps, as a convolution kernel is shared across positions. A new mesh or a new medium changes where the laws are evaluated and leaves the laws unchanged. This is discretization invariance in the sense used for neural operators (Kovachki et al. 2023). The same sharing identifies the law: on unseen media the recovered field of interaction coefficients has a Pearson r of 0.999 and a slope of 0.99 to 1.01 against the truth. Without the site descriptors the error is 7 to 16 times larger.

**Qualification.** The MLP form of the excess free energy loses accuracy on the two test sets where the concentrations exceed the training range. The virial form matches the true functional class on this task.

### Q3. Can a shared module fit new systems without training and identify what one system cannot?

A family of 176 phosphorylation cycles on a 4×4 spatial grid shares one mobility law. Each system has six interaction coefficients drawn from two hidden variables (a crowding fraction and an ionic strength) and four kinetic factors that scale its rate constants. In the ground truth, every rate is multiplied by a factor $1/(1+s/K)$ that falls with the total local density. This law is the same in every system and is never given to the model.

A new system provides a short trajectory and its coefficients are solved in 0.12 seconds with no gradient steps. Training a model on the same data of that system alone takes 84 seconds, about 700 times longer. The single-system models were fitted on 8 of the 32 test systems. On these, the rollout error of the shared model is 5.2 to 17.6 times lower than that of the best model trained on one system, the Neural Chart with an MLP free energy, in all 12 cells (4 amounts of data × 3 test sets). The shared model with 25 time steps of one trajectory is also more accurate than every single-system model with 16 trajectories.

| | 25 time steps | 1 trajectory | 4 trajectories | 16 trajectories |
|---|---|---|---|---|
| **Shared mobility** | **6.0e-04 / 5.2e-04 / 8.2e-04** | **3.1e-04 / 4.2e-04 / 5.2e-04** | **1.6e-04 / 2.0e-04 / 2.8e-04** | **1.3e-04 / 1.9e-04 / 2.6e-04** |
| One system, MLP | 7.7e-03 / 7.9e-03 / 0.014 | 3.2e-03 / 4.1e-03 / 6.6e-03 | 1.3e-03 / 1.4e-03 / 3.7e-03 | 8.5e-04 / 1.0e-03 / 3.4e-03 |
| One system, virial | 0.014 / 0.022 / 0.035 | 0.011 / 0.016 / 0.024 | 2.5e-03 / 5.4e-03 / 5.8e-03 | 2.2e-03 / 3.4e-03 / 3.8e-03 |
| One system, constant k | 0.077 / 0.068 / 0.162 | 0.025 / 0.025 / 0.057 | 0.023 / 0.024 / 0.059 | 0.026 / 0.021 / 0.062 |
| One system, CRNN | 0.175 / 0.184 / 0.179 | 0.131 / 0.138 / 0.134 | 0.116 / 0.107 / 0.108 | 0.112 / 0.112 / 0.115 |

Three numbers per cell: training conditions, stronger drive, stronger potential. Relative L2 error at 10 training horizons, median over systems and test trajectories. No sample has negative entropy production or negative concentration. Full tables: [results/phosphorylation_family_mobility/](results/phosphorylation_family_mobility/results.md).

![Interaction coefficients, the learned mobility law, and rollout error](assets/fig_family.png)

Left: recovered versus true interaction coefficients, one system (orange, slope 0.59) and shared law from 25 time steps (blue). Open markers: the coefficient determined up to a family-wide constant. Middle: the learned mobility law. Right: rollout error versus data from the new system.

![Family: a test system under a new discretization and stronger potential](assets/phosphorylation_family_new_system.gif)

A test system from the family. Each model sees only 25 time steps on a 4×4 grid. The rollout is 200 steps on a 16×16 grid under a stronger potential. From left to right: reference, shared mobility (error 2.4e-3), single-system MLP (2.6e-2), single-system virial (2.8e-2), single-system CRNN (0.26). This scene is not in the test set and was chosen before seeing any model output.

The shared model recovers five of the six interaction coefficients at a slope of 1.00 from 16 trajectories. The sixth (E-E) carries the same offset of about $-0.025$ in every system, a remaining gauge freedom in which a constant and the shared mobility network trade a uniform shift. The learned mobility law has slope 0.991 against the truth. The error of the entropy production is 2.0 to 18.0 times lower than that of the best single-system model.

This experiment is the cleanest demonstration that generalization and identifiability improve together. A model trained on one system predicts trajectories accurately, recovers interaction coefficients at a slope of only 0.59, and has large entropy-production error. The shared model improves all three at once. The data of the new system are the same in both cases. What changes is that the mobility law was fixed by the variation across the training systems, which separates it from the free energy.

**When sharing does not help.** The same factorization predicts when there is no gain. When the mobility is constant within each system, the data of one system already determine its coefficients, because a constant cannot absorb a state-dependent part of the free energy. On the same family with a constant mobility in the truth, the closed-form and Gauss-Newton solve on one system alone is the most accurate model in all 12 cells, and sharing brings no accuracy gain. The gain appears where one system cannot separate the free energy from the mobility, and it is absent where one system can. A larger training set alone does not explain the gain on the main family.

**Limitations of this experiment.** Results are from one seed, one family, and one form of the mobility law. The ground truth is in the model class. The CRNN baseline was fitted on 4 test systems and the other single-system models on 8. Whether one system observed under drives in both directions would already be identifiable has not been tested.

### Q4. Can modules be composed?

**Question.** Two modules that share species can be glued into a larger system by taking the union of their hypergraphs. Each module is fitted on its own data. Do the module laws hold in the composite, which neither module saw?

**Setup.** Four cases, fixed before any result ([docs/gluing.md](docs/gluing.md)). A well-mixed phosphorylation cycle is glued to transport on an 8×8 grid, which creates 63 new cycles. Two phosphorylation cycles are glued at a shared species. Two further cases add an interaction between the modules, one in the free energy and one in the kinetics.

**Results.** With no interaction between the modules, the glued chart is as accurate without retraining as a chart fitted on composite data. On reaction and transport the error is 1.6e-6 to 2.1e-6 against 2.5e-6 to 3.0e-6, and on the two cycles 7.1e-7 to 1.1e-6 against 5.0e-7 to 8.3e-7. With an interaction between the modules, the glued chart fails as predicted: the error is 6.0e-3 to 0.050 with a cross term in the free energy and 0.096 to 0.20 with a kinetic one. Refinement on 8 coupled trajectories of 20 steps brings these to 2.4e-3 to 4.3e-3 and to 6.5e-3 to 0.020. The tables are in [docs/benchmarks.md](docs/benchmarks.md#composing-manifolds).

**Interpretation.** Gluing changes the topology and leaves the laws of each module unchanged, so they carry over. What does not carry over is what the data of the modules cannot determine: an interaction between species that were never observed together ([docs/gluing.md](docs/gluing.md), Part 3). The coupled trajectories that make the composite accurate are also the data that identify this interaction. The theory also gives the obstruction for the potentials: its dimension is the number of new cycles that the gluing creates.

**Qualification.** The cases have two modules each, and no recovery of parameters is measured separately. This is the weakest of the four lines of evidence.

### Q5. Does the factorization account for the gains?

To test whether the gains come from the factorization or from the architecture and data alone, we compare against a message-passing network on the same hypergraph that directly outputs per-step forward and reverse rates, without the decomposition into force and mobility.

| | Neural Chart | Message-passing network (no factorization) |
|---|---|---|
| Parameters | 5,702 | 150,850 |
| Training conditions | 6.7e-04 | 1.8e-03 |
| New conditions (higher concentrations) | 0.011 | 0.265 |
| Largest fraction of step fluxes against the true force | 0.007% | 52% |

Non-ideal Schlögl benchmark. The network without the factorization has 26 times as many parameters. Under the training conditions its error is 2.7 times larger. Under new conditions it is 24 times larger, and more than half of its step fluxes run against the true force.

The black-box baselines show the same pattern. On porous-medium transport with a drive eight times larger, FNO reaches 1.432, BSMS-GNN 2.482 and GENERIC-FNO 1.456, all above the 0.955 of the persistence baseline. On the MAPK cascade at ATP levels above the training range (3 to 5), FNO reaches 57.5 and BSMS-GNN reaches 1.12 (Neural Chart: 8.6e-3). FNO produces negative density on all 64 porous-medium test trajectories. BSMS-GNN produces negative density on 61 of 64. Neural Chart produces no negative density and no negative entropy production on any benchmark.

| Model | training conditions | temperature ×4 | drive ×8 | trajectories with negative density (of 64) |
|---|---|---|---|---|
| Neural Chart | 0.030 | 0.011 | 0.183 | 0 |
| FNO | 0.422 | 1.083 | 1.432 | 64 |
| BSMS-GNN | 0.699 | 1.716 | 2.482 | 61 |
| GENERIC-FNO | 2.136 | 2.353 | 1.456 | 64 |
| Persistence | 0.839 | 0.856 | 0.955 | 0 |

Relative L2 error on porous-medium transport. Persistence predicts no change. With the drive eight times larger, and with the temperature four times larger, all three black-box baselines are above the persistence baseline. The ablation tables of every benchmark are in [docs/benchmarks.md](docs/benchmarks.md#how-each-part-contributes).

The pattern across all five questions is the same. The factorization separates *how the system is driven* from *what the material is*. The driving part follows known formulas. The learned part is a local material law that does not depend on conditions, geometry, or system identity. When any of these change, the learned part stays in distribution. At the same time, the variation identifies the learned part. When the factorization is removed, generalization and physical consistency degrade together.

The same structure also predicts when there is no gain and where transfer fails. When the mobility is constant within each system, one system's data already determine its coefficients, and sharing across systems brings no accuracy gain (Q3). When a cross-module interaction exists, module data cannot determine it, and composition fails at exactly that component (Q4). A direction the data cannot see and no shift will ever reach is a gauge freedom: it does not affect any prediction (the E-E coefficient in Q3). These three cases follow from the same picture: a shift hurts where it moves the system along a direction that the training data did not determine.

## Conclusion and limitations

Neural Chart factorizes the rate of each step in a reaction or transport network into three modules: the network topology, the thermodynamic driving force, and the mobility. The driving force absorbs all dependence on external conditions through known formulas. The networks learn only the material law. Each type of distribution shift acts on one module. Across four types of shift, the module that is not affected transfers to the new setting, and the module that is affected becomes identifiable from the variation. Out-of-distribution generalization and identifiability improve together, from the same factorization.

The broader point is that an inductive bias which removes physically impossible behaviors, and excludes no system of the class, makes a model more general. The class-level structure constrains the hypothesis class and routes all situation-dependent quantities through known formulas. What is left for the networks to learn is situation-independent and therefore portable. This is the same principle by which convolutional networks gain generality from translation equivariance, applied here to the thermodynamic structure of reaction and transport dynamics. In both cases, the structure is a property of the class of problems (images under translation, dynamics under thermodynamic exchanges), and writing it into the model removes directions that would otherwise consume capacity and produce physically impossible predictions.

The factorization comes from thermodynamics, namely time reversal and local detailed balance, and applies to systems that can be written as steps on a hypergraph exchanging with equilibrated reservoirs. The benchmarks cover transport, reaction-diffusion and signaling networks. Gradient energies as in Cahn-Hilliard models, long-range interactions and inertial dynamics are outside the model class.

**Method limitations.** The hypergraph is given, with the stoichiometry of every step. The model does not discover the reaction mechanism or the network topology from data: these must be known or hypothesized. Local detailed balance and the mass-action rate form are assumptions of the model, given and not learned. The excess free energy is local and depends only on the local concentrations. That the mobility law belongs to the material and does not read the conditions is an assumption. A real material can violate it, for example when the mobility itself depends on temperature, and transfer across that condition is then not guaranteed. Entropy production is non-negative with respect to the model's own force.

**Evaluation limitations.** All benchmarks are simulated. No real experimental data are used. The family results come from one seed, one family, and one form of the mobility law. The ground truth is in the model class: the true dynamics satisfy the assumptions of the model, and the model has enough capacity to represent them. The CRNN baseline on the family task was fitted on 4 test systems. On the medium task the MLP excess free energy loses accuracy where the concentrations exceed the training range. Of the 44 test sets of Q1, a baseline is ahead on 4. The shift across systems has no theorem, and its evidence is one family. Whether one system observed under drives in both directions would already be identifiable has not been tested. The composition cases have two modules each. All numbers come from one seed.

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
  baselines/            the ablation without the chart (Flux-GNN), CRNN, BSMS-GNN, GENERIC-FNO, CoDA, PINN, HelmFluid wrapper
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
