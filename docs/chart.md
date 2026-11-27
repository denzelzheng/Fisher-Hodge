# The chart in detail

The problem of one system under changing conditions, the two coordinates of a step, the condition-invariant material coordinate and what follows from it.
The summary is in the [README](../README.md).

## The problem

Most neural simulators learn the flux or the time derivative from the state $c$, the conditions $\theta$ (temperature, external field, drive, chemostat levels) and the material features $\xi$ together in one network.
Examples are FNO, graph networks that emit fluxes, and closures in universal differential equations.
Seen as a learning problem, this mixing leads to three failures, all visible in the benchmarks below.

1. **Spurious correlation and failure under a shift of the conditions.** The network cannot tell which changes of the rate come from the material and which come from the temperature or the drive. When the test conditions leave the training range, it fails. Trained at one temperature, FNO reaches an error of 1.1 at four times that temperature in porous media, and the UDE closure 0.16.
2. **An ill-conditioned, non-convex optimization.** The kinetic parameters and the state are strongly coupled, and gradient descent from a generic start stops at poor local optima. On the crowded MAPK cascade every black-box model stays above an error of 0.35.
3. **Observational equivalence.** Very different internal parameters can produce almost the same trajectories. A model of the phosphorylation cycle built on a network of candidate reactions reaches a trajectory error of 2e-5, and its entropy production is still wrong by a factor of 10. Fluxes that circulate around a cycle leave the state unchanged and change the entropy production (Theorem 1 of [docs/theory.md](theory.md)). The learned flux of each step, and every readout built on it, then cannot be trusted. The same freedom lets the UDE closure send up to 82 % of its edge fluxes against the physical force.

The Neural Chart addresses all three with one structural factorization of the rate of each step on a given hypergraph.

## Where the hypergraph is known

The hypergraph states which steps exist and their stoichiometry. It does not choose a rate law.
In many fields the steps are known and the rate law is the hard part.

**Transport in mixtures and porous media.** The mesh or the pore network is the hypergraph, with one step per pair of neighbouring cells.
In a concentrated or multicomponent mixture the flux of a species depends on the gradients of the chemical potentials, and the diffusion coefficients depend on the composition (Krishna and Wesselingh, Chem. Eng. Sci. 52, 861–911, 1997).
In the chart the non-ideal part of the chemical potential is $\nabla G_\theta$, and the dependence of the mobility on the local state is $g_\theta$.

**Cell metabolism and signalling.** Pathways such as glycolysis and the MAPK cascade are curated in databases such as Reactome (Milacic et al., Nucleic Acids Res. 52, D672–D678, 2024) and BioModels (Malik-Sheriff et al., Nucleic Acids Res. 48, D407–D415, 2020), which provide the species, the reactions and the stoichiometry.
Rate laws are often measured in dilute solution. Inside a cell, macromolecules occupy 20 to 30% of the volume (Ellis, Trends Biochem. Sci. 26, 597–604, 2001), and crowding and interactions between species change activities and rates (Zhou, Rivas and Minton, Annu. Rev. Biophys. 37, 375–397, 2008).
In the chart these effects enter through $G_\theta$ and $g_\theta$.

**Batteries and porous electrodes.** The main intercalation reaction, for example $\mathrm{Li}^++e^-+\mathrm{C}_6\rightleftharpoons\mathrm{LiC}_6$, and the transport mesh are known.
The excess free energy of the solid phase is strongly nonlinear at high lithium content (Bazant, Acc. Chem. Res. 2013), and the effective diffusivity depends on the pore structure and the local concentration. Zhao et al. (Nature 2023) learn the free energy and the reaction kinetics of battery particles from X-ray images.
$G_\theta$ is local, so it does not include the interface energy of a phase-separating electrode.

**Catalysis and reactor engineering.** For reactions such as ammonia synthesis, microkinetic networks come from quantum-chemical calculations and surface experiments (Motagamwala and Dumesic, Chem. Rev. 121, 1049–1076, 2021).
Adsorbate coverage changes the free energy of the surface species, and transport inside catalyst pellets changes the effective rates.
Both make it hard to carry an ideal rate law to other temperatures, pressures and reactor meshes.

All benchmarks in this repository use simulated data, and none of these fields has been tested with experimental data.
A wrong hypergraph cannot be repaired by the fit (see [Why the hypergraph is an input](#why-the-hypergraph-is-an-input)).

## The idea: what stays the same when the conditions change

### Channel fluxes on a directed hypergraph

The Neural Chart treats transport on a mesh and reactions in a network in one way, as channel fluxes on a directed hypergraph.
A step $h$ takes the species in its reactant count vector $\nu_h^+$ to those in its product count vector $\nu_h^-$, with species at sites as nodes.
A transfer between two cells moves one unit from one node to another, so an ordinary graph is the special case in which every column of the stoichiometric matrix $S=\nu^--\nu^+$ has one entry $-1$ and one entry $+1$.
A reaction joins several reactants to several products, for example $X+E+\mathrm{ATP}\to X_p+E+\mathrm{ADP}$ in the phosphorylation cycle.

The stoichiometry enters every formula below.
The force of a step is the difference of the chemical potentials on its two sides, weighted by the counts, $f_h=\langle\nu_h^+-\nu_h^-,\mu\rangle+A_h$.
The known scaling factor $\varepsilon_h=\exp\big(\tfrac12\langle\nu_h^++\nu_h^-,y\rangle\big)$, with $y=\log c+\nabla G$, is the geometric mean of the mass-action terms of the two sides.
With both written this way, the rate of a step is linear in its mobility however many molecules take part, and this linearity gives the convex closed-form start.

The cycles of the hypergraph are the vectors $z\in\ker S$, combinations of steps that leave every species unchanged.
Along a cycle the chemical potentials of the intermediate species cancel in $\sum_hz_hf_h$, and what remains is the drive that the chemostats and external fields supply.
In the phosphorylation cycle this is the free energy of ATP hydrolysis.
With the chemostat values as inputs, the cycle affinity of the model equals the true value exactly.
This works only because the stoichiometry of every reaction, including ATP, ADP and the enzyme, is part of the hypergraph.

### Two coordinates for each step

On a fixed hypergraph each step $h$ runs forward at rate $a_h$ and backward at rate $b_h$.
Write the two rates in the coordinates

$$f_h=\log\frac{a_h}{b_h},\qquad g_h=\sqrt{a_h b_h}.$$

Local detailed balance says that the driving coordinate $f_h$ is the thermodynamic force of the step,

$$f_h=\langle\nu_h^+-\nu_h^-,\mu\rangle+A_h,\qquad \mu=\partial_cF,\qquad F(c)=\sum_sc_s(\log c_s-1)+\frac{\langle c,U+\mu^0\rangle}{T}+G(c),$$

set by the free energy $F$ and the drive $A_h$.
The term $G$ is the excess free energy, and its gradient $\nabla G$ is the excess potential.
The flux of the step is $J_h=a_h-b_h=g_h\,\Psi(f_h)$ with $\Psi(f)=2\sinh(f/2)$.
For a given hypergraph the rate laws that satisfy local detailed balance form the thermodynamic manifold, with coordinates $f$ and $g$.
The hypergraph fixes this manifold: its stoichiometry sets how $f$ and $g$ depend on the chemical potentials, and a different hypergraph gives a different manifold.

### The condition-invariant material coordinate

The symmetric coordinate $g$ also changes with the state and the conditions $\theta$ (temperature, potential, drive, chemostat levels).
Part of that change is known.
We write

$$g_h(c,\theta,\xi)=k_h(\xi,c)\,\varepsilon_h(c,\theta),\qquad \varepsilon_h=\exp\Big(\tfrac12\big\langle\nu_h^++\nu_h^-,y\big\rangle\Big),\qquad y=\log c+\nabla G(c),$$

with the hypergraph factor $\varepsilon_h$ defined above.
It collects the mass-action factors, including the chemostat levels.
Known prefactors, the temperature $T$ and the geometric weight of a mesh edge, join it.
What remains is the material coordinate $k_h(\xi,c)>0$, the mobility of the step. It belongs to the material and its local state, such as the permeability of a pore or the rate constant of a reaction.

The roles are now divided.
The force $f$ and the factor $\varepsilon$ are computed by known formulas and take up every change of the conditions $\theta$.
Two functions are learned, the excess free energy $G$ and the material coordinate $k$, and neither reads $\theta$.
The standard potentials $\mu^0$ of the internal species are learned constants, and those of the chemostats are looked up.
Learning the dynamics becomes the task of locating one free energy and one mobility law on a manifold whose other coordinates are fixed.

**The central assumption.** Once the known factors are taken out, the excess free energy and the material coordinate do not read the conditions.
Where a mobility depends on the conditions in a known way, that dependence goes into a known prefactor.
In every benchmark here the true material coordinate has this property.

**Geometric remark.** The coordinates $(f,g)$ come from the information geometry of reaction networks and non-equilibrium thermodynamics.
At a frozen state the forward and backward event counts of a step are Poisson with intensities $a_h$ and $b_h$.
These laws form a dually flat exponential family, in which $(f_h,\log g_h)$ are natural coordinates and the current and the traffic $a_h+b_h$ are their dual coordinates.
The entropy production of a step is the Jeffreys divergence between this law and its reverse, which is a symmetrised Bregman divergence.
The Fisher metric couples $f_h$ and $\log g_h$ in proportion to the current $J_h$, so the two are Fisher-orthogonal only for a step at equilibrium.
The split used here is a product structure: the condition sets $f$ and the material sets $k$.
[docs/information_geometry.md](information_geometry.md) says what this geometry contributes.

### The chart

A Neural Chart is a chart of the thermodynamic manifold under this assumption, strictly a parametrisation of it.
It has one form on every system,

$$a_h,b_h=k_h\,\varepsilon_h\,e^{\pm f_h/2},\qquad \log k_h=\log\omega_{c(h)}+g_\theta(\text{class},\xi_h,\log\bar c_h),\qquad G=G_\theta(c),$$

with one constant $\omega_c$ per class of steps, one MLP $g_\theta$ for all hyperedges, and one MLP $G_\theta$ per site with shared weights.
The local state $\bar c_h$ is the mean, over the cells $h$ touches, of the density of all species, and the material descriptors $\xi_h$ are optional.
What the model learns is thus a constitutive functional, a map from material descriptors and local state to mobilities and chemical potentials.
The dynamics follow from it through the master equation $\dot c=\sum_hS_h(a_h-b_h)$.

![Inputs, the library with its two networks, and outputs](../assets/fig_pipeline.svg)

## What the invariance gives

[docs/theory.md](theory.md) states and proves the results below (Theorem 0, Theorem 1, Proposition 4 and IG2).
It also shows what a gray-box model loses when its learned part reads the conditions or learns the force freely.

### Extrapolation in the drive

A new condition changes $f$ and $\varepsilon$ by known formulas and changes no learned parameter. At a fixed state, if the true mobility lies in the model class and the force is right, the flux error at any condition has a closed form, $\|J-J^{\rm true}\|^2_{\Lambda^{-1}}=\sum_h\delta_h^2\,\sigma_h^{\rm true}$ with $\delta_h=k_h/k_h^{\rm true}-1$ (IG2(c)). This does not make transfer automatic. A new condition can drive the system into states that training never visited, and it can change the true mobility of the material. Over long rollouts the error also depends on the stability of the dynamics.
In the benchmarks, eight times the training drive in porous media gives an error of 0.18, against 0.65 for the best baseline, and the stronger drive of the phosphorylation cycle leaves the error at 2.6e-6.

### Optimization

At initialisation both networks are zero, so every one-way rate is a class constant times a factor that the state and the conditions fix. The change of the state over a sampling interval is linear in the one-way class constants, and fitting it is a non-negative least-squares problem. This relaxation is convex and its optimum is global. The constants are then mapped back to the shared physical parameters, the class mobilities $\omega_c$ and the standard potentials, by least squares on their logarithms. When the classes are coupled through shared parameters, the code then minimises the residual over those parameters with L-BFGS, which is not convex.

The convex problem holds only when both networks are zero. The residual at its optimum also holds the error of the quadrature over a sampling step, which no parameter should fit. The integrator measures that error for the fitted constants, as the same integral along the model's own path. If the rest of the residual is no larger than the quadrature error, the class constants already hold the data, and $G_\theta$ and $g_\theta$ stay zero. This is what happens on the two ideal reaction networks and on the phosphorylation cycle. Otherwise variable projection trains $G_\theta$ and $g_\theta$ jointly on the same residual for 500 steps. At each step the class constants are solved again by non-negative least squares for the current networks, so the networks and the constants do not compete for the same part of the rate. Rollout training follows in both cases. Neither of these two stages is convex. With variable projection the error on the non-ideal Schlögl model at 10T under training conditions falls from 0.077 to 6.7e-4.

### Identifiability

Under the invariance, trajectories recorded at different conditions constrain the same mobilities. The flux of step $h$ is $J_h=k_h\varphi_h(c,\theta)$ with a known $\varphi_h$. Noise-free data determine every $k_h$ exactly when no nonzero $v$ satisfies $\mathrm{diag}(\varphi^i)\,v\in\ker S$ at every data point $i$ (Theorem 0(iii)(d)). New conditions add data points with new $\varphi^i$ and shrink this set. Once $k$ and the force are determined, so are the flux of every step, the cycle currents and the entropy production. When the set is not empty, the data cannot separate the mechanisms it contains. In the phosphorylation cycle, for example, the two rate constants are identified when the cycle affinity is nonzero and the data contain two ratios of phosphorylated to unphosphorylated substrate. At zero affinity only their sum is. Two steps that remove the same species in the same proportion at every data point are never separated (the parallel-channel lemma).
In the benchmarks the learned $\log k$ has a Pearson r of 0.9999 on the interacting and 0.998 to 0.999 on the saturating phosphorylation task, and 0.94 to 0.96 on heterogeneous media. Without the hypergraph the readouts fail ([Why the hypergraph is an input](#why-the-hypergraph-is-an-input)).

### Non-negative dissipation

This part comes from local detailed balance alone. For every parameter value the flux of each step runs along the model's own force, so the entropy production computed with that force is non-negative. Local detailed balance with respect to that force, conservation of every moiety and positivity also hold, with no penalty or projection. Whether the model's force equals the true force depends on whether the learned standard potentials and excess free energy are right. We measure the gap and report it in every physics table as the fraction of steps whose flux runs against the true force.

[docs/method.md](method.md) gives the fit and the evaluation protocol.

## Why the hypergraph is an input

The hypergraph is the base of the chart.
On a fixed hypergraph the data determine the coordinates of the model, up to the directions that Theorem 0(iii)(d) of the theory notes identifies.
Without it, trajectories do not determine the thermodynamic structure.
Different hypergraphs can produce nearly the same trajectories with different forces and a different entropy production.

On the reaction networks the hypergraph does two concrete things.

1. **Hyperedges turn high-order reactions into a problem that is linear in $k$.** The step $2X+Y\rightleftharpoons3X$ of the Brusselator is cubic in the concentrations. On its hyperedge the rate is one class constant times a factor that the stoichiometry and the current chemical potentials fix, so the closed-form start treats it in the same way as a transfer between two cells.
2. **Hypergraph cycles fix the energy balance.** ATP, ADP, the enzyme and the substrate are bound together on one hyperedge, so a sum of forces around a cycle cancels the intermediates and leaves the free energy of hydrolysis. With the hypergraph given and the chemostat values as inputs, the cycle affinity of the phosphorylation cycle equals the truth. On a network of candidates the phosphorylation step splits into two half-reactions, and the entropy production becomes 10.2 times the truth. The right hypergraph is necessary for these readouts, and it does not suffice on its own. On the Brusselator and the MAPK cascade nearly irreversible steps leave the internal potentials uncertain, and the readouts inherit that error.

We tested this with version 1.0 of the model on a network of all candidate reactions with up to three state molecules on each side.
This network has a larger thermodynamic manifold, and every smaller network is one of its boundary faces, where $k_e=0$ for the reactions it leaves out.
Finding a sparse network then means projecting the data onto a low-dimensional boundary face.
A sparsity penalty on $k$ pushes the fit towards such a face, and the reactions that carry at least 1 % of the flux are read out as the network.
This experiment is not part of the release, and every value in the table comes from version 1.0.

| Benchmark | 10T error, network of candidates | 10T error, hypergraph given | entropy production, candidate model / truth |
|---|---|---|---|
| Brusselator | 0.019 | 2.6e-03 | 1.08, with 6.4 % of the steps against the true force |
| Phosphorylation cycle | 2.0e-05 | 5.9e-06 | 10.2 |

The candidate model still predicts the trajectories, but its entropy production is wrong by a factor of up to 10.
The data cannot tell its extra reactions apart from the true ones.
Conservation laws and catalysts give the manifold directions along which the Fisher metric of the data is singular, so the trajectories do not determine the internal fluxes.
In the phosphorylation cycle the product of the ATP and ADP levels is constant in the data, so the phosphorylation step splits into two half-reactions with the same effect on the state.
In the Brusselator the reverse of $A\to X$ and the step $X\to E$ both remove $X$ in proportion to its concentration, so their split is not determined.

An accurate trajectory therefore does not imply the right thermodynamics.
Fixing the hypergraph removes these directions.

![Smaller networks are boundary faces of the larger manifold, and some directions are invisible to the trajectories](../assets/fig_boundary_faces.svg)
