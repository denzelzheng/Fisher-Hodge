# Notes

## Training times in the README

The README gives projected times for 4000 steps on one NVIDIA L40 with the recommended flags.

- Flux-GNN (`--compile_rates --fuse_net`): 1.0 s per step measured on an L40, 1.1 h for 4000 steps.
- UDE closure (`--control err_only --rtol 1e-3 --compile_rates`): 0.099 s per step measured on an L40, about 7 min.
- ≈ Neural Chart: measured 13.6 min (porous media) and 24.0 min (with crowding) on an RTX PRO 6000 Blackwell, without speed flags. The L40 time is not measured.
- FNO, BSMS-GNN, GENERIC-FNO and HelmFluid: measured on an L40 for the variant with crowding, 5.3, 2.0, 2.9 and 29.9 min. The models and the number of steps are the same for both variants.

## The PINN and CoDA (`few_shot*.md`)

Both baselines receive data that the other models do not receive. `benchmarks/porous_media/extra_data.py` generates it.

- The Neural Chart and the baselines of `main.md` train on 32 trajectories at temperature 1 and drive 1.
- The PINN receives 1 or 4 trajectories on every test medium at the training conditions (100 steps, with fields $U$, $\psi$ and $\rho_0$ that are not in the test sets). Its mobility network reads coordinates only.
- CoDA trains on 160 trajectories: the 32 training media under (temperature, drive) = (1, 1), (0.5, 1), (2, 1), (1, 0.5) and (1, 2). It then fits a context on 1, 4 or 16 trajectories recorded under the test condition on the test media (100 steps). It does not read the temperature or the drive.

In `few_shot.md` and `few_shot_coda.md` a dash marks a set at the training conditions, where no context is adapted.
The PINN was not run on the 32×32 grid or the point cloud. CoDA has an FNO backbone and needs a grid.
Parameter counts follow `main.md` (one per tensor entry).

### PINN

- The written equation was checked against the reference solver. With the true mobility its relative residual is 0.020 to 0.072. With the sign of the drive or of the potential reversed it is 1.1 to 7.1.
- Settings were chosen in six rounds on support trajectories at the training conditions: three trajectories per medium for the identification and the fourth for validation. The true mobility of the test media was not used. The validation error at step 100 went from 0.74–0.86 to 0.40. On the same trajectories persistence has 0.90 and the finite-volume solver with the true mobility has 0.026.
- The identification did not recover the mobility (`few_shot_mobility.md`). During training the mobility network drifts to small values and the density networks change little in time. A density at rest with zero mobility satisfies the equation. A data-only warm-up of 3,000 iterations, a mobility that starts at 1 and a ten times smaller learning rate for the mobility network reduce this drift and do not remove it. Residual weights from 1e-4 to 1 were tried.
- The forward PINN stays close to the finite-volume solution with the same mobility (`few_shot_pinn.md`). Its residual does not converge in the late time windows: the median ratio of the residual norm to the norm of $\partial_t\rho$ is 0.42 to 1.63 in the windows up to $t=2$ and 1.45 to 5.80 in the last window, where $\partial_t\rho$ is small.
- Times on one RTX PRO 6000 Blackwell: identification 491 s (1 trajectory per medium) and 1,299 s (4 trajectories) for 16 media, forward PINN about 8.6 s per test trajectory.

### CoDA

- The backbone is the FNO of `main.md` with the same rollout loss and 4,000 steps. The context has two dimensions.
- The weights of Appendix F.2 of the paper ($\lambda_\xi=10^{-3}$, $\lambda_\Omega=2\times10^{-3}$) shrank every row of the decoder $W$ below 1e-5 here, which leaves one shared model. The runs use the weights of the README of the authors' repository ($\lambda_\xi=10^{-4}$, $\lambda_\Omega=10^{-6}$).
- The learning rate (1e-3) and the number of steps (100) of the adaptation were chosen on a training condition that was held out, (1, 2). There the mean validation error over 1, 4 and 16 trajectories fell from 0.265 without adaptation to 0.183.
- The last two rows of `few_shot_coda.md` adapt for 1,000 steps at ten times the learning rate. Their readout uses the test trajectories, so they are a check of the adaptation length and select nothing. Over the readouts after 100, 250, 500 and 1,000 steps the error on the adaptation trajectories themselves (at their last step, 100) stays at 0.77 to 0.86 at drive ×4 and 0.91 to 1.02 at drive ×8.
- Times on one RTX PRO 6000 Blackwell: training 537 s, each adaptation about 11 s.
