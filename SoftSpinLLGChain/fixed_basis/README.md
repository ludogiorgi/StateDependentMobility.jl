# Periodic soft-spin benchmark

The fixed-basis implementation uses onsite mobility fields, translation-averaged
lagged equations, weighted least squares, six-fold validation and trajectory
jackknife errors. `src/generic.jl` defines the nineteen candidate fields.
Run the following stages from the repository root.

## 1. Generate observations, scores and reference maps

```bash
sh scores/train_manuscript_scores.sh spin
sh scores/run_spin_fine.sh
```

The score driver generates reference-step (`2.5e-4`) and fine-step (`2.5e-5`)
Euler–Maruyama observations when absent. Both records use 12 sites, 72
trajectories, saving interval 0.0365, duration 10138.8605 and seed 20260507.
`run_simulate_fine.jl` reads model/recording metadata from `SPIN_REF` when
available, otherwise from `configs/sim_fine.toml`. Optional arguments are
`OUT.h5 DT T NTRAJ SCHEME`. Stationary-score training and the conditional-score
warm start are specified in [scores](../../scores/README.md).

`run_spin_fine.sh` creates `output/spin_reference.bson` with
`export_spin_reference.jl`. The producer uses only reference-step observations
and `configs/reference.toml`: a 121×91 axial grid, a seeded 500-frame KDE support
mask, the post-burn-in histogram, analytic true maps and a constant-mobility
map. The config explicitly records the fitted axial Phi block at its checkpoint
precision. These fixed values define the paper's field-map baseline; they are
different from the rounded Phi coefficients used for forward simulation.
The bundle can also be generated independently:

```bash
S=SoftSpinLLGChain/fixed_basis
julia --project="$S" "$S/export_spin_reference.jl" "$S/output/spin_reference.bson" "$S/output/data/spin_states.h5"
```

`SPIN_REFERENCE` selects this bundle. No trained mobility model is required to
produce it. The fine driver exports scores on every frame, checks Stein
identities, computes observed curves and sampling floors, accumulates lag sums,
and performs derivative/integrated field selection and sampling-interval fits.
Its main fit is `output/fine/spin_generic.bson`; the selected fields are the
identity, spin-length times identity, cross-product matrix and outer product.

## 2. Train and assess neural mobilities

```bash
sh scores/run_spin_manuscript.sh prepare
sh scores/run_spin_manuscript.sh train
sh scores/run_spin_manuscript.sh select
sh scores/run_sampling_torch.sh spin
```

The main MLX model trains for 150 epochs with 25-epoch checkpoints. Epoch 25
supplies the paper's model. The sampling driver evaluates those weights on
800000 training and 200000 held-out pairs at `q=1`, and trains mobilities at
`q=2,4,8,16`. Every interval uses the same stationary and conditional scores.
See [scores](../../scores/README.md) for all budgets and selection settings.

## 3. Forward validation, sampling comparison and figures

```bash
sh scores/run_spin_fine_forward.sh
python scores/run_spin_paths.py
sh paper_figures/render_spin.sh
# After completing the 2D sampling study:
sh paper_figures/render_sampling.sh
```

`run_spin_paths.py` adds the remaining 54 forward simulations for Fig. 6(e–g)
to `spin_forward_all_sw.bson`. Each batch contains 18 models. Divergent runs
are recorded separately from missing data.

Forward comparisons use 288 trajectories, duration 500, burn-in 50 and Heun
drift with Itô noise. Fixed-basis and KM simulations use seed 2026; neural runs
use seed 1. The Phi forward coefficients are `0.04149`, `0.02962`, `-0.00904`.

At `q=16`, `invariant_sums.py` and `invariant_fit.py` add spin-length and
collective-magnetization observables with integrated window 3.0 and no PSD
constraint. The four-coefficient fit supplies the starred sampling point;
other intervals use coordinate observables. Score-free KM fits use 23 drift
and 11 diffusion fields. `kmfree_to_rows.jl` and `spin_density_floor.jl` assemble
the comparison and symmetrized-density floor. `render_sampling.sh` selects
drift-centered KM, in-plane targets and the slow-observable `q=16` fit.

`render_spin.sh` produces calibration, field/forward accuracy, correlations and
neural operator-residual panels for Sec. 3.3 and Appendix S5.3. See the exact
[figure mapping](../../paper_figures/README.md). `SPIN_DATA`, `SAMPLING_DIR`,
`PY`, `J` and `THREADS` select inputs and executables. Generated products stay
in ignored `output/` directories.
