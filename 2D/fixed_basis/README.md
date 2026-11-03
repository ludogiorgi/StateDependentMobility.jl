# Two-dimensional affine-noise benchmark

Centered polynomial fields, weighted least squares, positivity constraints,
six-fold trajectory validation and jackknife errors implement fixed-basis
calibration. Run these stages in order from the repository root.

## 1. Generate observations and scores

```bash
julia --project=2D/fixed_basis --threads auto 2D/fixed_basis/run_simulate.jl 2D/fixed_basis/configs/sim_alpha3.toml
mkdir -p 2D/fixed_basis/output/models 2D/fixed_basis/output/grid
julia --project=2D/fixed_basis 2D/fixed_basis/run_poly_score.jl 2D/fixed_basis/output/data/sim_alpha3.h5 2D/fixed_basis/output/models/score_poly.bson
julia --project=2D/fixed_basis --threads auto 2D/fixed_basis/run_grid_lagsums.jl 2D/fixed_basis/configs/fit_grid.toml
sh scores/train_manuscript_scores.sh 2d
```

The simulation uses 36 trajectories, duration 3000, integration step 0.001,
saving interval 0.01 and seed 20260406. The polynomial score supplies the
assessment circulation reference. The energy network supplies the stationary
score used for calibration; see [scores](../../scores/README.md).

## 2. Fit the basis grid and main neural mobility

```bash
julia --project=2D/fixed_basis --threads auto 2D/fixed_basis/run_grid_lagsums.jl 2D/fixed_basis/configs/fit_grid_iscore.toml
julia --project=2D/fixed_basis --threads auto 2D/fixed_basis/run_grid_analyze.jl 2D/fixed_basis/output/grid/gridsums_iscore.bson 2D/fixed_basis/output/grid/results_iscore.bson 2D/fixed_basis/output/grid/gridsums.bson
julia --project=. --threads auto 2D/fit_dm.jl 2D/fit_dm_iscore.toml
sh paper_figures/render_2d.sh
```

The grid spans symmetric degree through 3 and circulation degree through 5;
targets are monomials through degree 3 and the fitted lags are 5–100. The main
neural fit uses HDF5 energy scores, 18 ordered target pairs, two hidden layers
of width 128 and 250 epochs. The configuration sets the decorrelation-time
fallback to 1.5 when the observation statistic is absent. A fresh run writes
`2D/output/neural_iscore/runs/run_001/data/mobility_model.bson`; set
`NEURAL_MODEL` for another run number.

The rendering driver assembles `output/iscore_fig/`, recomputes selection using
conjugate-observable equations, writes Gram/coefficients/fit-window summaries,
and evaluates fixed-basis and neural forward ensembles on a common variance
scale. It exports and renders `calib_2d.pdf`, `accuracy_2d.pdf`, `forward_2d.pdf`
and `forward_all_2d.pdf`. These supply Sec. 3.2 and Appendix S5.2; the manuscript
names the accuracy file `accuracy_2d_responses.pdf`.

The main numerical summaries are `output/iscore_fig/summary_report.txt` and the
coefficient, field-error and forward-error arrays exported by
`export_nn_final_2d.jl`. The driver uses `export_2d_plot_grid.jl` for observation
bounds and support, `export_nn_calib_2d.jl` for calibration diagnostics, and
`run_nn_perlag_tq.jl` for per-lag errors. `SCORE_DIR`, `SKIP_FORWARD=1` and
`SKIP_EXPORT=1` select an assembled bundle or completed products.

## 3. Sampling intervals and score-free Kramers–Moyal comparison

```bash
julia --project=2D/fixed_basis 2D/fixed_basis/dtstudy/export_neural_truth.jl
sh scores/run_sampling_torch.sh 2d
sh scores/run_sampling_2d_eval.sh
# After completing the spin sampling study:
sh paper_figures/render_sampling.sh
```

The interval multipliers are 1, 2, 5, 10, 20 and 50, with shared score networks.
The evaluation driver fits the integrated fixed-basis identities, fits the
score-free increment estimators, simulates all models and computes the moment
sampling floor. `dtstudy/export_km_2d.jl` writes `km_2d.h5`; the renderer selects
drift-centered KM and writes `km_2d.pdf` for Sec. 3.2 and Appendix S4.
The integration-by-parts score check is documented in [scores](../../scores/README.md).
