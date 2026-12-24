# Residual covariance and generalized least squares

Appendix S6 compares the weights of Eq. (18) with residual-diagonal, lag-block
and full-covariance weights. Start from the outputs of the [2D](../2D/fixed_basis/README.md)
and [spin](../SoftSpinLLGChain/fixed_basis/README.md) examples. The analysis uses
the 2D observations, grid fits with the stationary score and `dtstudy/truth2d.h5`,
both spin datasets, `fine/init.h5`, `fine/spin_forward_data.bson` and the two
stationary score networks under `scores/output/models`.

Use the 2D Julia project and a separate Python 3.10 environment with the
[analysis dependencies](requirements.txt). The simulations and trajectory
sums use PyTorch with CUDA 12.8. Figure rendering uses LaTeX with Latin Modern.
Run from the repository root with the environment active.

```sh
python -m pip install -r gls/requirements.txt
sh gls/run.sh prepare
sh gls/run.sh fit
sh gls/run.sh pilot
sh gls/run.sh forward
sh gls/run.sh figures
```

- `prepare` exports reference quantities and computes sufficient statistics
  separately for each observed trajectory.
- `fit` solves the constrained calibration problems, selects shrinkage,
  checks the fits and computes paired jackknife errors. For each derivative
  fit, six outer folds measure the residual and five inner folds select
  shrinkage. The comparison uses eleven partitions. The reported coefficients
  use all trajectories and six-fold selection on the cyclic partition.
  Only this partition is needed for the sampling-interval curves.
- `pilot` checks the CUDA graph against a direct step and times 1,000 steps
  for each model. `forward` pairs noise across estimators, simulates distinct
  fitted models once per seed and saves grouped correlations.
- `figures` computes `forward/errors.csv` and `forward/replication.csv`,
  prints Table S2 and writes Figs. S3, S4 and S5 to `plots/gls_fits.pdf`,
  `plots/gls_sampling.pdf` and `plots/gls_forward.pdf`, respectively.

Outputs go to `gls/output` by default. Set `GLS_OUTPUT` to a fresh directory
when changing inputs. Interrupted stages can reuse completed sums and fits.
Forward runs resume in blocks of 1,000 records. Each temporary trajectory file
is removed after its summary is verified. Use `PY` and `J` to select executables.
