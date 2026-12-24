# StateDependentMobility.jl

Code accompanying Ludovico T. Giorgini, *Score-Based Modeling of Effective
Langevin Dynamics with State-Dependent Mobility* (2026; arXiv:2604.23952).
The two numerical benchmarks compare fixed-basis and neural mobility
calibration, validate forward dynamics and assess Kramers–Moyal estimators.
The CIR example is analytic.

## Installation

Use Julia 1.11 and Python 3.12. From the repository root:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=2D/fixed_basis -e 'using Pkg; Pkg.instantiate()'
julia --project=SoftSpinLLGChain/fixed_basis -e 'using Pkg; Pkg.instantiate()'
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-mlx.txt -r requirements-torch.txt
```

Score training and the main spin mobility trainer use MLX on Apple silicon
with Metal. PyTorch handles the sampling-interval mobility fits and spin
forward simulations; the GPU experiments used PyTorch 2.11.0 with CUDA 12.8.
Install the appropriate PyTorch build for the target platform. Analysis-only
Python dependencies are in `requirements.txt`.

Figure rendering requires LaTeX with `lmodern`. Julia GLMakie diagnostics
require a display or Xvfb; `X11_LOCK_DIR` selects its temporary lock directory.
Each Julia environment has a pinned manifest.

## Reproduction order

Run commands from this directory. The linked instructions give all commands
from simulation through the final figure, including intermediate products.
Full data generation, training and forward ensembles require substantial compute.

| Order | Paper result | Instructions and principal entry points |
| --- | --- | --- |
| 1 | Sec. 3.2: observations, scores and basis selection; Appendix S2–S3 | [2D](2D/fixed_basis/README.md): `run_simulate.jl`, `run_poly_score.jl`, `train_manuscript_scores.sh 2d`, `run_grid_lagsums.jl`, `run_grid_analyze.jl`. |
| 2 | Sec. 3.2: main neural mobility, calibration and forward validation; Appendix S5.2 | [2D](2D/fixed_basis/README.md): `2D/fit_dm.jl 2D/fit_dm_iscore.toml`, then `paper_figures/render_2d.sh`. |
| 3 | Sec. 3.2: sampling-interval comparison; Appendix S4 | [2D](2D/fixed_basis/README.md): `export_neural_truth.jl`, `scores/run_sampling_torch.sh 2d`, `scores/run_sampling_2d_eval.sh`. |
| 4 | Sec. 3.3: observations, scores, reference maps and fixed-basis calibration | [Spin](SoftSpinLLGChain/fixed_basis/README.md): `scores/train_manuscript_scores.sh spin`, then `scores/run_spin_fine.sh`. |
| 5 | Sec. 3.3: neural mobility, sampling study and forward validation; Appendix S4–S5 | [Spin](SoftSpinLLGChain/fixed_basis/README.md): `scores/run_spin_manuscript.sh`, `scores/run_sampling_torch.sh spin`, `scores/run_spin_fine_forward.sh`, `python scores/run_spin_paths.py`, `paper_figures/render_spin.sh`. |
| 6 | Both sampling figures | `paper_figures/render_sampling.sh`, after orders 3 and 5. |
| 7 | Conditional-score integration-by-parts checks in Appendix S3/S5 | [Scores](scores/README.md): `scores/cond_diagnostics.py`. |
| 8 | Appendix S6, Table S2 and Figs. S3–S5 | [GLS analysis](gls/README.md) after steps 1, 3, 4 and 5. |

[Figure export](paper_figures/README.md) maps every renderer to its manuscript
filename. [Scores](scores/README.md) specifies training budgets, warm starts,
checkpoint selection and conditional-score checks. Calibration implementation
is in `2D/fixed_basis/src/` and `SoftSpinLLGChain/fixed_basis/src/`.

## Data and output locations

Seeded programs generate trajectories and weights; those large files are not
part of the source distribution. All generated products go into ignored
`output/` directories. `CSM_2D_DATA` and `SPIN_DATA` select Python observation
files; `SPIN_REF` selects spin simulation metadata and reference-step data.
`SPIN_REFERENCE` selects the spin map bundle. Shell drivers accept `PY`, `J`
and, where applicable, `THREADS`. Configuration paths are relative to the
configuration file. Run directories are numbered; use `NEURAL_MODEL` to select
the main 2D model if its run number differs from the default `run_001`.

## Validation and citation

```bash
julia test/runtests.jl
python -m compileall -q gls scores paper_figures SoftSpinLLGChain/fixed_basis/dtstudy
for script in gls/*.sh scores/*.sh paper_figures/*.sh; do sh -n "$script"; done
julia --project=2D/fixed_basis 2D/fixed_basis/km/validate_estimators.jl
julia --project=SoftSpinLLGChain/fixed_basis SoftSpinLLGChain/fixed_basis/km/validate_rotation.jl
julia --project=SoftSpinLLGChain/fixed_basis test/spin_reference.jl
```

The source checks validate syntax, configuration, local includes and environment
consistency without training. The numerical checks use synthetic diffusion and
rotation problems. CI runs both kinds of checks. Citation metadata are in
[CITATION.cff](CITATION.cff); the code uses the [BSD 3-Clause License](LICENSE).
