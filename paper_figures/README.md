# Paper figures

Run the [2D](../2D/fixed_basis/README.md) and [spin](../SoftSpinLLGChain/fixed_basis/README.md)
reproduction stages first, then run from the repository root:

```bash
sh paper_figures/render_2d.sh
sh paper_figures/render_spin.sh
sh paper_figures/render_sampling.sh
```

Optional arguments are `EXPORT_DIR FIGURE_DIR`, defaulting to
`paper_figures/output/export_final` and `paper_figures/output/final`.
`SKIP_EXPORT=1` renders existing arrays. The 2D driver also accepts
`SKIP_FORWARD=1`, `SCORE_DIR` and `NEURAL_MODEL`. All products are ignored.

| Renderer key | HDF5 input and producing stage | Output PDF → manuscript filename |
| --- | --- | --- |
| `calib_2d` | `calib_2d.h5`; `export_nn_calib_2d.jl`, `run_nn_perlag_tq.jl` | `calib_2d.pdf` |
| `accuracy_2d` | `accuracy_2d.h5`, `fields_2d.h5`; `export_nn_final_2d.jl` | `accuracy_2d.pdf` → `accuracy_2d_responses.pdf` |
| `forward_2d` | `forward_2d.h5`; `export_nn_final_2d.jl` | `forward_2d.pdf` |
| `forward_all_2d` | `forward_2d.h5`; `export_nn_final_2d.jl` | `forward_all_2d.pdf` |
| `km_2d` | `km_2d.h5`; `dtstudy/export_km_2d.jl` | `km_2d.pdf` |
| `calib_spin_gen` | `calib_spin.h5`; `export_spin_iscore.jl` | `calib_spin.pdf` → `spin_calibration.pdf` |
| `spin_accuracy_gen` | `spin_accuracy.h5`; `export_spin_iscore.jl` | `spin_accuracy.pdf` |
| `spin_forward2` | `spin_forward2.h5`; `export_spin_iscore.jl` | `spin_forward2.pdf` → `spin_forward.pdf` |
| `km_spin` | `km_spin.h5`; `dtstudy/export_km_spin.jl` | `km_spin.pdf` |
| `spin_residuals_final` | `spin_residuals.h5`; `spin_neural_torch.py residuals`, copied by `render_spin.sh` | `spin_residuals_final.pdf` |

For individual figures:

```bash
python paper_figures/make_figures_fb.py EXPORT_DIR FIGURE_DIR KEY ...
```

Each renderer writes PDF and PNG. `csmstyle.py` supplies publication styling;
`figure_data.py` supplies shared array-layout and labeling helpers. Rendering
requires Matplotlib and LaTeX with `lmodern`.

The spin exporters consume `spin_reference.bson`, generated from reference-step
observations and `configs/reference.toml` by `export_spin_reference.jl`.
`spin_phi_bandwidth.py` computes the fine-data bandwidth diagnostic.
The sampling driver selects shared-score mobility fits, drift-centered
score-free KM, spin in-plane targets, the slow-observable `q=16` correction and
stationary moment/density floors. Correlation errors use centered covariances
scaled by observed standard deviations for every model.

[Appendix S6](../gls/README.md) uses a separate renderer. After its fits and
forward simulations, `sh gls/run.sh figures` produces Table S2 and Figs. S3–S5.
