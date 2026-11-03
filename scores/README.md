# Energy scores and neural mobility

`iscore.py` implements energy networks with analytic gradients and Laplacians;
`data.py` reads trajectories and writes HDF5 weights. `EnergyScore.jl` evaluates
the 2D energy scores in Julia. Training uses MLX on Apple silicon; PyTorch
mobility and forward programs read the same score weights. Commands below run
from the repository root. `PY` and `J` select executables; `CSM_2D_DATA` and
`SPIN_DATA` select observation files (`DATA2D` has priority in the 2D PyTorch program).

## 1. Train the stationary and conditional scores

```bash
sh scores/train_manuscript_scores.sh 2d
sh scores/train_manuscript_scores.sh spin
```

Generate 2D observations first; the spin driver generates both observation
records when absent. All score commands use seed 1. Weight files below are
under `scores/output/models/`.

| Weight file | Training protocol |
| --- | --- |
| `v2_2d_q1_w64_d3.h5` | All saved frames; width 64, depth 3; 10 epochs, batch 4096, learning rate 0.002, patience 3. |
| `cond2d_w128_d3.h5` | Width 128, depth 3, lags 1–150; 30000 steps, batch 4096, learning rate 0.002. |
| `v3_spin_q16_r1_w128.h5` | Reference-step data, `q=16`, radius 1, width 128, depth 3, linear ISM initialization; 15 epochs, batch 2048, learning rate 0.002, patience 4. |
| `condspin_v4_r2_l7.h5` | Reference-step data, radius 2, width 128, depth 3, lags 7–24; 30000 steps, batch 2048, learning rate 0.002. |
| `fine_spin_q16_r1_w128.h5` | Fine-step data; same stationary settings as the reference-step network. |
| `condspin_fine_ft.h5` | Continue the reference-step conditional network on fine data for 8000 steps with learning rate 0.0005 and the fine stationary score. |

`export_spin_score.py` writes scores on every frame for Julia lag sums.
`write_spin_init.py` draws 288 common post-burn-in initial states with seed 5.
Both are called by `run_spin_fine.sh`.

## 2. Fit the main mobilities

The main 2D fit is `julia --project=. 2D/fit_dm.jl 2D/fit_dm_iscore.toml`:
18 ordered target pairs, two hidden layers of width 128, 250 epochs and learning
rate 0.0003. [2D instructions](../2D/fixed_basis/README.md) cover its inputs.

For spin, run the `prepare`, `train` and `select` stages of `run_spin_manuscript.sh`
after `run_spin_fine.sh`. The cache uses 200000/50000 training/held-out pairs
per lag, bandwidth 3 saved steps, stride 2 and physical window 0.2555–0.876.
The model has width 256, depth 4 and `neighbor_r2` features. Training uses 150
epochs, 64 batches/epoch, 16384 pairs/batch, 2 lags/step, learning rate 0.0003,
weight decay `1e-7`, cosine scheduling, warmup 200, final ratio 0.01 and seed 1.
Checkpoints are saved every 25 epochs. Selection compares `best.npz` and epochs
25, 50, 75, 100, 125, 150 with short Heun simulations (288 trajectories,
duration 60, burn-in 20, axial window 20). Epoch 25 is the reported model.

## 3. Sampling-interval models and forward validation

```bash
julia --project=2D/fixed_basis 2D/fixed_basis/dtstudy/export_neural_truth.jl
sh scores/run_sampling_torch.sh 2d
sh scores/run_sampling_torch.sh spin
```

The drivers accept a stage (`prepare`, `train`, `finish`, `all`) and interval
multipliers, for example `spin finish 1 4`. Scores are shared at every interval.

| System | Sampling and cache settings | Mobility training and selection |
| --- | --- | --- |
| 2D | `q=1,2,5,10,20,50`; quadratic tests; 131072/65536 train/held-out pairs; bandwidth 0.03, window 0.025–1.48; integrated identity through `q=20`, derivative at `q=50`. | 400 epochs, width 128, 16 batches/epoch, batch 32768, 8 equations/step, learning rate 0.0003, mean penalty 0.1; select `best.pt` and export to Flux BSON. |
| Spin | `q=1,2,4,8,16`; bandwidths `3,1.5,1,1,1`; training pairs `800000,1600000,2800000,1800000,900000`; 200000 held-out pairs, stride 2, window 0.2555–0.876. | `q=1` evaluates the main epoch-25 weights. Other intervals use 150 epochs, 64 batches/epoch, batch 16384, 2 lags/step, learning rate 0.0003, cosine scheduling and 25-epoch saves; select among `best`, epochs 50, 100, 150. |

Reported coarse-spin checkpoints are epoch 100 at `q=2,4,16` and epoch 50 at
`q=8`. Selection uses the short Heun protocol above. Long forward simulations
use 288 trajectories, duration 500, burn-in 50 and seed 1. The sampling driver
uses the larger `q=1` pair cache for the main field/operator assessment and
creates `selected_eval.h5`, `spin_residuals.h5` and `forward.h5`.
Complete the [2D](../2D/fixed_basis/README.md) and [spin](../SoftSpinLLGChain/fixed_basis/README.md)
evaluation stages before rendering the sampling comparisons.

## 4. Conditional-score integration-by-parts checks

```bash
mkdir -p scores/output/diagnostics
python scores/cond_diagnostics.py 2d scores/output/models/v2_2d_q1_w64_d3.h5 scores/output/models/cond2d_w128_d3.h5 scores/output/diagnostics/conditional_2d.txt
SPIN_DATA=SoftSpinLLGChain/fixed_basis/output/data/spin_states_fine.h5 python scores/cond_diagnostics.py spin scores/output/models/fine_spin_q16_r1_w128.h5 scores/output/models/condspin_fine_ft.h5 scores/output/diagnostics/conditional_spin.txt
```

These produce the Appendix S3/S5 data-only checks with 20 batch means, 800000
pairs per 2D lag and 200000 pairs per spin lag. Reports include pooled
integration-by-parts residuals and standardized errors.
