"""Inputs produced by the two fixed-basis examples and stationary score trainers."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TWO = ROOT / "2D/fixed_basis/output"
SPIN = ROOT / "SoftSpinLLGChain/fixed_basis/output"
MODELS = ROOT / "scores/output/models"
TWO_DATA = Path(os.environ.get("CSM_2D_DATA", TWO / "data/sim_alpha3.h5"))
SPIN_DATA = Path(os.environ.get("SPIN_DATA", SPIN / "data/spin_states_fine.h5"))
TWO_SCORE = MODELS / "v2_2d_q1_w64_d3.h5"
SPIN_SCORE = MODELS / "fine_spin_q16_r1_w128.h5"
