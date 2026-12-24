"""Complete the three elimination paths in Fig. 6(e–g) after run_spin_fine_forward.sh."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "SoftSpinLLGChain/fixed_basis"
O = S / "output/fine"


def paths():
    # The standard forward run already includes one point per library.
    for library, existing in [("targets", 3), ("q", 4), ("q + targets", 4)]:
        for n in range(1, 20):
            if n != existing:
                yield f"{library} | {n}", f"path/{library}/{n}"


def main():
    julia = [os.getenv("J", "julia"), f"--project={S}"]
    score = ROOT / "scores/output/models/fine_spin_q16_r1_w128.h5"
    dest = O / "fwd_path"
    coefs = O / "coefs_path.h5"
    evaluation = O / "spin_forward_all_sw.bson"
    if not evaluation.is_file():
        raise SystemExit("Run scores/run_spin_fine_forward.sh first.")
    dest.mkdir(exist_ok=True)
    specs = [f"{name}={O}/spin_generic.bson:{selector}" for name, selector in paths()]
    subprocess.run([*julia, S / "export_spin_coefs.jl", coefs, *specs], check=True)
    names = [name for name, _ in paths()]
    for i in range(3):
        batch = names[i::3]
        subprocess.run(
            [
                sys.executable,
                ROOT / "scores/forward_spin_torch.py",
                score,
                coefs,
                dest,
                "--init",
                O / "init.h5",
                "--names",
                ",".join(batch),
                "--scheme",
                "heun",
                "--seed",
                "2026",
            ],
            check=True,
        )
        subprocess.run(
            [
                *julia,
                "-t",
                os.getenv("THREADS", "4"),
                S / "run_spin_nn_forward_eval.jl",
                evaluation,
                *(f"{name}/iscore={dest}/{name}.h5" for name in batch),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
