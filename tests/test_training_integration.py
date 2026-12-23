"""Run each training configuration in a fresh process to isolate the trainer globals."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "variant", ["flexible_pure_dense_ffn", "flexible_predictor_dense_ffn"]
)
def test_training_round_trip(variant):
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name("smoke_training.py")), variant],
        env={
            **{k: v for k, v in os.environ.items() if not k.startswith("PADSPECTRA_")},
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        },
        check=True,
    )
