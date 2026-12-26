#!/usr/bin/env bash
set -euo pipefail

repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${LEARNING_DYNAMICS_PYTHON:-python}"
cd "$repository_root"

"$python_bin" src/learning_dynamics/sweep.py \
  --sweep src/learning_dynamics/sweep_configs/rnn/filtered_cubic_phase_pilot.yaml \
  --gpus 0,1,2,3

"$python_bin" scripts/analyze_filtered_polynomial_phase.py \
  runs/experiments/filtered_cubic_phase_pilot

"$python_bin" src/learning_dynamics/sweep.py \
  --sweep src/learning_dynamics/sweep_configs/rnn/filtered_polynomial_controls_pilot.yaml \
  --gpus 0,1,2,3

"$python_bin" src/learning_dynamics/sweep.py \
  --sweep src/learning_dynamics/sweep_configs/rnn/driven_resonator_pilot.yaml \
  --gpus 0,1,2,3

"$python_bin" scripts/analyze_driven_resonator_realizations.py \
  runs/experiments/driven_resonator_pilot
