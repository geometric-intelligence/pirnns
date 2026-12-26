#!/usr/bin/env bash
set -euo pipefail

repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${TIMESCALES_PYTHON:-python}"
cd "$repository_root"

"$python_bin" timescales/sweep.py \
  --sweep timescales/sweep_configs/rnn/filtered_cubic_phase_pilot.yaml \
  --gpus 0,1,2,3

"$python_bin" scripts/analyze_filtered_polynomial_phase.py \
  timescales/logs/experiments/filtered_cubic_phase_pilot

"$python_bin" timescales/sweep.py \
  --sweep timescales/sweep_configs/rnn/filtered_polynomial_controls_pilot.yaml \
  --gpus 0,1,2,3

"$python_bin" timescales/sweep.py \
  --sweep timescales/sweep_configs/rnn/driven_resonator_pilot.yaml \
  --gpus 0,1,2,3

"$python_bin" scripts/analyze_driven_resonator_realizations.py \
  timescales/logs/experiments/driven_resonator_pilot
