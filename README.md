# Learning Dynamics

*How task structure shapes computation and representations in neural networks.*

Research code for task-defined prediction, recurrent and sequence models, and
the emergence of predictive computations during learning.

## Repository structure

```text
learning-dynamics/
├── src/learning_dynamics/   # Models, synthetic tasks, training and sweeps
│   ├── rnns/
│   ├── transformers/
│   ├── datamodules/
│   ├── language/
│   ├── configs/
│   └── sweep_configs/
├── scripts/                # Experiment launchers and analysis entry points
├── notebooks/              # Exploratory analyses and notebook exports
├── test/                   # Scientific and implementation checks
├── docs/                   # Development and experiment documentation
├── paper/                  # Figure reproduction runner and configurations
├── runs_data/              # Curated figure inputs and their analysis source
├── experiments/            # Additional experiments, including the sparsity pilot
├── project_site/           # Local interactive experiment dashboard
├── tools/                  # Checkout verification and storage linking
├── pyproject.toml
└── poetry.lock
```

The layout follows the broad organization of
[Sequential Group Composition](https://github.com/geometric-intelligence/sequential-group-composition).
See [docs/repository-layout.md](docs/repository-layout.md) for the migration map.
Private manuscript inputs, reviews, run logs, checkpoints and environments are
excluded from this public repository. Historical Git commits remain available.

## Install and test

```sh
git clone --branch transformer-timescales https://github.com/geometric-intelligence/learning-dynamics.git
cd learning-dynamics
poetry install
poetry run pytest
```

The distribution is `learning-dynamics`; Python imports use `learning_dynamics`.
Install from the repository root. Configurations live alongside the package in
`src/learning_dynamics/configs/` and `src/learning_dynamics/sweep_configs/`.

## Training and storage

Training requires existing execution storage: set `LEARNING_DYNAMICS_RUNS` to
the server data directory, or link `runs` to that directory. A fresh clone does
not automatically create a local run directory. On the configured Daisy
checkout, `runs` links to its large data disk.

```sh
poetry run python -m learning_dynamics.sweep --help
poetry run python -m learning_dynamics.train --help
```

See [paper/README.md](paper/README.md) for reproduction commands and
[docs/development.md](docs/development.md) for development notes.

## Local dashboard

```sh
python3 project_site/serve.py
```

Open http://127.0.0.1:8765/ . The plotting library is bundled locally. Result
pages require the private companion inputs already present in the research
workspace. [project_site/README.md](project_site/README.md) describes rebuilding
and checking the manuscript pages.

## Synchronization

The current integrated research branch is `transformer-timescales`. Use
`python3 tools/verify_checkout.py` to compare commits and tracked-file digests
across development and execution machines.
