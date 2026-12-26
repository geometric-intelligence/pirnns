# Learning Dynamics

*How task structure shapes computation and representations in neural networks.*

Research code for studying task-defined temporal prediction and recurrent
neural-network learning. The repository preserves the original Git history;
the Python project now lives in `code/timescales/` within one project workspace.

## Source layout

| Directory | Purpose |
| --- | --- |
| `code/timescales/timescales/` | RNNs, sequence models, synthetic tasks, training and sweeps |
| `code/timescales/scripts/` | Analysis and experiment entry points |
| `code/timescales/tests/` | Scientific and implementation checks |
| `code/timescales/paper/` | Paper reproduction runner and configurations |
| `code/timescales/experiment_results/*/source/` | Archived figure-analysis source |
| `experiments/sparsity_bcl/` | Linear NBFF regularization pilot |
| `project_site/` | Local interactive experiment notebook |
| `tools/` | Workspace verification and synchronization utilities |

The local workspace may also contain an independently versioned Overleaf paper
checkout, private rebuttal documents and experimental inputs. Those are not
part of this public code repository. Run logs, checkpoints and environments
are also excluded from Git.

## Python environment

The package is a Poetry project:

```sh
cd code/timescales
poetry install
poetry run pytest tests
```

See that directory's README and `paper/README.md` for training and analysis
commands. Run experiment commands from the directory their configuration
expects; the Python package remains in its original relative layout.

## Local experiment notebook

From this repository root:

```sh
python3 project_site/serve.py
```

Open http://127.0.0.1:8765/ . The plotting library is bundled locally. Scientific
dashboard inputs are private companion data and must be restored or linked
into the workspace before opening result pages; a code-only clone does not
contain the unpublished manuscript or run archives.

## Reproducibility

Use the same Git commit on development and execution machines. The
`transformer-timescales` branch contains the current integrated research source.
Keep environment installations and large experimental outputs outside the
tracked tree, and link logs to an appropriate data disk on execution machines.
