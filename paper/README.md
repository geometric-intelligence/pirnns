# Linear-to-Nonlinear Transitions in the Learning Dynamics of Recurrent Neural Networks

Code for training recurrent networks and studying how their input–output
realizations develop during learning.

[Mathematical setup](#mathematical-setup) · [Installation](#installation) ·
[Training](#training) · [Analyses and figures](#analyses-and-figures)

## Mathematical setup

### Optimal linear prediction

For a stationary input–target process, the best causal linear
predictor minimizes mean squared error over causal filters:

$$
H^\star = \underset{H}{\operatorname{argmin}}\;
\mathbb{E}\left\|y_t-\sum_{k\geq 0}H_k x_{t-k}\right\|^2.
$$

The input covariance and input–target cross-covariance determine this filter
through the Wiener–Hopf equations. A linear recurrent realization has the form

$$
h_t=Ah_{t-1}+Bx_t,\qquad \widehat y_t=Ch_t,\qquad H_k=CA^kB.
$$

We compare learned recurrent spectra and their input–output
contributions with this task-defined linear reference.

### Tasks

**Signed flip-flop.** Each input channel receives independent signed pulses
with channel-dependent pulse probabilities; its target stores the most recent pulse sign. For
unit-amplitude pulses, the stationary optimal linear filter is

$$
H_k^\star=\operatorname{diag}\!\left((1-p_1)^k,\ldots,(1-p_M)^k\right).
$$

The experiments use pulse probabilities (0.01, 0.005, 0.0025), corresponding
to predictive timescales of approximately 100, 200, and 400 steps: the exact
channel timescale is the negative reciprocal of the log of its pole. The task generator and
analytic filter are in [signed_flip_flop.py](../src/learning_dynamics/datamodules/signed_flip_flop.py).

**Filtered cubic.** Independent standard Gaussian inputs drive a normalized
cubic target through a scalar temporal filter:

$$
y_t=\rho y_{t-1}+\sqrt{1-\rho^2}\,\frac{x_t^3}{\sqrt{15}},
\qquad \rho=0.9.
$$

The Hermite decomposition

$$
x^3=3\operatorname{He}_1(x)+\operatorname{He}_3(x)
$$

separates the target into orthogonal first- and third-order contributions. In
the stationary population, their variances are 3/5 and 2/5, so the optimal linear
prediction leaves MSE 2/5. Finite validation estimates differ from this population value. The
implementation is in [filtered_polynomial.py](../src/learning_dynamics/datamodules/filtered_polynomial.py).

### Networks

The flip-flop experiments compare bias-free voltage RNNs with identity and
tanh activations at width 512. The cubic experiment uses rate RNNs at width 128,
with a normalized tanh activation and its linear limit:

$$
\phi_\beta(z)=\frac{\tanh(\beta z)}{\beta},\qquad \phi_0(z)=z.
$$

Both use leaky updates with fixed neuronal time constants:

$$
\alpha_i=1-\exp(-\Delta t/\tau_i),\qquad \tau_i=1.
$$

See [rnn.py](../src/learning_dynamics/rnns/rnn.py) and
[activations.py](../src/learning_dynamics/rnns/activations.py) for the update equations and
parameterizations.

## Installation

Download and extract the repository ZIP, then run these commands from its root.
Use Python 3.11 or newer.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-training.txt
```

To generate figures from the supplied numerical data without installing Torch,
install `requirements-figures.txt` instead. The exact tested Python 3.11 macOS
ARM64 environment is recorded in `requirements-lock-py311-macos-arm64.txt`.

## Training

Run a short CPU check of all three model/task combinations:

```sh
make smoke
```

Train the nonlinear flip-flop network or the representative cubic network:

```sh
python paper/reproduce.py train --config paper/configs/figure3_tanh.yaml --seed 0 --device cuda:0
python paper/reproduce.py train --config paper/configs/cubic_selected.yaml --seed 2 --device cuda:0
```

Use `--device cpu` for CPU execution and `--output PATH` to choose an output
directory. Training uses generated synthetic trajectories and requires no dataset
download or experiment-tracking account. All paper conditions use Adam with
learning rate 0.001.

| Experiment | Configuration | Conditions |
|---|---|---|
| Linear gain sweep | `paper/configs/figure2_gain*.yaml` | Five gains; seeds 0, 1, 2; 4,000 updates |
| Matched linear/tanh pair | `paper/configs/figure3_linear.yaml`, `figure3_tanh.yaml` | Seed 0; 4,000 updates |
| Cubic curvature sweep | `paper/configs/cubic_beta*.yaml` | Five curvature values; seeds 0, 1, 2; 5,000 updates |
| Cubic early trajectories | `paper/configs/cubic_dense_beta*.yaml` | Dense validation through 100 updates |
| Representative cubic run | `paper/configs/cubic_selected.yaml` | Initialization scale 0.5, curvature 0.5; seed 2; 8,000 updates |

Run all 48 jobs listed in [experiments.json](paper/manifests/experiments.json)
sequentially on one GPU with:

```sh
make train-paper
```

Each run writes its resolved configuration, validation curves, model weights,
checkpoints, and RNG states to `outputs/<configuration>/seed_<seed>/`.

## Analyses and figures

Regenerate all experimental figures from the supplied numerical inputs:

```sh
make verify
make figures
```

To generate a single figure:

| Result | Command | Analysis represented |
|---|---|---|
| Figure 2 | `python paper/reproduce.py figures --figure 2` | Linear learning curves, mode trajectories, and pole-relative spectral displacement |
| Figure 3 | `python paper/reproduce.py figures --figure 3` | Matched linear/nonlinear learning, origin-mode timescales, PCA geometry, and fixed points |
| Cubic appendix | `python paper/reproduce.py figures --figure cubic` | First-/third-order recovery and activation-curvature dependence |

The PDFs are written to `outputs/figure2.pdf`, `outputs/figure3.pdf`, and
`outputs/appendix_cubic.pdf`. Figure 1 is an illustrative schematic and is not
part of the computational reproduction.

The analysis inputs and figure implementations are organized as follows:

| Directory | Contents |
|---|---|
| [figure2_current](../runs_data/figure2_current/) | Representative linear trajectory and figure builder |
| [figure2_gain](../runs_data/figure2_gain/) | Gain-sweep curves, tracked task modes, and endpoint spectra |
| [figure3_mse_current](../runs_data/figure3_mse_current/) | Mode branches, matched learning curves, PCA coordinates, fixed-point arrays, and figure builders |
| [figure4_curvature_v1](../runs_data/figure4_curvature_v1/) | Cubic component de-mixing and curvature-sweep figure builders |
| [figure4_exploration](../runs_data/figure4_exploration/) | Original cubic trajectories and finite-validation reference losses |

Figure commands use the supplied analysis arrays; a complete pipeline from new
training checkpoints to the Figure 2/3 panel data is not yet included. The cubic
builder recomputes component de-mixing and across-seed summaries from supplied
curves. Its curvature traces use dense samples before step 50 and original
samples from step 50 onward; the runner checks agreement at the join.

`make verify` checks the source/data manifest and the Figure 2 seed list. To run
the task-statistics, analytic-filter, and activation tests:

```sh
python -m pip install -r requirements-test.txt
make test
```
