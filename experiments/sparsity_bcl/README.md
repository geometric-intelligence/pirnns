# Sparsity and BCL realization pilot

Executed November 21, 2026. This experiment is independent of the manuscript's
reproduction package; no paper code or figures were modified.

## Interactive local notebook

The supported dashboard is now the standalone local project site. From the
workspace root run `python3 project_site/serve.py`, then open
http://127.0.0.1:8765/experiments/sparsity-bcl/ . The homepage is
http://127.0.0.1:8765/ . It renders charts without the chat visualization runtime
or external libraries. Do not open `dashboard.template.html` directly: that
file is an authoring template with unresolved placeholders. The older inline
dashboard builder is retained as historical tooling.

The local site's real browser checks covered chart rendering, protocol and
regularizer selection, fidelity filtering, seed and λ selection, learning
trajectory and spectrum switching, and chart-driven run selection.

## Design

195 optimized networks: three protocols × 13 conditions × five paired seeds.
Each is a bias-free, 16-unit linear RNN on stationary, signed, three-bit
flip-flop with pulse probabilities `[0.01, 0.005, 0.0025]`.

1. **From scratch:** random contracting recurrence and random input/readout
   matrices, 8,000 Adam updates, followed by 1,000 lower-rate updates.
2. **Continuation:** start with the exact BCL in a random orthogonal embedding,
   train all recurrence/input/readout entries for 1,800 + 1,000 updates.
3. **Fixed BCL control:** optimize an invertible state-coordinate transform for
   1,200 updates while preserving every impulse-response coefficient exactly.

The conditions are no penalty; recurrent weight L1 with λ in
`[0.0003, 0.003, 0.03, 0.3]`; and normalized activity sparsity with λ in
`[-0.3, -0.03, -0.003, -0.0003, 0.0003, 0.003, 0.03, 0.3]`.
Initialization is identical across conditions within a seed and protocol.

## Objective and constraints

The recurrence is `h[t] = A h[t-1] + B x[t]`, with output `C h[t]`.
This is equivalent to the project's linear leaky RNN using
`W_rec = (A - (1-alpha) I)/alpha`, `W_in = B/alpha`,
`alpha = 1-exp(-0.1)`, and unit readout scale.

For white pulse covariance `P = diag(p)`, the stationary hidden covariance
satisfies `S = A S A.T + B P B.T`. Differentiable Smith doubling evaluates
65,536 impulse-response terms. For each channel j,
`K[:,j] = solve(I - (1-p[j])*A, B[:,j]*p[j])` is its cross covariance
with the analytic BCL. Exact population prediction discrepancy is

`D = (trace(C S C.T) - 2 trace(C K) + sum(1/(2-p))) / 3`.

Population task MSE is `D + mean((1-p)/(2-p))`; the BCL MSE is
0.49853617404202155. Thus this is training on the exact stationary NBFF
squared-error objective, rather than finite-sequence BPTT or distillation
on sampled BCL targets.

The weight penalty is `mean(abs(W_rec))`. The signed activity penalty is
`sum(rms)/(sqrt(N)*norm(rms))`, where `rms = sqrt(diag(S))`. It is a bounded,
scale-normalized penalty on neuron RMS recruitment, **not raw per-timestep
activation L1**. Negative coefficients favor distributed recruitment.
Weight coefficients and activity coefficients have different units and
should not be compared directly.

Free networks are projected to `||A||_2 <= 0.9995` after each update, and
input/readout Frobenius norms are capped at 8. Adam initially uses 0.0001,
with per-run gradient norm clipping at 1. A finishing stage reduces its rate
linearly from 0.00001 to 0.000001. The original endpoints are retained in
`before_polish*` files. No seeds were removed or selected by performance.

The fixed-operator control constrains coordinate-transform singular values
to `[0.25,4]`. Its objective adds `0.01*||T-T_initial||_F^2/N` to λ times
the chosen penalty. Its λ sweep trades against this displacement cost;
it is a feasibility control, not a test of discovering the BCL from scratch.
The control may be nonnormal and is not subject to the free network's
contraction projection; its eigenvalues stay fixed and stable.

## Findings

The pilot supports a family of near-equivalent predictors with different
weight magnitude and neuron recruitment. It also demonstrates that covariance
participation ratio can vary without a change in the minimal predictive order.

From random initialization, seed means are:

| Condition | Excess MSE | Covariance PR | Neuron-energy participation |
| --- | ---: | ---: | ---: |
| No penalty | 0.0000201 | 2.994 | 11.544 |
| Weight L1, λ=0.3 | 0.0000417 | 3.068 | 6.542 |
| Activity ratio, λ=-0.3 | 0.00100 | 3.216 | 15.955 |
| Activity ratio, λ=0.03 | 0.000502 | 2.184 | 6.611 |
| Activity ratio, λ=0.3 | 0.00847 | 1.510 | 5.560 |

Weight L1 at λ=0.3 reduces mean absolute recurrent weight from about 0.278
to 0.029. All five seeds have excess MSE below 0.0001. Strong activity
penalties have larger seed variability and prediction costs; equal
performance should not be assumed from these mean values.

In the exact-BCL controls, signed activity penalties move mean neuron-energy
participation from approximately 1.04 to 16.00, and covariance PR from 1.03
to 2.88 at opposite sweep endpoints. The predictor remains exactly BCL and
its minimal order remains three. Covariance PR is sensitive to state scaling;
lower PR does not establish a reduction in minimal order. Negative activity
penalties mostly distribute existing computations across neurons, rather
than creating many new predictive dimensions.

These are finite-optimization, small-network results under explicit stability
and norm constraints. They do not yet establish the effect in the original
width-512 stochastic-training regime or convergence to a global optimum.

## Validation

Independent held-out simulation uses 96 shared trajectories, 2,400 burn-in
steps and 6,000 scored steps each. The sampled BCL MSE is 0.492265 with
trajectory-level SE 0.004917; it is consistent with the stationary analytic
value. Population and held-out prediction discrepancies agree within six
trajectory-level standard errors plus numerical tolerance for every model.
The fixed-operator control's largest held-out discrepancy is below 2e-27.

SciPy's independent discrete Lyapunov solver matches the differentiable
covariance calculation to roughly 1e-14. A finite-difference directional
derivative checks gradients through covariance, cross covariance and both
penalties. `verify.py` also checks run completeness, stability, PR bounds,
and fixed-operator identities.

The dashboard includes protocol and penalty selection, a performance gate,
individual seeds, optimization trajectories, and hidden-covariance and
input-weighted Hankel spectra. Overview marks show all five individual seeds,
without fitted curves or connections across λ. The default discrepancy gate is a descriptive tolerance of 0.001,
not a statistical equivalence test. Filtering is off initially.

## Reproduce

Requires Python 3.11+, NumPy, SciPy and PyTorch (tested using the existing
Python 3.11 release environment with Torch 2.15.0). Run from the workspace:

```sh
python experiments/sparsity_bcl/run_pilot.py
python experiments/sparsity_bcl/polish.py experiments/sparsity_bcl/results
python experiments/sparsity_bcl/run_pilot.py --initialization random --steps 8000 --output experiments/sparsity_bcl/results/from_scratch
python experiments/sparsity_bcl/polish.py experiments/sparsity_bcl/results/from_scratch
python experiments/sparsity_bcl/run_controls.py
python experiments/sparsity_bcl/verify.py
python experiments/sparsity_bcl/build_dashboard.py /absolute/path/dashboard.html
```

The polishing command refuses to apply twice. Rerunning the training driver
creates a fresh results file and permits a fresh polish. Raw models, initial
endpoints, complete traces, compact dashboard data, and a per-run CSV live in
`results/`. Dashboard source is `dashboard.template.html`; its browser code
contains no remote data calls. Charts use the pinned visualization runtime.
`validate_dashboard.mjs` checks actual controls against DOM stubs and writes
representative configurations for the visualization validator. It does not
claim browser rendering was inspected.
