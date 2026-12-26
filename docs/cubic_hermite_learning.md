# Cubic Hermite Learning: Experiment Specification

**Status:** Draft for review  
**Implementation status:** No implementation or experiment launch authorized yet  
**Primary experiment family:** Memoryless scalar regression under a Gaussian input distribution  
**Working experiment name:** `cubic_hermite_learning`

## 1. Executive summary

This experiment asks whether a small neural network trained by gradient-based
optimization learns a cubic target through a lower-functional-order intermediate.
The primary task is

\[
X\sim\mathcal N(0,1),\qquad Y=X^3,
\]

with a two-hidden-layer tanh MLP trained using population-like MSE. The learned
function is repeatedly projected onto probabilists' Hermite polynomials. Because

\[
X^3=3H_1(X)+H_3(X),
\]

the central observable is whether the first-order component approaches its target
substantially before the third-order component.

The experiment has four scientific purposes:

1. Test whether the network passes through the optimal linear predictor
   \(f(x)=3x\) before learning the nonlinear residual \(H_3(x)=x^3-3x\).
2. Separate smooth, rate-separated learning from a genuinely stage-like transition.
3. Test whether an already-learned first-order component facilitates subsequent
   acquisition of the third-order component.
4. Determine whether any separation is explained by a fixed lazy/kernel regime or
   requires feature learning.

This is the zero-memory, single-output counterpart of the project's existing
filtered-Hermite experiments. It isolates functional-order acquisition from
recurrence, temporal filtering, and competition among output channels.

## 2. Scope and non-goals

### 2.1 In scope

- Scalar Gaussian regression with exactly known population Hermite structure.
- End-to-end MLP training trajectories, not only final performance.
- Hermite orders \(0\) through \(8\) for the cubic experiments.
- Direct comparison of Hermite and monomial coordinates.
- Pure-order, mixed-order, optimizer, width, initialization, and lazy-feature
  controls.
- Multiple paired random seeds.
- Explicit treatment of acquisition latency, plateaus, abruptness, leakage, and
  right-censoring.

### 2.2 Out of scope for the primary experiment

- Claims about recurrent dynamical timescales or spectral timescale matching.
- Claims about individual hidden units as uniquely identifiable mechanisms.
- High-dimensional Gaussian inputs.
- Classification losses or non-Gaussian input distributions.
- Launching the full sweep before the numerical and expressivity gates pass.

The term **acquisition timescale** in this document means optimization time measured
in parameter-update steps. It must not be conflated with a task memory timescale or
an autonomous network dynamical timescale.

## 3. Mathematical conventions

### 3.1 Hermite bases

The unnormalized probabilists' Hermite polynomials satisfy

\[
H_0(x)=1,\quad H_1(x)=x,\quad H_2(x)=x^2-1,\quad
H_3(x)=x^3-3x,
\]

and

\[
\mathbb E[H_m(X)H_n(X)]=n!\,\delta_{mn}.
\]

For a square-integrable learned function

\[
f_t(x)=\sum_{n=0}^{\infty}a_n(t)H_n(x),
\]

the population coefficient is

\[
a_n(t)=\frac{1}{n!}\mathbb E[f_t(X)H_n(X)].
\]

The project normally uses normalized Hermite functions

\[
\phi_n(x)=\frac{H_n(x)}{\sqrt{n!}},
\qquad
\mathbb E[\phi_m(X)\phi_n(X)]=\delta_{mn}.
\]

The corresponding normalized coefficient is

\[
b_n(t)=\mathbb E[f_t(X)\phi_n(X)]=\sqrt{n!}\,a_n(t).
\]

Both conventions will be saved. Plots intended to match the motivating question
will show \(a_n\); energy and cross-order comparisons will use \(b_n\).

### 3.2 Cubic target and loss landmarks

For \(y=x^3\),

\[
a_1^*=3,\qquad a_3^*=1,
\]

or, in the normalized basis,

\[
b_1^*=3,\qquad b_3^*=\sqrt 6.
\]

All other target coefficients are zero. Population MSE decomposes as

\[
L(t)=\mathbb E[(f_t(X)-X^3)^2]
=\sum_{n=0}^{\infty}n!\,[a_n(t)-a_n^*]^2
=\sum_{n=0}^{\infty}[b_n(t)-b_n^*]^2.
\]

Important reference values are

\[
L(f=0)=\mathbb E[X^6]=15,
\]

and

\[
L(f=3x)=\mathbb E[H_3(X)^2]=3!=6.
\]

Thus the optimal linear predictor captures \(9/15=60\%\) of the target energy.
A loss trajectory near \(6\), accompanied by \(a_1\approx3\) and \(a_3\approx0\),
is the clean signature of a transient optimal-linear solution.

### 3.3 Hermite versus monomial coordinates

Within the odd degree-three projection,

\[
a_1H_1+a_3H_3=(a_1-3a_3)x+a_3x^3.
\]

Define the derived monomial coordinates

\[
c_x(t)=a_1(t)-3a_3(t),\qquad c_{x^3}(t)=a_3(t).
\]

If \(a_1\) stays at \(3\) while \(a_3\) rises from \(0\) to \(1\), the same
function-space trajectory can be described in two equivalent ways:

- Hermite coordinates: retain \(3H_1\) and add \(H_3\).
- Monomial coordinates: decrease the explicit \(x\) coefficient from \(3\) to
  \(0\) while increasing the \(x^3\) coefficient from \(0\) to \(1\).

These are not distinct function-level mechanisms. Any claim about preserving versus
repurposing internal features requires an intervention or representation-level
analysis described in Section 12.

## 4. Research questions and hypotheses

### RQ1: Is functional-order acquisition sequential?

**Sequential-acquisition hypothesis:** For the cubic target, the first-order
component reaches its target before the third-order component across most random
seeds.

Primary evidence:

- Positive paired acquisition lag \(\Delta t_{50}=t_{50}^{(3)}-t_{50}^{(1)}\).
- A nonzero interval in which \(H_1\) is at least 90% acquired while \(H_3\) is less
  than 10% acquired.
- Prediction snapshots resembling \(3x\) during that interval.
- MSE near the population linear benchmark \(6\).

### RQ2: Is the separation smooth or stage-like?

**Smooth rate-separation hypothesis:** Both components begin improving early, but
\(H_1\) has a much shorter acquisition time than \(H_3\).

**Stage-like hypothesis:** \(H_1\) reaches a sustained plateau near its target,
followed by a relatively short transition in which \(H_3\) is acquired.

Sequential and stage-like are not mutually exclusive labels. The analysis will use
two axes:

1. **Ordering:** which order is acquired first and by how much.
2. **Shape:** whether the later component changes smoothly or after a sustained
   plateau with a comparatively abrupt transition.

No single composite "staircaseness" score will be used.

### RQ3: Does the linear component facilitate learning of the cubic residual?

**Linear-foothold hypothesis:** Holding the \(H_3\) target coefficient fixed,
increasing the target's \(H_1\) coefficient reduces the acquisition time of \(H_3\)
or produces a more abrupt \(H_3\) transition.

The main control family is

\[
y=c_1H_1(x)+H_3(x),
\]

with a prespecified sweep over \(c_1\).

### RQ4: Is the phenomenon present in a fixed-feature regime?

**Lazy-rate hypothesis:** A frozen-feature or initialization-linearized model shows
similar ordering, implying that much of the separation is an initialization-kernel
effect.

**Feature-learning hypothesis:** The full network shows a plateau, late acceleration,
or final performance that the frozen-feature and linearized controls do not reproduce,
accompanied by material parameter, feature, or empirical-NTK change.

### RQ5: Does acquisition generalize beyond orders one and three?

**Low-to-high-order hypothesis:** For an equal-energy target composed of
\(\phi_1,\phi_3,\phi_5\), acquisition times increase systematically with functional
order.

## 5. Primary model specification

### 5.1 Architecture

Primary network:

```text
scalar input
  -> Linear(1, 128)
  -> Tanh
  -> Linear(128, 128)
  -> Tanh
  -> Linear(128, 1)
```

Terminology: this is a two-hidden-layer MLP with three affine layers.

Primary architectural choices:

- Activation: `tanh`.
- Hidden width: 128 in both hidden layers.
- Output activation: identity.
- Biases: disabled in the primary odd-target assay.
- Training precision: float32 parameters with float64 metric accumulation unless a
  quadrature-convergence test indicates that float64 training is necessary.

The bias-free primary model is an odd function for all parameter values. This removes
irrelevant even-order drift and makes the \(H_1\) versus \(H_3\) comparison maximally
clean. A zero-initialized, trainable-bias condition will be run as a robustness
control because the existing instantaneous feature assay uses standard biased linear
layers.

### 5.2 Initialization

For affine layer \(\ell\), initialize

\[
W_{ij}^{(\ell)}\sim\mathcal N\left(0,
\frac{s^2}{\operatorname{fan\_in}_\ell}\right),
\]

where \(s\) is the initialization-scale multiplier.

Primary value:

\[
s=1.
\]

All biases, when present, initialize to zero. Target conditions with the same model
seed must begin from bitwise-identical parameters.

### 5.3 Parameter-count and initialization logging

Every run will save:

- Total and trainable parameter count.
- Per-layer weight norms at initialization.
- Initial output variance under the evaluation measure.
- Initial coefficients \(a_0,\ldots,a_8\) and \(b_0,\ldots,b_8\).
- The complete initial state dictionary or a hash plus reproducible seed.

## 6. Data and population-objective specification

### 6.1 Primary training measure

Because the input is one-dimensional and Gaussian, the primary population-like
training loss will use deterministic Gauss-Hermite quadrature rather than a finite
random training sample. This prevents empirical nonorthogonality between \(H_1\) and
\(H_3\) from masquerading as functional-order coupling.

Recommended primary rule:

- 256-point probabilists' Gauss-Hermite quadrature.
- Nodes and weights computed in float64 using a numerically stable routine such as
  `scipy.special.roots_hermitenorm`.
- Weights normalized so that

  \[
  \mathbb E[g(X)]\approx\frac{1}{\sqrt{2\pi}}
  \sum_i w_i g(x_i).
  \]

- One weighted full-batch optimizer update per training step.

Quadrature orders 128, 256, and 512 will be compared during method validation. The
lowest order agreeing with the next two on coefficient trajectories and final MSE
within the tolerances in Section 14 will be retained.

### 6.2 Independent Monte Carlo evaluation set

To verify that quadrature training has not produced a node-specific artifact, every
run will also be evaluated on a fixed, independent Gaussian Monte Carlo set:

- Total evaluation size: 65,536.
- Constructed as 32,768 independent draws and their negatives.
- Fixed evaluation seed shared by every condition.
- Never used for model selection, gradient computation, or learning-rate tuning.
- Evaluated in chunks to bound memory use.

Antithetic pairing reduces parity-related estimator noise. All final reported results
must agree qualitatively between quadrature and Monte Carlo evaluation.

### 6.3 Monte Carlo training robustness control

After the primary result is established, selected conditions will be repeated using
a conventional fixed Gaussian training dataset:

- Total training size: 65,536 antithetic points.
- Very large minibatch or gradient accumulation producing an exact full-dataset
  update.
- Dataset seeds paired across target conditions.
- Same initialization and optimizer settings as the matched quadrature condition.

This control determines whether the phenomenon survives ordinary empirical-risk
training.

### 6.4 No clipping of inputs or targets

Inputs and cubic targets will not be clipped. Prediction plots may restrict the
display domain, but all loss and coefficient estimates use the full Gaussian measure.

## 7. Target conditions

### 7.1 Primary three-target panel

| Condition | Target | Purpose | Target variance |
|---|---|---|---:|
| `linear_only` | \(3H_1=3x\) | Reference acquisition of the optimal linear component | 9 |
| `residual_only` | \(H_3=x^3-3x\) | Tests third-order learning without a linear foothold | 6 |
| `cubic_mixture` | \(3H_1+H_3=x^3\) | Main experiment | 15 |

The \(H_3\) coefficient is exactly one in both `residual_only` and `cubic_mixture`.
This is intentional: the comparison asks whether adding a linear target component
changes acquisition of the same nonlinear residual.

### 7.2 Linear-foothold dose-response panel

Train on

\[
y=c_1H_1+H_3
\]

with

\[
c_1\in\{0,\ 0.75,\ 1.5,\ 2.25,\ 3.0\}.
\]

The endpoints reuse `residual_only` and `cubic_mixture`. The primary outcome is
\(H_3\) acquisition time as a function of \(c_1\), with the \(H_3\) target amplitude
held fixed.

An optional matched-total-variance panel may be added later, but it must not replace
the fixed-residual-amplitude panel because normalizing every target would change the
causal quantity of interest.

### 7.3 Higher-order panel

For the \(H_1/H_3/H_5\) extension, use normalized features so that each component
has unit variance:

| Condition | Target |
|---|---|
| `phi1_only` | \(\phi_1\) |
| `phi3_only` | \(\phi_3\) |
| `phi5_only` | \(\phi_5\) |
| `phi135_equal` | \(\phi_1+\phi_3+\phi_5\) |

The isolated conditions distinguish intrinsic order difficulty from competition
within a mixed target. Equal coefficients of unnormalized \(H_n\) must not be used
for this comparison because their variances are \(n!\); equal unnormalized
coefficients would give component energies \(1,6,120\).

A raw \(x^5\) target may be added as a secondary natural-polynomial analogue only
after the equal-energy panel is complete. It has substantially heavier tail moments
and is not the clean primary order comparison.

## 8. Optimizer and training schedule

### 8.1 Primary optimizer

- Optimizer: Adam.
- Learning rate: \(10^{-3}\).
- Betas: \((0.9,0.999)\).
- Epsilon: framework default, saved explicitly in the run configuration.
- Weight decay: zero.
- Learning-rate scheduler: none.
- Gradient clipping: disabled in the primary experiment.
- Maximum steps: 5,000 for cubic targets.

Gradient norms will be logged before any optional clipping. If the pilot is unstable,
the first remedy is a smaller learning rate. A clipped-gradient condition may be
included as a robustness control, but clipping must not silently enter the primary
trajectory because it can itself create apparent stages.

### 8.2 Full-batch gradient-descent control

Use ordinary full-batch gradient descent with momentum zero. Select one learning rate
from a prespecified pilot grid

\[
\eta\in\{10^{-4},3\times10^{-4},10^{-3},3\times10^{-3},10^{-2}\}
\]

using only the designated pilot seed. Selection criterion:

1. Stable for 5,000 steps.
2. Reaches the cubic expressivity gate in Section 14.
3. Among qualifying rates, choose the largest rate that does not produce persistent
   coefficient oscillation or loss increases.

Once selected, the gradient-descent learning rate is locked across confirmatory
seeds and target conditions.

### 8.3 Higher-order horizon

The \(H_5\) experiments will use a provisional 20,000-step horizon. The horizon may
be revised after the single-seed pilot, but it must then be locked before multi-seed
confirmation. Runs that do not acquire a component by the horizon are right-censored,
not silently discarded.

### 8.4 Metric and model checkpoints

Metrics are evaluated at:

- Every 5 steps from step 0 through 500.
- Every 25 steps from step 500 through the final step.
- The final step regardless of divisibility.

Model state dictionaries are saved at:

- Step 0.
- Every 100 steps.
- The final step.
- Event-selected checkpoints identified after training for plotting or continuation.

If event-selected states were not saved exactly, use the nearest earlier saved model
and record the step discrepancy. The implementation may instead save lightweight
model states at every metric checkpoint if storage estimates make that preferable.

## 9. Seeds, pairing, and experimental unit

### 9.1 Experimental unit

One independently initialized network trained on one target condition is one run.
The model initialization seed is the primary replicate index.

### 9.2 Pairing

For each model seed:

- All target conditions start from the same initial parameters.
- All conditions use identical quadrature nodes and weights.
- Monte Carlo robustness conditions use the same paired training dataset.
- Evaluation points are shared across all runs.

This pairing allows within-initialization comparisons of \(H_3\) acquisition with
and without an \(H_1\) foothold.

### 9.3 Seed counts

- Smoke test: 1 seed.
- Discovery pilot: 3 seeds.
- Primary confirmation: 10 seeds.
- Large regime sweep: 5 seeds per cell.
- Any claim about stage frequency must report the number of qualifying seeds, not
  only an averaged curve.

The exact integer seed list will be written into every sweep specification before
launch. Seeds will not be replaced because a run looks atypical; failed numerical
runs remain in the failure-rate denominator.

## 10. Quantities saved at every metric checkpoint

### 10.1 Core performance

- Optimization step.
- Wall-clock time.
- Weighted quadrature training MSE.
- Independent Monte Carlo MSE at scheduled Monte Carlo checkpoints.
- MSE against `linear_only`, `residual_only`, and the active target when relevant.
- Gradient norm and per-layer gradient norms.

### 10.2 Functional coefficients

For \(n=0,\ldots,8\):

- Unnormalized coefficient \(a_n(t)\).
- Normalized coefficient \(b_n(t)=\sqrt{n!}a_n(t)\).
- Target coefficients \(a_n^*\) and \(b_n^*\).
- Per-order target error contribution

  \[
  E_n(t)=n![a_n(t)-a_n^*]^2=[b_n(t)-b_n^*]^2.
  \]

- Output energy \(b_n(t)^2\).

For the higher-order experiment, extend the saved range through at least \(n=12\).

### 10.3 Derived cubic coordinates

- \(c_x(t)=a_1(t)-3a_3(t)\).
- \(c_{x^3}(t)=a_3(t)\).
- Coefficients of the post-plateau function increment when a plateau checkpoint is
  defined.

### 10.4 Truncation and Parseval diagnostics

Save

\[
E_{>8}(t)=L(t)-\sum_{n=0}^{8}E_n(t).
\]

This is the functional error not explained by the recorded orders. Under exact
population integration it is nonnegative. Small negative values within numerical
tolerance may occur; larger negative values indicate an estimator or normalization
bug.

Also save the reconstruction discrepancy between direct MSE and the truncated sum.

### 10.5 Parameter-change diagnostics

- Total parameter displacement \(\|\theta_t-\theta_0\|_2\).
- Relative displacement \(\|\theta_t-\theta_0\|_2/\max(\|\theta_0\|_2,\epsilon)\).
- The same quantities per layer.
- Parameter norm per layer.
- Bias norm for biased controls.

Relative displacement will not be compared across initialization scales without also
reporting absolute displacement, because division by a small initial norm can create
a mechanically large ratio.

## 11. Acquisition and stage metrics

### 11.1 Normalized progress

For an active target order \(n\), define coefficient-error progress relative to the
run's own initialization:

\[
p_n(t)=1-
\frac{|b_n(t)-b_n^*|}
{|b_n(0)-b_n^*|}.
\]

Properties:

- \(p_n(0)=0\).
- \(p_n=1\) at the target coefficient.
- Negative values are retained if training initially moves away from the target.
- Values are not clipped for analysis.

If the initialization denominator is below a numerical tolerance, the run/order is
flagged and a target-scale normalization is used as a documented fallback.

### 11.2 Persistent acquisition times

For \(q\in\{0.1,0.5,0.9\}\), define \(t_q^{(n)}\) as the first metric checkpoint at
which \(p_n\ge q\) for three consecutive metric evaluations.

Save:

- \(t_{10}^{(n)}\), \(t_{50}^{(n)}\), and \(t_{90}^{(n)}\).
- Whether each value is observed or right-censored.
- Transition width

  \[
  W_n=t_{90}^{(n)}-t_{10}^{(n)}.
  \]

### 11.3 Ordering metrics

Primary paired lag:

\[
\Delta t_{50}=t_{50}^{(3)}-t_{50}^{(1)}.
\]

Also report \(\Delta t_{10}\) and \(\Delta t_{90}\).

Define the clean linear-first interval

\[
D_{\mathrm{linear}}=
\max\left(0,t_{10}^{(3)}-t_{90}^{(1)}\right).
\]

During this interval, report:

- Median relative \(H_1\) coefficient error.
- Median \(H_3\) progress.
- Median MSE distance from the theoretical linear benchmark \(6\).
- Prediction distance from \(3x\) under the Gaussian measure.

### 11.4 Shape and abruptness metrics

Let

\[
e_3(t)=\max\left(|b_3(t)-b_3^*|,10^{-12}\right).
\]

When the relevant intervals contain at least five metric checkpoints, estimate:

- \(k_{\mathrm{plateau}}\): minus the ordinary-least-squares slope of
  \(\log e_3(t)\) over \([t_{90}^{(1)},t_{10}^{(3)}]\).
- \(k_{\mathrm{transition}}\): minus the corresponding slope over
  \([t_{10}^{(3)},t_{90}^{(3)}]\).
- Acceleration ratio

  \[
  A_3=\frac{k_{\mathrm{transition}}}
  {\max(k_{\mathrm{plateau}},1/T_{\max})},
  \]

  where \(T_{\max}\) is the fixed training horizon.

Report separately:

- \(H_3\) transition width \(W_3\).
- Plateau duration \(D_{\mathrm{linear}}\).
- Ratio \(D_{\mathrm{linear}}/W_3\), when both are defined.
- Fraction of total \(H_3\) coefficient improvement occurring in the largest 10% of
  checkpoint-to-checkpoint changes.
- Early and late slopes of log coefficient error using prespecified windows bounded
  by \(t_{10}^{(3)}\) and \(t_{90}^{(3)}\).

These quantities remain separate in tables and saved summaries.

### 11.5 Interpretation rules

The final report may use the following labels:

- **Sequential:** the paired bootstrap interval for median \(\Delta t_{50}\) is
  strictly positive and at least 70% of uncensored seeds have
  \(\Delta t_{50}>0\).
- **Strong linear-first sequential:** at least 70% of seeds have
  \(t_{90}^{(1)}<t_{10}^{(3)}\).
- **Parallel-compatible:** the bootstrap interval for median \(\Delta t_{50}\)
  includes zero and there is no reproducible linear-first interval.
- **Stage-like qualifier:** the result is strong linear-first sequential, the median
  \(D_{\mathrm{linear}}\) is at least as long as the median \(W_3\), and the late
  acceleration ratio has median \(A_3\ge3\).

If fewer than 70% of seeds acquire both active components by the fixed horizon, the
condition is labeled **incomplete/right-censored** rather than parallel or
stage-like. The observed ordering, acquisition fractions, and lag lower bounds are
still reported.

The report must still show the underlying metrics. A label cannot replace the
per-seed curves or be assigned from an averaged loss curve alone.

## 12. Internal-mechanism follow-up

This phase is contingent on finding a reproducible linear-first interval. It asks
whether the unconstrained network preserves early linear features and recruits new
features, or repurposes existing features through internal cancellation.

### 12.1 Post-plateau function increment

For each qualifying seed, define \(t_0=t_{90}^{(1)}\) and compute

\[
\Delta f_t(x)=f_t(x)-f_{t_0}(x).
\]

Project \(\Delta f_t\) onto Hermite orders \(0\) through \(8\). If the output-level
trajectory is a clean residual acquisition, then

\[
\Delta a_1(t)\approx0,
\qquad
\Delta a_3(t)\rightarrow1.
\]

This establishes the functional update but cannot uniquely identify which hidden
features implemented it.

### 12.2 Last-hidden-feature projections

Let \(z_j(x,t)\) be unit \(j\) of the final hidden layer and \(v_j(t)\) its output
weight. Save

\[
q_{jn}(t)=\mathbb E[z_j(X,t)\phi_n(X)]
\]

and the readout-weighted contribution \(v_j(t)q_{jn}(t)\) for selected checkpoints.

Analyze:

- Persistence of the subspace carrying early \(H_1\) projection.
- Emergence of new \(H_3\)-aligned feature directions.
- Redistribution of output weights among existing directions.
- Principal-angle or CCA alignment of feature subspaces between initialization,
  linear plateau, \(H_3\) transition, and final state.

Per-unit stories will be treated as descriptive because unit permutation and hidden
basis symmetries make them non-identifiable.

### 12.3 Plateau continuation interventions

From the same plateau checkpoint, compare:

1. **Normal continuation:** all parameters remain trainable.
2. **Frozen-hidden continuation:** freeze both hidden layers and train only the
   readout. This tests whether adequate cubic features already exist at the plateau.
3. **Frozen-old-network residual branch:** freeze the plateau network and add a
   zero-output-initialized MLP branch trained on the remaining target error. This
   explicitly tests the sufficiency of additive residual recruitment.

These are counterfactual interventions. They test possible mechanisms but do not by
themselves prove that the unconstrained network used the same mechanism.

## 13. Lazy versus feature-learning regime sweep

### 13.1 Factorial sweep

For the `cubic_mixture` target, sweep:

- Width \(\in\{32,128,512\}\).
- Initialization scale \(s\in\{0.1,0.3,1.0,3.0\}\).
- Optimizer \(\in\{\text{Adam},\text{full-batch GD}\}\).
- Five paired seeds per cell.

This gives 120 primary regime-sweep runs. Learning rates are selected only in the
pilot and then locked by optimizer. If a cell is unstable at the locked rate, report
the failure; do not silently substitute a different rate for that cell in the main
factorial comparison.

### 13.2 Fixed-feature and linearized controls

At selected width-128 anchors \(s\in\{0.1,1.0,3.0\}\):

- Train only the final readout from initialization.
- Train the initialization-linearized model under full-batch gradient descent.
- Compute empirical-NTK drift on a fixed 128-point quadrature probe at
  initialization, the linear plateau, the middle of the \(H_3\) transition, and the
  final checkpoint.

The empirical-NTK drift statistic is

\[
\frac{\|K_t-K_0\|_F}{\max(\|K_0\|_F,\epsilon)}.
\]

Interpretation must combine functional trajectories with parameter displacement and
kernel drift; width alone is not sufficient evidence of laziness.

### 13.3 Learning-rate sensitivity

Learning rate will not be crossed with every width and initialization cell in the
first regime sweep. Instead, at the width-128, scale-1 anchor, run each optimizer at

\[
\eta\in\{0.3\eta_0,\eta_0,3\eta_0\},
\]

where \(\eta_0\) is that optimizer's locked baseline learning rate, with five paired
seeds per cell. This adds 30 runs before any reuse. Report acquisition timing both in
raw optimizer steps and, as a sensitivity visualization only, against
learning-rate-rescaled time \(\eta t\).

If ordering or stage metrics change qualitatively across this threefold range,
expand the learning-rate grid before making an optimizer-level claim. Learning-rate
rescaling cannot be used to conceal instability or nonconvergence.

## 14. Method validation and launch gates

### 14.1 Analytic coefficient-estimator tests

Before any training sweep, the estimator must recover the following functions:

| Function | Nonzero unnormalized coefficients |
|---|---|
| \(0\) | none |
| \(3x\) | \(a_1=3\) |
| \(H_3\) | \(a_3=1\) |
| \(x^3\) | \(a_1=3,a_3=1\) |
| \(2H_1-0.5H_3+0.25H_5\) | \(a_1=2,a_3=-0.5,a_5=0.25\) |

Required tolerances:

- Quadrature active-coefficient absolute error \(\le10^{-10}\) in float64 for the
  analytic polynomial tests.
- Quadrature inactive coefficients through order 12 have absolute error
  \(\le10^{-10}\).
- Monte Carlo estimates include the analytic value within an estimated 95% interval
  or meet a prespecified absolute tolerance supported by repeated evaluation draws.

### 14.2 Loss-decomposition tests

- Direct population loss of \(f=0\) against \(x^3\) equals 15.
- Direct population loss of \(f=3x\) against \(x^3\) equals 6.
- Direct loss and complete analytic Hermite sum agree for test polynomials.
- Derived monomial coordinates satisfy
  \(a_1H_1+a_3H_3=(a_1-3a_3)x+a_3x^3\) on random inputs.

### 14.3 Symmetry tests

For the bias-free model:

- Verify \(f(-x)=-f(x)\) numerically at initialization and after an optimizer step.
- Verify even coefficients remain within numerical tolerance.

For the trainable-bias control:

- Verify the paired population-like objective gives zero population bias gradient at
  an exactly odd model, within numerical tolerance.
- Save any observed even-order leakage rather than forcing it to zero in analysis.

### 14.4 Quadrature-convergence gate

For one representative trained checkpoint, coefficient estimates and population MSE
from 128-, 256-, and 512-point rules must agree to:

- Relative MSE tolerance: \(10^{-4}\), or a stricter empirically stable tolerance.
- Active coefficient absolute tolerance: \(10^{-5}\).
- No qualitative change in the inferred acquisition ordering.

If these fail, increase quadrature order or use adaptive integration before launching
confirmatory runs.

### 14.5 Expressivity and horizon gate

The primary tanh baseline must demonstrate that the model can substantially learn the
population cubic target before acquisition timing is interpreted. Provisional gate:

- Final \(|a_1-3|/3\le0.05\).
- Final \(|a_3-1|\le0.10\).
- Final unexplained error above order 8 is less than 5% of target energy.
- Terminal loss slope indicates convergence rather than clear right-censoring.

If this gate fails, extend the horizon or width using the pilot seed, then lock the
revised choice before the multi-seed run. Do not interpret failure to reach \(a_3=1\)
as evidence for a permanent stage without first establishing model and optimization
capacity.

### 14.6 Reproducibility tests

- Repeating a run with the same configuration and seeds reproduces the saved metric
  trajectory within deterministic-backend tolerance.
- Resuming from a checkpoint reproduces an uninterrupted continuation.
- Paired target runs begin from identical parameter hashes.
- Configuration, code revision, package versions, device, and precision are saved.

## 15. Primary figures

### Figure 1: Cubic acquisition trajectory

For each seed and aggregated across seeds:

- Panel A: MSE versus optimizer step, with horizontal lines at 15 and 6.
- Panel B: \(a_1(t)\) and \(a_3(t)\), with target lines at 3 and 1.
- Panel C: normalized progress \(p_1(t)\) and \(p_3(t)\).
- Panel D: per-order error contributions \(E_1(t)\), \(E_3(t)\), and \(E_{>8}(t)\)
  on a log scale.

Show thin per-seed curves and a median with interquartile band. Do not rely only on
the mean curve.

### Figure 2: Equivalent coordinate descriptions

- Panel A: Hermite coordinates \(a_1,a_3\).
- Panel B: monomial coordinates \(c_x=a_1-3a_3\) and \(c_{x^3}=a_3\).
- Panel C: coefficients of \(\Delta f_t=f_t-f_{t_0}\) after the linear plateau.

The caption must explicitly state that "adding \(H_3\)" and "adding \(x^3\) while
subtracting \(3x\)" are identical descriptions of the same function-space update.

### Figure 3: Function snapshots

Plot \(f_t(x)\), \(x^3\), and \(3x\) over \([-3.5,3.5]\) at event-based checkpoints:

- Initialization.
- \(t_{50}^{(1)}\).
- \(t_{90}^{(1)}\).
- \(t_{10}^{(3)}\).
- \(t_{50}^{(3)}\).
- \(t_{90}^{(3)}\).
- Final.

Deduplicate coincident checkpoints. A secondary panel should plot
\(f_t(x)-3x\) against \(H_3(x)\). The display range is for readability only; all
metrics continue to use the full Gaussian measure.

### Figure 4: Linear-foothold control

- \(H_3\) progress curves for each \(c_1\).
- Paired \(t_{50}^{(3)}\) and \(t_{90}^{(3)}\) versus \(c_1\).
- Plateau duration and transition width versus \(c_1\).
- Pure \(H_3\), cubic mixture, and linear-only reference curves.

### Figure 5: Lazy versus feature learning

- Heatmaps of \(\Delta t_{50}\), final MSE, and acquisition fractions over width and
  initialization scale.
- Full-network versus frozen-readout versus linearized trajectories at selected
  anchors.
- Parameter displacement and empirical-NTK drift against stage metrics.

### Figure 6: Orders one, three, and five

- Per-order progress for the equal-energy mixed target.
- Acquisition time versus order for isolated and joint targets.
- Final performance and acquisition fraction by order.

## 16. Statistical summaries

### 16.1 Primary summaries

Report per condition:

- Number attempted, numerically completed, converged, and acquired by order.
- Median and IQR of \(t_{10},t_{50},t_{90}\).
- Median and IQR of \(\Delta t_{50}\), \(D_{\mathrm{linear}}\), and \(W_3\).
- Paired seed-level differences between `residual_only` and `cubic_mixture`.
- Final coefficients, MSE, and truncation residual.

### 16.2 Uncertainty

- Use paired bootstrap intervals across model seeds for paired target comparisons.
- Preserve model seed as the resampling unit.
- Report acquisition fractions separately from timing among acquired runs.
- Treat unacquired components as right-censored at the training horizon.
- Do not report only the mean acquisition time among successful runs.

### 16.3 Foothold dose response

Report:

- Per-seed \(H_3\) acquisition curves across \(c_1\).
- A seed-blocked slope or monotonic-trend estimate for acquisition time versus
  \(c_1\), with bootstrap uncertainty.
- Whether increased \(c_1\) changes final learnability, latency, transition width,
  or all three.

The foothold claim requires more than a difference between the two endpoint targets;
it should be supported by a reproducible dose-response or a clearly paired endpoint
effect.

## 17. Proposed run sequence and gates

### Phase 0: Numerical validation

No scientific runs.

- Implement and test Hermite recurrence, quadrature, coefficient conversion, and
  Parseval diagnostics.
- Validate analytic functions and symmetry.
- Compare quadrature orders.

**Gate:** All Section 14 numerical tests pass.

### Phase 1: One-seed smoke test

- Three primary targets.
- Adam, width 128, scale 1.
- Short diagnostic run followed by the full 5,000-step horizon if stable.

**Gate:** No numerical failure; cubic target passes or approaches the expressivity
gate sufficiently to justify horizon tuning.

### Phase 2: Three-seed discovery

- Three primary targets.
- Adam baseline.
- Gradient-descent learning-rate pilot using only the designated pilot seed.
- Generate all primary diagnostic figures.

**Gate:** Estimators are stable, metrics identify interpretable events, and the
chosen horizon is not materially right-censored.

### Phase 3: Ten-seed primary confirmation

- Three primary targets under Adam: 30 runs.
- Three primary targets under locked full-batch GD: 30 runs.
- Five-value foothold panel under Adam, reusing endpoints: 30 additional unique runs.

**Incremental total:** approximately 90 confirmatory runs, depending on reuse of
discovery seeds.

**Gate:** Decide whether there is evidence for sequential, strong linear-first, or
stage-like learning before launching mechanistic continuations.

### Phase 4: Regime sweep

- Width by initialization scale by optimizer: 120 runs.
- Anchor learning-rate sensitivity: up to 30 runs before reuse.
- Frozen-feature and linearized controls at selected anchors.
- Biased-network and finite-training-sample robustness at selected conditions.

This phase may be narrowed after Phase 3 if the primary phenomenon is absent or if
one factor is clearly uninformative.

### Phase 5: Higher-order extension

- Three isolated normalized odd orders and one equal-energy joint target.
- Ten seeds per condition: 40 runs.
- Provisional 20,000-step horizon.

### Phase 6: Internal-mechanism interventions

Launch only if a reproducible plateau or strong linear-first interval exists.

- Feature projections on qualifying baseline seeds.
- Frozen-hidden and residual-branch continuations from matched plateau checkpoints.

## 18. Output and artifact specification

Recommended output layout:

```text
logs/experiments/cubic_hermite_learning/
  <sweep_name>/
    <condition>/
      seed_<seed>/
        run_config.yaml
        job_result.yaml
        initial_state.pt
        trajectory.npz
        trajectory_summary.json
        predictions.npz
        checkpoints/
          step_000000.pt
          step_000100.pt
          ...
          final.pt
```

### 18.1 `trajectory.npz`

Required arrays:

- `steps`
- `wall_time_seconds`
- `train_mse_quadrature`
- `eval_mse_quadrature`
- `eval_mse_monte_carlo`
- `a_coefficients` with shape `[checkpoint, order]`
- `b_coefficients` with shape `[checkpoint, order]`
- `target_a_coefficients`
- `target_b_coefficients`
- `order_error_contributions`
- `tail_error`
- `monomial_c_x`
- `monomial_c_x3`
- `gradient_norm`
- `parameter_displacement_absolute`
- `parameter_displacement_relative`
- Per-layer parameter and gradient diagnostics.

Missing Monte Carlo evaluations at quadrature-only checkpoints should be stored as
`NaN`, never silently forward-filled.

### 18.2 `trajectory_summary.json`

Required entries:

- Run identity and completion status.
- Acquisition times and censoring flags.
- Ordering and shape metrics.
- Final coefficients and loss.
- Expressivity-gate results.
- Event-selected checkpoint steps.
- Numerical warnings and estimator discrepancies.

### 18.3 `predictions.npz`

Save predictions on:

- A dense visualization grid over \([-4,4]\).
- Quadrature evaluation nodes.
- Selected independent Monte Carlo points if storage permits.

Store the corresponding targets and checkpoint steps so figures can be regenerated
without loading models.

## 19. Proposed implementation surface

The exact file names may change during implementation review, but the intended split
is:

```text
scripts/run_cubic_hermite_learning.py
scripts/analyze_cubic_hermite_learning.py
src/learning_dynamics/configs/mlp/cubic_hermite.yaml
src/learning_dynamics/sweep_configs/mlp/cubic_hermite_primary.yaml
src/learning_dynamics/sweep_configs/mlp/cubic_hermite_regimes.yaml
src/learning_dynamics/sweep_configs/mlp/cubic_hermite_higher_orders.yaml
tests/test_cubic_hermite_learning.py
```

Implementation should reuse the existing normalized-Hermite recurrence where
practical, but should avoid forcing this small memoryless experiment through the RNN
training abstraction if that adds unnecessary complexity. The runner must remain
configuration-driven, resumable, and compatible with the project's seed and result
conventions.

Minimum test coverage:

- Hermite coefficient recovery.
- Normalized/unnormalized conversion.
- Hermite/monomial conversion.
- Analytic loss landmarks.
- Odd-model symmetry.
- Quadrature-weight normalization.
- Paired initialization across target conditions.
- Metric serialization and checkpoint resumption.
- Persistent acquisition-time logic.
- Right-censoring behavior.

## 20. Risks and interpretation safeguards

### 20.1 Bounded tanh network versus unbounded cubic target

A finite tanh MLP is bounded for finite parameters, whereas \(x^3\) is unbounded.
It can approximate the target well in Gaussian \(L^2\) but cannot equal it globally.
Therefore:

- Verify final coefficient and MSE convergence before interpreting stages.
- Report tail/truncation error.
- Include width and activation robustness if approximation error remains material.
- Do not judge success only from a plot on a finite interval.

### 20.2 Finite-sample Hermite nonorthogonality

A random fixed training sample does not make \(H_1\) and \(H_3\) exactly orthogonal.
Quadrature is the primary defense. For Monte Carlo training controls, save the
empirical Hermite Gram matrix and quantify off-diagonal terms.

### 20.3 High-order estimator variance

Monte Carlo products involving high Hermite orders have heavy tails. Use quadrature
for checkpoint coefficients, antithetic Monte Carlo checks, float64 accumulation,
and uncertainty estimates. Do not interpret small high-order wiggles below the
estimator's noise floor.

### 20.4 Averaging can hide or manufacture stages

Asynchronous transitions can look smooth after averaging, while noisy curves can
look stepped after smoothing. Always show per-seed trajectories, compute event times
per seed, and keep raw unsmoothed metrics.

### 20.5 Optimizer artifacts

Adam adaptivity, learning-rate schedules, and gradient clipping can change apparent
stage structure. The primary experiment has no scheduler or clipping and includes
ordinary full-batch gradient descent as a control.

### 20.6 Internal non-identifiability

The scalar output trajectory cannot distinguish "preserving a linear circuit and
adding a residual circuit" from internal feature repurposing. Use invariant
function-space claims by default and reserve internal-mechanism language for explicit
interventions and subspace-level evidence.

## 21. Completion criteria

The experiment family is considered complete when:

1. Numerical validation and quadrature-convergence tests pass.
2. The primary cubic, pure-linear, and pure-\(H_3\) conditions have ten paired seeds
   under Adam and full-batch GD, or failures are explicitly documented.
3. The cubic condition satisfies the expressivity gate in a sufficient fraction of
   seeds to interpret acquisition timing.
4. Acquisition fractions, censoring, per-seed trajectories, and uncertainty are
   reported.
5. Hermite and monomial coordinate plots are both included and correctly described.
6. The foothold conclusion is supported or rejected using the fixed-\(H_3\)-amplitude
   comparison.
7. Lazy/fixed-feature controls are completed for any claim that a stage reflects
   feature learning.
8. All figures can be regenerated from saved non-model artifacts.
9. No result is promoted from pilot to claim without the prespecified multi-seed
   confirmation.

## 22. Decisions requested at review

Before implementation, confirm or revise:

1. Whether deterministic Gauss-Hermite quadrature should be the primary training
   objective, with large-sample empirical training as a robustness control.
2. Whether the primary network should be bias-free, with trainable biases relegated
   to a robustness condition.
3. Whether width 128, initialization scale 1, Adam learning rate \(10^{-3}\), and a
   5,000-step cubic horizon are acceptable pilot defaults.
4. Whether the foothold grid
   \(c_1\in\{0,0.75,1.5,2.25,3\}\) has sufficient resolution.
5. Whether ten confirmatory seeds and five regime-sweep seeds per cell are the desired
   replication levels.
6. Whether the full width-by-scale-by-optimizer regime sweep should wait until after
   the primary and foothold results.
7. Whether the higher-order extension should use only the equal-energy normalized
   target or also include raw \(x^5\).
8. Whether the internal-mechanism interventions are desired only after a reproducible
   plateau, as specified here.
9. Whether the provisional stage acceleration threshold \(A_3\ge3\) should be
   retained or revised before any pilot curves are inspected.
