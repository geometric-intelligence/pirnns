import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from numbers import Integral
from scipy.stats import levy_stable


class RNNStep(nn.Module):
    """
    RNN step where each hidden unit has its own update rate (time constant).
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        dt: float,
        time_constants: torch.Tensor | None = None,
        activation: type[nn.Module] = nn.Tanh,
        learn_time_constants: bool = False,
        init_time_constant: float | None = None,
        init_log_tau_tensor: torch.Tensor | None = None,
        shared_time_constant: bool = False,
        normalize_hidden: bool = False,
        zero_diag_wrec: bool = True,
        recurrent_gain: float = 1.0,
        recurrent_parameterization: str = "standard",
        use_biases: bool = True,
        noise_std: float = 0.0,
        alpha_parameterization: str = "exponential",
        dynamics_type: str = "rate",
    ) -> None:
        """
        :param input_size: The size of the input.
        :param hidden_size: The size of the hidden state (number of neurons).
        :param dt: The time step.
        :param time_constants: Tensor of shape (hidden_size,) containing time constants for each unit.
                          Only used when learn_time_constants=False.
        :param activation: The activation function.
        :param learn_time_constants: If True, time constants become trainable parameters.
        :param init_time_constant: If provided and learn_time_constants=True, initialize all time constants
                              to this value (uniform initialization). Ignored if init_log_tau_tensor
                              is provided.
        :param init_log_tau_tensor: If provided and learn_time_constants=True, initialize
                              log_time_constants directly from this tensor (shape: hidden_size,).
                              Takes precedence over init_time_constant.
        :param shared_time_constant: If True and learn_time_constants=True, use a single shared time constant
                                for all neurons instead of per-neuron time constants.
        :param normalize_hidden: If True, apply LayerNorm to hidden state after each step.
        :param zero_diag_wrec: If True, enforce diag(W_rec) = 0 (no self-connections).
        :param recurrent_gain: Multiplicative gain applied to W_rec output in the forward pass.
        :param recurrent_parameterization: ``"standard"`` stores an effective
                         recurrent matrix and applies ``g * W_rec``. ``"clark"``
                         stores the O(1) matrix J from Clark et al. and applies
                         ``(g/sqrt(N)) * J``.
        :param use_biases: Whether W_in and W_rec include trainable biases.
        :param noise_std: Standard deviation of Gaussian noise injected at each step.
                         Scaled by sqrt(dt/tau) per unit for consistent OU-process noise.
        :param alpha_parameterization: How alpha is computed from dt and tau.
                         "exponential": alpha = 1 - exp(-dt/tau)  (exact discretization)
                         "linear":      alpha = dt/tau             (first-order Euler)
        :param dynamics_type: Which ODE formulation to discretize.
                         "rate":    tau*dr/dt = -r + phi(g*W*r + W_in*u)   (rate-based)
                         "voltage": tau*dx/dt = -x + g*W*phi(x) + W_in*u  (voltage-based)
        """
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.dt = dt
        self.activation = activation()
        self.learn_time_constants = learn_time_constants
        self.shared_time_constant = shared_time_constant
        self.normalize_hidden = normalize_hidden
        self.zero_diag_wrec = zero_diag_wrec
        self.recurrent_gain = recurrent_gain
        if recurrent_parameterization not in ("standard", "clark"):
            raise ValueError(
                "recurrent_parameterization must be 'standard' or 'clark', "
                f"got {recurrent_parameterization!r}"
            )
        self.recurrent_parameterization = recurrent_parameterization
        self.noise_std = noise_std
        self.alpha_parameterization = alpha_parameterization
        self.dynamics_type = dynamics_type

        if normalize_hidden:
            self.layer_norm = nn.LayerNorm(hidden_size)
        else:
            self.layer_norm = None

        self.register_buffer("_dt_val", torch.tensor(dt))

        if learn_time_constants:
            if init_log_tau_tensor is not None:
                # Distribution-based init supplied by caller (e.g. power-law)
                log_time_constants = init_log_tau_tensor.float()
            elif init_time_constant is not None:
                init_log_tau = float(torch.log(torch.tensor(init_time_constant)))
                if shared_time_constant:
                    log_time_constants = torch.tensor([init_log_tau])
                else:
                    log_time_constants = torch.full((hidden_size,), init_log_tau)
            else:
                init_log_tau = -0.5  # ~0.6s default
                if shared_time_constant:
                    log_time_constants = torch.tensor([init_log_tau])
                else:
                    log_time_constants = torch.randn(hidden_size) * 0.5 - 0.5

            self.log_time_constants = nn.Parameter(log_time_constants)
        else:
            if time_constants is None:
                raise ValueError("time_constants must be provided when learn_time_constants=False")
            self.register_buffer("time_constants", time_constants)
            alphas = self._compute_alpha(dt, time_constants)
            self.register_buffer("alphas", alphas)

        self.W_in = nn.Linear(input_size, hidden_size, bias=use_biases)
        self.W_rec = nn.Linear(hidden_size, hidden_size, bias=use_biases)
        
        if zero_diag_wrec:
            self.W_rec.weight.data.fill_diagonal_(0)
            self.W_rec.weight.register_hook(lambda g: g.clone().fill_diagonal_(0))

    def _compute_alpha(self, dt, time_constants):
        """Compute alpha from dt and time constants using the configured parameterization."""
        if self.alpha_parameterization == "exponential":
            return 1 - torch.exp(-dt / time_constants)
        elif self.alpha_parameterization == "linear":
            return dt / time_constants
        else:
            raise ValueError(f"Unknown alpha_parameterization: {self.alpha_parameterization}")

    @property
    def recurrent_weight_scale(self) -> float:
        """Multiplier that maps the stored matrix to effective recurrence."""
        if self.recurrent_parameterization == "clark":
            return self.recurrent_gain / self.hidden_size**0.5
        return self.recurrent_gain

    @property
    def current_time_constants(self) -> torch.Tensor:
        """Get current time constant values (computed from log_time_constants if learnable).
        
        For shared_time_constant=True, returns a scalar tensor.
        For shared_time_constant=False (default), returns tensor of shape (hidden_size,).
        """
        if self.learn_time_constants:
            return torch.exp(self.log_time_constants)
        else:
            return self.time_constants

    @property
    def current_alphas(self) -> torch.Tensor:
        """Get current alpha values (computed from log_time_constants if learnable).
        
        Always returns tensor of shape (hidden_size,) for broadcasting in forward pass.
        For shared_time_constant=True, expands the single alpha to all neurons.
        """
        if self.learn_time_constants:
            time_constants = torch.exp(self.log_time_constants)
            alphas = self._compute_alpha(self._dt_val, time_constants)
            if self.shared_time_constant:
                alphas = alphas.expand(self.hidden_size)
            return alphas
        else:
            return self.alphas

    def _sample_noise(self, hidden: torch.Tensor) -> torch.Tensor:
        """
        Sample tau-normalized OU noise consistent with the alpha discretization.

        Convention: stationary variance = sigma^2/2, independent of tau.
          linear (Euler-Maruyama): scale = sigma * sqrt(dt / tau)
          exponential (exact OU):  scale = sigma * sqrt(tau/2 * (1 - exp(-2*dt/tau)))
        """
        time_constants = self.current_time_constants
        dt = self._dt_val
        if self.alpha_parameterization == "linear":
            noise_scale = self.noise_std * torch.sqrt(dt / time_constants)
        else:
            noise_scale = self.noise_std * torch.sqrt(
                time_constants / 2 * (1 - torch.exp(-2 * dt / time_constants))
            )
        return torch.randn_like(hidden) * noise_scale

    def forward(
        self,
        input: torch.Tensor,
        hidden: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass with per-unit update rates.

        :param input: (batch, input_size)
        :param hidden: (batch, hidden_size)
        :return: new_hidden: (batch, hidden_size)
        """
        alphas = self.current_alphas

        if self.dynamics_type == "rate":
            pre_activation = self.recurrent_weight_scale * self.W_rec(hidden) + self.W_in(input)
            drive = self.activation(pre_activation)
        elif self.dynamics_type == "voltage":
            drive = self.recurrent_weight_scale * self.W_rec(self.activation(hidden)) + self.W_in(input)
        else:
            raise ValueError(f"Unknown dynamics_type: {self.dynamics_type}")

        new_hidden = (1 - alphas) * hidden + alphas * drive

        if self.noise_std > 0.0 and self.training:
            new_hidden = new_hidden + self._sample_noise(new_hidden)

        if self.layer_norm is not None:
            new_hidden = self.layer_norm(new_hidden)

        return new_hidden


class RNN(nn.Module):
    """
    RNN where each hidden unit has its own update rate (time constant).
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        dt: float,
        time_constants_config: dict | None = None,
        activation: type[nn.Module] = nn.Tanh,
        learn_time_constants: bool = False,
        init_time_constant: float | None = None,
        init_time_constants_config: dict | None = None,
        shared_time_constant: bool = False,
        normalize_hidden: bool = False,
        zero_diag_wrec: bool = False,
        recurrent_gain: float = 1.0,
        noise_std: float = 0.0,
        wrec_init: str = "orthogonal",
        wrec_init_config: dict | None = None,
        wrec_init_scale: float = 1.0,
        win_init_scale: float = 1.0,
        wout_init_scale: float = 1.0,
        recurrent_parameterization: str = "standard",
        output_coupling_gamma: float | None = None,
        use_biases: bool = True,
        input_bias_init_std: float = 0.0,
        alpha_parameterization: str = "exponential",
        stability_param: float = 2.0,
        dynamics_type: str = "rate",
    ) -> None:
        """
        :param input_size: The size of the input.
        :param hidden_size: The size of the hidden state (number of neurons).
        :param output_size: The size of the output vector.
        :param dt: The time step size.
        :param time_constants_config: Dictionary specifying how to set fixed time constants.
                                  Only used when learn_time_constants=False.
        :param activation: The activation function.
        :param learn_time_constants: If True, time constants become trainable parameters.
        :param init_time_constant: If provided and learn_time_constants=True, initialize all 
                              time constants to this scalar value (uniform). Ignored when
                              init_time_constants_config is provided.
        :param init_time_constants_config: If provided and learn_time_constants=True, sample
                              initial tau values from this distribution (same format as
                              time_constants_config: type/distribution/min/max/exponent keys).
                              Takes precedence over init_time_constant.
        :param shared_time_constant: If True and learn_time_constants=True, use a single shared
                                time constant for all neurons instead of per-neuron time constants.
        :param normalize_hidden: If True, apply LayerNorm to hidden state after each step.
        :param zero_diag_wrec: If True, enforce diag(W_rec) = 0 (no self-connections).
        :param recurrent_gain: Multiplicative gain on recurrent weights in forward pass.
        :param noise_std: Std of injected Gaussian noise per step (0 = no noise).
        :param wrec_init: Initialization scheme for W_rec.
                         "orthogonal": orthogonal initialization.
                         "normal_scaled": N(0, 1/N) entries (Sompolinsky et al. 1988).
                         "svd_low_rank": draw the same Gaussian base matrix as
                              "normal_scaled", retain its leading singular components,
                              and rescale the truncation to preserve the base Frobenius
                              norm. Requires ``wrec_init_config = {rank,
                              normalization?}``, where normalization currently must be
                              "frobenius". This constrains initialization only; W_rec
                              remains a dense trainable parameter.
                         "levy_stable": alpha-stable (Levy) distribution.
                         "lognormal": |W_ij| ~ LogNormal(0, 1) with random signs, scaled by 1/sqrt(N).
                         "schur_powerlaw": sample a base W (per `wrec_init_config["base_init"]`,
                              default "normal_scaled"), build J = (I-A) + g A W, perform
                              real Schur surgery so that J's eigenvalue magnitudes are
                              exp(-1/tau_i) for tau_i ~ p(tau) ∝ tau^{-beta_H} on
                              [tau_min, tau_max], and recover the implied W_rec.
                              Requires `wrec_init_config = {beta_H, tau_min, tau_max,
                              base_init?, seed?}`.
        :param wrec_init_config: Optional dict carrying extra hyperparameters for
                              wrec_init schemes that need them (currently
                              "svd_low_rank" and "schur_powerlaw"). Mirrors
                              `init_time_constants_config`.
        :param wrec_init_scale: Multiplicative scale applied to the recurrent
                              initialization. Under the Clark parameterization,
                              J_ij ~ N(0, wrec_init_scale^2); under the standard
                              parameterization, W_ij ~ N(0, wrec_init_scale^2/N).
        :param win_init_scale: Multiplicative scale applied to W_in after its
                              base initialization.
        :param wout_init_scale: Multiplicative scale applied to W_out after its
                               base initialization.
        :param recurrent_parameterization: ``"standard"`` for this project's
                              historical effective-weight convention or
                              ``"clark"`` for raw O(1) recurrent parameters with
                              a g/sqrt(N) forward multiplier.
        :param output_coupling_gamma: If provided, use Clark et al.'s readout
                              y = V phi(x)/(N gamma), with V initialized N(0, 1).
        :param use_biases: Whether recurrent and input linear maps have biases.
        :param input_bias_init_std: Standard deviation of the initial W_in bias.
                              Zero preserves the historical zero-bias initialization.
        :param alpha_parameterization: "exponential" for 1-exp(-dt/tau), "linear" for dt/tau.
        :param stability_param: Stability exponent for Levy-stable distribution (only for wrec_init="levy_stable").
        :param dynamics_type: ODE formulation to discretize ("rate" or "voltage").
        """
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.dt = dt
        self.learn_time_constants = learn_time_constants
        self.init_time_constant = init_time_constant
        self.shared_time_constant = shared_time_constant
        self.normalize_hidden = normalize_hidden
        self.zero_diag_wrec = zero_diag_wrec
        self.stability_param = stability_param
        self.wrec_init = wrec_init
        self.wrec_init_config = wrec_init_config
        if wrec_init == "svd_low_rank":
            cfg = dict(wrec_init_config or {})
            rank = cfg.get("rank")
            if isinstance(rank, bool) or not isinstance(rank, Integral):
                raise ValueError(
                    "wrec_init='svd_low_rank' requires an integer "
                    "wrec_init_config['rank']"
                )
            rank = int(rank)
            if not 1 <= rank <= hidden_size:
                raise ValueError(
                    "wrec_init_config['rank'] must be between 1 and hidden_size "
                    f"({hidden_size}), got {rank}"
                )
            normalization = cfg.get("normalization", "frobenius")
            if normalization != "frobenius":
                raise ValueError(
                    "wrec_init='svd_low_rank' currently supports only "
                    "normalization='frobenius', got "
                    f"{normalization!r}"
                )
            if zero_diag_wrec:
                raise ValueError(
                    "wrec_init='svd_low_rank' requires zero_diag_wrec=False; "
                    "zeroing the diagonal after truncation generally changes rank"
                )
            cfg["rank"] = rank
            cfg["normalization"] = normalization
            self.wrec_init_config = cfg
        if wrec_init_scale < 0.0:
            raise ValueError(
                f"wrec_init_scale must be non-negative, got {wrec_init_scale}"
            )
        self.wrec_init_scale = float(wrec_init_scale)
        if win_init_scale < 0.0 or wout_init_scale < 0.0:
            raise ValueError("input and output initialization scales must be nonnegative")
        self.win_init_scale = float(win_init_scale)
        self.wout_init_scale = float(wout_init_scale)
        if recurrent_parameterization not in ("standard", "clark"):
            raise ValueError(
                "recurrent_parameterization must be 'standard' or 'clark', "
                f"got {recurrent_parameterization!r}"
            )
        self.recurrent_parameterization = recurrent_parameterization
        if recurrent_parameterization == "clark" and wrec_init not in (
            "normal_scaled",
            "svd_low_rank",
        ):
            raise ValueError(
                "recurrent_parameterization='clark' currently requires "
                "wrec_init='normal_scaled' or 'svd_low_rank' so J is based on "
                "an i.i.d. Gaussian draw"
            )
        if output_coupling_gamma is not None and output_coupling_gamma <= 0.0:
            raise ValueError(
                "output_coupling_gamma must be positive when provided, "
                f"got {output_coupling_gamma}"
            )
        self.output_coupling_gamma = (
            None if output_coupling_gamma is None else float(output_coupling_gamma)
        )
        self.use_biases = use_biases
        if input_bias_init_std < 0.0:
            raise ValueError(
                "input_bias_init_std must be non-negative, "
                f"got {input_bias_init_std}"
            )
        self.input_bias_init_std = float(input_bias_init_std)
        self.recurrent_gain = recurrent_gain

        # Build initial log-tau tensor (only for learnable case)
        init_log_tau_tensor = None
        if learn_time_constants:
            time_constants = None
            if init_time_constants_config is not None:
                init_taus = self._generate_time_constants(hidden_size, init_time_constants_config)
                init_log_tau_tensor = torch.log(init_taus)
                cfg_desc = (f"distribution init: {init_time_constants_config.get('distribution', 'n/a')}, "
                            f"tau in [{init_taus.min():.2f}, {init_taus.max():.2f}]")
                print(f"Time constants are LEARNABLE (per-neuron, {cfg_desc})")
            elif shared_time_constant:
                print(f"Time constants are LEARNABLE (SHARED, init at τ={init_time_constant}s)")
            elif init_time_constant is not None:
                print(f"Time constants are LEARNABLE (per-neuron, uniform init at τ={init_time_constant}s)")
            else:
                print("Time constants are LEARNABLE (per-neuron, randomly initialized)")
        else:
            if time_constants_config is None:
                raise ValueError("time_constants_config must be provided when learn_time_constants=False")
            time_constants = self._generate_time_constants(hidden_size, time_constants_config)

        self.rnn_step = RNNStep(
            input_size=input_size,
            hidden_size=hidden_size,
            dt=dt,
            time_constants=time_constants,
            activation=activation,
            learn_time_constants=learn_time_constants,
            init_time_constant=init_time_constant,
            init_log_tau_tensor=init_log_tau_tensor,
            shared_time_constant=shared_time_constant,
            normalize_hidden=normalize_hidden,
            zero_diag_wrec=zero_diag_wrec,
            recurrent_gain=recurrent_gain,
            recurrent_parameterization=recurrent_parameterization,
            use_biases=use_biases,
            noise_std=noise_std,
            alpha_parameterization=alpha_parameterization,
            dynamics_type=dynamics_type,
        )
        self.W_out = nn.Linear(hidden_size, output_size, bias=False)

        self.W_h_init = nn.Linear(output_size, hidden_size, bias=False)

        self._initialize_weights()

    def _generate_time_constants(
        self, hidden_size: int, time_constants_config: dict
    ) -> torch.Tensor:
        """
        Generate time constants based on configuration.

        :param hidden_size: Number of hidden units
        :param time_constants_config: Configuration dictionary
        :return: Tensor of time constants of shape (hidden_size,)
        """
        tc_type = time_constants_config["type"]

        if tc_type == "discrete":
            discrete_values = time_constants_config["values"]
            discrete_values = torch.tensor(discrete_values, dtype=torch.float32)

            if len(discrete_values) == 1:
                time_constants = discrete_values.repeat(hidden_size)
            else:
                indices = torch.randint(0, len(discrete_values), (hidden_size,))
                time_constants = discrete_values[indices]

        elif tc_type == "continuous":
            distribution = time_constants_config["distribution"]

            if distribution == "uniform":
                min_tc = float(time_constants_config["min_time_constant"])
                max_tc = float(time_constants_config["max_time_constant"])
                time_constants = torch.uniform(
                    min_tc, max_tc, size=(hidden_size,)
                )

            elif distribution == "powerlaw":
                exponent = float(time_constants_config["exponent"])
                min_tc = float(time_constants_config["min_time_constant"])
                max_tc = float(time_constants_config["max_time_constant"])

                u = torch.rand(hidden_size)

                if abs(exponent - 1.0) < 1e-6:
                    time_constants = min_tc * torch.pow(
                        torch.tensor(max_tc / min_tc), u
                    )
                else:
                    ratio = max_tc / min_tc
                    exponent_term = 1.0 - exponent
                    power_term = (ratio**exponent_term) * u + (1 - u)
                    time_constants = min_tc * torch.pow(
                        power_term, 1.0 / exponent_term
                    )
            elif distribution == "gaussian":
                mean = float(time_constants_config["mean"])
                std = float(time_constants_config["std"])

                time_constants = torch.normal(mean, std, size=(hidden_size,))

                min_tc = time_constants_config.get("min_time_constant", 0.01)
                max_tc = time_constants_config.get("max_time_constant", 1.0)
                time_constants = torch.clamp(time_constants, min=min_tc, max=max_tc)

            elif distribution == "lognormal":
                # tau = exp(N(ln(median), sigma^2)), clipped to the same
                # [min, max] range as the power-law init for a fair comparison.
                median = float(time_constants_config["median"])
                sigma = float(time_constants_config["sigma"])

                log_tau = torch.normal(
                    float(torch.log(torch.tensor(median))), sigma,
                    size=(hidden_size,),
                )
                time_constants = torch.exp(log_tau)

                min_tc = time_constants_config.get("min_time_constant")
                max_tc = time_constants_config.get("max_time_constant")
                if min_tc is not None or max_tc is not None:
                    time_constants = torch.clamp(
                        time_constants, min=min_tc, max=max_tc
                    )

            else:
                raise ValueError(f"Unknown continuous distribution: {distribution}")

        return time_constants

    def forward(
        self,
        inputs: torch.Tensor,
        init_context: torch.Tensor | None = None,
        init_hidden: torch.Tensor | None = None,
        return_hidden_states: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """
        Forward pass through the RNN.

        :param inputs: (batch, time, input_size)
        :param init_context: (batch, output_size) - optional context mapped through
            W_h_init to produce the initial hidden state.
        :param init_hidden: (batch, hidden_size) - optional raw initial hidden state,
            used directly (bypasses W_h_init). Takes precedence over init_context.
        :param return_hidden_states: whether to collect and stack the full hidden
            trajectory. Disable during routine training to avoid an unnecessary
            additional sequence-sized tensor.
        :return: hidden_states: (batch, time, hidden_size), or None when disabled
        :return: outputs: (batch, time, output_size)
        """
        batch_size, seq_len, _ = inputs.shape

        hidden_states = [] if return_hidden_states else None
        outputs = []
        if init_hidden is not None:
            hidden = init_hidden
        elif init_context is not None:
            hidden = self.W_h_init(init_context)
        else:
            hidden = torch.zeros(batch_size, self.hidden_size, device=inputs.device)

        for t in range(seq_len):
            input_t = inputs[:, t, :]
            hidden = self.rnn_step(input_t, hidden)
            if hidden_states is not None:
                hidden_states.append(hidden)
            outputs.append(self.readout_scale * self.W_out(self.readout_features(hidden)))

        hidden_sequence = (
            torch.stack(hidden_states, dim=1) if hidden_states is not None else None
        )
        return hidden_sequence, torch.stack(outputs, dim=1)

    def readout_features(self, hidden: torch.Tensor) -> torch.Tensor:
        """Return the firing-rate variable consumed by the linear readout.

        In voltage dynamics ``hidden`` is the preactivation x, so the
        conventional readout is phi(x). In rate dynamics the state is already
        the firing rate and applying phi a second time would be incorrect.
        """
        if self.rnn_step.dynamics_type == "voltage":
            return self.rnn_step.activation(hidden)
        return hidden

    @property
    def readout_scale(self) -> float:
        if self.output_coupling_gamma is None:
            return 1.0
        return 1.0 / (self.hidden_size * self.output_coupling_gamma)

    @property
    def effective_readout_weight(self) -> torch.Tensor:
        """Weight matrix that maps readout features directly to outputs."""
        return self.readout_scale * self.W_out.weight

    def _initialize_weights(self) -> None:
        """Initialize weights for RNN training."""
        if self.recurrent_parameterization == "clark":
            nn.init.normal_(self.rnn_step.W_in.weight, mean=0.0, std=1.0)
        else:
            nn.init.xavier_uniform_(self.rnn_step.W_in.weight)
        if self.win_init_scale != 1.0:
            with torch.no_grad():
                self.rnn_step.W_in.weight.mul_(self.win_init_scale)
        if self.rnn_step.W_in.bias is not None:
            if self.input_bias_init_std == 0.0:
                nn.init.zeros_(self.rnn_step.W_in.bias)
            else:
                nn.init.normal_(
                    self.rnn_step.W_in.bias,
                    mean=0.0,
                    std=self.input_bias_init_std,
                )

        n = self.hidden_size
        if self.wrec_init == "orthogonal":
            nn.init.orthogonal_(self.rnn_step.W_rec.weight)
        elif self.wrec_init == "normal_scaled":
            std = 1.0 if self.recurrent_parameterization == "clark" else 1.0 / n**0.5
            nn.init.normal_(self.rnn_step.W_rec.weight, mean=0.0, std=std)
        elif self.wrec_init == "svd_low_rank":
            self._init_wrec_svd_low_rank(n)
        elif self.wrec_init == "levy_stable":
            samples = levy_stable.rvs(
                alpha=self.stability_param,
                beta=0,
                loc=0,
                scale=1.0 / n**0.5,
                size=(n, n),
            )
            with torch.no_grad():
                self.rnn_step.W_rec.weight.copy_(torch.tensor(samples, dtype=torch.float32))
        elif self.wrec_init == "lognormal":
            magnitudes = np.random.lognormal(mean=0.0, sigma=1.0, size=(n, n))
            signs = np.random.choice([-1.0, 1.0], size=(n, n))
            samples = signs * magnitudes / n**0.5
            with torch.no_grad():
                self.rnn_step.W_rec.weight.copy_(torch.tensor(samples, dtype=torch.float32))
        elif self.wrec_init == "schur_powerlaw":
            if self.recurrent_parameterization == "clark":
                raise ValueError(
                    "wrec_init='schur_powerlaw' is not compatible with "
                    "recurrent_parameterization='clark'"
                )
            self._init_wrec_schur_powerlaw(n)
        else:
            raise ValueError(f"Unknown wrec_init: {self.wrec_init}")
        if self.wrec_init_scale != 1.0:
            with torch.no_grad():
                self.rnn_step.W_rec.weight.mul_(self.wrec_init_scale)
        if self.zero_diag_wrec:
            with torch.no_grad():
                self.rnn_step.W_rec.weight.fill_diagonal_(0)
        if self.rnn_step.W_rec.bias is not None:
            nn.init.zeros_(self.rnn_step.W_rec.bias)

        if self.output_coupling_gamma is None:
            nn.init.xavier_uniform_(self.W_out.weight)
        else:
            nn.init.normal_(self.W_out.weight, mean=0.0, std=1.0)
        if self.wout_init_scale != 1.0:
            with torch.no_grad():
                self.W_out.weight.mul_(self.wout_init_scale)
        nn.init.xavier_uniform_(self.W_h_init.weight)

    def _init_wrec_svd_low_rank(self, n: int) -> None:
        """Initialize from a Frobenius-matched truncated Gaussian matrix.

        Following Liu et al. (2024), this first draws the same dense Gaussian
        matrix used by ``normal_scaled``. It then retains the leading ``rank``
        singular components and rescales the truncation to the dense matrix's
        Frobenius norm. The model still stores a dense ``nn.Parameter``; rank is
        not constrained after initialization.

        The base draw deliberately uses the global PyTorch RNG. Consequently,
        rank cells constructed with the same run seed and otherwise identical
        model construction share the same underlying dense matrix.
        """
        cfg = self.wrec_init_config or {}
        rank = int(cfg["rank"])
        weight = self.rnn_step.W_rec.weight
        std = 1.0 if self.recurrent_parameterization == "clark" else 1.0 / n**0.5

        with torch.no_grad():
            nn.init.normal_(weight, mean=0.0, std=std)
            dense_fro = torch.linalg.vector_norm(weight)
            left, singular_values, right_h = torch.linalg.svd(
                weight, full_matrices=False
            )
            truncated = (
                left[:, :rank] * singular_values[:rank]
            ) @ right_h[:rank, :]
            truncated_fro = torch.linalg.vector_norm(truncated)
            if not torch.isfinite(truncated_fro) or truncated_fro <= 0:
                raise RuntimeError(
                    "Could not Frobenius-normalize the truncated recurrent matrix"
                )
            truncated.mul_(dense_fro / truncated_fro)
            weight.copy_(truncated)

    def _init_wrec_schur_powerlaw(self, n: int) -> None:
        """Initialize W_rec via real-Schur spectral surgery on the Jacobian.

        Builds J = (I - A) + g A W_base, replaces J's eigenvalue magnitudes
        with exp(-1/tau_i) for tau_i drawn from a power law on
        [tau_min, tau_max], and recovers the implied W_rec. See
        :mod:`learning_dynamics.rnns.schur_init` for the math.
        """
        from learning_dynamics.rnns.schur_init import compute_W_tilde

        cfg = self.wrec_init_config or {}
        try:
            beta_H = float(cfg["beta_H"])
            tau_min = float(cfg["tau_min"])
            tau_max = float(cfg["tau_max"])
        except KeyError as e:
            raise ValueError(
                "wrec_init='schur_powerlaw' requires wrec_init_config with "
                "keys: beta_H, tau_min, tau_max (and optionally base_init, seed)."
            ) from e

        base_init = cfg.get("base_init", "normal_scaled")
        seed = cfg.get("seed", None)
        rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()

        if base_init == "normal_scaled":
            W_base = rng.standard_normal(size=(n, n)) / np.sqrt(n)
        elif base_init == "orthogonal":
            A = rng.standard_normal(size=(n, n))
            Q_, R_ = np.linalg.qr(A)
            W_base = Q_ * np.sign(np.diag(R_))[None, :]
        else:
            raise ValueError(
                f"Unsupported base_init for schur_powerlaw: {base_init!r}. "
                f"Use 'normal_scaled' or 'orthogonal'."
            )

        alphas = self.rnn_step.current_alphas.detach().cpu().numpy().astype(np.float64)
        if alphas.shape != (n,):
            raise RuntimeError(
                f"Expected alphas shape ({n},), got {alphas.shape}. "
                f"shared_time_constant=True is not supported for schur_powerlaw."
            )

        W_tilde = compute_W_tilde(
            W=W_base,
            alphas=alphas,
            g=float(self.recurrent_gain),
            beta_H=beta_H,
            tau_min=tau_min,
            tau_max=tau_max,
            rng=rng,
        )

        with torch.no_grad():
            self.rnn_step.W_rec.weight.copy_(torch.tensor(W_tilde, dtype=torch.float32))

        print(
            f"  wrec_init=schur_powerlaw: base={base_init}, beta_H={beta_H}, "
            f"tau in [{tau_min}, {tau_max}], g={self.recurrent_gain}, "
            f"||W_tilde||_F={np.linalg.norm(W_tilde):.3f}"
        )

    def get_time_constant_stats(self) -> dict:
        """Return statistics about the time constant values.
        
        Works for both fixed and learnable time constants.
        """
        time_constants = self.rnn_step.current_time_constants
        alphas = self.rnn_step.current_alphas
        
        return {
            "time_constant_min": time_constants.min().item(),
            "time_constant_max": time_constants.max().item(),
            "time_constant_mean": time_constants.mean().item(),
            "time_constant_std": time_constants.std().item(),
            "alpha_min": alphas.min().item(),
            "alpha_max": alphas.max().item(),
            "alpha_mean": alphas.mean().item(),
            "unique_time_constants": len(torch.unique(time_constants)),
            "learn_time_constants": self.learn_time_constants,
        }


class RNNLightning(L.LightningModule):
    def __init__(
        self,
        model: "RNN",
        learning_rate: float,
        weight_decay: float,
        step_size: int,
        gamma: float,
        task: str = "flip_flop",
        precondition_gradients: bool = False,
        eps_alpha: float = 1e-2,
        lr_interval: str = "epoch",
        init_hidden_value: float | None = None,
        signed_output_threshold: float = 0.33,
        loss_burn_in_steps: int = 0,
        optimizer_name: str = "adam",
        use_lr_scheduler: bool = True,
        lr_scheduler_gamma: float | None = None,
        sgld_beta: float = 2000.0,
        sgld_add_noise: bool = True,
        sgld_parameter_prior: bool = False,
        sgd_momentum: float = 0.9,
        sgd_nesterov: bool = False,
        clark_loss_scaling: bool = True,
        n_components: int | None = None,
        functional_component_orders: list[int] | tuple[int, ...] | None = None,
    ) -> None:
        """
        :param model: The RNN model.
        :param learning_rate: The learning rate.
        :param weight_decay: Explicit L2 coefficient for recurrent weights.
            This is kept for backward compatibility; it is separate from the
            optimizer and logged only as part of the training objective.
        :param step_size: The step size for the learning rate scheduler.
        :param gamma: The gamma for the learning rate scheduler.
        :param task: The task type.
        :param precondition_gradients: If True, apply alpha-based gradient preconditioning.
        :param eps_alpha: Damping constant for numerical stability in preconditioner.
        :param lr_interval: LR scheduler interval — "epoch" or "step".
        :param init_hidden_value: If set, initialize all hidden units to this
            scalar value instead of zeros (used by sine_wave task).
        :param signed_output_threshold: Threshold used to binarize signed
            flip-flop outputs into {-1, 0, +1} for accuracy.
        :param loss_burn_in_steps: Ignore this many initial timesteps in both
            the loss and task metric. Useful when evaluating stationary theory
            on finite trajectories with a forced initial condition.
        :param optimizer_name: ``"adam"``, ``"sgd"``, or ``"sgld"``.
        :param use_lr_scheduler: Whether to attach the historical StepLR schedule.
        :param lr_scheduler_gamma: Unambiguous StepLR decay factor. If omitted,
            the legacy ``gamma`` argument is used.
        :param sgld_beta: Inverse temperature for SGLD noise.
        :param sgld_add_noise: If False, SGLD reduces to plain gradient descent.
        :param sgld_parameter_prior: Add Clark et al.'s ||Theta||^2/(2 beta)
            prior to the objective. Off by default so weight regularization is
            an explicit experimental choice.
        :param sgd_momentum: Momentum coefficient for the SGD audit.
        :param sgd_nesterov: Whether the SGD audit uses Nesterov momentum.
        :param clark_loss_scaling: Multiply task loss by N gamma^2 / 2 when
            ``model.output_coupling_gamma`` is set.
        :param n_components: Number of latent binary HMM components. Required
            for categorical token diagnostics.
        """
        super().__init__()
        self.model = model
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.step_size = step_size
        self.lr_scheduler_gamma = (
            gamma if lr_scheduler_gamma is None else lr_scheduler_gamma
        )
        # Legacy attribute retained for notebooks/checkpoints that inspect it.
        self.gamma = self.lr_scheduler_gamma
        self.task = task
        self.precondition_gradients = precondition_gradients
        self.eps_alpha = eps_alpha
        self.lr_interval = lr_interval
        self.init_hidden_value = init_hidden_value
        self.signed_output_threshold = signed_output_threshold
        if loss_burn_in_steps < 0:
            raise ValueError("loss_burn_in_steps must be nonnegative")
        self.loss_burn_in_steps = int(loss_burn_in_steps)
        optimizer_name = optimizer_name.lower()
        if optimizer_name not in ("adam", "sgd", "sgld"):
            raise ValueError(
                "optimizer_name must be 'adam', 'sgd', or 'sgld', "
                f"got {optimizer_name!r}"
            )
        if sgld_beta <= 0.0:
            raise ValueError(f"sgld_beta must be positive, got {sgld_beta}")
        self.optimizer_name = optimizer_name
        self.use_lr_scheduler = use_lr_scheduler
        self.sgld_beta = float(sgld_beta)
        self.sgld_add_noise = sgld_add_noise
        self.sgld_parameter_prior = sgld_parameter_prior
        if not 0.0 <= sgd_momentum < 1.0:
            raise ValueError(
                f"sgd_momentum must lie in [0, 1), got {sgd_momentum}"
            )
        self.sgd_momentum = float(sgd_momentum)
        self.sgd_nesterov = bool(sgd_nesterov)
        self.clark_loss_scaling = clark_loss_scaling
        self.n_components = None if n_components is None else int(n_components)
        self.functional_component_orders = tuple(
            int(order) for order in (functional_component_orders or ())
        )
        
        if task == "flip_flop":
            self.loss_fn = nn.BCEWithLogitsLoss(reduction='none')
        elif task == "categorical_multiscale_hmm":
            if self.n_components is None or self.n_components <= 0:
                raise ValueError(
                    "n_components is required for categorical diagnostics"
                )
            vocabulary_size = int(model.output_size)
            if vocabulary_size != 2**self.n_components:
                raise ValueError(
                    "categorical HMM vocabulary must equal 2**n_components"
                )
            token_ids = torch.arange(vocabulary_size, dtype=torch.long)
            shifts = torch.arange(self.n_components, dtype=torch.long)
            bit_table = ((token_ids[:, None] >> shifts[None, :]) & 1).float()
            self.register_buffer("token_bit_table", bit_table, persistent=False)
            self.loss_fn = None
        elif task in (
            "sine_wave",
            "signed_flip_flop",
            "cumulative_vector_addition",
            "filtered_hermite",
            "filtered_polynomial",
            "driven_resonator",
            "context_gated_memory",
            "wiener_flip_flop",
            "gaussian_flip_flop_surrogate",
            "hermite_sine_cue",
            "sequential_mnist",
        ):
            self.loss_fn = nn.MSELoss(reduction='none')

        if precondition_gradients:
            print(f"Gradient preconditioning ENABLED (eps_alpha={eps_alpha})")
        else:
            print("Gradient preconditioning DISABLED")

    @property
    def task_loss_scale(self) -> float:
        """Clark et al. energy prefactor, or one for the standard readout."""
        output_gamma = self.model.output_coupling_gamma
        if output_gamma is None or not self.clark_loss_scaling:
            return 1.0
        return 0.5 * self.model.hidden_size * output_gamma**2

    def _compute_objective(self, task_loss: torch.Tensor) -> torch.Tensor:
        """Build the optimized objective while keeping task loss separately loggable."""
        objective = self.task_loss_scale * task_loss
        if self.weight_decay:
            objective = objective + self.weight_decay * (
                self.model.rnn_step.W_rec.weight**2
            ).sum()
        if self.sgld_parameter_prior:
            squared_norm = sum(
                (parameter**2).sum() for parameter in self.model.parameters()
            )
            objective = objective + 0.5 * squared_norm / self.sgld_beta
        return objective

    def _compute_loss(self, outputs: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        outputs, targets = self._after_burn_in(outputs, targets)
        if self.task == "categorical_multiscale_hmm":
            task_loss = F.cross_entropy(
                outputs.reshape(-1, outputs.shape[-1]), targets.reshape(-1).long()
            )
            probabilities = torch.softmax(outputs, dim=-1)
            bit_probabilities = torch.einsum(
                "btv,vk->btk", probabilities, self.token_bit_table
            ).clamp(1e-7, 1.0 - 1e-7)
            target_bits = self.token_bit_table[targets.long()]
            per_channel = -(
                target_bits * torch.log(bit_probabilities)
                + (1.0 - target_bits) * torch.log1p(-bit_probabilities)
            ).mean(dim=(0, 1))
            return task_loss, {
                f"channel_{index}": channel_loss
                for index, channel_loss in enumerate(per_channel)
            }
        if self.task == "sequential_mnist":
            outputs_final = outputs[:, -1, :]
            targets_final = targets[:, -1, :]
            per_channel_loss = self.loss_fn(outputs_final, targets_final).mean(dim=0)
            return per_channel_loss.mean(), {
                f"channel_{i}": per_channel_loss[i].item()
                for i in range(per_channel_loss.shape[0])
            }
        if self.task in (
            "flip_flop",
            "sine_wave",
            "signed_flip_flop",
            "cumulative_vector_addition",
            "filtered_hermite",
            "filtered_polynomial",
            "driven_resonator",
            "context_gated_memory",
            "wiener_flip_flop",
            "gaussian_flip_flop_surrogate",
            "hermite_sine_cue",
        ):
            batch_size, seq_len, n_channels = outputs.shape
            outputs_flat = outputs.reshape(-1, n_channels)
            targets_flat = targets.reshape(-1, n_channels)
            per_sample_loss = self.loss_fn(outputs_flat, targets_flat)
            per_channel_loss = per_sample_loss.mean(dim=0)
            total_loss = per_channel_loss.mean()
            per_channel_dict = {
                f"channel_{i}": per_channel_loss[i].item()
                for i in range(n_channels)
            }
            return total_loss, per_channel_dict
        else:
            raise ValueError(f"Unknown task: {self.task}")

    def _compute_accuracy(
        self, outputs: torch.Tensor, targets: torch.Tensor
    ) -> tuple[torch.Tensor | None, dict[str, float] | None]:
        outputs, targets = self._after_burn_in(outputs, targets)
        if self.task == "categorical_multiscale_hmm":
            probabilities = torch.softmax(outputs, dim=-1)
            bit_probabilities = torch.einsum(
                "btv,vk->btk", probabilities, self.token_bit_table
            )
            target_bits = self.token_bit_table[targets.long()]
            per_channel = (
                (bit_probabilities >= 0.5) == (target_bits >= 0.5)
            ).float().mean(dim=(0, 1))
            token_accuracy = (
                outputs.argmax(dim=-1) == targets.long()
            ).float().mean()
            return token_accuracy, {
                f"channel_{index}": channel_accuracy
                for index, channel_accuracy in enumerate(per_channel)
            }
        if self.task == "flip_flop":
            preds = (torch.sigmoid(outputs) > 0.5).float()
            per_channel_acc = (preds == targets).float().mean(dim=(0, 1))
            overall_acc = per_channel_acc.mean()
            per_channel_dict = {
                f"channel_{i}": per_channel_acc[i].item()
                for i in range(per_channel_acc.shape[0])
            }
            return overall_acc, per_channel_dict
        elif self.task == "signed_flip_flop":
            threshold = self.signed_output_threshold
            preds = torch.zeros_like(outputs)
            preds = torch.where(outputs > threshold, torch.ones_like(preds), preds)
            preds = torch.where(outputs < -threshold, -torch.ones_like(preds), preds)
            per_channel_acc = (preds == targets).float().mean(dim=(0, 1))
            overall_acc = per_channel_acc.mean()
            per_channel_dict = {
                f"channel_{i}": per_channel_acc[i].item()
                for i in range(per_channel_acc.shape[0])
            }
            return overall_acc, per_channel_dict
        elif self.task in (
            "sine_wave",
            "cumulative_vector_addition",
            "filtered_hermite",
            "filtered_polynomial",
            "driven_resonator",
            "context_gated_memory",
            "wiener_flip_flop",
            "gaussian_flip_flop_surrogate",
            "hermite_sine_cue",
        ):
            mse = ((outputs - targets) ** 2).mean()
            var = targets.var()
            r_squared = 1.0 - mse / (var + 1e-8)
            per_channel_r2 = {}
            for i in range(outputs.shape[-1]):
                ch_mse = ((outputs[..., i] - targets[..., i]) ** 2).mean()
                ch_var = targets[..., i].var()
                per_channel_r2[f"channel_{i}"] = (1.0 - ch_mse / (ch_var + 1e-8)).item()
            return r_squared, per_channel_r2
        elif self.task == "sequential_mnist":
            outputs_final = outputs[:, -1, :]
            targets_final = targets[:, -1, :]
            labels = targets_final.argmax(dim=-1)
            predictions = outputs_final.argmax(dim=-1)
            correct = predictions == labels
            per_class = {}
            for class_index in range(outputs_final.shape[-1]):
                mask = labels == class_index
                per_class[f"channel_{class_index}"] = (
                    correct[mask].float().mean().item() if mask.any() else float("nan")
                )
            return correct.float().mean(), per_class
        else:
            return None, None

    def _after_burn_in(
        self, outputs: torch.Tensor, targets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.loss_burn_in_steps == 0:
            return outputs, targets
        if self.loss_burn_in_steps >= outputs.shape[1]:
            raise ValueError(
                "loss_burn_in_steps must be smaller than the sequence length"
            )
        return (
            outputs[:, self.loss_burn_in_steps :, :],
            targets[:, self.loss_burn_in_steps :, ...],
        )

    def _prepare_inputs(self, inputs: torch.Tensor) -> torch.Tensor:
        """Convert categorical token IDs to the RNN's dense input vectors."""
        if self.task != "categorical_multiscale_hmm":
            return inputs
        if inputs.ndim != 2 or inputs.is_floating_point():
            raise ValueError("categorical RNN inputs must be integer token IDs [B, T]")
        return F.one_hot(
            inputs.long(), num_classes=self.model.input_size
        ).to(dtype=self.model.rnn_step.W_in.weight.dtype)

    def _get_init_kwargs(self, inputs, targets):
        """Build init_context / init_hidden kwargs for the forward pass."""
        if self.init_hidden_value is not None:
            batch_size = inputs.shape[0]
            init_h = torch.full(
                (batch_size, self.model.hidden_size),
                self.init_hidden_value,
                device=inputs.device,
            )
            return {"init_hidden": init_h}
        return {}

    def training_step(self, batch) -> torch.Tensor:
        inputs, aux_info, targets = batch

        _, outputs = self.model(
            inputs=self._prepare_inputs(inputs),
            return_hidden_states=False,
            **self._get_init_kwargs(inputs, targets),
        )

        task_loss, per_channel_losses = self._compute_loss(outputs, targets)
        objective = self._compute_objective(task_loss)

        self.log("train_loss", task_loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("train_objective", objective, on_step=True, on_epoch=True, sync_dist=True)
        
        if per_channel_losses is not None:
            for channel_name, channel_loss in per_channel_losses.items():
                self.log(f"train_loss_{channel_name}", channel_loss, on_step=True, on_epoch=True, sync_dist=True)

        accuracy, per_channel_acc = self._compute_accuracy(outputs, targets)
        if accuracy is not None:
            self.log("train_accuracy", accuracy, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
            if per_channel_acc is not None:
                for channel_name, acc in per_channel_acc.items():
                    self.log(f"train_accuracy_{channel_name}", acc, on_step=True, on_epoch=True, sync_dist=True)

        self._log_functional_component_recovery(
            "train", outputs, aux_info, on_step=True
        )

        return objective

    def validation_step(self, batch) -> torch.Tensor:
        inputs, aux_info, targets = batch

        _, outputs = self.model(
            inputs=self._prepare_inputs(inputs),
            return_hidden_states=False,
            **self._get_init_kwargs(inputs, targets),
        )

        task_loss, per_channel_losses = self._compute_loss(outputs, targets)
        objective = self._compute_objective(task_loss)

        self.log("val_loss", task_loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val_objective", objective, on_step=False, on_epoch=True, sync_dist=True)
        
        if per_channel_losses is not None:
            for channel_name, channel_loss in per_channel_losses.items():
                self.log(f"val_loss_{channel_name}", channel_loss, on_step=False, on_epoch=True, sync_dist=True)

        accuracy, per_channel_acc = self._compute_accuracy(outputs, targets)
        if accuracy is not None:
            self.log("val_accuracy", accuracy, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
            if per_channel_acc is not None:
                for channel_name, acc in per_channel_acc.items():
                    self.log(f"val_accuracy_{channel_name}", acc, on_step=False, on_epoch=True, sync_dist=True)

        self._log_functional_component_recovery(
            "val", outputs, aux_info, on_step=False
        )

        return task_loss

    def _log_functional_component_recovery(
        self,
        prefix: str,
        outputs: torch.Tensor,
        auxiliary_components: torch.Tensor,
        *,
        on_step: bool,
    ) -> None:
        """Log projections onto orthogonal target contributions when available."""
        if self.task != "filtered_polynomial":
            return
        outputs, components = self._after_burn_in(outputs, auxiliary_components)
        if outputs.shape[-1] != 1 or components.ndim != 3:
            raise ValueError(
                "filtered_polynomial expects scalar outputs and [B,T,Q] components"
            )
        if len(self.functional_component_orders) != components.shape[-1]:
            raise ValueError(
                "functional_component_orders must match the auxiliary component axis"
            )
        prediction = outputs[..., 0]
        for index, order in enumerate(self.functional_component_orders):
            component = components[..., index]
            denominator = component.square().mean().clamp_min(1e-12)
            recovery = (prediction * component).mean() / denominator
            self.log(
                f"{prefix}_component_recovery_order_{order}",
                recovery,
                on_step=on_step,
                on_epoch=True,
                sync_dist=True,
            )

    def configure_optimizers(self):
        if self.optimizer_name == "adam":
            optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=0.0,
            )
        elif self.optimizer_name == "sgd":
            optimizer = torch.optim.SGD(
                self.model.parameters(),
                lr=self.learning_rate,
                momentum=self.sgd_momentum,
                nesterov=self.sgd_nesterov,
                weight_decay=0.0,
            )
        else:
            from learning_dynamics.optimizers import SGLD

            optimizer = SGLD(
                self.model.parameters(),
                lr=self.learning_rate,
                beta=self.sgld_beta,
                add_noise=self.sgld_add_noise,
            )

        if not self.use_lr_scheduler:
            return optimizer

        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=self.step_size, gamma=self.lr_scheduler_gamma
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": self.lr_interval,
                "monitor": "val_loss",
            },
        }

    def on_before_optimizer_step(self, optimizer):
        """Apply alpha-based gradient preconditioning before optimizer step."""
        if not self.precondition_gradients:
            return

        alphas = self.model.rnn_step.current_alphas.detach()
        preconditioner = 1.0 / (alphas + self.eps_alpha)
        
        if self.model.rnn_step.W_in.weight.grad is not None:
            self.model.rnn_step.W_in.weight.grad *= preconditioner.unsqueeze(1)
        if self.model.rnn_step.W_in.bias.grad is not None:
            self.model.rnn_step.W_in.bias.grad *= preconditioner
        if self.model.rnn_step.W_rec.weight.grad is not None:
            self.model.rnn_step.W_rec.weight.grad *= preconditioner.unsqueeze(1)
        if self.model.rnn_step.W_rec.bias.grad is not None:
            self.model.rnn_step.W_rec.bias.grad *= preconditioner
        if self.model.W_h_init.weight.grad is not None:
            self.model.W_h_init.weight.grad *= preconditioner.unsqueeze(1)

    def on_train_start(self):
        """Log time constant statistics at the start of training."""
        stats_fn = getattr(self.model, "get_time_constant_stats", None)
        if stats_fn is not None:
            tc_stats = stats_fn()
            print(f"Time constant statistics: {tc_stats}")
        if self.precondition_gradients:
            print(f"Gradient preconditioning ENABLED (eps_alpha={self.eps_alpha})")
