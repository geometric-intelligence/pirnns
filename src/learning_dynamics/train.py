"""
Unified training entry point for sequence models.

``model_type`` selects an architecture factory (currently RNNs and small
transformer/linear-sequence models) while tasks share the same datamodule,
artifact, checkpoint, and sweep machinery.

Usage:
    python train.py --config configs/rnn/flip_flop.yaml
"""

# Resolve this checkout before any environment-installed package.
from pathlib import Path as _LayoutPath
import sys as _layout_sys
_layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '__notebook__.py')).resolve()
_layout_root = next((p for p in _layout_file.parents if (p / 'pyproject.toml').is_file()), None)
if _layout_root is not None:
    _layout_sys.path.insert(0, str(_layout_root))
    _layout_sys.path.insert(0, str(_layout_root / 'src'))


import argparse
import datetime
import json
import os

import torch
import torch.nn as nn
import yaml
import wandb
from lightning import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.utilities.rank_zero import rank_zero_only

from learning_dynamics.callbacks import (
    LossLoggerCallback,
    GradientStatisticsCallback,
    TauTrajectoryCallback,
    LocalDynamicsTrajectoryCallback,
    SpectralSnapshotCallback,
    SpectralTrajectoryCallback,
    RecurrentRestructuringCallback,
)
from learning_dynamics.datamodules import (
    FlipFlopDataModule,
    SignedFlipFlopDataModule,
    GaussianFlipFlopSurrogateDataModule,
    NullDataModule,
    SineWaveDataModule,
    CumulativeVectorAdditionDataModule,
    FilteredHermiteDataModule,
    FilteredPolynomialDataModule,
    DrivenResonatorDataModule,
    ContextGatedMemoryDataModule,
    HermiteSineCueDataModule,
    MultiscaleHMMDataModule,
    CategoricalMultiscaleHMMDataModule,
    SequentialMNISTDataModule,
)
from learning_dynamics import run_ids
from learning_dynamics import convergence as convergence_metrics
from learning_dynamics import provenance
from learning_dynamics.presets import resolve_presets

from learning_dynamics.paths import require_runs_root

log_dir = None


def _capture_rng_state() -> dict:
    """Snapshot torch + numpy + cuda RNG states for reproducibility."""
    import numpy as _np
    state = {
        "torch": torch.get_rng_state(),
        "numpy": _np.random.get_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


@rank_zero_only
def _dump_rng_state(run_dir: str, tag: str) -> None:
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, f"rng_state_{tag}.pt")
    torch.save(_capture_rng_state(), path)
    print(f"RNG state ({tag}) saved to: {path}")


@rank_zero_only
def _write_completion_marker(run_dir: str, result: dict) -> None:
    """Write the completion marker that makes reruns skippable/resumable."""
    os.makedirs(run_dir, exist_ok=True)
    with open(run_ids.marker_path(run_dir), "w") as f:
        yaml.dump(result, f, default_flow_style=False)


def _prepare_checkpoint_continuation(
    config: dict,
) -> tuple[str | None, dict | None]:
    """Resolve a Lightning checkpoint and infer continuation bookkeeping.

    ``max_steps`` remains the total desired horizon, not an additional-step
    count.  For online multiscale-HMM data, the iterator offset is advanced to
    the next pseudo-epoch so a resumed job does not replay its original data.
    The preceding loss curve is also carried into the new run by default.
    """
    checkpoint_path = config.get("resume_from_checkpoint")
    if checkpoint_path is None:
        return None, None

    checkpoint_path = os.path.expanduser(str(checkpoint_path))
    if not os.path.isabs(checkpoint_path):
        checkpoint_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), checkpoint_path)
        )
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"resume checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    source_step = int(checkpoint.get("global_step", 0))
    source_epoch = int(checkpoint.get("epoch", -1))
    if config.get("max_steps") is not None and int(config["max_steps"]) <= source_step:
        raise ValueError(
            f"max_steps={config['max_steps']} must exceed resumed global_step="
            f"{source_step}"
        )

    config["resume_from_checkpoint"] = checkpoint_path
    if config.get("task") == "multiscale_hmm":
        config.setdefault("train_iterator_start", source_epoch + 1)

    initial_curve_path = config.get("initial_training_curve_path")
    if initial_curve_path is None and config.get("prepend_training_curve", True):
        source_run_dir = os.path.dirname(os.path.dirname(checkpoint_path))
        candidate = os.path.join(source_run_dir, "training_losses.json")
        if os.path.isfile(candidate):
            initial_curve_path = candidate
    elif initial_curve_path is not None:
        initial_curve_path = os.path.expanduser(str(initial_curve_path))
        if not os.path.isabs(initial_curve_path):
            initial_curve_path = os.path.abspath(
                os.path.join(os.path.dirname(__file__), initial_curve_path)
            )

    if initial_curve_path is not None:
        if not os.path.isfile(initial_curve_path):
            raise FileNotFoundError(
                f"initial training curve not found: {initial_curve_path}"
            )
        with open(initial_curve_path) as f:
            initial_curve = json.load(f)
        initial_steps = initial_curve.get("steps", [])
        if initial_steps and int(initial_steps[-1]) > source_step:
            raise ValueError(
                "initial training curve extends beyond the resume checkpoint: "
                f"curve ends at step {initial_steps[-1]}, checkpoint is at "
                f"step {source_step}"
            )
        config["initial_training_curve_path"] = initial_curve_path

    return checkpoint_path, {
        "checkpoint": checkpoint_path,
        "source_global_step": source_step,
        "source_epoch": source_epoch,
        "train_iterator_start": config.get("train_iterator_start"),
        "initial_training_curve_path": initial_curve_path,
    }


# ============================================================================
# Datamodule factory (shared across all architectures)
# ============================================================================

def create_datamodule(config: dict):
    """Create datamodule based on task type in config."""
    task = config.get("task", "flip_flop")

    if task == "flip_flop":
        datamodule = FlipFlopDataModule(
            n_bits=config["n_bits"],
            p_pulse=config["p_pulse"],
            pulse_amplitude=config.get("pulse_amplitude", 1.0),
            force_initial_pulse=config.get("force_initial_pulse", False),
            num_time_steps=config["num_time_steps"],
            num_val_trajectories=config.get("num_val_trajectories", 2000),
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
            validation_seed=config.get("validation_seed"),
        )
        config["input_size"] = datamodule.input_size
        config["output_size"] = datamodule.output_size

    elif task == "signed_flip_flop":
        datamodule = SignedFlipFlopDataModule(
            n_bits=config["n_bits"],
            p_pulse=config["p_pulse"],
            pulse_amplitude=config.get("pulse_amplitude", 1.0),
            num_time_steps=config["num_time_steps"],
            num_val_trajectories=config.get("num_val_trajectories", 100),
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
            validation_seed=config.get("validation_seed"),
        )
        config["input_size"] = datamodule.input_size
        config["output_size"] = datamodule.output_size

    elif task == "wiener_flip_flop":
        datamodule = SignedFlipFlopDataModule(
            n_bits=config.get("n_bits", 1),
            p_pulse=config["p_pulse"],
            pulse_amplitude=config.get("pulse_amplitude", 1.0),
            num_time_steps=config["num_time_steps"],
            num_val_trajectories=config.get("num_val_trajectories", 512),
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
            validation_seed=config.get("validation_seed"),
        )
        config["input_size"] = datamodule.input_size
        config["output_size"] = datamodule.output_size

    elif task == "gaussian_flip_flop_surrogate":
        datamodule = GaussianFlipFlopSurrogateDataModule(
            n_bits=config.get("n_bits", 1),
            p_pulse=config["p_pulse"],
            num_time_steps=config["num_time_steps"],
            num_val_trajectories=config.get("num_val_trajectories", 512),
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
            validation_seed=config.get("validation_seed", 0),
            training_seed=config.get("training_seed", config.get("seed")),
        )
        config["input_size"] = datamodule.input_size
        config["output_size"] = datamodule.output_size

    elif task == "sine_wave":
        datamodule = SineWaveDataModule(
            n_pairs=config.get("n_pairs", 1),
            periods=config.get("periods", config.get("period", 10.0)),
            dt=config["dt"],
            num_time_steps=config["num_time_steps"],
            init_hidden_value=config.get("init_hidden_value", 1.0),
            random_phase=config.get("random_phase", False),
            num_val_trajectories=config.get("num_val_trajectories", 200),
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
        )
        config["input_size"] = datamodule.input_size
        config["output_size"] = datamodule.output_size
        config["init_hidden_value"] = datamodule.init_hidden_value

    elif task == "hermite_sine_cue":
        datamodule = HermiteSineCueDataModule(
            hermite_orders=config.get("hermite_orders", [1, 2]),
            input_feature_orders=config.get("input_feature_orders", [1]),
            period=config.get("period", 20.0),
            dt=config["dt"],
            num_time_steps=config["num_time_steps"],
            num_val_trajectories=config.get("num_val_trajectories", 512),
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
            validation_seed=config.get("validation_seed", 0),
        )
        config["input_size"] = datamodule.input_size
        config["output_size"] = datamodule.output_size

    elif task == "cumulative_vector_addition":
        datamodule = CumulativeVectorAdditionDataModule(
            vector_size=config.get("vector_size", 2),
            increment_distribution=config.get(
                "increment_distribution", "gaussian"
            ),
            increment_std=config.get("increment_std", 0.1),
            increment_probability=config.get("increment_probability", 1.0),
            num_time_steps=config["num_time_steps"],
            num_val_trajectories=config.get("num_val_trajectories", 500),
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
        )
        config["input_size"] = datamodule.input_size
        config["output_size"] = datamodule.output_size

    elif task == "filtered_hermite":
        datamodule = FilteredHermiteDataModule(
            hermite_orders=config.get("hermite_orders", [1, 2]),
            pole_radii=config.get("pole_radii", [0.95]),
            input_feature_orders=config.get("input_feature_orders", [1]),
            num_time_steps=config["num_time_steps"],
            num_val_trajectories=config.get("num_val_trajectories", 500),
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
            validation_seed=config.get("validation_seed", 0),
            training_seed=config.get("training_seed", config.get("seed")),
            stationary_initialization=config.get(
                "stationary_initialization", False
            ),
        )
        config["input_size"] = datamodule.input_size
        config["output_size"] = datamodule.output_size

    elif task == "filtered_polynomial":
        datamodule = FilteredPolynomialDataModule(
            polynomial_coefficients=config.get(
                "polynomial_coefficients", [0.0, 0.0, 0.0, 1.0]
            ),
            pole_radius=config.get("pole_radius", 0.9),
            input_ar1=config.get("input_ar1", 0.0),
            center_polynomial=config.get("center_polynomial", True),
            normalize_target_variance=config.get(
                "normalize_target_variance", True
            ),
            num_time_steps=config["num_time_steps"],
            num_val_trajectories=config.get("num_val_trajectories", 512),
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
            validation_seed=config.get("validation_seed", 2718),
            training_seed=config.get("training_seed", config.get("seed")),
        )
        config["input_size"] = datamodule.input_size
        config["output_size"] = datamodule.output_size
        config["functional_component_orders"] = list(
            datamodule.component_orders
        )

    elif task == "driven_resonator":
        datamodule = DrivenResonatorDataModule(
            radii=config.get("resonator_radii", [0.75, 0.88, 0.96]),
            frequencies=config.get(
                "resonator_frequencies",
                [0.2617993877991494, 0.5235987755982988, 1.0471975511965976],
            ),
            input_std=config.get("input_std", 1.0),
            observation_noise_std=config.get("observation_noise_std", 0.0),
            num_time_steps=config["num_time_steps"],
            num_val_trajectories=config.get("num_val_trajectories", 512),
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
            validation_seed=config.get("validation_seed", 31415),
            training_seed=config.get("training_seed", config.get("seed")),
        )
        config["input_size"] = datamodule.input_size
        config["output_size"] = datamodule.output_size

    elif task == "context_gated_memory":
        datamodule = ContextGatedMemoryDataModule(
            memory_poles=config.get("memory_poles", [0.9, 0.98]),
            context_correlation=config.get("context_correlation", 0.95),
            num_time_steps=config["num_time_steps"],
            num_val_trajectories=config.get("num_val_trajectories", 512),
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
            validation_seed=config.get("validation_seed", 0),
        )
        config["input_size"] = datamodule.input_size
        config["output_size"] = datamodule.output_size

    elif task == "multiscale_hmm":
        datamodule = MultiscaleHMMDataModule(
            n_components=config.get("n_components", 3),
            timescales=config.get("timescales", [8.0, 32.0, 128.0]),
            observation_flip_probability=config.get(
                "observation_flip_probability", 0.15
            ),
            num_time_steps=config.get(
                "context_length", config.get("num_time_steps", 256)
            ),
            num_val_trajectories=config.get("num_val_trajectories", 1024),
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
            seed=config.get("seed", 0),
            validation_seed=config.get("validation_seed", 0),
            prediction_mode=config.get("prediction_mode", "last"),
            train_iterator_start=config.get("train_iterator_start", 0),
        )
        config["input_size"] = datamodule.input_size
        config["output_size"] = datamodule.output_size

    elif task == "categorical_multiscale_hmm":
        datamodule = CategoricalMultiscaleHMMDataModule(
            n_components=config.get("n_components", 3),
            timescales=config.get("timescales", [8.0, 32.0, 128.0]),
            observation_flip_probabilities=config.get(
                "observation_flip_probabilities",
                config.get("observation_flip_probability", 0.15),
            ),
            num_time_steps=config.get(
                "context_length", config.get("num_time_steps", 128)
            ),
            num_train_tokens=config.get("num_train_tokens"),
            nested_pool_num_tokens=config.get("nested_pool_num_tokens"),
            num_val_trajectories=config.get("num_val_trajectories", 1024),
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
            seed=config.get("data_seed", config.get("seed", 0)),
            validation_seed=config.get("validation_seed", 1),
            prediction_mode=config.get("prediction_mode", "all"),
            bayes_reference_context_length=config.get(
                "bayes_reference_context_length"
            ),
            bayes_reference_trajectories=config.get(
                "bayes_reference_trajectories", 8192
            ),
            statistic_fit_min_lag=config.get("statistic_fit_min_lag", 2),
            statistic_fit_max_lag=config.get("statistic_fit_max_lag"),
            entropy_fit_min_context=config.get("entropy_fit_min_context"),
            entropy_fit_max_context=config.get("entropy_fit_max_context"),
        )
        config["input_size"] = datamodule.input_size
        config["output_size"] = datamodule.output_size

    elif task == "sequential_mnist":
        datamodule = SequentialMNISTDataModule(
            data_dir=config.get("data_dir", "~/.cache/timescales/mnist"),
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
            data_seed=config.get("data_seed", 0),
            train_subset=config.get("train_subset"),
            val_subset=config.get("val_subset"),
            center_targets=config.get("center_targets", True),
            download=config.get("download", True),
        )
        config["input_size"] = datamodule.input_size
        config["output_size"] = datamodule.output_size
        config["context_length"] = datamodule.num_time_steps

    elif task == "null":
        datamodule = NullDataModule(
            input_size=config.get("input_size", 1),
            num_time_steps=config["num_time_steps"],
            num_trajectories=config["num_trajectories"],
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
            train_val_split=config["train_val_split"],
        )
        config["input_size"] = datamodule.input_size
        config["output_size"] = datamodule.output_size

    else:
        raise ValueError(f"Unknown task: {task}")

    return datamodule


# ============================================================================
# Model factories
# ============================================================================

def _create_rnn_model(config: dict):
    from learning_dynamics.rnns.rnn import RNN, RNNLightning
    from learning_dynamics.rnns.activations import resolve_activation

    global_init_scale = config.get("global_init_scale")
    default_init_scale = (
        1.0 if global_init_scale is None else float(global_init_scale)
    )
    model = RNN(
        input_size=config["input_size"],
        hidden_size=config["hidden_size"],
        output_size=config["output_size"],
        dt=config["dt"],
        time_constants_config=config.get("time_constants_config"),
        activation=resolve_activation(
            config["activation"], config.get("activation_kwargs")
        ),
        learn_time_constants=config["learn_time_constants"],
        init_time_constant=config.get("init_time_constant"),
        init_time_constants_config=config.get("init_time_constants_config"),
        shared_time_constant=config["shared_time_constant"],
        normalize_hidden=config["normalize_hidden"],
        zero_diag_wrec=config["zero_diag_wrec"],
        recurrent_gain=config["recurrent_gain"],
        noise_std=config["noise_std"],
        wrec_init=config["wrec_init"],
        wrec_init_config=config.get("wrec_init_config"),
        wrec_init_scale=config.get("wrec_init_scale", default_init_scale),
        win_init_scale=config.get("win_init_scale", default_init_scale),
        wout_init_scale=config.get("wout_init_scale", default_init_scale),
        recurrent_parameterization=config.get(
            "recurrent_parameterization", "standard"
        ),
        output_coupling_gamma=config.get("output_coupling_gamma"),
        use_biases=config.get("use_biases", True),
        input_bias_init_std=config.get("input_bias_init_std", 0.0),
        alpha_parameterization=config["alpha_parameterization"],
        stability_param=config.get("stability_param", 2.0),
        dynamics_type=config["dynamics_type"],
    )

    if "max_steps" in config:
        lr_step_size = config.get("lr_step_size", 1000)
        lr_interval = "step"
    else:
        lr_step_size = config["step_size"]
        lr_interval = "epoch"

    lightning_module = RNNLightning(
        model=model,
        learning_rate=config["learning_rate"],
        weight_decay=config["weight_decay"],
        step_size=lr_step_size,
        gamma=config.get("gamma", 1.0),
        task=config.get("task", "flip_flop"),
        precondition_gradients=config.get("precondition_gradients", False),
        eps_alpha=config.get("eps_alpha", 1e-2),
        lr_interval=lr_interval,
        init_hidden_value=config.get("init_hidden_value"),
        signed_output_threshold=config.get("signed_output_threshold", 0.33),
        loss_burn_in_steps=config.get("loss_burn_in_steps", 0),
        optimizer_name=config.get("optimizer_name", "adam"),
        use_lr_scheduler=config.get("use_lr_scheduler", True),
        lr_scheduler_gamma=config.get("lr_scheduler_gamma"),
        sgld_beta=config.get("sgld_beta", 2000.0),
        sgld_add_noise=config.get("sgld_add_noise", True),
        sgld_parameter_prior=config.get("sgld_parameter_prior", False),
        sgd_momentum=config.get("sgd_momentum", 0.9),
        sgd_nesterov=config.get("sgd_nesterov", False),
        clark_loss_scaling=config.get("clark_loss_scaling", True),
        n_components=config.get("n_components"),
        functional_component_orders=config.get("functional_component_orders"),
    )
    return model, lightning_module


def _create_gated_flip_flop_model(config: dict):
    from learning_dynamics.rnns import GatedFlipFlopPredictor, RNNLightning

    model = GatedFlipFlopPredictor(
        n_bits=config.get("n_bits", config["input_size"]),
        p_pulse=config["p_pulse"],
        pulse_amplitude=config.get("pulse_amplitude", 1.0),
        init_a=config.get("gated_init_a"),
        init_b=config.get("gated_init_b", 1.0),
        init_c=config.get("gated_init_c", 0.0),
    )
    lightning_module = RNNLightning(
        model=model,
        learning_rate=config["learning_rate"],
        weight_decay=0.0,
        step_size=config.get("lr_step_size", 1000),
        gamma=config.get("gamma", 1.0),
        task=config["task"],
        lr_interval="step",
        loss_burn_in_steps=config.get("loss_burn_in_steps", 0),
        optimizer_name=config.get("optimizer_name", "adam"),
        use_lr_scheduler=config.get("use_lr_scheduler", False),
    )
    return model, lightning_module


def _create_transformer_model(config: dict):
    from learning_dynamics.transformers import (
        TransformerSequenceLightning,
        create_sequence_model,
    )

    model = create_sequence_model(
        architecture=config["architecture"],
        input_size=config["input_size"],
        output_size=config["output_size"],
        d_model=config.get("d_model", 48),
        n_heads=config.get("n_heads", 3),
        max_context_length=config.get(
            "max_context_length", config["context_length"]
        ),
        d_mlp=config.get("d_mlp", 96),
        residual_init_scale=config.get("residual_init_scale", 0.08),
        residual_gain=config.get("residual_gain", 1.0),
        attention_logit_scale=config.get("attention_logit_scale", 1.0),
        output_coupling_gamma=config.get("output_coupling_gamma"),
    )
    lightning_module = TransformerSequenceLightning(
        model=model,
        learning_rate=config["learning_rate"],
        weight_decay=config.get("weight_decay", 0.0),
        optimizer_name=config.get("optimizer_name", "adam"),
        use_lr_scheduler=config.get("use_lr_scheduler", False),
        lr_step_size=config.get("lr_step_size", 1000),
        lr_scheduler_gamma=config.get("lr_scheduler_gamma", 1.0),
        sgld_beta=config.get("sgld_beta", 2000.0),
        sgld_add_noise=config.get("sgld_add_noise", True),
        clark_loss_scaling=config.get("clark_loss_scaling", True),
        prediction_mode=config.get("prediction_mode", "last"),
        loss_function=config.get("loss_function", "mse"),
        n_components=config.get("n_components"),
    )
    return model, lightning_module


MODEL_FACTORIES = {
    "rnn": _create_rnn_model,
    "multitimescale": _create_rnn_model,  # backward compat
    "transformer": _create_transformer_model,
    "gated_flip_flop": _create_gated_flip_flop_model,
}


# ============================================================================
# Callback assembly
# ============================================================================

def _build_callbacks(config: dict, run_dir: str, datamodule=None):
    """Build the list of Lightning callbacks based on config."""
    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(run_dir, "checkpoints"),
        filename="best-model-{epoch:02d}-{val_loss:.3f}",
        save_top_k=1,
        monitor="val_loss",
        mode="min",
        save_last=True,
    )
    loss_logger = LossLoggerCallback(
        save_dir=run_dir,
        initial_curve_path=config.get("initial_training_curve_path"),
    )
    callbacks = [checkpoint_callback, loss_logger]

    is_rnn = config.get("model_type") in {"rnn", "multitimescale"}

    if config.get("track_tau_trajectory", is_rnn) and is_rnn:
        callbacks.append(TauTrajectoryCallback(save_dir=run_dir))

    if config.get("track_spectral_snapshots", True) and config.get("model_type") == "rnn":
        callbacks.append(SpectralSnapshotCallback(
            save_dir=run_dir,
            eps_real_axis=config.get("eps_real_axis", 0.1),
        ))

    if config.get("track_spectral_trajectory", False) and config.get("model_type") == "rnn":
        callbacks.append(SpectralTrajectoryCallback(
            save_dir=run_dir,
            top_k=config.get("spectral_trajectory_top_k", 2),
            log_every_n_validation_epochs=config.get(
                "spectral_trajectory_log_every_n_validation_epochs", 1
            ),
            include_wrec=config.get("spectral_trajectory_include_wrec", True),
        ))

    if config.get("track_local_dynamics_trajectory", False) and is_rnn:
        callbacks.append(LocalDynamicsTrajectoryCallback(
            save_dir=run_dir,
            log_every_n_validation_epochs=config.get(
                "local_dynamics_log_every_n_validation_epochs", 1
            ),
            fixed_point_tolerance=config.get(
                "fixed_point_tolerance", 1e-7
            ),
            fixed_point_max_iterations=config.get(
                "fixed_point_max_iterations", 500
            ),
        ))

    if config.get("track_gradients", False):
        callbacks.append(GradientStatisticsCallback(
            save_dir=run_dir,
            log_every_n_steps=config.get("grad_log_every_n_steps", 100),
            track_per_weight_matrix=config.get("grad_track_per_weight_matrix", True),
        ))

    if config.get("track_recurrent_restructuring", False) and is_rnn:
        callbacks.append(RecurrentRestructuringCallback(save_dir=run_dir))

    checkpoint_every_n_steps = config.get("save_checkpoint_every_n_steps")
    if checkpoint_every_n_steps is not None and checkpoint_every_n_steps > 0:
        callbacks.append(ModelCheckpoint(
            dirpath=os.path.join(run_dir, "checkpoints"),
            filename="checkpoint-step={step:06d}",
            every_n_train_steps=int(checkpoint_every_n_steps),
            save_top_k=-1,
            auto_insert_metric_name=False,
        ))

    checkpoint_every_n = config.get("save_checkpoint_every_n_epochs", None)
    if checkpoint_every_n is not None and checkpoint_every_n > 0:
        callbacks.append(ModelCheckpoint(
            dirpath=os.path.join(run_dir, "checkpoints"),
            filename="checkpoint-epoch={epoch:03d}",
            every_n_epochs=checkpoint_every_n,
            save_top_k=-1,
        ))

    return callbacks


# ============================================================================
# Training loop (shared across all architectures)
# ============================================================================

def single_seed(config: dict) -> dict:
    """Train a single seed. Used by both single runs and sweeps."""
    global log_dir
    log_dir = str(require_runs_root())
    seed_everything(config["seed"], workers=True)

    model_type = config["model_type"]
    seed = config["seed"]

    # Deterministic identity: same (config, seed) -> same run_id and output dir,
    # so reruns are idempotent and sweeps resumable. started_at is kept only for
    # human-readable logging/wandb, not for the directory layout.
    # NOTE: fingerprint the *as-authored* config BEFORE preset resolution, so
    # sweep-level resume (which fingerprints the authored config) agrees.
    fingerprint = run_ids.config_fingerprint(config)
    run_id = run_ids.run_id_for(config, seed)
    started_at = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    # Expand high-level presets (trainable / tau_init) into low-level keys; the
    # resolved config is what gets saved alongside the run.
    resolve_presets(config)

    print(f"[train] model_type={model_type}, seed={seed}, run_id={run_id}")

    if model_type not in MODEL_FACTORIES:
        raise ValueError(
            f"Unknown model_type: {model_type!r}. "
            f"Supported: {list(MODEL_FACTORIES.keys())}"
        )

    # Directory layout
    if "sweep_dir" in config and "experiment_name" in config:
        run_dir = os.path.join(
            config["sweep_dir"], config["experiment_name"], f"seed_{seed}"
        )
        wandb_name = (
            f"{config['project_name']}_{config['experiment_name']}_seed{seed}_{run_id}"
        )
        wandb_group = os.path.basename(config["sweep_dir"])
        wandb_job_type = config["experiment_name"]
    else:
        run_dir = os.path.join(log_dir, "single_runs", f"{model_type}_{run_id}")
        wandb_name = f"{config['project_name']}_{model_type}_{run_id}"
        wandb_group = None
        wandb_job_type = "single_run"

    wandb_tags = [model_type]
    if config.get("architecture"):
        wandb_tags.append(config["architecture"])
    if config.get("activation"):
        wandb_tags.append(config["activation"])
    if "experiment_name" in config:
        wandb_tags.append(config["experiment_name"])

    checkpoints_dir = os.path.join(run_dir, "checkpoints")

    # Idempotent rerun: if this exact run already finished, skip it (unless forced).
    if run_ids.is_complete(run_dir, fingerprint) and not config.get("force_rerun", False):
        print(f"  [skip] run already complete: {run_dir}")
        marker = run_ids.load_marker(run_dir) or {}
        return {
            "final_val_loss": marker.get("final_val_loss"),
            "run_id": run_id,
            "fingerprint": fingerprint,
            "seed": seed,
            "skipped": True,
        }

    resume_checkpoint, resume_info = _prepare_checkpoint_continuation(config)
    if resume_info is not None:
        print(
            "  Continuing from "
            f"step={resume_info['source_global_step']}, "
            f"epoch={resume_info['source_epoch']}: {resume_checkpoint}"
        )

    enable_wandb = bool(config.get("enable_wandb", True))
    wandb_logger = (
        WandbLogger(
            project=config["project_name"],
            name=wandb_name,
            group=wandb_group,
            job_type=wandb_job_type,
            tags=wandb_tags,
            dir=log_dir,
            save_dir=log_dir,
            config=config,
        )
        if enable_wandb
        else False
    )

    # Data
    datamodule = create_datamodule(config)
    datamodule.prepare_data()
    datamodule.setup()
    train_loader = datamodule.train_dataloader()
    val_loader = datamodule.val_dataloader()

    # Model
    factory = MODEL_FACTORIES[model_type]
    model, lightning_module = factory(config)

    if config.get("freeze_wrec", False) and hasattr(model, "rnn_step"):
        wrec = getattr(model.rnn_step, "W_rec", None)
        if wrec is not None:
            for p in wrec.parameters():
                p.requires_grad_(False)
            print("  freeze_wrec=True — W_rec frozen")

    if config.get("freeze_win", False) and hasattr(model, "rnn_step"):
        win = getattr(model.rnn_step, "W_in", None)
        if win is not None:
            for p in win.parameters():
                p.requires_grad_(False)
            print("  freeze_win=True — W_in frozen")

    if config.get("freeze_initial_context_projection", False):
        initial_projection = getattr(model, "W_h_init", None)
        if initial_projection is not None:
            for p in initial_projection.parameters():
                p.requires_grad_(False)
            print(
                "  freeze_initial_context_projection=True — "
                "unused initial-state projection frozen"
            )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model: {model.__class__.__name__}, trainable params: {n_params}")

    @rank_zero_only
    def create_directories():
        os.makedirs(checkpoints_dir, exist_ok=True)
    create_directories()

    @rank_zero_only
    def save_resume_info():
        if resume_info is None:
            return
        with open(os.path.join(run_dir, "resume_info.json"), "w") as f:
            json.dump(resume_info, f, indent=2)

    save_resume_info()

    @rank_zero_only
    def save_task_metadata():
        metadata_fn = getattr(datamodule, "analysis_metadata", None)
        if metadata_fn is None:
            return
        with open(os.path.join(run_dir, "task_metadata.json"), "w") as f:
            json.dump(metadata_fn(), f, indent=2)

    save_task_metadata()

    _dump_rng_state(run_dir, tag="init")

    @rank_zero_only
    def save_untrained_model():
        torch.save({
            "state_dict": lightning_module.state_dict(),
            "lr_schedulers": [],
            "epoch": 0,
            "global_step": 0,
            "hyper_parameters": dict(config),
        }, os.path.join(checkpoints_dir, "untrained.ckpt"))
    if resume_checkpoint is None:
        save_untrained_model()

    # Callbacks
    callbacks = _build_callbacks(config, run_dir, datamodule=datamodule)

    # Trainer
    devices = config.get("devices", "auto")
    accelerator = config.get("accelerator", "auto")
    if devices == "auto" and "device" in config:
        device_str = config["device"]
        if device_str.startswith("cuda:"):
            gpu_ids = device_str.replace("cuda:", "").split(",")
            devices = [int(g.strip()) for g in gpu_ids]
            accelerator = "gpu"

    strategy = config.get("strategy", "auto")
    if devices == 1 or (isinstance(devices, list) and len(devices) == 1):
        strategy = "auto"
    elif strategy == "auto":
        strategy = "ddp_find_unused_parameters_true"

    validation_schedule = config.get("validation_schedule")
    normalized_validation_schedule = None
    if validation_schedule is not None:
        if "max_steps" not in config:
            raise ValueError("validation_schedule requires max_steps")
        if not isinstance(validation_schedule, list) or not validation_schedule:
            raise ValueError("validation_schedule must be a nonempty list")
        normalized_validation_schedule = []
        previous_stop = 0
        for index, segment in enumerate(validation_schedule):
            if not isinstance(segment, dict):
                raise ValueError(
                    f"validation_schedule[{index}] must be a mapping"
                )
            stop_step = int(segment["until_step"])
            every_n_steps = int(segment["every_n_steps"])
            if stop_step <= previous_stop:
                raise ValueError(
                    "validation_schedule until_step values must be strictly "
                    "increasing"
                )
            if every_n_steps <= 0:
                raise ValueError(
                    "validation_schedule every_n_steps values must be positive"
                )
            normalized_validation_schedule.append(
                {"until_step": stop_step, "every_n_steps": every_n_steps}
            )
            previous_stop = stop_step
        if previous_stop != int(config["max_steps"]):
            raise ValueError(
                "the final validation_schedule until_step must equal max_steps"
            )

    if "max_steps" in config and normalized_validation_schedule is None:
        val_every = config.get("val_every_n_steps", 50)
        max_steps = config["max_steps"]
        max_epochs = (max_steps + val_every - 1) // val_every
        trainer_kwargs = dict(
            logger=wandb_logger,
            max_epochs=max_epochs,
            limit_train_batches=val_every,
            default_root_dir=log_dir,
            callbacks=callbacks,
            devices=devices,
            accelerator=accelerator,
            strategy=strategy,
        )
        gradient_clip_val = config.get("gradient_clip_val")
        if gradient_clip_val is not None:
            trainer_kwargs["gradient_clip_val"] = gradient_clip_val
        trainer = Trainer(**trainer_kwargs)
    elif normalized_validation_schedule is not None:
        # A trainer is constructed for each schedule segment below. Segment
        # boundaries are joined by exact Lightning checkpoints so optimizer,
        # model, RNG, and global-step state are preserved while the number of
        # training batches between validation epochs changes.
        trainer = None
    else:
        trainer_kwargs = dict(
            logger=wandb_logger,
            max_epochs=config["max_epochs"],
            check_val_every_n_epoch=config.get("check_val_every_n_epoch", 1),
            default_root_dir=log_dir,
            callbacks=callbacks,
            devices=devices,
            accelerator=accelerator,
            strategy=strategy,
        )
        gradient_clip_val = config.get("gradient_clip_val")
        if gradient_clip_val is not None:
            trainer_kwargs["gradient_clip_val"] = gradient_clip_val
        trainer = Trainer(**trainer_kwargs)

    skip_training = config.get("skip_training", False)
    final_val_loss = None

    if skip_training:
        print("skip_training=True — saving untrained network only.")
    else:
        print("Training…")
        if normalized_validation_schedule is None:
            trainer.fit(
                lightning_module,
                train_loader,
                val_loader,
                ckpt_path=resume_checkpoint,
            )
        else:
            current_checkpoint = resume_checkpoint
            resumed_step = (
                int(resume_info["source_global_step"])
                if resume_info is not None
                else 0
            )
            for segment_index, segment in enumerate(normalized_validation_schedule):
                stop_step = int(segment["until_step"])
                if stop_step <= resumed_step:
                    continue
                every_n_steps = int(segment["every_n_steps"])
                print(
                    "  Validation schedule segment: "
                    f"step>{resumed_step} through {stop_step}, "
                    f"validate every {every_n_steps} step(s)"
                )
                segment_kwargs = dict(
                    logger=wandb_logger,
                    max_epochs=-1,
                    max_steps=stop_step,
                    limit_train_batches=every_n_steps,
                    default_root_dir=log_dir,
                    callbacks=callbacks,
                    devices=devices,
                    accelerator=accelerator,
                    strategy=strategy,
                    num_sanity_val_steps=0,
                )
                gradient_clip_val = config.get("gradient_clip_val")
                if gradient_clip_val is not None:
                    segment_kwargs["gradient_clip_val"] = gradient_clip_val
                trainer = Trainer(**segment_kwargs)
                if (
                    segment_index == 0
                    and resumed_step == 0
                    and config.get("validate_at_step_zero", False)
                ):
                    trainer.validate(
                        lightning_module,
                        dataloaders=val_loader,
                        verbose=False,
                    )
                trainer.fit(
                    lightning_module,
                    train_loader,
                    val_loader,
                    ckpt_path=current_checkpoint,
                )
                resumed_step = int(trainer.global_step)
                # A resumed phase can stop one logging tick before max_steps.
                # Record each later boundary explicitly so the curve contains
                # steps 100 and max_steps exactly.
                if segment_index > 0:
                    trainer.validate(
                        lightning_module,
                        dataloaders=val_loader,
                        verbose=False,
                    )
                if stop_step != int(config["max_steps"]):
                    current_checkpoint = os.path.join(
                        checkpoints_dir,
                        f"validation-schedule-step={stop_step:06d}.ckpt",
                    )
                    trainer.save_checkpoint(current_checkpoint)
        print("Training complete!")

        if hasattr(lightning_module, "trainer") and lightning_module.trainer.callback_metrics:
            fvl = lightning_module.trainer.callback_metrics.get("val_loss")
            if fvl is not None:
                final_val_loss = float(fvl)

    @rank_zero_only
    def save_artifacts():
        torch.save(
            lightning_module.model.state_dict(),
            os.path.join(run_dir, f"final_model_seed{seed}.pth"),
        )
        with open(os.path.join(run_dir, f"config_seed{seed}.yaml"), "w") as f:
            yaml.dump(config, f)
        print(f"  Artifacts saved: {run_dir}")

    save_artifacts()
    _dump_rng_state(run_dir, tag="final")
    if enable_wandb:
        wandb.finish()

    # Steps-to-convergence from the full validation curve LossLoggerCallback wrote.
    # Every curve-based candidate is computed and stored, so the headline metric
    # can be chosen at aggregation time without rerunning (config.convergence_metric
    # selects the headline; None defers the choice).
    convergence = None
    curve_path = os.path.join(run_dir, "training_losses.json")
    if not skip_training and os.path.exists(curve_path):
        with open(curve_path) as f:
            curve = json.load(f)
        convergence = convergence_metrics.compute_convergence(curve, config)

    result = {
        "final_val_loss": final_val_loss,
        "run_id": run_id,
        "fingerprint": fingerprint,
        "seed": seed,
        "started_at": started_at,
        "completed_at": datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
        "skipped": False,
        "convergence": convergence,
        "steps_to_convergence": (convergence or {}).get("steps_to_convergence"),
        "provenance": provenance.collect_provenance(),
    }
    _write_completion_marker(run_dir, result)
    return result


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a sequence model")
    parser.add_argument(
        "--config", type=str, default="configs/rnn/flip_flop.yaml",
        help="Path to config file (relative to this script's directory)",
    )
    args = parser.parse_args()

    config_path = os.path.join(os.path.dirname(__file__), args.config)
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    single_seed(config)
