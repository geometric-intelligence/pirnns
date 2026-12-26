#!/usr/bin/env python3
"""Compare raw matched residues with prediction-weighted modal strengths.

The current Figure 3 mode selector ranks individual eigenmodes for output i by

    q_ij = |(C v_j)_i (V^{-1} B)_{j,i}|.

The prediction-weighted alternative is the channel-specific white-input H2
energy of a real mode or complex-conjugate pair G,

    s_iG^2 = p_i sum_{a,b in G}
        r_ia conj(r_ib) / (1 - lambda_a conj(lambda_b)),

where r_ij = (C v_j)_i (V^{-1} B)_{j,i}.  This script evaluates both
definitions only while the origin linearization is stable, as required by the
H2 expression in Appendix B.2.
"""

from __future__ import annotations

# Resolve this checkout before any environment-installed package.
from pathlib import Path as _LayoutPath
import sys as _layout_sys
_layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '__notebook__.py')).resolve()
_layout_root = next((p for p in _layout_file.parents if (p / 'pyproject.toml').is_file()), None)
if _layout_root is not None:
    _layout_sys.path.insert(0, str(_layout_root))
    _layout_sys.path.insert(0, str(_layout_root / 'src'))


import argparse
import collections
import io
import json
import pickle
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


STEP_PATTERN = re.compile(r"checkpoint-step=(\d+)\.ckpt$")


@dataclass(frozen=True)
class _StorageType:
    dtype: np.dtype


@dataclass(frozen=True)
class _Storage:
    values: np.ndarray


class _TorchCheckpointUnpickler(pickle.Unpickler):
    """Minimal reader for the dense float tensors in these Lightning files."""

    def __init__(self, payload: bytes, archive: zipfile.ZipFile, prefix: str):
        super().__init__(io.BytesIO(payload))
        self.archive = archive
        self.prefix = prefix

    def find_class(self, module: str, name: str):
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch" and name == "FloatStorage":
            return _StorageType(np.dtype("<f4"))
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return self._rebuild_tensor_v2
        raise pickle.UnpicklingError(f"Unsupported checkpoint global: {module}.{name}")

    def persistent_load(self, identifier):
        kind, storage_type, key, _location, count = identifier
        if kind != "storage" or not isinstance(storage_type, _StorageType):
            raise pickle.UnpicklingError(f"Unsupported persistent object: {identifier}")
        raw = self.archive.read(f"{self.prefix}data/{key}")
        values = np.frombuffer(raw, dtype=storage_type.dtype, count=int(count))
        return _Storage(values)

    @staticmethod
    def _rebuild_tensor_v2(
        storage: _Storage,
        storage_offset: int,
        size: tuple[int, ...],
        stride: tuple[int, ...],
        _requires_grad: bool,
        _backward_hooks,
    ) -> np.ndarray:
        base = storage.values
        byte_offset = int(storage_offset) * base.dtype.itemsize
        byte_strides = tuple(int(value) * base.dtype.itemsize for value in stride)
        view = np.ndarray(
            shape=tuple(int(value) for value in size),
            dtype=base.dtype,
            buffer=base,
            offset=byte_offset,
            strides=byte_strides,
        )
        return view.copy()


def _load_checkpoint_without_torch(path: Path) -> dict:
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        data_name = next(name for name in names if name.endswith("data.pkl"))
        prefix = data_name[: -len("data.pkl")]
        payload = archive.read(data_name)
        return _TorchCheckpointUnpickler(payload, archive, prefix).load()


def load_state(path: Path) -> dict[str, np.ndarray]:
    payload = _load_checkpoint_without_torch(path)
    return {
        key.removeprefix("model."): value
        for key, value in payload["state_dict"].items()
        if key.startswith("model.")
    }


def conjugate_groups(eigenvalues: np.ndarray, tolerance: float = 1e-7) -> list[list[int]]:
    """Return singleton real modes and two-element complex-conjugate groups."""
    remaining = set(range(eigenvalues.size))
    groups: list[list[int]] = []
    while remaining:
        index = min(remaining)
        remaining.remove(index)
        value = eigenvalues[index]
        if abs(value.imag) <= tolerance:
            groups.append([index])
            continue
        candidates = np.asarray(sorted(remaining), dtype=int)
        if candidates.size == 0:
            groups.append([index])
            continue
        distances = np.abs(eigenvalues[candidates] - np.conjugate(value))
        partner_position = int(np.argmin(distances))
        partner = int(candidates[partner_position])
        scale = max(1.0, abs(value))
        if float(distances[partner_position]) <= tolerance * scale:
            remaining.remove(partner)
            groups.append(sorted([index, partner]))
        else:
            groups.append([index])
    return groups


def group_h2_energy(
    eigenvalues: np.ndarray,
    residues: np.ndarray,
    indices: list[int],
    input_variance: float,
) -> float:
    """Exact white-input H2 energy for one scalar channel and one mode group."""
    lam = eigenvalues[indices]
    res = residues[indices]
    denominator = 1.0 - lam[:, None] * np.conjugate(lam[None, :])
    energy = input_variance * np.sum(
        res[:, None] * np.conjugate(res[None, :]) / denominator
    )
    return float(max(0.0, np.real_if_close(energy).real))


def representative_mode(
    indices: list[int], residues: np.ndarray, eigenvalues: np.ndarray
) -> int:
    """Choose one member for reporting; conjugate members have equal timescales."""
    return int(
        max(indices, key=lambda index: (abs(residues[index]), abs(eigenvalues[index])))
    )


def mode_summary(mode: int, eigenvalues: np.ndarray) -> dict:
    value = eigenvalues[mode]
    magnitude = float(abs(value))
    timescale = float(1.0 / abs(np.log(magnitude)))
    return {
        "mode_index": int(mode),
        "eigenvalue_real": float(value.real),
        "eigenvalue_imag": float(value.imag),
        "eigenvalue_magnitude": magnitude,
        "characteristic_timescale_steps": timescale,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-step", type=int, default=100)
    parser.add_argument(
        "--maximum-step",
        type=int,
        default=980,
        help="Last stable checkpoint to evaluate; the representative run crosses at 990.",
    )
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    config = yaml.safe_load((run_dir / "run_config.yaml").read_text())
    n_hidden = int(config["hidden_size"])
    recurrent_scale = (
        float(config["recurrent_gain"]) / np.sqrt(n_hidden)
        if config["recurrent_parameterization"] == "clark"
        else float(config["recurrent_gain"])
    )
    readout_scale = (
        1.0
        if config.get("output_coupling_gamma") is None
        else 1.0 / (n_hidden * float(config["output_coupling_gamma"]))
    )
    pulse_probabilities = np.asarray(config["p_pulse"], dtype=float)

    checkpoints: list[tuple[int, Path]] = []
    for path in (run_dir / "checkpoints").glob("checkpoint-step=*.ckpt"):
        match = STEP_PATTERN.search(path.name)
        if match is None:
            continue
        step = int(match.group(1))
        if args.minimum_step <= step <= args.maximum_step:
            checkpoints.append((step, path))
    checkpoints.sort()
    if not checkpoints:
        raise RuntimeError("No checkpoints found in the requested interval")

    rows = []
    for count, (step, path) in enumerate(checkpoints, start=1):
        state = load_state(path)
        alpha = state["rnn_step.alphas"].astype(np.float64)
        recurrent = recurrent_scale * state["rnn_step.W_rec.weight"].astype(np.float64)
        input_map = alpha[:, None] * state["rnn_step.W_in.weight"].astype(np.float64)
        readout = readout_scale * state["W_out.weight"].astype(np.float64)
        jacobian = np.diag(1.0 - alpha) + alpha[:, None] * recurrent

        eigenvalues, right = np.linalg.eig(jacobian)
        spectral_radius = float(np.max(np.abs(eigenvalues)))
        if spectral_radius >= 1.0:
            raise RuntimeError(
                f"Prediction-weighted H2 strength requires stability, but "
                f"rho(J)={spectral_radius:.9f} at step {step}."
            )
        inverse_right = np.linalg.inv(right)
        output_projection = readout @ right
        modal_input = inverse_right @ input_map
        matched_residues = output_projection * modal_input.T
        groups = conjugate_groups(eigenvalues)
        group_for_mode = {
            mode: group_index
            for group_index, group in enumerate(groups)
            for mode in group
        }

        channels = []
        for channel in range(pulse_probabilities.size):
            residues = matched_residues[channel]
            raw_strengths = np.abs(residues)
            raw_mode = int(np.argmax(raw_strengths))
            raw_group_index = int(group_for_mode[raw_mode])

            predictive_energies = np.asarray(
                [
                    group_h2_energy(
                        eigenvalues,
                        residues,
                        group,
                        float(pulse_probabilities[channel]),
                    )
                    for group in groups
                ],
                dtype=float,
            )
            predictive_group_index = int(np.argmax(predictive_energies))
            predictive_group = groups[predictive_group_index]
            predictive_mode = representative_mode(
                predictive_group, residues, eigenvalues
            )

            raw_group_energy = float(predictive_energies[raw_group_index])
            predictive_energy = float(predictive_energies[predictive_group_index])
            sorted_energies = np.sort(predictive_energies)[::-1]
            channels.append(
                {
                    "channel": channel,
                    "task_timescale_steps": float(
                        1.0 / pulse_probabilities[channel]
                    ),
                    "same_group": bool(raw_group_index == predictive_group_index),
                    "raw_residue": {
                        **mode_summary(raw_mode, eigenvalues),
                        "group_index": raw_group_index,
                        "group_members": groups[raw_group_index],
                        "score": float(raw_strengths[raw_mode]),
                        "prediction_weighted_energy_of_group": raw_group_energy,
                    },
                    "prediction_weighted": {
                        **mode_summary(predictive_mode, eigenvalues),
                        "group_index": predictive_group_index,
                        "group_members": predictive_group,
                        "score": predictive_energy,
                        "score_ratio_to_runner_up": (
                            float(predictive_energy / sorted_energies[1])
                            if sorted_energies.size > 1 and sorted_energies[1] > 0.0
                            else None
                        ),
                        "raw_residue_amplitude_of_representative": float(
                            raw_strengths[predictive_mode]
                        ),
                    },
                    "predictive_score_ratio_winner_to_raw_group": (
                        float(predictive_energy / raw_group_energy)
                        if raw_group_energy > 0.0
                        else None
                    ),
                }
            )

        rows.append(
            {
                "step": step,
                "spectral_radius": spectral_radius,
                "channels": channels,
            }
        )
        if count == 1 or count % 10 == 0 or count == len(checkpoints):
            print(
                f"[{count:03d}/{len(checkpoints):03d}] "
                f"step={step} rho={spectral_radius:.9f}",
                flush=True,
            )

    summary = []
    for channel in range(pulse_probabilities.size):
        records = [row["channels"][channel] for row in rows]
        agreements = np.asarray([record["same_group"] for record in records])
        raw_timescales = np.asarray(
            [record["raw_residue"]["characteristic_timescale_steps"] for record in records]
        )
        predictive_timescales = np.asarray(
            [
                record["prediction_weighted"]["characteristic_timescale_steps"]
                for record in records
            ]
        )
        summary.append(
            {
                "channel": channel,
                "task_timescale_steps": float(1.0 / pulse_probabilities[channel]),
                "agreement_fraction": float(np.mean(agreements)),
                "agreement_count": int(np.sum(agreements)),
                "checkpoint_count": int(agreements.size),
                "median_log10_timescale_difference": float(
                    np.median(np.abs(np.log10(raw_timescales / predictive_timescales)))
                ),
                "maximum_log10_timescale_difference": float(
                    np.max(np.abs(np.log10(raw_timescales / predictive_timescales)))
                ),
            }
        )

    result = {
        "run_dir": str(run_dir),
        "checkpoint_interval": [args.minimum_step, args.maximum_step],
        "stability_requirement": "All analyzed origin Jacobians satisfy rho(J) < 1.",
        "raw_score": "q_ij = |(C v_j)_i (V^{-1} B)_{j,i}| for individual modes.",
        "prediction_weighted_score": (
            "Matched-channel white-input H2 energy of each real mode or "
            "complex-conjugate group; input variance p_i included."
        ),
        "pulse_probabilities": pulse_probabilities.tolist(),
        "summary": summary,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
