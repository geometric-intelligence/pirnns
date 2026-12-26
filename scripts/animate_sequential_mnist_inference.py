#!/usr/bin/env python3
"""Animate row-by-row inference in a trained Sequential-MNIST RNN."""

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
import json
import sys
from pathlib import Path

import matplotlib.animation as animation
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import TwoSlopeNorm, to_rgba
from matplotlib.patches import Rectangle
import numpy as np
from sklearn.decomposition import PCA
import torch
import yaml

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from learning_dynamics.datamodules.sequential_mnist import load_mnist_arrays  # noqa: E402

from analyze_sequential_mnist_rnn_orders import create_model, load_checkpoint  # noqa: E402


def project_to_simplex(vector: np.ndarray) -> np.ndarray:
    """Euclidean projection of a vector onto the probability simplex."""
    ordered = np.sort(vector)[::-1]
    cumulative = np.cumsum(ordered) - 1.0
    indices = np.arange(1, len(vector) + 1)
    valid = ordered - cumulative / indices > 0
    rho = np.flatnonzero(valid)[-1]
    threshold = cumulative[rho] / float(rho + 1)
    return np.maximum(vector - threshold, 0.0)


def centered_outputs_to_probabilities(outputs: np.ndarray) -> np.ndarray:
    """Map centered-MSE outputs to their nearest valid probability vectors."""
    flat = outputs.reshape(-1, outputs.shape[-1]) + 0.1
    projected = np.stack([project_to_simplex(row) for row in flat])
    return projected.reshape(outputs.shape)


def fit_input_row_pca(
    train_images: np.ndarray,
    normalized_image: np.ndarray,
    mean: float,
    std: float,
    fit_rows: int,
    cloud_points: int,
    seed: int = 20260827,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a three-dimensional PCA basis to normalized MNIST row vectors."""
    if train_images.ndim != 3 or train_images.shape[1:] != (28, 28):
        raise ValueError("Expected MNIST training images with shape (n, 28, 28)")
    rng = np.random.default_rng(seed)
    total_rows = len(train_images) * 28
    count = min(fit_rows, total_rows)
    flat_indices = rng.choice(total_rows, size=count, replace=False)
    image_indices, row_indices = np.divmod(flat_indices, 28)
    sampled_rows = train_images[image_indices, row_indices].astype(np.float32) / 255.0
    sampled_rows = (sampled_rows - mean) / std

    pca = PCA(n_components=3, random_state=seed)
    fitted_coordinates = pca.fit_transform(sampled_rows)
    image_coordinates = pca.transform(normalized_image)
    cloud_count = min(cloud_points, len(fitted_coordinates))
    cloud_indices = rng.choice(len(fitted_coordinates), size=cloud_count, replace=False)
    return (
        image_coordinates.astype(np.float32),
        fitted_coordinates[cloud_indices].astype(np.float32),
        pca.explained_variance_ratio_.astype(np.float32),
    )


def recurrent_node_positions(hidden_size: int) -> np.ndarray:
    """Arrange recurrent units in a deterministic sunflower layout."""
    indices = np.arange(hidden_size, dtype=float)
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    radii = np.sqrt((indices + 0.5) / hidden_size)
    angles = indices * golden_angle
    return np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))


def strongest_recurrent_edges(
    recurrent_weights: np.ndarray,
    max_edges: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the strongest directed off-diagonal recurrent weights."""
    weights = np.asarray(recurrent_weights, dtype=float)
    if weights.ndim != 2 or weights.shape[0] != weights.shape[1]:
        raise ValueError("Recurrent weight matrix must be square")
    magnitudes = np.abs(weights).copy()
    np.fill_diagonal(magnitudes, 0.0)
    available = int(np.count_nonzero(magnitudes))
    count = min(max(0, max_edges), available)
    if count == 0:
        empty = np.asarray([], dtype=float)
        return empty.astype(int), empty.astype(int), empty, empty
    flat = magnitudes.ravel()
    selected = np.argpartition(flat, -count)[-count:]
    selected = selected[np.argsort(flat[selected])[::-1]]
    targets, sources = np.unravel_index(selected, weights.shape)
    values = weights[targets, sources]
    selected_magnitudes = np.abs(values)
    scale = max(float(selected_magnitudes.max()), 1e-12)
    strengths = selected_magnitudes / scale
    return sources, targets, values, strengths


def model_predictions(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    hidden_batches, output_batches = [], []
    model.to(device).eval()
    with torch.inference_mode():
        for start in range(0, len(inputs), batch_size):
            hidden, outputs = model(inputs[start : start + batch_size].to(device))
            hidden_batches.append(hidden.cpu().numpy())
            output_batches.append(outputs.cpu().numpy())
    model.to("cpu")
    return np.concatenate(hidden_batches), np.concatenate(output_batches)


def choose_sample(
    labels: np.ndarray,
    probabilities: np.ndarray,
    digit: int | None,
) -> int:
    """Choose a correct example with a visible confidence change during inference."""
    guesses = probabilities.argmax(axis=-1)
    final_correct = guesses[:, -1] == labels
    eligible = final_correct.copy()
    if digit is not None:
        eligible &= labels == digit
    candidates = np.flatnonzero(eligible)
    if not len(candidates):
        raise RuntimeError("No correctly classified candidate matches the requested digit")
    true_paths = probabilities[np.arange(len(labels)), :, labels]
    confidence_gain = true_paths[:, -1] - true_paths[:, 0]
    switches = np.sum(guesses[:, 1:] != guesses[:, :-1], axis=1)
    # Prefer a meaningful reveal while only weakly rewarding prediction switches.
    scores = confidence_gain + 0.015 * np.minimum(switches, 6)
    return int(candidates[np.argmax(scores[candidates])])


def make_animation(
    image: np.ndarray,
    input_pca: np.ndarray,
    pca_cloud: np.ndarray,
    pca_explained_variance: np.ndarray,
    hidden: np.ndarray,
    recurrent_weights: np.ndarray,
    probabilities: np.ndarray,
    label: int,
    output_path: Path,
    fps: int,
    final_hold_seconds: float,
    sample_index: int,
    max_recurrent_edges: int,
) -> None:
    n_steps, hidden_size = hidden.shape
    hidden_limit = float(np.quantile(np.abs(hidden), 0.995))
    hidden_limit = max(hidden_limit, 1e-3)
    hidden_norm = TwoSlopeNorm(vmin=-hidden_limit, vcenter=0.0, vmax=hidden_limit)

    figure = plt.figure(figsize=(14.4, 7.2), constrained_layout=True)
    grid = figure.add_gridspec(
        2, 3, width_ratios=(0.9, 1.45, 1.15), height_ratios=(1.0, 1.0)
    )
    image_axis = figure.add_subplot(grid[0, 0])
    pca_axis = figure.add_subplot(grid[1, 0], projection="3d")
    hidden_axis = figure.add_subplot(grid[:, 1])
    output_axis = figure.add_subplot(grid[:, 2])

    initial_display = image.copy()
    initial_display[1:] *= 0.16
    image_artist = image_axis.imshow(
        initial_display, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest"
    )
    row_highlight = Rectangle(
        (-0.5, -0.5), 28, 1, facecolor="#44AAFF", edgecolor="#0066AA",
        linewidth=2.0, alpha=0.28,
    )
    image_axis.add_patch(row_highlight)
    image_axis.set_title("Input image")
    image_axis.set_xlabel("28 pixels in the current row")
    image_axis.set_ylabel("row index")
    image_axis.set_xticks([0, 7, 14, 21, 27])
    image_axis.set_yticks([0, 7, 14, 21, 27])

    pca_axis.scatter(
        pca_cloud[:, 0],
        pca_cloud[:, 1],
        pca_cloud[:, 2],
        s=5,
        c="0.55",
        alpha=0.075,
        depthshade=False,
    )
    pca_path, = pca_axis.plot(
        input_pca[:1, 0],
        input_pca[:1, 1],
        input_pca[:1, 2],
        color="#0072B2",
        linewidth=2.2,
        marker="o",
        markersize=3.0,
    )
    pca_current = pca_axis.scatter(
        [input_pca[0, 0]],
        [input_pca[0, 1]],
        [input_pca[0, 2]],
        s=55,
        c="#E69F00",
        edgecolors="white",
        linewidths=0.9,
        depthshade=False,
        zorder=5,
    )
    variance_text = ", ".join(f"{100 * value:.0f}%" for value in pca_explained_variance)
    pca_axis.set_title(f"Current input row $x_t$ in PCA space\nvariance: {variance_text}")
    pca_axis.set_xlabel("PC1", labelpad=-1)
    pca_axis.set_ylabel("PC2", labelpad=-1)
    pca_axis.set_zlabel("PC3", labelpad=-1)
    pca_axis.tick_params(labelsize=7, pad=0)
    pca_axis.view_init(elev=24, azim=-58)
    pca_axis.set_box_aspect((1.0, 1.0, 0.78))
    combined_pca = np.concatenate((pca_cloud, input_pca), axis=0)
    for dimension, setter in enumerate(
        (pca_axis.set_xlim, pca_axis.set_ylim, pca_axis.set_zlim)
    ):
        low, high = np.quantile(combined_pca[:, dimension], [0.01, 0.99])
        low = min(float(low), float(input_pca[:, dimension].min()))
        high = max(float(high), float(input_pca[:, dimension].max()))
        padding = max(0.15 * (high - low), 1e-3)
        setter(low - padding, high + padding)

    node_positions = recurrent_node_positions(hidden_size)
    sources, targets, edge_values, edge_strengths = strongest_recurrent_edges(
        recurrent_weights, max_recurrent_edges
    )
    if len(edge_values):
        segments = np.stack((node_positions[sources], node_positions[targets]), axis=1)
        negative_color = np.asarray(to_rgba("#3B4CC0"))
        positive_color = np.asarray(to_rgba("#B40426"))
        edge_colors = np.stack(
            [positive_color if value > 0 else negative_color for value in edge_values]
        )
        edge_colors[:, 3] = 0.05 + 0.42 * edge_strengths
        edge_widths = 0.15 + 1.45 * edge_strengths**1.5
        hidden_axis.add_collection(
            LineCollection(
                segments,
                colors=edge_colors,
                linewidths=edge_widths,
                zorder=1,
            )
        )
    hidden_artist = hidden_axis.scatter(
        node_positions[:, 0],
        node_positions[:, 1],
        c=hidden[0],
        s=34,
        cmap="coolwarm",
        norm=hidden_norm,
        edgecolors="0.15",
        linewidths=0.35,
        zorder=3,
    )
    hidden_axis.set_title(f"Recurrent state $h_t$ ({hidden_size} neurons)")
    hidden_axis.text(
        0.5,
        -0.035,
        f"strongest {len(edge_values)} recurrent weights · red + · blue − · width $\\propto |w|$",
        transform=hidden_axis.transAxes,
        ha="center",
        va="top",
        fontsize=9,
        color="0.3",
    )
    hidden_axis.set_xlim(-1.08, 1.08)
    hidden_axis.set_ylim(-1.08, 1.08)
    hidden_axis.set_aspect("equal")
    hidden_axis.set_xticks([])
    hidden_axis.set_yticks([])
    for spine in hidden_axis.spines.values():
        spine.set_visible(False)
    colorbar = figure.colorbar(hidden_artist, ax=hidden_axis, fraction=0.045, pad=0.03)
    colorbar.set_label("signed activation")

    digits = np.arange(10)
    bars = output_axis.bar(digits, probabilities[0], color="#8FA7BF", width=0.76)
    output_axis.set_ylim(0.0, 1.0)
    output_axis.set_xticks(digits)
    output_axis.set_xlabel("digit class")
    output_axis.set_ylabel("projected probability")
    output_axis.set_title("Time-resolved network output")
    output_axis.axvline(label, color="#228833", linewidth=1.4, linestyle="--", alpha=0.8)
    status_text = output_axis.text(
        0.02, 0.96, "", transform=output_axis.transAxes, ha="left", va="top", fontsize=12
    )
    probability_note = output_axis.text(
        0.02,
        0.02,
        "MSE output + 0.1, projected to simplex",
        transform=output_axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.5,
        color="0.35",
    )
    probability_note.set_in_layout(False)

    step_text = figure.suptitle("", fontsize=14)
    figure.text(
        0.5,
        -0.01,
        "Training loss was applied only at the final row ($t=28$).",
        ha="center",
        va="bottom",
        fontsize=10,
        color="0.3",
    )

    hold_frames = max(1, int(round(final_hold_seconds * fps)))
    frame_steps = list(range(n_steps)) + [n_steps - 1] * hold_frames

    def update(frame_index: int):
        step = frame_steps[frame_index]
        display = image.copy()
        if step + 1 < n_steps:
            display[step + 1 :] *= 0.16
        image_artist.set_data(display)
        row_highlight.set_y(step - 0.5)
        observed_pca = input_pca[: step + 1]
        pca_path.set_data(observed_pca[:, 0], observed_pca[:, 1])
        pca_path.set_3d_properties(observed_pca[:, 2])
        pca_current._offsets3d = (
            [input_pca[step, 0]],
            [input_pca[step, 1]],
            [input_pca[step, 2]],
        )
        hidden_artist.set_array(hidden[step])

        guess = int(np.argmax(probabilities[step]))
        for digit, (bar, probability) in enumerate(zip(bars, probabilities[step], strict=True)):
            bar.set_height(float(probability))
            if digit == guess:
                bar.set_color("#228833" if guess == label else "#CC6677")
            else:
                bar.set_color("#8FA7BF")
            bar.set_edgecolor("#1B5E20" if digit == label else "none")
            bar.set_linewidth(2.0 if digit == label else 0.0)

        is_final = step == n_steps - 1
        prefix = "FINAL PREDICTION" if is_final else "current prediction"
        mark = "✓" if guess == label else ""
        status_text.set_text(
            f"{prefix}: {guess} {mark}\n"
            f"true class: {label}\n"
            f"confidence: {probabilities[step, guess]:.2f}"
        )
        step_text.set_text(
            f"Sequential MNIST inference · row {step + 1} of {n_steps} · "
            f"test sample {sample_index}"
        )
        return [
            image_artist,
            row_highlight,
            pca_path,
            pca_current,
            hidden_artist,
            *bars,
            status_text,
            step_text,
        ]

    movie = animation.FuncAnimation(
        figure,
        update,
        frames=len(frame_steps),
        interval=1000 / fps,
        blit=False,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = animation.FFMpegWriter(
        fps=fps,
        codec="libx264",
        bitrate=2600,
        extra_args=["-pix_fmt", "yuv420p"],
        metadata={
            "title": "Sequential MNIST inference",
            "comment": (
                "Actual inputs, hidden states, recurrent weights, and outputs from "
                "a trained Sequential-MNIST RNN"
            ),
        },
    )
    movie.save(output_path, writer=writer, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--sample-index", type=int)
    parser.add_argument("--digit", type=int, default=7)
    parser.add_argument("--search-samples", type=int, default=2000)
    parser.add_argument("--fps", type=int, default=4)
    parser.add_argument("--final-hold-seconds", type=float, default=2.0)
    parser.add_argument("--pca-fit-rows", type=int, default=100_000)
    parser.add_argument("--pca-cloud-points", type=int, default=2_500)
    parser.add_argument("--max-recurrent-edges", type=int, default=384)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    with (args.run_dir / "run_config.yaml").open() as handle:
        config = yaml.safe_load(handle)
    checkpoint = args.checkpoint or args.run_dir / "checkpoints/checkpoint-step=010000.ckpt"
    model = create_model(config)
    load_checkpoint(model, checkpoint)

    x_train, _, x_test, y_test = load_mnist_arrays(args.data_dir, download=False)
    train_float = x_train.astype(np.float64) / 255.0
    mean = float(train_float.mean())
    std = float(train_float.std())
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    if args.sample_index is None:
        count = min(args.search_samples, len(x_test))
        search_inputs = torch.from_numpy(
            ((x_test[:count].astype(np.float32) / 255.0 - mean) / std).astype(np.float32)
        )
        _, search_outputs = model_predictions(model, search_inputs, device)
        search_probabilities = centered_outputs_to_probabilities(search_outputs)
        sample_index = choose_sample(y_test[:count], search_probabilities, args.digit)
    else:
        sample_index = args.sample_index
        if sample_index < 0 or sample_index >= len(x_test):
            raise ValueError("sample-index is outside the MNIST test split")

    normalized = (
        (x_test[sample_index].astype(np.float32) / 255.0 - mean) / std
    ).astype(np.float32)
    hidden, outputs = model_predictions(model, torch.from_numpy(normalized[None]), device)
    probabilities = centered_outputs_to_probabilities(outputs[0])
    input_pca, pca_cloud, pca_explained_variance = fit_input_row_pca(
        train_images=x_train,
        normalized_image=normalized,
        mean=mean,
        std=std,
        fit_rows=args.pca_fit_rows,
        cloud_points=args.pca_cloud_points,
    )
    recurrent_weights = (
        model.rnn_step.recurrent_weight_scale
        * model.rnn_step.W_rec.weight.detach().cpu().numpy()
    )
    label = int(y_test[sample_index])
    final_prediction = int(probabilities[-1].argmax())

    output_dir = args.output_dir or args.run_dir / "animations"
    stem = f"sequential_mnist_inference_digit{label}_sample{sample_index}"
    movie_path = output_dir / f"{stem}.mp4"
    make_animation(
        image=x_test[sample_index].astype(np.float32) / 255.0,
        input_pca=input_pca,
        pca_cloud=pca_cloud,
        pca_explained_variance=pca_explained_variance,
        hidden=hidden[0],
        recurrent_weights=recurrent_weights,
        probabilities=probabilities,
        label=label,
        output_path=movie_path,
        fps=args.fps,
        final_hold_seconds=args.final_hold_seconds,
        sample_index=sample_index,
        max_recurrent_edges=args.max_recurrent_edges,
    )

    metadata = {
        "run_dir": str(args.run_dir),
        "checkpoint": str(checkpoint),
        "sample_index": sample_index,
        "true_class": label,
        "final_prediction": final_prediction,
        "correct": final_prediction == label,
        "fps": args.fps,
        "final_hold_seconds": args.final_hold_seconds,
        "input_row_pca_explained_variance_ratio": pca_explained_variance.tolist(),
        "pca_fit_rows": args.pca_fit_rows,
        "pca_cloud_points": args.pca_cloud_points,
        "max_recurrent_edges": args.max_recurrent_edges,
        "recurrent_weight_definition": (
            "Effective W_rec after applying the model's recurrent weight scale"
        ),
        "probability_definition": (
            "Euclidean projection of centered MSE output + 0.1 onto the probability simplex"
        ),
        "probabilities_by_row": probabilities.tolist(),
        "output_path": str(movie_path),
    }
    metadata_path = output_dir / f"{stem}_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
