import numpy as np

from scripts.analyze_filtered_hermite_2d import hermite_lag_kernels


def test_fft_hermite_lag_kernel_matches_direct_estimate():
    rng = np.random.RandomState(7)
    inputs = rng.standard_normal((5, 12, 1)).astype(np.float32)
    predictions = rng.standard_normal((5, 12, 3)).astype(np.float32)
    burn_in = 5
    max_lag = 4
    estimate = hermite_lag_kernels(
        inputs, predictions, [1, 2], burn_in, max_lag
    )
    direct = np.empty_like(estimate)
    scalar = inputs[..., 0].astype(np.float64)
    features = np.stack(
        [scalar, (scalar**2 - 1.0) / np.sqrt(2.0)], axis=1
    )
    for order in range(2):
        for output in range(3):
            for lag in range(max_lag + 1):
                x = features[:, order, burn_in - lag : 12 - lag]
                y = predictions[:, burn_in:, output]
                direct[order, output, lag] = np.mean(
                    (x - x.mean()) * (y - y.mean())
                )
    # The FFT path accumulates float32 model outputs in a different order than
    # the direct expression, so agreement is expected to single-precision
    # roundoff rather than bitwise float64 equality.
    np.testing.assert_allclose(estimate, direct, rtol=3e-6, atol=2e-8)
