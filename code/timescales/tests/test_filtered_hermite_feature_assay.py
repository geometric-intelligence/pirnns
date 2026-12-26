import torch

from scripts.run_filtered_hermite_feature_assay import (
    FeatureNetwork,
    normalized_hermite_features,
)


def test_feature_assay_targets_are_normalized_hermites():
    x = torch.tensor([[-2.0], [0.0], [1.5]])
    features = normalized_hermite_features(x)
    torch.testing.assert_close(features[:, 0], x[:, 0])
    torch.testing.assert_close(
        features[:, 1], (x[:, 0].square() - 1.0) / 2.0**0.5
    )


def test_all_feature_assay_networks_have_four_outputs():
    inputs = torch.randn(7, 1)
    for activation in ("Tanh", "ReLU", "ResidualQuadratic"):
        assert FeatureNetwork(activation, width=8)(inputs).shape == (7, 4)
