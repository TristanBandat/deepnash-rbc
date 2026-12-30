"""A training run that produces invalid numbers stops and saves nothing."""

import pytest
import torch

from deepnash_rbc.async_train import check_losses, check_weights


def test_healthy_run_goes_on():
    check_losses({"loss": -3.0, "lr": 1e-4, "steps": 5})
    check_weights({"net": torch.nn.Linear(2, 2), "critic": None}, 5)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_invalid_loss_or_weight_stops_the_run(value):
    with pytest.raises(FloatingPointError, match="step 7"):
        check_losses({"loss": value, "steps": 7})
    net = torch.nn.Linear(2, 2)
    with torch.no_grad():
        net.weight[0, 1] = value
    with pytest.raises(FloatingPointError, match="critic.weight at step 7"):
        check_weights({"net": torch.nn.Linear(2, 2), "critic": net}, 7)
