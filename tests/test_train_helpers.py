import torch

from train_mnist import make_fixed_grid_inputs


def test_make_fixed_grid_inputs_uses_requested_rows():
    z, labels = make_fixed_grid_inputs(rows=1, z_dim=32, device=torch.device("cpu"))

    assert z.shape == (10, 32)
    assert labels.tolist() == list(range(10))


def test_make_fixed_grid_inputs_repeats_digits_per_row():
    z, labels = make_fixed_grid_inputs(rows=3, z_dim=16, device=torch.device("cpu"))

    assert z.shape == (30, 16)
    assert labels.tolist() == list(range(10)) * 3
