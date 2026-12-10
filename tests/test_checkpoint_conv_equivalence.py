
"""Etapa 14: equivalencia del checkpointing en KAN_Conv2d."""

import copy

import pytest
import torch

from KAN.KAN_Conv2d import KAN_Conv2d


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
@pytest.mark.parametrize("chunk_pixels", [16, 256])
def test_checkpoint_conv_equivalence(precision, chunk_pixels):
    if not torch.cuda.is_available():
        pytest.skip("CUDA no disponible")

    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 no disponible")

    torch.manual_seed(123)
    torch.cuda.manual_seed_all(123)

    device = "cuda"

    common = dict(
        in_channels=3,
        out_channels=8,
        kernel_size=3,
        padding=1,
        grid_size=8,
        spline_degree=3,
        projector_type="spline",
        basis_backend="optimized",
        chunk_pixels=chunk_pixels,
        projector_chunk_size=16,
    )

    normal = KAN_Conv2d(
        **common,
        checkpoint_chunks=False,
    ).to(device)

    checked = KAN_Conv2d(
        **common,
        checkpoint_chunks=True,
    ).to(device)

    checked.load_state_dict(copy.deepcopy(normal.state_dict()))

    normal.train()
    checked.train()

    x = torch.randn(1, 3, 12, 12, device=device).clamp(-0.9, 0.9)
    target = torch.randn(1, 8, 12, 12, device=device)

    x_normal = x.detach().clone().requires_grad_(True)
    x_checked = x.detach().clone().requires_grad_(True)

    with torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
        enabled=(precision == "bf16"),
    ):
        y_normal = normal(x_normal)
        y_checked = checked(x_checked)

        loss_normal = (y_normal.float() - target).square().mean()
        loss_checked = (y_checked.float() - target).square().mean()

    loss_normal.backward()
    loss_checked.backward()

    atol = 1e-6 if precision == "fp32" else 1e-4
    rtol = 1e-5 if precision == "fp32" else 1e-3

    torch.testing.assert_close(
        y_normal, y_checked, atol=atol, rtol=rtol
    )
    torch.testing.assert_close(
        x_normal.grad, x_checked.grad, atol=atol, rtol=rtol
    )

    for (name_a, param_a), (name_b, param_b) in zip(
        normal.named_parameters(),
        checked.named_parameters(),
    ):
        assert name_a == name_b
        assert param_a.grad is not None
        assert param_b.grad is not None

        error = (
            param_a.grad.float() - param_b.grad.float()
        ).abs().max().item()

        print(
            f"{precision} chunk_pixels={chunk_pixels} "
            f"{name_a}: grad_diff={error:.8e}"
        )

        torch.testing.assert_close(
            param_a.grad,
            param_b.grad,
            atol=atol,
            rtol=rtol,
        )

    forward_error = (
        y_normal.float() - y_checked.float()
    ).abs().max().item()

    input_error = (
        x_normal.grad.float() - x_checked.grad.float()
    ).abs().max().item()

    print(
        f"{precision} chunk_pixels={chunk_pixels} "
        f"forward_diff={forward_error:.8e} "
        f"input_grad_diff={input_error:.8e}"
    )
