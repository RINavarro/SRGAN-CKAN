
"""Etapa 14: equivalencia numérica del checkpointing por fragmentos CKAN."""

import copy

import pytest
import torch
import torch.nn.functional as F

from KAN.KANSplineProjector import KANSplineProjector


def max_abs_diff(a, b):
    return (a.detach().float() - b.detach().float()).abs().max().item()


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_checkpoint_chunks_equivalence(precision):
    if not torch.cuda.is_available():
        pytest.skip("Se requiere CUDA")

    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        pytest.skip("Se requiere soporte CUDA BF16")

    torch.manual_seed(123)
    torch.cuda.manual_seed_all(123)

    device = torch.device("cuda")

    common = dict(
        in_features=27,
        out_features=16,
        grid_size=8,
        spline_degree=3,
        grid_range=(-1.0, 1.0),
        chunk_size=16,
        basis_backend="optimized",
    )

    normal = KANSplineProjector(
        **common,
        checkpoint_chunks=False,
    ).to(device)

    checked = KANSplineProjector(
        **common,
        checkpoint_chunks=True,
    ).to(device)

    checked.load_state_dict(copy.deepcopy(normal.state_dict()))

    normal.train()
    checked.train()

    # 73 posiciones: fuerza varios fragmentos, incluido uno incompleto.
    x = torch.randn(73, 27, device=device).clamp(-0.9, 0.9)
    target = torch.randn(73, 16, device=device)

    x_normal = x.detach().clone().requires_grad_(True)
    x_checked = x.detach().clone().requires_grad_(True)

    enabled = precision == "bf16"

    with torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
        enabled=enabled,
    ):
        y_normal = normal(x_normal)
        y_checked = checked(x_checked)

        loss_normal = F.mse_loss(
            y_normal.float(), target.float()
        )
        loss_checked = F.mse_loss(
            y_checked.float(), target.float()
        )

    loss_normal.backward()
    loss_checked.backward()

    atol = 1e-6 if precision == "fp32" else 1e-4
    rtol = 1e-5 if precision == "fp32" else 1e-3

    print(f"\nPrecision: {precision}")
    print("Forward max abs:", max_abs_diff(y_normal, y_checked))
    print("Loss abs:", abs(loss_normal.item() - loss_checked.item()))
    print("Input grad max abs:", max_abs_diff(x_normal.grad, x_checked.grad))

    torch.testing.assert_close(
        y_normal, y_checked, atol=atol, rtol=rtol
    )

    torch.testing.assert_close(
        x_normal.grad, x_checked.grad, atol=atol, rtol=rtol
    )

    normal_params = dict(normal.named_parameters())
    checked_params = dict(checked.named_parameters())

    assert normal_params.keys() == checked_params.keys()

    for name in normal_params:
        g_normal = normal_params[name].grad
        g_checked = checked_params[name].grad

        assert g_normal is not None, f"Gradiente ausente: {name}"
        assert g_checked is not None, f"Gradiente ausente: {name}"

        error = max_abs_diff(g_normal, g_checked)

        print(f"Parameter {name}: max abs grad diff={error:.8e}")

        torch.testing.assert_close(
            g_normal,
            g_checked,
            atol=atol,
            rtol=rtol,
        )
