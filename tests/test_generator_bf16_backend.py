"""
Etapa 11.3E — Equivalencia del generador bajo autocast BF16.

Ejecutar:
    python -m pytest -v -s tests/test_generator_bf16_backend.py
"""

import pytest
import torch

# Registra nn.KAN_Conv2d antes de construir Generator.
from KAN.KAN_Conv2d import KAN_Conv2d  # noqa: F401
from models.Generator import Generator


CONFIG = dict(
    num_residual_blocks=1,
    scale_factor=2,
    norm="none",
    post_activation=True,
    spline_degrees=(3,),
    external_spline_degree=3,
    grid_size=8,
    projector_type="spline",
    chunk_pixels=64,
    projector_chunk_size=32,
    checkpoint_final=False,
)


def _require_bf16():
    if not torch.cuda.is_available():
        pytest.skip("CUDA no disponible")

    if not torch.cuda.is_bf16_supported():
        pytest.skip("La GPU no soporta BF16")


def _models():
    torch.manual_seed(123)

    original = Generator(
        **CONFIG,
        basis_backend="original",
    ).cuda().train()

    optimized = Generator(
        **CONFIG,
        basis_backend="optimized",
    ).cuda().train()

    optimized.load_state_dict(
        original.state_dict(),
        strict=True,
    )

    return original, optimized


def _inputs():
    torch.manual_seed(456)

    x = (
        torch.rand(1, 3, 4, 4, device="cuda") * 1.6 - 0.8
    )

    target = torch.linspace(
        -0.5, 0.5, 3 * 8 * 8, device="cuda"
    ).reshape(1, 3, 8, 8)

    return x, target


def _compare(a, b, name, rtol=0.03, atol=0.003):
    assert torch.isfinite(a).all(), f"{name}: original no finito"
    assert torch.isfinite(b).all(), f"{name}: optimizado no finito"

    max_abs = (a.float() - b.float()).abs().max().item()

    print(f"{name}: max_abs={max_abs:.8e}")

    torch.testing.assert_close(
        a.float(),
        b.float(),
        rtol=rtol,
        atol=atol,
        msg=lambda msg: f"{name}\n{msg}",
    )


@pytest.mark.parametrize("backend", ["original", "optimized"])
def test_bf16_forward_backward_finite(backend):
    _require_bf16()

    torch.manual_seed(123)

    model = Generator(
        **CONFIG,
        basis_backend=backend,
    ).cuda().train()

    x, target = _inputs()
    x = x.detach().requires_grad_(True)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(x)
        loss = torch.nn.functional.mse_loss(output, target)

    assert output.shape == target.shape
    assert torch.isfinite(output).all()
    assert torch.isfinite(loss)

    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_bf16_backend_equivalence_and_optimizer_step():
    _require_bf16()

    original, optimized = _models()
    x, target = _inputs()

    xr = x.detach().clone().requires_grad_(True)
    xo = x.detach().clone().requires_grad_(True)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        yr = original(xr)
        yo = optimized(xo)

        loss_r = torch.nn.functional.mse_loss(yr, target)
        loss_o = torch.nn.functional.mse_loss(yo, target)

    _compare(yr, yo, "forward")
    _compare(loss_r, loss_o, "loss", rtol=0.01, atol=1e-4)

    loss_r.backward()
    loss_o.backward()

    _compare(xr.grad, xo.grad, "input_gradient")

    original_params = dict(original.named_parameters())
    optimized_params = dict(optimized.named_parameters())

    assert original_params.keys() == optimized_params.keys()

    max_gradient_difference = 0.0

    for name in original_params:
        pr = original_params[name]
        po = optimized_params[name]

        assert pr.grad is not None, name
        assert po.grad is not None, name

        _compare(
            pr.grad,
            po.grad,
            f"gradient:{name}",
        )

        difference = (
            pr.grad.float() - po.grad.float()
        ).abs().max().item()

        max_gradient_difference = max(
            max_gradient_difference,
            difference,
        )

    optimizer_r = torch.optim.Adam(
        original.parameters(),
        lr=1e-4,
    )
    optimizer_o = torch.optim.Adam(
        optimized.parameters(),
        lr=1e-4,
    )

    optimizer_r.step()
    optimizer_o.step()

    for name in original_params:
        _compare(
            original_params[name].detach(),
            optimized_params[name].detach(),
            f"updated_parameter:{name}",
            rtol=0.003,
            atol=3e-4,
        )

    print(
        "\nMáxima diferencia absoluta de gradientes:",
        f"{max_gradient_difference:.8e}",
    )
