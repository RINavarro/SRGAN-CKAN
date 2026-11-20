"""Etapa 11.3B: equivalencia del generador completo (sin benchmark).

Ejecutar desde la raíz: python -m pytest -v tests/test_generator_basis_backend.py
Para CPU (más lento): SRGAN_TEST_CPU=1 python -m pytest -v tests/test_generator_basis_backend.py
"""
import os

import pytest
import torch

# El generador usa nn.KAN_Conv2d; importar este módulo registra la clase.
from KAN.KAN_Conv2d import KAN_Conv2d
from models.Generator import Generator


def _devices():
    if torch.cuda.is_available():
        return ['cuda'] + (['cpu'] if os.getenv('SRGAN_TEST_CPU') == '1' else [])
    return ['cpu']


def _make_pair(device):
    config = dict(
        num_residual_blocks=1, scale_factor=2, norm='none',
        spline_degrees=(3,), external_spline_degree=3,
        grid_size=8, projector_type='spline', chunk_pixels=64,
        projector_chunk_size=32, checkpoint_final=False,
    )
    torch.manual_seed(123)
    ref = Generator(**config, basis_backend='original').to(device)
    opt = Generator(**config, basis_backend='optimized').to(device)
    opt.load_state_dict(ref.state_dict(), strict=True)
    return ref, opt, config


def _assert_close(a, b, *, gradient=False):
    torch.testing.assert_close(
        a, b,
        rtol=3e-3 if gradient else 5e-4,
        atol=3e-4 if gradient else 5e-5,
    )


@pytest.mark.parametrize('device', _devices())
def test_generator_forward_backward_and_step(device):
    ref, opt, _ = _make_pair(device)
    ref.train()
    opt.train()

    ref_layers = [m for m in ref.modules() if isinstance(m, KAN_Conv2d)]
    opt_layers = [m for m in opt.modules() if isinstance(m, KAN_Conv2d)]
    assert len(ref_layers) == len(opt_layers) > 0
    assert all(m.KAN_NM.basis_backend == 'original' for m in ref_layers)
    assert all(m.KAN_NM.basis_backend == 'optimized' for m in opt_layers)

    names_ref = list(dict(ref.named_parameters()))
    names_opt = list(dict(opt.named_parameters()))
    assert names_ref == names_opt
    assert sum(p.numel() for p in ref.parameters()) == sum(p.numel() for p in opt.parameters())

    # Evitar puntos de quiebre exactos de las B-splines.
    torch.manual_seed(456)
    x = (torch.rand(1, 3, 4, 4, device=device) * 1.6 - 0.8).float()
    xr = x.detach().clone().requires_grad_(True)
    xo = x.detach().clone().requires_grad_(True)

    yr = ref(xr)
    yo = opt(xo)
    assert yr.shape == yo.shape == (1, 3, 8, 8)
    _assert_close(yr, yo)

    # Mismo escalar, sin cancelaciones por suma simple.
    target = torch.linspace(-0.5, 0.5, yr.numel(), device=device).reshape_as(yr)
    loss_ref = (yr - target).square().mean()
    loss_opt = (yo - target).square().mean()
    _assert_close(loss_ref, loss_opt)
    loss_ref.backward()
    loss_opt.backward()
    _assert_close(xr.grad, xo.grad, gradient=True)

    for (name, pr), (_, po) in zip(ref.named_parameters(), opt.named_parameters()):
        assert pr.grad is not None, f'Gradiente ausente: {name} (original)'
        assert po.grad is not None, f'Gradiente ausente: {name} (optimized)'
        _assert_close(pr.grad, po.grad, gradient=True)

    # Una actualización SGD determinista debe conservar la equivalencia.
    sr = torch.optim.SGD(ref.parameters(), lr=1e-4)
    so = torch.optim.SGD(opt.parameters(), lr=1e-4)
    sr.step()
    so.step()
    for (name, pr), (_, po) in zip(ref.named_parameters(), opt.named_parameters()):
        _assert_close(pr, po)


@pytest.mark.parametrize('device', _devices())
def test_generator_state_dict_roundtrip(device):
    ref, opt, config = _make_pair(device)
    assert set(ref.state_dict()) == set(opt.state_dict())
    # Carga estricta en ambas direcciones, sin cambiar la topología.
    ref.load_state_dict(opt.state_dict(), strict=True)
    restored = Generator(**config, basis_backend='original').to(device)
    restored.load_state_dict(opt.state_dict(), strict=True)
    assert set(restored.state_dict()) == set(ref.state_dict())


@pytest.mark.parametrize('device', _devices())
def test_generator_eval_equivalence(device):
    ref, opt, _ = _make_pair(device)
    ref.eval()
    opt.eval()
    x = torch.linspace(-0.7, 0.7, 3 * 4 * 4, device=device).reshape(1, 3, 4, 4)
    with torch.no_grad():
        _assert_close(ref(x), opt(x))