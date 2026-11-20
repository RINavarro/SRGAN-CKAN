"""Ejecutar desde la raíz del repositorio: pytest -q tests/test_bspline_optimized.py"""
import pytest
import torch

from KAN.BSplineBasis import BSplineBasis
from KAN.BSplineBasisOptimized import BSplineBasisOptimized


@pytest.mark.parametrize('degree', [1, 2, 3, 4])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('device', ['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu'])
def test_forward_and_gradients(degree, dtype, device):
    torch.manual_seed(123)
    ref = BSplineBasis(grid_size=8, degree=degree).to(device)
    opt = BSplineBasisOptimized(grid_size=8, degree=degree).to(device)
    # Interior, exterior, nudos y extremos: comprueba valores de forward.
    knots = ref.knots.to(device=device, dtype=dtype)
    samples = torch.cat((torch.rand(100, device=device, dtype=dtype) * 2.4 - 1.2,
                         knots, torch.tensor([-1.0, 1.0, -1.2, 1.2],
                                             device=device, dtype=dtype)))
    atol = 2e-5 if dtype == torch.float32 else 1e-11
    torch.testing.assert_close(ref(samples), opt(samples), rtol=1e-5, atol=atol)

    # Gradientes solo en puntos alejados de los nudos, donde son comparables.
    # El gradiente de sum(B) sería trivial (=0 en el interior): usar pesos variados.
    x0 = (torch.rand(128, device=device, dtype=dtype) * 1.8 - 0.9)
    distances = (x0[:, None] - knots[None, :]).abs().amin(dim=1)
    x0 = x0[distances > 1e-3]
    xr = x0.clone().detach().requires_grad_(True)
    xo = x0.clone().detach().requires_grad_(True)
    weights = torch.randn(x0.numel(), ref.n_basis, device=device, dtype=dtype)
    yr = (ref(xr) * weights).sum()
    yo = (opt(xo) * weights).sum()
    gr, = torch.autograd.grad(yr, xr)
    go, = torch.autograd.grad(yo, xo)
    torch.testing.assert_close(gr, go, rtol=1e-4, atol=1e-4 if dtype == torch.float32 else 1e-10)
