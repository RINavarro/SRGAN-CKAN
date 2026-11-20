"""Etapa 11.3: validación del selector sin entrenar el generador completo."""
import pytest
import torch
from KAN.KANSplineProjector import KANSplineProjector
from KAN.KAN_Conv2d import KAN_Conv2d


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_projector_backend_forward_and_gradients(device):
    torch.manual_seed(123)
    reference = KANSplineProjector(4, 3, grid_size=8, spline_degree=3,
                                  chunk_size=16, basis_backend='original').to(device)
    optimized = KANSplineProjector(4, 3, grid_size=8, spline_degree=3,
                                  chunk_size=16, basis_backend='optimized').to(device)
    # Los coeficientes entrenables deben coincidir exactamente.
    optimized.load_state_dict(reference.state_dict(), strict=True)
    assert sum(p.numel() for p in reference.parameters()) == sum(p.numel() for p in optimized.parameters())
    x = torch.linspace(-0.91, 0.91, 48, device=device).reshape(12, 4)
    x_ref = x.clone().requires_grad_(True)
    x_opt = x.clone().requires_grad_(True)
    y_ref, y_opt = reference(x_ref), optimized(x_opt)
    torch.testing.assert_close(y_ref, y_opt, rtol=1e-4, atol=1e-5)
    y_ref.square().sum().backward()
    y_opt.square().sum().backward()
    torch.testing.assert_close(x_ref.grad, x_opt.grad, rtol=2e-3, atol=2e-4)
    for (name, p_ref), (other, p_opt) in zip(reference.named_parameters(), optimized.named_parameters()):
        assert name == other
        torch.testing.assert_close(p_ref.grad, p_opt.grad, rtol=2e-3, atol=2e-4)


def test_convolution_backend_selection():
    conv = KAN_Conv2d(1, 2, kernel_size=3, padding=1,
                      projector_chunk_size=16, basis_backend='optimized')
    assert conv.KAN_NM.basis_backend == 'optimized'
    with pytest.raises(ValueError, match='basis_backend'):
        KAN_Conv2d(1, 2, basis_backend='unknown')
