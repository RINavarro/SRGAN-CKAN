"""Evaluador B-spline experimental: inversos de denominadores precalculados.

Mantiene la recurrencia densa de Cox-de Boor y la diferenciación por autograd.
No reemplaza la implementación de referencia sin validación experimental.
"""

import torch
from torch import nn
from torch.profiler import record_function


class BSplineBasisOptimized(nn.Module):
    def __init__(self, grid_size: int = 8, degree: int = 3,
                 grid_range: tuple[float, float] = (-1.0, 1.0)):
        super().__init__()
        if not isinstance(grid_size, int) or grid_size < 1:
            raise ValueError('grid_size debe ser un entero >= 1')
        if not isinstance(degree, int) or degree < 1:
            raise ValueError('degree debe ser un entero >= 1')
        a, b = map(float, grid_range)
        if not a < b:
            raise ValueError('grid_range debe satisfacer a < b')

        self.grid_size = grid_size
        self.degree = degree
        self.grid_range = (a, b)
        self.n_basis = grid_size + degree

        interior = torch.linspace(a, b, grid_size + 1, dtype=torch.float64)[1:-1]
        knots = torch.cat((
            torch.full((degree + 1,), a, dtype=torch.float64),
            interior,
            torch.full((degree + 1,), b, dtype=torch.float64),
        ))
        self.register_buffer('knots', knots)

        # Los inversos dependen solo de los nudos fijos, no de x.
        # Buffers no persistentes: se reconstruyen al instanciar el módulo.
        for k in range(1, degree + 1):
            count = knots.numel() - k - 1
            left_den = knots[k:k + count] - knots[:count]
            right_den = knots[k + 1:k + 1 + count] - knots[1:1 + count]
            left_inv = torch.where(left_den > 0, left_den.clamp_min(
                torch.finfo(torch.float64).tiny).reciprocal(), torch.zeros_like(left_den))
            right_inv = torch.where(right_den > 0, right_den.clamp_min(
                torch.finfo(torch.float64).tiny).reciprocal(), torch.zeros_like(right_den))
            self.register_buffer(f'left_inv_{k}', left_inv, persistent=False)
            self.register_buffer(f'right_inv_{k}', right_inv, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with record_function('BSPLINE_BASIS_OPT'):
            return self._evaluate_basis(x)

    def _evaluate_basis(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_floating_point():
            raise TypeError('x debe ser un tensor de punto flotante')
        work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        z = x.to(dtype=work_dtype)
        t = self.knots.to(dtype=work_dtype)
        _, b = self.grid_range
        z_exp = z.unsqueeze(-1)
        basis = ((z_exp >= t[:-1]) & (z_exp < t[1:])).to(work_dtype)

        for k in range(1, self.degree + 1):
            count = t.numel() - k - 1
            left_inv = getattr(self, f'left_inv_{k}').to(dtype=work_dtype)
            right_inv = getattr(self, f'right_inv_{k}').to(dtype=work_dtype)
            left_weight = (z_exp - t[:count]) * left_inv
            right_weight = (t[k + 1:k + 1 + count] - z_exp) * right_inv
            basis = (left_weight * basis[..., :count]
                     + right_weight * basis[..., 1:count + 1])

        at_right = z == b
        last_basis = torch.nn.functional.one_hot(
            torch.full_like(z, self.n_basis - 1, dtype=torch.long),
            num_classes=self.n_basis,
        ).to(work_dtype)
        return torch.where(at_right.unsqueeze(-1), last_basis, basis)
