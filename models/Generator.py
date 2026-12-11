"""Generador SRGAN-CKAN con perfil de grados por bloque residual."""
import math
import torch
from collections.abc import Sequence

from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.utils.checkpoint import checkpoint_sequential

from models.ResidualBlock import ResidualBlock
from models.operators import make_operator


class Generator(nn.Module):
    """Generador SRGAN con d_l variable en cada bloque residual.

    spline_degrees=None: todos los bloques usan external_spline_degree.
    spline_degrees=int: grado uniforme explícito.
    spline_degrees=secuencia: un grado por bloque residual.

    Las capas externas usan external_spline_degree, independientemente
    del perfil residual, para aislar su efecto en los experimentos.
    """

    def __init__(self, num_residual_blocks=16, scale_factor=4, norm: str = 'in',
                 post_activation: bool = True, spline_degrees=None,
                 external_spline_degree: int = 3, grid_size: int = 8,
                 projector_type: str = 'spline', chunk_pixels: int = 8192,
                 projector_chunk_size: int = 256, checkpoint_final: bool = False,
                 basis_backend: str = 'original',
                 checkpoint_chunks: bool = False, *, channels=64, residual_operators=None,
                 external_operators=None, grid_range=(-1., 1.), residual_checkpointing=True,
                 residual_scale: float = 1.0):
        super().__init__()
        if scale_factor not in (2, 4, 8):
            raise ValueError('scale_factor debe ser 2, 4 u 8')
        if isinstance(num_residual_blocks, bool) or not isinstance(num_residual_blocks, int) or num_residual_blocks < 1:
            raise ValueError('num_residual_blocks debe ser un entero positivo')
        if isinstance(external_spline_degree, bool) or not isinstance(external_spline_degree, int) or external_spline_degree < 1:
            raise ValueError('external_spline_degree debe ser un entero positivo')

        if spline_degrees is None:
            profile = (external_spline_degree,) * num_residual_blocks
        elif isinstance(spline_degrees, int) and not isinstance(spline_degrees, bool):
            profile = (spline_degrees,) * num_residual_blocks
        elif isinstance(spline_degrees, Sequence) and not isinstance(spline_degrees, (str, bytes)):
            profile = tuple(spline_degrees)
        else:
            raise ValueError('spline_degrees debe ser None, entero o secuencia de enteros')
        if len(profile) != num_residual_blocks:
            raise ValueError(f'Se esperaban {num_residual_blocks} grados, se recibieron {len(profile)}')
        if any(isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in profile):
            raise ValueError('Cada grado debe ser un entero positivo')
        self.spline_degrees = profile
        self.external_spline_degree = external_spline_degree
        self.projector_type = projector_type
        self.basis_backend = basis_backend
        self.checkpoint_final = bool(checkpoint_final)

        kinds = residual_operators if residual_operators is not None else [projector_type]*num_residual_blocks
        if len(kinds) != num_residual_blocks:
            raise ValueError("Invalid residual operator count")
        external = external_operators or {}
        self.residual_checkpointing = residual_checkpointing

        def conv(cin, cout, kernel, padding, degree, location):
            return make_operator(external.get(location, projector_type),
                cin,
                cout,
                kernel_size=kernel,
                padding=padding,
                grid_size=grid_size,
                spline_degree=degree,
                grid_range=grid_range,
                chunk_pixels=chunk_pixels,
                projector_chunk_size=projector_chunk_size,
                basis_backend=basis_backend,
                checkpoint_chunks=checkpoint_chunks,
            )

        def norm_layer(kind, c):
            if kind == 'bn':
                return nn.BatchNorm2d(c, affine=True)
            if kind == 'in':
                return nn.InstanceNorm2d(c, affine=True, track_running_stats=False)
            if kind == 'none':
                return nn.Identity()
            raise ValueError(f'norm inválido: {kind}')

        self.initial = nn.Sequential(conv(3, channels, 9, 4, external_spline_degree, "initial"), nn.PReLU())
        self.res_blocks = nn.Sequential(*[
            ResidualBlock(
                channels,
                norm=norm,
                post_activation=post_activation,
                spline_degree=d,
                grid_size=grid_size,
                projector_type=kind,
                grid_range=grid_range,
                chunk_pixels=chunk_pixels,
                projector_chunk_size=projector_chunk_size,
                basis_backend=basis_backend,
                checkpoint_chunks=checkpoint_chunks,
                residual_scale=residual_scale,
            )
            for d, kind in zip(profile, kinds)
        ])
        self.post_res = nn.Sequential(conv(channels, channels, 3, 1, external_spline_degree, "post_residual"),
                                      norm_layer(norm, channels))
        up_layers = []
        for _ in range(int(math.log2(scale_factor))):
            up_layers += [conv(channels, channels*4, 3, 1, external_spline_degree, "upsampling"),
                          nn.PixelShuffle(2), nn.PReLU()]
        self.upsample = nn.Sequential(*up_layers)
        self.final = nn.Sequential(conv(channels, 3, 9, 4, external_spline_degree, "final"), nn.Tanh())
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.KAN_Conv2d):
                continue
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.PReLU):
                nn.init.constant_(m.weight, 0.25)
            # No reinicializar nn.Linear de los proyectores spline.

    def forward(self, x):
        initial = self.initial(x)
        segments = max(1, min(4, len(self.res_blocks)))
        if self.residual_checkpointing and self.training and torch.is_grad_enabled():
            x = checkpoint_sequential(self.res_blocks, segments=segments,
                                      input=initial, use_reentrant=False)
        else:
            x = self.res_blocks(initial)
        x = self.post_res(x) + initial
        x = self.upsample(x)
        if self.checkpoint_final and self.training and torch.is_grad_enabled():
            x = checkpoint(self.final[0], x, use_reentrant=False)
            return self.final[1](x)
        return self.final(x)
