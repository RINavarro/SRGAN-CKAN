import pytest
import torch
from models.ResidualBlock import ResidualBlock
from configuration import load_config, build_generator

@pytest.mark.parametrize('kind', ['cnn', 'linear', 'spline'])
def test_scaled_branch(kind):
    block = ResidualBlock(2, norm='none', projector_type=kind, residual_scale=0.1)
    x = torch.randn(1, 2, 4, 4)
    torch.testing.assert_close(block(x), block.post_act(x + 0.1 * block.block(x)))
    legacy = ResidualBlock(2, norm='none', projector_type=kind)
    legacy.load_state_dict(block.state_dict())
    torch.testing.assert_close(legacy(x), legacy.post_act(x + legacy.block(x)))

@pytest.mark.parametrize('value', [0, -1, 2, float('nan'), True])
def test_invalid_scale(value):
    with pytest.raises(ValueError):
        ResidualBlock(2, residual_scale=value)

def test_config_propagation():
    g = build_generator(load_config('configs/cnn.yaml'))
    assert all(b.residual_scale == 0.1 for b in g.res_blocks)
    assert sum(p.numel() for p in g.parameters()) == 1545254
