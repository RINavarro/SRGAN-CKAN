"""Equivalencia del checkpoint final, con pesos idénticos."""
import torch
import KAN.KAN_Conv2d  # registra nn.KAN_Conv2d
from models.Generator import Generator


def test_checkpoint_final_forward_and_gradients_cpu():
    torch.manual_seed(17)
    opts = dict(num_residual_blocks=1, scale_factor=2, spline_degrees=(2,),
                projector_type='linear', projector_chunk_size=32)
    reference = Generator(**opts, checkpoint_final=False).train()
    candidate = Generator(**opts, checkpoint_final=True).train()
    candidate.load_state_dict(reference.state_dict())
    x = torch.randn(1, 3, 4, 4)
    x1 = x.clone().requires_grad_()
    x2 = x.clone().requires_grad_()
    y1, y2 = reference(x1), candidate(x2)
    torch.testing.assert_close(y1, y2, rtol=1e-5, atol=1e-6)
    y1.square().mean().backward()
    y2.square().mean().backward()
    torch.testing.assert_close(x1.grad, x2.grad, rtol=1e-4, atol=1e-6)
    for (name, p), (name2, q) in zip(reference.named_parameters(), candidate.named_parameters()):
        assert name == name2
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=1e-6)


def test_checkpoint_flag_does_not_change_parameters():
    opts = dict(num_residual_blocks=1, scale_factor=2, spline_degrees=(2,),
                projector_type='linear')
    a = Generator(**opts, checkpoint_final=False)
    b = Generator(**opts, checkpoint_final=True)
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters())
