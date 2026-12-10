import torch.nn.functional as F
from training.precision import autocast

def step(g, opt, lr, hr, precision):
    opt.zero_grad(set_to_none=True)
    with autocast(lr.device,precision): sr=g(lr)
    loss=F.mse_loss(sr.float(),hr)
    loss.backward(); opt.step()
    return {'pixel':loss.item()}
