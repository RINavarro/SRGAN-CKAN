import torch
import torch.nn.functional as F
from training.precision import autocast

def step(g,d,vgg,go,do,lr,hr,cfg):
    go.zero_grad(set_to_none=True); do.zero_grad(set_to_none=True)
    with autocast(lr.device,cfg['precision']):
        sr=g(lr); real=d(hr); fake=d(sr.detach())
    dl=(F.binary_cross_entropy_with_logits(real.float(),torch.ones_like(real).float())+F.binary_cross_entropy_with_logits(fake.float(),torch.zeros_like(fake).float()))/2
    dl.backward(); do.step(); do.zero_grad(set_to_none=True)
    d.requires_grad_(False)
    try:
        with autocast(lr.device,cfg['precision']): pred=d(sr)
        # Explicit [-1,1] conversion; avoid legacy range inference.
        def features(x): return vgg.vgg(((x.float()+1)/2-vgg.mean)/vgg.std)
        with torch.no_grad(): target=features(hr)
        content=F.mse_loss(features(sr),target)
        pixel=F.mse_loss(sr.float(),hr)
        adv=F.binary_cross_entropy_with_logits(pred.float(),torch.ones_like(pred).float())
        loss=cfg['pixel_weight']*pixel+cfg['content_weight']*content+cfg['adversarial_weight']*adv
        loss.backward(); go.step()
    finally: d.requires_grad_(True)
    return {'generator':loss.item(),'discriminator':dl.item(),'pixel':pixel.item(),'content':content.item(),'adversarial':adv.item()}
