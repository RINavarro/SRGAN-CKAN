import torch

def autocast(device, precision):
    return torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=precision=='bf16')
