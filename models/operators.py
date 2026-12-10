from torch import nn
from KAN.KAN_Conv2d import KAN_Conv2d


def make_operator(kind, cin, cout, *, kernel_size, padding, **kwargs):
    if kind == "cnn":
        return nn.Conv2d(cin, cout, kernel_size, padding=padding)
    if kind not in ("linear", "spline"):
        raise ValueError(f"Unknown operator: {kind}")
    return KAN_Conv2d(cin, cout, kernel_size, padding=padding,
                      projector_type=kind, **kwargs)
